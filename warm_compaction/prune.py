"""Cold-cache tool-result pruning with lossless host archives.

The warm engine owns the policy; Hermes owns archive writes and their rollback.
No model call is made and no original tool row is changed in place.
"""
from __future__ import annotations

import logging
from typing import Any

from .rows import estimate_tokens

logger = logging.getLogger(__name__)

# Loading a skill is an instruction for the active task, not disposable output.
_PROTECTED_TOOLS = frozenset({"skill_view", "skills_list"})


def _calls(messages: list[dict[str, Any]]) -> dict[int, tuple[str, str]]:
    """Map tool-row indexes to their nearest preceding matching call."""
    by_id: dict[str, tuple[str, str]] = {}
    result: dict[int, tuple[str, str]] = {}
    for index, row in enumerate(messages):
        if not isinstance(row, dict):
            continue
        if row.get("role") == "assistant":
            for call in row.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                if isinstance(function, dict):
                    by_id[str(call.get("id") or "")] = (
                        str(function.get("name") or "unknown"),
                        function.get("arguments") if isinstance(function.get("arguments"), str) else "",
                    )
        elif row.get("role") == "tool":
            result[index] = by_id.get(str(row.get("tool_call_id") or ""), ("unknown", ""))
    return result


def _stub(tool_name: str, arguments: str, content: str) -> str:
    """Use Hermes's deterministic one-line tool summary, with a safe fallback."""
    try:
        from agent.context_compressor import _summarize_tool_result
        return _summarize_tool_result(tool_name, arguments, content)
    except Exception as error:
        logger.warning("warm_compaction prune stub failed for %s: %s", tool_name, error)
        return f"[{tool_name}] result archived; recover the original before relying on details"


def prune(
    engine: Any,
    messages: list[dict[str, Any]],
    current_tokens: int | None = None,
    *,
    cold_cache: bool = False,
    turn_start: int | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Prune old large results only after the provider cache is already cold.

    The independent ``prune_tokens`` trigger leaves full compaction cadence alone.
    A new list is returned only after every committed stub has an archive pointer
    and the measured reclaim passes its gate. Every no-op returns the input object.
    """
    trigger = int(getattr(engine, "prune_trigger_tokens", 0) or 0)
    if not cold_cache or trigger <= 0:
        return messages, 0
    if current_tokens is not None and current_tokens < trigger:
        return messages, 0
    if current_tokens is not None and current_tokens < int(getattr(engine, "_prune_rearm_tokens", 0) or 0):
        return messages, 0
    if turn_start is not None and not (
        isinstance(turn_start, int) and 0 <= turn_start < len(messages)
        and isinstance(messages[turn_start], dict) and messages[turn_start].get("role") == "user"
    ):
        return messages, 0

    boundary = len(messages) - max(0, int(getattr(engine, "protect_last_n", 6) or 0))
    if turn_start is not None:
        boundary = min(boundary, turn_start)
    # Do not split one assistant step's parallel tool results at the tail edge.
    while (0 < boundary < len(messages) and isinstance(messages[boundary], dict)
           and messages[boundary].get("role") == "tool"):
        boundary -= 1
    if boundary <= 0:
        return messages, 0

    minimum_chars = int(getattr(engine, "prune_min_result_chars", 8000) or 8000)
    calls = _calls(messages)
    pruned = list(messages)
    for index in range(boundary):
        row = messages[index]
        if not isinstance(row, dict) or row.get("role") != "tool":
            continue
        content = row.get("content")
        if not isinstance(content, str) or len(content) <= minimum_chars:
            continue
        tool_name, arguments = calls.get(index, ("unknown", ""))
        if tool_name in _PROTECTED_TOOLS or content.startswith("<persisted-output>"):
            continue
        try:
            from tools.results import has_archive_pointer
            if has_archive_pointer(content):
                continue
        except Exception:
            if "cache/pruned/" in content:
                continue
        summary = _stub(tool_name, arguments, content)
        if len(summary) >= len(content):
            continue
        pruned[index] = {**row, "content": summary}
        pruned[index].pop("api_content", None)

    changed = sum(old is not new and old != new for old, new in zip(messages, pruned))
    if not changed:
        return messages, 0
    before = sum(estimate_tokens(row) for row in messages)
    minimum_reclaim = int(getattr(engine, "prune_min_reclaim_tokens", 16_000) or 16_000)
    if before - sum(estimate_tokens(row) for row in pruned) < minimum_reclaim:
        return messages, 0

    archives: list[str] = []
    try:
        from tools.results import archive_pruned_originals, discard_archives
        pruned, archives, reverted = archive_pruned_originals(
            messages, pruned, str(getattr(engine, "_session_id", "") or ""))
        changed = sum(
            isinstance(old, dict) and isinstance(new, dict) and old.get("role") == "tool"
            and old.get("content") != new.get("content")
            for old, new in zip(messages, pruned)
        )
        reclaimed = max(0, before - sum(estimate_tokens(row) for row in pruned))
        if not changed or reclaimed < minimum_reclaim:
            discard_archives(archives)
            return messages, 0
    except Exception as error:
        try:
            discard_archives(archives)
        except Exception:
            pass
        logger.warning("warm_compaction prune archive failed; history unchanged: %s", error)
        return messages, 0

    # A rewrite must not become a once-per-turn cache break. Require fresh growth
    # beyond both the trigger and the amount just reclaimed before rearming.
    baseline = current_tokens if current_tokens is not None else before - reclaimed
    engine._prune_rearm_tokens = baseline + max(trigger, reclaimed, minimum_reclaim)
    logger.info("warm_compaction pruned %d tool results; reclaimed ~%d tokens (%d archives; %d reverted)",
                changed, reclaimed, len(archives), reverted)
    return pruned, changed

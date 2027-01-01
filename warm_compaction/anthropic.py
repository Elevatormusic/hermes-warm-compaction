"""Build a bounded warm request for the Anthropic Messages API."""

from __future__ import annotations

import copy
import json
from typing import Any
from urllib.parse import urlsplit

from .rows import api_content, attr, tool_calls_of
from .warm import HANDOFF_MAX_TOKENS, HANDOFF_MIN_TOKENS, WarmRefusal, fits, split_history

COMMON_BETAS = "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"
OPAQUE_ROWS = ("reasoning_details", "reasoning_content", "anthropic_content_blocks", "_anthropic_content_blocks")
SETTINGS = {"model", "messages", "system", "tools", "tool_choice", "max_tokens", "stream", "stop_sequences",
            "thinking", "output_config", "temperature", "top_p", "top_k", "metadata", "service_tier",
            "cache_control"}


_ROLES = frozenset({"user", "assistant", "tool", "system", "developer"})
_BLOCK_TYPES = frozenset({"text", "thinking", "redacted_thinking", "tool_use", "tool_result"})


def _refuse(subcode: str = "unspecified", **ctx: Any) -> None:
    raise WarmRefusal("source_transform_unsupported", detail={"subcode": subcode, **ctx})


def _role_label(value: Any) -> str:
    """Allowlisted role label only; never echo an arbitrary stored role string."""
    return value if isinstance(value, str) and value in _ROLES else "other"


def _text(content: Any, *, empty: str = "") -> list[dict]:
    if content is None:
        content = ""
    if isinstance(content, str):
        text = content if content.strip() else empty
        return [{"type": "text", "text": text}] if text else []
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text"
                                         and isinstance(p.get("text"), str)
                                         and set(p) <= {"type", "text", "cache_control"} for p in content):
        # Hermes 6e7b83a drops blank text blocks. Keep all bytes of each nonblank block.
        blocks = [{"type": "text", "text": p["text"]} for p in content if p["text"].strip()]
        return blocks or ([{"type": "text", "text": empty}] if empty else [])
    _refuse("non_text_part")


def _id(value: Any) -> str:
    if not isinstance(value, str) or not value or any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in value):
        sizes = {"value_len": len(value)} if isinstance(value, str) else {}
        _refuse("tool_id_empty" if not isinstance(value, str) or not value else "tool_id_charset", **sizes)
    return value


def _thinking(blocks: Any) -> list[dict]:
    if blocks is None:
        return []
    if not isinstance(blocks, list):
        _refuse("thinking_not_list")
    result = []
    for block in blocks:
        if not isinstance(block, dict):
            _refuse("thinking_block_not_dict")
        fields = {"thinking": {"type", "thinking", "signature"}, "redacted_thinking": {"type", "data"}}
        kind = block.get("type")
        if kind not in fields or set(block) != fields[kind] or any(type(v) is not str for v in block.values()):
            _refuse("thinking_block_shape")
        if not block.get("signature" if kind == "thinking" else "data"):
            _refuse("thinking_signature_missing")
        result.append(copy.deepcopy(block))
    return result


def _assistant_blocks(row: Any, text: list[dict], calls: list[dict], base_url: Any) -> list[dict]:
    if attr(row, "_anthropic_content_blocks"):
        _refuse("private_anthropic_blocks")
    details = _thinking(attr(row, "reasoning_details"))
    mirror = attr(row, "reasoning_content")
    if mirror and (not details or mirror != "\n\n".join(b["thinking"] for b in details if b["type"] == "thinking")):
        _refuse("reasoning_mirror_mismatch")
    ordered = attr(row, "anthropic_content_blocks")
    if ordered:
        if not isinstance(ordered, list):
            _refuse("blocks_not_list")
        clean = []
        for block in ordered:
            if not isinstance(block, dict):
                _refuse("blocks_block_not_dict")
            kind = block.get("type")
            if kind in ("thinking", "redacted_thinking"):
                clean.extend(_thinking([block]))
            elif kind == "text":
                clean.extend(_text([block]))
            elif kind == "tool_use" and set(block) == {"type", "id", "name", "input"}:
                clean.append(copy.deepcopy(block))
            else:
                _refuse("blocks_key_shape")
        if ([b for b in clean if b["type"] == "tool_use"] != calls
                or "\n".join(b["text"] for b in clean if b["type"] == "text") != "\n".join(b["text"] for b in text)
                or [b for b in clean if b["type"] in ("thinking", "redacted_thinking")] != details):
            _refuse("blocks_content_mismatch")
    else:
        clean = [*details, *text, *calls]
    host = (urlsplit(str(base_url or "https://api.anthropic.com")).hostname or "").lower()
    if details and host != "api.anthropic.com":
        # Generic gateways can strip or reject native signatures. That renderer is not reproduced here.
        _refuse("thinking_non_anthropic_host")
    return clean


def _rows(rows: list, *, new: bool = False, base_url: Any = None) -> list[dict]:
    """Render stored rows. Per-row refusals carry hist_index (index in rows) and an allowlisted row_role."""
    result: list[dict] = []
    pending: set[str] = set()
    pending_since: dict[str, int] = {}
    seen: set[str] = set()
    for row_idx, row in enumerate(rows):
        try:
            role = attr(row, "role")
            if role in ("system", "developer"):
                if new:
                    _refuse("system_row_in_new")
                continue
            if role != "assistant" and any(attr(row, key) for key in OPAQUE_ROWS):
                _refuse("opaque_on_non_assistant")
            if role == "tool":
                call_id = _id(attr(row, "tool_call_id"))
                if call_id not in pending or not isinstance(attr(row, "content"), str):
                    _refuse("orphan_tool_result" if call_id not in pending else "tool_content_not_str")
                pending.remove(call_id)
                pending_since.pop(call_id, None)
                content = [{"type": "tool_result", "tool_use_id": call_id,
                            "content": attr(row, "content") or "(no output)"}]
                role = "user"
            elif role in ("user", "assistant"):
                if pending:
                    _refuse("pending_tool_open")
                content = _text(api_content(row), empty="(empty message)" if role == "user" else "")
                calls = []
                for call_id, name, arguments in tool_calls_of(row):
                    if role != "assistant" or not isinstance(name, str) or not name:
                        _refuse("tool_call_on_non_assistant" if role != "assistant" else "tool_name_invalid")
                    call_id = _id(call_id)
                    if call_id in seen:
                        _refuse("duplicate_tool_id")
                    try:
                        args = json.loads(arguments) if isinstance(arguments, str) else arguments
                    except (TypeError, ValueError):
                        _refuse("tool_args_not_json")
                    if not isinstance(args, dict):
                        _refuse("tool_args_not_object")
                    calls.append({"type": "tool_use", "id": call_id, "name": name, "input": args})
                    pending.add(call_id)
                    pending_since[call_id] = row_idx
                    seen.add(call_id)
                if role == "assistant":
                    content = _assistant_blocks(row, content, calls, base_url)
                content = content or [{"type": "text", "text": "(empty)" if role == "assistant" else "(empty message)"}]
            else:
                _refuse("unsupported_role")
            if result and result[-1]["role"] == role:
                if role == "assistant" and any(b["type"] in ("thinking", "redacted_thinking") for b in content):
                    _refuse("adjacent_assistant_thinking_merge")
                result[-1]["content"].extend(content)
            else:
                result.append({"role": role, "content": content})
        except WarmRefusal as exc:
            if exc.code == "source_transform_unsupported":
                exc.detail.setdefault("hist_index", row_idx)
                exc.detail.setdefault(
                    "row_role", _role_label(attr(row, "role") if isinstance(row, dict) else None))
            raise
    if pending:
        _refuse("pending_tool_at_end", pending_count=len(pending),
                hist_index=min(pending_since.values()),
                hist_count=len(rows) if isinstance(rows, list) else None)
    return result


def _native_rows(rows: Any) -> list[dict]:
    """Normalize wire messages. Refusals carry wire_index (index in wire messages), never block text."""
    if not isinstance(rows, list):
        _refuse("native_messages_not_list")
    normalized = []
    for row_idx, row in enumerate(rows):
        try:
            if not isinstance(row, dict) or set(row) != {"role", "content"} or row["role"] not in ("user", "assistant"):
                _refuse("native_row_shape")
            blocks = _text(row["content"]) if isinstance(row["content"], str) else row["content"]
            if not isinstance(blocks, list):
                _refuse("native_content_not_blocks")
            clean = []
            for block in blocks:
                if not isinstance(block, dict):
                    _refuse("native_block_not_dict")
                part = {k: v for k, v in block.items() if k != "cache_control"}
                kind = part.get("type")
                if kind in ("thinking", "redacted_thinking") and row["role"] == "assistant":
                    clean.extend(_thinking([part]))
                    continue
                fields = {"text": {"type", "text"}, "tool_use": {"type", "id", "name", "input"},
                          "tool_result": {"type", "tool_use_id", "content"}}
                if kind not in fields or set(part) != fields[kind]:
                    _refuse("native_block_shape")
                clean.append(part)
            normalized.append({"role": row["role"], "content": clean})
        except WarmRefusal as exc:
            if exc.code == "source_transform_unsupported":
                exc.detail.setdefault("wire_index", row_idx)
                exc.detail.setdefault(
                    "wire_role", _role_label(row.get("role")) if isinstance(row, dict) else "other")
            raise
    return normalized


def _block_types(msg: Any) -> tuple[list[str], int]:
    blocks = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(blocks, list):
        return [], 0
    labels = [
        block["type"] if isinstance(block, dict) and isinstance(block.get("type"), str)
        and block["type"] in _BLOCK_TYPES else ("non_dict" if not isinstance(block, dict) else "other")
        for block in blocks[:16]
    ]
    return labels, len(blocks)


def _block_texts(msg: Any) -> list[str]:
    blocks = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(blocks, list):
        return []
    texts = []
    for block in blocks:
        if isinstance(block, dict):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                texts.append(block["text"])
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), str):
                texts.append(block["content"])
    return texts


def _native_compare_detail(actual: Any, expected: list, hist_count: int) -> dict[str, Any]:
    """Bounded summary of the first differing native message pair; never block text or tool input."""
    got_list = actual if isinstance(actual, list) else []
    first_diff = 0
    limit = min(len(got_list), len(expected))
    while first_diff < limit and got_list[first_diff] == expected[first_diff]:
        first_diff += 1
    detail: dict[str, Any] = {
        "stage": "native_compare",
        "subcode": "native_messages_differ",
        "hist_count": hist_count,
        "wire_count": len(got_list) if isinstance(actual, list) else 0,
        "expected_count": len(expected),
        "first_diff_index": first_diff,
        "wire_index": first_diff,
    }
    if first_diff >= len(got_list):
        detail["got_exhausted"] = True
    if first_diff >= len(expected):
        detail["want_exhausted"] = True
    if first_diff < len(got_list) and first_diff < len(expected):
        got_msg, want_msg = got_list[first_diff], expected[first_diff]
        if isinstance(got_msg, dict):
            detail["got_role"] = _role_label(got_msg.get("role"))
        if isinstance(want_msg, dict):
            detail["want_role"] = _role_label(want_msg.get("role"))
        got_labels, got_count = _block_types(got_msg)
        want_labels, want_count = _block_types(want_msg)
        detail["got_types"] = got_labels
        detail["want_types"] = want_labels
        detail["got_block_count"] = got_count
        detail["want_block_count"] = want_count
        got_texts, want_texts = _block_texts(got_msg), _block_texts(want_msg)
        detail["text_len_got"] = sum(len(t) for t in got_texts)
        detail["text_len_want"] = sum(len(t) for t in want_texts)
        detail["leading_ws_only"] = (
            len(got_texts) == len(want_texts)
            and any(g != w for g, w in zip(got_texts, want_texts))
            and all(g == w.strip() for g, w in zip(got_texts, want_texts))
        )
    return detail


def check_source(body: dict[str, Any], history: list, base_url: Any = None, native_type: str | None = None) -> None:
    """Check that the text and tool data in the captured prefix describe the stored history."""
    del native_type
    try:
        expected = _rows(history, base_url=base_url)
    except WarmRefusal as exc:
        if exc.code == "source_transform_unsupported":
            exc.detail["stage"] = "project_rows"
        raise
    try:
        actual = _native_rows(body.get("messages"))
    except WarmRefusal as exc:
        if exc.code == "source_transform_unsupported":
            exc.detail["stage"] = "native_normalize"
        raise
    if actual != expected:
        _refuse(**_native_compare_detail(actual, expected, len(history) if isinstance(history, list) else 0))


def build_request(capture: dict[str, Any], messages: list, route: tuple, context_length: int,
                  instruction: str, native_type: str | None = None) -> dict[str, Any]:
    """Keep the native prefix and append a text and tool handoff turn."""
    del native_type
    if route[2] != "anthropic_messages":
        raise WarmRefusal("api_mode_unsupported")
    if tuple(capture["route"]) != tuple(route):
        raise WarmRefusal("route_changed")
    body = capture.get("body")
    if body is None:
        raise WarmRefusal(capture.get("refusal") or "settings_unsupported")
    if set(body) - SETTINGS or not isinstance(body.get("messages"), list):
        raise WarmRefusal("settings_unsupported")
    if isinstance(body.get("output_config"), dict) and set(body["output_config"]) - {"effort"}:
        raise WarmRefusal("settings_unsupported")
    choice = body.get("tool_choice")
    if choice is not None and choice not in ({"type": "auto"}, {"type": "none"}):
        raise WarmRefusal("settings_unsupported")
    if any(not isinstance(t, dict) or "input_schema" not in t or t.get("type") for t in body.get("tools", [])):
        raise WarmRefusal("settings_unsupported")
    new_rows, trailing = split_history(capture, messages)
    check_source(body, messages[:len(capture["digests"])], route[1])
    try:
        added = _rows([*new_rows, *trailing], new=True, base_url=route[1])
    except WarmRefusal as exc:
        if exc.code == "source_transform_unsupported":
            exc.detail["stage"] = "build_append"
            if "hist_index" in exc.detail:
                exc.detail["append_index"] = exc.detail.pop("hist_index")
        raise
    block = {"type": "text", "text": instruction}
    if added and added[-1]["role"] == "user":
        added[-1]["content"].append(block)
    else:
        added.append({"role": "user", "content": [block]})
    if body["messages"] and added and body["messages"][-1]["role"] == added[0]["role"]:
        # Merging into the old turn would change its cache boundary or a thinking signature.
        _refuse("merge_into_captured_last_row", stage="build_append")
    request = copy.deepcopy(body)
    request["messages"].extend(added)
    request["stream"] = False
    request.pop("stop_sequences", None)
    limit = body.get("max_tokens")
    limit = limit if type(limit) is int and limit > 0 else HANDOFF_MAX_TOKENS
    request["max_tokens"] = min(max(limit, HANDOFF_MIN_TOKENS), HANDOFF_MAX_TOKENS)
    thinking = request.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "enabled":
        budget = thinking.get("budget_tokens")
        if type(budget) is not int or budget <= 0:
            raise WarmRefusal("settings_unsupported")
        request["max_tokens"] = max(request["max_tokens"], budget + HANDOFF_MIN_TOKENS)
    if not fits(request, context_length, capture.get("prompt_tokens"), len(body["messages"]),
                api_mode="anthropic_messages"):
        raise WarmRefusal("capacity")
    return request


def route_headers(key: str, base_url: Any, existing_headers: dict, provider: str = "") -> dict[str, str]:
    """Use API-key auth for native Anthropic and ordinary Messages gateways. Refuse other auth routes."""
    url = urlsplit(str(base_url or "https://api.anthropic.com"))
    host = (url.hostname or "").lower()
    oauth = key and not key.startswith("sk-ant-api") and key.startswith(("sk-ant-", "eyJ", "cc-"))
    if oauth or provider in {"bedrock", "nous"}:
        raise WarmRefusal("auth_unsupported")
    if any(part in host for part in ("minimax", "moonshot", "kimi", "azure", "anthropic.aws")):
        raise WarmRefusal("auth_unsupported")
    if any(host == name or host.endswith("." + name) for name in (
            "api.commandcode.ai", "palantirfoundry.com", "inference-api.nousresearch.com")):
        raise WarmRefusal("auth_unsupported")
    for name, value in existing_headers.items():
        if name.lower() == "authorization":
            raise WarmRefusal("auth_unsupported")
        if name.lower() == "x-api-key" and value != key:
            raise WarmRefusal("auth_unsupported")
    headers = {k: v for k, v in existing_headers.items() if k.lower() not in ("authorization", "x-api-key")}
    if not any(k.lower() == "anthropic-version" for k in headers):
        headers["anthropic-version"] = "2023-06-01"
    if not any(k.lower() == "anthropic-beta" for k in headers):
        headers["anthropic-beta"] = COMMON_BETAS
    if key:
        headers["x-api-key"] = key
    return headers


def parse_reply(payload: dict) -> dict[str, Any]:
    """Read the completed native message and its optional token counters."""
    try:
        if payload.get("type") != "message" or payload.get("role") != "assistant":
            raise ValueError
        blocks = payload["content"]
        if not isinstance(blocks, list) or any(not isinstance(b, dict) for b in blocks):
            raise ValueError
        text = []
        for block in blocks:
            if block.get("type") == "text":
                if not isinstance(block.get("text"), str):
                    raise ValueError
                text.append(block["text"])
        reason = payload.get("stop_reason")
        finish = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
                  "model_context_window_exceeded": "length", "tool_use": "tool_calls",
                  "refusal": "content_filter"}.get(reason)
        usage = payload.get("usage")
        usage = {} if usage is None else usage
        if not isinstance(usage, dict):
            raise ValueError
        counters = [usage.get(k) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")]
        def count(value):
            return value if type(value) is int and value >= 0 else None
        prompt = sum(counters) if all(count(v) is not None for v in counters) else None
        return {"content": "\n".join(text), "finish_reason": finish,
                "tool_calls": any(b.get("type") not in ("text", "thinking", "redacted_thinking") for b in blocks),
                "refusal": reason == "refusal", "prompt_tokens": prompt,
                "completion_tokens": count(usage.get("output_tokens")),
                "cached_tokens": count(usage.get("cache_read_input_tokens"))}
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        raise WarmRefusal("incomplete_response") from error

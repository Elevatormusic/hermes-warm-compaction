"""Optional real Hermes Agent checkout for the fork host-integration tests.

Without an importable checkout the host-only tests skip and everything else runs against
``wc_hermes_stub``. Set ``HERMES_SOURCE`` or ``HERMES_WORKSPACE`` (or place a checkout at
``<repo>/.work/hermes``) to enable the host-only tests in an interpreter that has Hermes's
dependencies installed.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

HOST_SKIP = "needs an importable Hermes Agent checkout (set HERMES_SOURCE or HERMES_WORKSPACE)"

# Every real-host module that the host-gated tests import or exercise directly.
PROBE_MODULES = (
    "agent.context_engine",
    "agent.context_compressor",
    "agent.agent_runtime_helpers",
    "agent.transports.anthropic",
    "agent.transports.codex",
    "agent.conversation_compression_reply_anchor",
    "session_rules.turns",
    "agent.tool_dispatch_helpers",
    "tools.results",
    "hermes_constants",
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _candidates() -> list[Path]:
    candidates: list[Path] = []
    for value in (os.environ.get("HERMES_SOURCE"), os.environ.get("HERMES_WORKSPACE")):
        if value and value.strip():
            candidates.append(Path(value.strip()).expanduser())
    candidates.append(REPO_ROOT / ".work" / "hermes")
    return candidates


def _find_host_source() -> Path | None:
    for candidate in _candidates():
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if (resolved / "agent").is_dir():
            return resolved
    return None


def _probe_host(source: Path) -> bool:
    source_str = str(source)
    added_path = source_str not in sys.path
    before_modules = dict(sys.modules)
    if added_path:
        sys.path.insert(0, source_str)
    importlib.invalidate_caches()
    try:
        for name in PROBE_MODULES:
            importlib.import_module(name)
    except Exception:
        # Roll back partial host imports and sys.path changes so stub-based tests never see a
        # half-imported real host (or a real ``agent.context_engine`` outside a test's stub patch).
        sys.modules.clear()
        sys.modules.update(before_modules)
        if added_path and source_str in sys.path:
            sys.path.remove(source_str)
        importlib.invalidate_caches()
        return False
    return True


HOST_SOURCE: Path | None = _find_host_source()
HOST_AVAILABLE: bool = HOST_SOURCE is not None and _probe_host(HOST_SOURCE)

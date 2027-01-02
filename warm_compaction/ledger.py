"""Work ledger: commands, their results, and file changes, extracted by code from the rows before the tail.

No model writes the ledger. A model summary keeps the goal and the state; the ledger keeps the hard facts that a
summary often drops: which command failed, with which error, and which files changed. The ledger is reference
data for the next model, not a list of tasks.
"""

from __future__ import annotations

import json
import re
from typing import Any
from collections.abc import Iterable

from .layout import COPY_HEADING, is_summary
from .rows import attr, estimate_tokens, plain_text, tool_calls_of

HEADING = "## Work ledger"
NOTE = "Recorded by the plugin from tool calls and results before this point. Reference only; not new tasks."
COMMANDS_HEADING = "### Commands"
FILES_HEADING = "### Files changed"
MAX_TOKENS = 1_000
COMMAND_CHARS = 120
DETAIL_CHARS = 200
PATH_CHARS = 200
# Argument keys that hold a shell command, and keys that hold a file path.
COMMAND_KEYS = ("command", "cmd")
PATH_KEYS = ("path", "file_path", "filepath", "filename", "target_file")
# The file action of a tool, from words in its name. The first match wins.
FILE_ACTIONS = (("delete", "deleted"), ("remove", "deleted"), ("move", "moved"), ("rename", "moved"),
                ("write", "written"), ("create", "written"), ("patch", "changed"), ("edit", "changed"),
                ("replace", "changed"), ("apply", "changed"))
# File headers of a V4A patch (the Hermes patch tool in patch mode).
PATCH_HEADER = re.compile(r"^\*\*\* (Update|Add|Delete|Move) File: (.+?)\s*$", re.MULTILINE)
PATCH_ACTIONS = {"Update": "changed", "Add": "written", "Delete": "deleted", "Move": "moved"}
# A line that reports a failure in tool output.
ERROR_LINE = re.compile(r"\b(error|errors|failed|failure|exception|traceback|fatal|denied|not found)\b", re.I)
# The exit code in plain text output ("exit code 2", "Exit status: 1").
EXIT_TEXT = re.compile(r"\bexit(?:ed)?(?: with)?(?: code| status)?[:= ]+(-?\d+)\b", re.I)


def _one_line(text: str, limit: int) -> str:
    """Collapse whitespace and keep at most limit characters (with an ellipsis when cut)."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


REPEAT_SUFFIX = re.compile(r" \(x(\d+)\)$")


def _repeat_command(line: str, amount: int = 1) -> str:
    """Add identical invocations to a rendered command row."""
    match = REPEAT_SUFFIX.search(line)
    count = (int(match.group(1)) if match else 1) + amount
    base = line[:match.start()] if match else line
    return f"{base} (x{count})"


def _exact_command_key(line: str) -> tuple[str, str, int] | None:
    """Return (full command, outcome, count) only when a prior row was not truncated."""
    repeat = REPEAT_SUFFIX.search(line)
    count = int(repeat.group(1)) if repeat else 1
    base = line[:repeat.start()] if repeat else line
    match = re.fullmatch(r"- `([^`]*)`: (.*)", base)
    if match is None:
        return None
    command, outcome = match.groups()
    if len(command) == COMMAND_CHARS and command.endswith("..."):
        return None
    return command, outcome, count


def _arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _last_error(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    if any("traceback (most recent call last)" in line.lower() for line in lines):
        return _one_line(lines[-1], DETAIL_CHARS) if lines else ""
    matches = [line for line in lines if ERROR_LINE.search(line)]
    return _one_line(matches[-1], DETAIL_CHARS) if matches else ""


def _result_details(result: str | None) -> tuple[str, bool, str]:
    """Return (outcome text, failed, full-output path) reported by one tool result."""
    if result is None:
        return "no result recorded", False, ""
    data: Any = None
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        pass
    if isinstance(data, dict):
        error = data.get("error")
        code = data.get("exit_code")
        output = data.get("output")
        output = output if isinstance(output, str) else ""
        full_path = data.get("full_output_path")
        full_path = full_path.strip() if isinstance(full_path, str) else ""
        if isinstance(code, int) and not isinstance(code, bool):
            detail = _one_line(str(error), DETAIL_CHARS) if error else (_last_error(output) if code else "")
            return f"exit {code}" + (f"; {detail}" if detail else ""), code != 0, full_path
        if error:
            return "error; " + _one_line(str(error), DETAIL_CHARS), True, full_path
        if data.get("success") is False:
            return "failed", True, full_path
        detail = _last_error(output)
        return ("exit unknown; " + detail if detail else "exit unknown"), False, full_path
    match = EXIT_TEXT.search(result)
    detail = _last_error(result)
    # Pruned rows carry the same pointer as plain text after the original JSON
    # has been archived. It is a reported path, never one inferred by the ledger.
    path_match = re.search(r"\bfull (?:output|result):\s*([^\s]+)", result, re.I)
    full_path = path_match.group(1) if path_match else ""
    if match:
        code = int(match.group(1))
        return f"exit {code}" + (f"; {detail}" if code and detail else ""), code != 0, full_path
    if result.lstrip().lower().startswith("error"):
        return "error; " + _one_line(result.lstrip(), DETAIL_CHARS), True, full_path
    return ("exit unknown; " + detail if detail else "exit unknown"), False, full_path


def _outcome(result: str | None) -> tuple[str, bool]:
    """Compatibility wrapper for callers that only need outcome and failure."""
    outcome, failed, _ = _result_details(result)
    return outcome, failed


def _file_action(name: str) -> str | None:
    lowered = name.lower()
    for word, action in FILE_ACTIONS:
        if word in lowered:
            return action
    return None


def _prior(messages: list, prefixes: tuple[str, ...]) -> tuple[list[str], dict[str, str]]:
    """The ledger lines of earlier summary rows, so that a later compaction keeps them."""
    commands: list[str] = []
    files: dict[str, str] = {}
    for row in messages:
        if not is_summary(row, prefixes):
            continue
        lines = plain_text(attr(row, "content")).splitlines()
        if HEADING not in lines:
            continue
        section = None
        for line in lines[lines.index(HEADING) + 1:]:
            if line in (COMMANDS_HEADING, FILES_HEADING) or line.startswith(COMMANDS_HEADING + ":"):
                section = COMMANDS_HEADING if line.startswith(COMMANDS_HEADING) else FILES_HEADING
            elif line.startswith("## ") or line == COPY_HEADING:
                break
            elif line.startswith("- ") and section == COMMANDS_HEADING:
                commands.append(line)
            elif line.startswith("- ") and section == FILES_HEADING and ": " in line:
                path, _, action = line[2:].rpartition(": ")
                files.pop(path, None)
                files[path] = action
    return commands, files


def entries(messages: Iterable[Any], prefixes: Iterable[str] = ()) -> tuple[list[str], dict[str, str]]:
    """Return (command lines, {path: action}) in the order of the rows, oldest first."""
    messages = list(messages)
    commands, files = _prior(messages, tuple(prefixes))
    command_keys: dict[tuple[str, str], int] = {}
    prior: list[str] = []
    for line in commands:
        parsed = _exact_command_key(line)
        if parsed is not None and parsed[:2] in command_keys:
            index = command_keys[parsed[:2]]
            prior[index] = _repeat_command(prior[index], parsed[2])
        else:
            if parsed is not None:
                command_keys[parsed[:2]] = len(prior)
            prior.append(line)
    commands = prior
    # Each result goes to the oldest earlier call with its id that has no result yet: a provider can use the same
    # call id again in a later turn, and each turn keeps its own result.
    calls: list[tuple[str, Any, list[str | None]]] = []
    waiting: dict[str, list[list[str | None]]] = {}
    for row in messages:
        if attr(row, "role") == "assistant":
            for call_id, name, raw_arguments in tool_calls_of(row):
                slot: list[str | None] = [None]
                calls.append((name, raw_arguments, slot))
                if call_id:
                    waiting.setdefault(call_id, []).append(slot)
        elif attr(row, "role") == "tool":
            pending = waiting.get(str(attr(row, "tool_call_id") or ""))
            if pending:
                pending.pop(0)[0] = plain_text(attr(row, "content"))
    for name, raw_arguments, slot in calls:
        arguments = _arguments(raw_arguments)
        outcome, failed, full_path = _result_details(slot[0])
        if full_path:
            outcome += f"; full output: {full_path}"
        command = next((arguments[key] for key in COMMAND_KEYS if isinstance(arguments.get(key), str)), None)
        if command is not None and command.strip():
            key = (command, outcome)
            if key in command_keys:
                commands[command_keys[key]] = _repeat_command(commands[command_keys[key]])
            else:
                command_keys[key] = len(commands)
                commands.append(f"- `{_one_line(command, COMMAND_CHARS).replace('`', chr(39))}`: {outcome}")
            continue
        action = _file_action(name)
        paths = [arguments[key] for key in PATH_KEYS if isinstance(arguments.get(key), str)]
        touched = [(path, action) for path in paths if action] if paths else []
        for value in arguments.values():
            if isinstance(value, str):
                touched.extend((path, PATCH_ACTIONS[kind]) for kind, path in PATCH_HEADER.findall(value))
        if failed or (touched and slot[0] is None):
            # A failed edit did not change the file, and an edit without a result is not confirmed: report a tool
            # line instead of a changed file.
            first = paths[0] if paths else touched[0][0] if touched else ""
            target = f" {_one_line(first, PATH_CHARS)}" if first else ""
            commands.append(f"- tool {_one_line(name, 60)}{target}: {outcome}")
            continue
        for path, kind in touched:
            path = _one_line(path, PATH_CHARS)
            if path:
                files.pop(path, None)
                files[path] = kind
    return commands, files


def _command_stats(commands: list[str]) -> tuple[int, int]:
    """Return (invocations, failed invocations), including deduplicated repeats."""
    total = failed = 0
    for line in commands:
        match = REPEAT_SUFFIX.search(line)
        count = int(match.group(1)) if match else 1
        base = line[:match.start()] if match else line
        outcome = base.split("`: ", 1)[1] if "`: " in base else base.split(": ", 1)[-1]
        is_failure = outcome.startswith(("error", "failed"))
        if outcome.startswith("exit "):
            code = outcome[5:].split(";", 1)[0].split(" ", 1)[0]
            is_failure = code.lstrip("-").isdigit() and int(code) != 0
        total += count
        failed += count if is_failure else 0
    return total, failed


def build(messages: Iterable[Any], prefixes: Iterable[str] = (), max_tokens: int = MAX_TOKENS) -> str:
    """Return the ledger block, or "" when it is empty.

    Successful command rows are discarded first, oldest first, followed by file
    rows. Nonzero exits and unrecorded outcomes are retained even when that makes
    the block exceed the soft token budget: dropping them would hide a failure.
    """
    commands, files = entries(messages, prefixes)
    paths = list(files.items())

    def render() -> str:
        lines = [HEADING, NOTE]
        if commands:
            total, failed = _command_stats(commands)
            lines += [f"{COMMANDS_HEADING}: {total} total, {failed} failed", *commands]
        if paths:
            lines += [FILES_HEADING, *(f"- {path}: {action}" for path, action in paths)]
        return "\n".join(lines)

    if not commands and not paths:
        return ""
    text = render()
    while estimate_tokens(text) > max_tokens and (commands or paths):
        successful = next((index for index, line in enumerate(commands)
                           if re.search(r": exit 0(?:;|$)", line)), None)
        if successful is not None:
            commands.pop(successful)
        elif paths:
            paths.pop(0)
        else:
            break
        text = render() if commands or paths else ""
    return text

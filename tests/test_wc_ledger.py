"""Unit tests for the work ledger. All rows, commands, paths, and outputs are SYNTHETIC."""

import json
import unittest

from warm_compaction import ledger
from warm_compaction.layout import COPY_HEADING
from warm_compaction.rows import estimate_tokens
from wc_fixtures import assistant, tool, user

PREFIXES = ("[HERMES PREFIX]", "[CONTEXT SUMMARY]:")


def terminal(call_id, command):
    return assistant("", [(call_id, "terminal", json.dumps({"command": command}))])


def result(call_id, output="", exit_code=0, error=None):
    return tool(call_id, json.dumps({"output": output, "exit_code": exit_code, "error": error}))


SESSION = [
    user("Synthetic task: fix tests/test_dates.py."),
    terminal("c1", "pytest tests/test_dates.py -q"),
    result("c1", "F.\nFAILED tests/test_dates.py::test_parse_dates - ValueError: unconverted data remains: Z\n"
                 "1 failed, 1 passed", exit_code=1),
    assistant("", [("c2", "read_file", json.dumps({"path": "src/dates.py"}))]),
    tool("c2", "def parse_date(text): ..."),
    assistant("", [("c3", "patch", json.dumps({"path": "src/dates.py", "old_string": "a", "new_string": "b"}))]),
    tool("c3", json.dumps({"success": True})),
    terminal("c4", "pytest tests/test_dates.py -q"),
    result("c4", "..\n2 passed in 0.04s", exit_code=0),
    assistant("", [("c5", "write_file", json.dumps({"path": "CHANGELOG.md", "content": "- Accept Z."}))]),
    tool("c5", json.dumps({"success": True})),
]


class LedgerTest(unittest.TestCase):
    def test_commands_keep_the_exit_code_and_the_last_error_line(self):
        text = ledger.build(SESSION, PREFIXES)
        # The last error-matching output line is kept (here pytest's summary line follows the FAILED line).
        self.assertIn("- `pytest tests/test_dates.py -q`: exit 1; 1 failed, 1 passed", text)
        self.assertNotIn("FAILED tests/test_dates.py::test_parse_dates", text)
        self.assertIn("- `pytest tests/test_dates.py -q`: exit 0", text)
        self.assertLess(text.index("exit 1"), text.index("exit 0"))
        self.assertIn("### Commands: 2 total, 1 failed", text)
        # An indented traceback keeps only its final error line, not the traceback or file frames.
        tb = "Traceback (most recent call last):\n  File \"bad.py\", line 1\nValueError: final detail"
        traceback_text = ledger.build([terminal("tb1", "python bad.py"), result("tb1", tb, exit_code=1)], PREFIXES)
        self.assertIn("- `python bad.py`: exit 1; ValueError: final detail", traceback_text)
        self.assertNotIn("Traceback", traceback_text)
        self.assertNotIn('File "bad.py"', traceback_text)

    def test_changed_files_are_listed_and_reads_are_not(self):
        text = ledger.build(SESSION, PREFIXES)
        files = text.split(ledger.FILES_HEADING, 1)[1]
        self.assertIn("- src/dates.py: changed", files)
        self.assertIn("- CHANGELOG.md: written", files)
        self.assertEqual(files.count("src/dates.py"), 1)

    def test_the_block_has_the_heading_and_the_reference_note(self):
        lines = ledger.build(SESSION, PREFIXES).splitlines()
        self.assertEqual(lines[:2], [ledger.HEADING, ledger.NOTE])

    def test_no_tool_calls_give_no_block(self):
        self.assertEqual(ledger.build([user("hi"), assistant("hello")], PREFIXES), "")

    def test_a_failed_edit_is_a_tool_line_not_a_changed_file(self):
        edit = json.dumps({"path": "src/x.py", "old_string": "a", "new_string": "b"})
        rows = [assistant("", [("e1", "patch", edit)]),
                tool("e1", json.dumps({"success": False, "error": "old_string not found in src/x.py"}))]
        text = ledger.build(rows, PREFIXES)
        self.assertIn("- tool patch src/x.py: error; old_string not found in src/x.py", text)
        self.assertNotIn(ledger.FILES_HEADING, text)

    def test_an_edit_without_a_result_is_a_tool_line_not_a_changed_file(self):
        edit = json.dumps({"path": "src/x.py", "old_string": "a", "new_string": "b"})
        patch = json.dumps({"mode": "patch", "patch": "*** Begin Patch\n*** Update File: y.py\n@@\n-x\n+y\n"})
        text = ledger.build([assistant("", [("u1", "patch", edit), ("u2", "patch", patch)])], PREFIXES)
        self.assertIn("- tool patch src/x.py: no result recorded", text)
        self.assertIn("- tool patch y.py: no result recorded", text)
        self.assertNotIn(ledger.FILES_HEADING, text)

    def test_v4a_patch_headers_give_each_file_and_action(self):
        patch = "*** Begin Patch\n*** Update File: a.py\n@@\n-x\n+y\n*** Add File: b.py\n+z\n*** Delete File: c.py\n"
        rows = [assistant("", [("p1", "patch", json.dumps({"mode": "patch", "patch": patch}))]),
                tool("p1", json.dumps({"success": True}))]
        files = ledger.build(rows, PREFIXES).split(ledger.FILES_HEADING, 1)[1]
        self.assertIn("- a.py: changed", files)
        self.assertIn("- b.py: written", files)
        self.assertIn("- c.py: deleted", files)

    def test_plain_text_results_and_terminal_errors(self):
        cases = (("make build\nexit code 2\nerror: missing header", "exit 2; error: missing header"),
                 ("Error: command not allowed", "error; Error: command not allowed"),
                 ("all good", "exit unknown"))
        for output, expected in cases:
            with self.subTest(output=output):
                rows = [terminal("t1", "make build"), tool("t1", output)]
                self.assertIn(f"- `make build`: {expected}", ledger.build(rows, PREFIXES))
        timeout = [terminal("t2", "sleep 999"),
                   result("t2", exit_code=124, error="Command timed out after 180 seconds")]
        self.assertIn("- `sleep 999`: exit 124; Command timed out after 180 seconds", ledger.build(timeout, PREFIXES))

    def test_a_reused_call_id_keeps_the_result_of_each_turn(self):
        # A provider can use the same call id again in a later turn (synthetic ids).
        rows = [terminal("call_0", "pytest -q"), result("call_0", "FAILED tests/test_a.py::test_x", exit_code=1),
                terminal("call_0", "pytest -q"), result("call_0", "3 passed", exit_code=0)]
        lines = [line for line in ledger.build(rows, PREFIXES).splitlines() if line.startswith("- `")]
        self.assertEqual(lines, ["- `pytest -q`: exit 1; FAILED tests/test_a.py::test_x", "- `pytest -q`: exit 0"])

    def test_a_result_before_its_call_is_not_used(self):
        rows = [result("r1", exit_code=1), terminal("r1", "make")]
        self.assertIn("- `make`: no result recorded", ledger.build(rows, PREFIXES))

    def test_a_call_without_a_result_says_so(self):
        self.assertIn("- `ls`: no result recorded", ledger.build([terminal("n1", "ls")], PREFIXES))

    def test_commands_are_one_bounded_line_without_backticks(self):
        rows = [terminal("b1", "echo `date`\n" + "x" * 500), result("b1")]
        line = next(line for line in ledger.build(rows, PREFIXES).splitlines() if line.startswith("- `"))
        self.assertNotIn("\n", line)
        self.assertLessEqual(len(line), ledger.COMMAND_CHARS + 40)
        self.assertEqual(line.count("`"), 2)

    def test_the_oldest_commands_go_first_when_the_block_is_too_large(self):
        rows = []
        for index in range(60):
            rows += [terminal(f"k{index}", f"run step {index}"), result(f"k{index}", exit_code=0)]
        rows += [assistant("", [("w1", "write_file", json.dumps({"path": "out.txt", "content": "x"}))]),
                 tool("w1", json.dumps({"success": True}))]
        text = ledger.build(rows, PREFIXES, max_tokens=200)
        self.assertLessEqual(estimate_tokens(text), 200)
        self.assertIn("run step 59", text)
        self.assertNotIn("run step 0`", text)
        self.assertIn("- out.txt: written", text)

    def test_a_budget_below_the_heading_gives_no_block(self):
        # When everything in the ledger is droppable (exit 0 commands / files), a budget below the heading
        # leaves no block.
        ok_only = [terminal("ok1", "ls"), result("ok1", "file.txt", exit_code=0)]
        self.assertEqual(ledger.build(ok_only, PREFIXES, max_tokens=5), "")
        # Nonzero exits are never dropped to fit: SESSION keeps its failed command even at max_tokens=5,
        # while the exit 0 command and file rows are dropped first.
        kept = ledger.build(SESSION, PREFIXES, max_tokens=5)
        self.assertIn("- `pytest tests/test_dates.py -q`: exit 1; 1 failed, 1 passed", kept)
        self.assertNotIn("exit 0", kept)
        self.assertNotIn(ledger.FILES_HEADING, kept)
        self.assertIn("### Commands: 1 total, 1 failed", kept)

    def test_identical_commands_share_a_repeat_count_across_legacy_and_new_headings(self):
        repeated = [terminal("f1", "python same.py"), result("f1", "Error: same failure", exit_code=1),
                    terminal("f2", "python same.py"), result("f2", "Error: same failure", exit_code=1)]
        text = ledger.build(repeated, PREFIXES)
        lines = [line for line in text.splitlines() if line.startswith("- `python same.py`")]
        self.assertEqual(lines, ["- `python same.py`: exit 1; Error: same failure (x2)"])
        self.assertIn("### Commands: 2 total, 2 failed", text)
        # A prior summary with a legacy bare '### Commands' heading is still parsed; its command and a new
        # identical command share one repeat count and are re-rendered under the counted heading.
        previous = ledger.build(repeated[:2], PREFIXES)
        legacy = previous.replace("### Commands: 1 total, 1 failed", ledger.COMMANDS_HEADING)
        self.assertIn("\n" + ledger.COMMANDS_HEADING + "\n", legacy)
        later = [{"role": "user", "content": legacy, "_compressed_summary": True}, *repeated[:2]]
        merged = ledger.build(later, PREFIXES)
        self.assertIn("- `python same.py`: exit 1; Error: same failure (x2)", merged)
        self.assertNotIn("(x3)", merged)
        self.assertIn("### Commands: 2 total, 2 failed", merged)

    def test_a_later_compaction_keeps_the_ledger_of_the_earlier_summary(self):
        first = ledger.build(SESSION, PREFIXES)
        content = f"[CONTEXT SUMMARY]:\n## Goal\n- x\n\n{first}\n\n{COPY_HEADING}\n\n(none)"
        summary_row = {"role": "user", "content": content, "_compressed_summary": True}
        later = [summary_row, terminal("z1", "pytest -q"),
                 result("z1", "FAILED tests/test_api.py::test_timeout - AssertionError: 30 != 60", exit_code=1),
                 assistant("", [("z2", "patch", json.dumps({"path": "src/dates.py", "old_string": "b",
                                                             "new_string": "c"}))]),
                 tool("z2", json.dumps({"success": True}))]
        text = ledger.build(later, PREFIXES)
        self.assertIn("- `pytest tests/test_dates.py -q`: exit 1; 1 failed, 1 passed", text)
        self.assertIn("- `pytest tests/test_dates.py -q`: exit 0", text)
        self.assertIn("### Commands: 3 total, 2 failed", text)
        self.assertIn("- `pytest -q`: exit 1; FAILED tests/test_api.py::test_timeout", text)
        files = text.split(ledger.FILES_HEADING, 1)[1].splitlines()
        self.assertEqual([line for line in files if line], ["- CHANGELOG.md: written", "- src/dates.py: changed"])
        self.assertEqual(text.count(ledger.HEADING), 1)


if __name__ == "__main__":
    unittest.main()

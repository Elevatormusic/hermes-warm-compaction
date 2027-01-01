from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import wc_hermes_stub
from wc_fork_host import HOST_AVAILABLE, HOST_SKIP
from warm_compaction import handoff, ledger
from warm_compaction.rows import estimate_tokens


def tool_round(call_id: str, command: str, result: dict) -> list[dict]:
    return [
        {"role": "assistant",
         "tool_calls": [{"id": call_id,
                         "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)},
    ]


class HandoffTests(unittest.TestCase):
    def summary(self, with_unverified: bool = False) -> str:
        headings = list(handoff.HEADINGS)
        if not with_unverified:
            headings.remove("## Unverified")
        return "\n".join(
            f"{heading}\n" + (f'- "concrete fact {index}"' if heading == "## User instructions"
                              else f"- concrete fact {index}")
            for index, heading in enumerate(headings))

    def test_unverified_is_optional_and_ordered(self) -> None:
        text, reason = handoff.gate_content(self.summary(False))
        self.assertIsNone(reason)
        self.assertIsNotNone(text)
        text, reason = handoff.gate_content(self.summary(True))
        self.assertIsNone(reason)
        self.assertIsNotNone(text)
        bad = self.summary(True).replace("## Unverified\n- concrete fact 5\n", "")
        bad = bad.replace("## Goal\n", "## Unverified\n- concrete fact 6\n## Goal\n", 1)
        self.assertEqual(handoff.gate_content(bad)[1], "heading_order")

    def test_instruction_contains_retrieval_and_unverified_rules(self) -> None:
        text = handoff.build_instruction()
        self.assertIn("## Unverified", text)
        self.assertIn("cite the path", text)
        self.assertIn("command or path", text)
        self.assertIn("optional", text)

    def test_filler_gate_warns_without_rejecting(self) -> None:
        text = self.summary(False).replace("- concrete fact 0", "- unknown")
        self.assertEqual(handoff.gate_content(text)[1], None)
        self.assertIn("goal_placeholder", handoff.filling_warnings(text))
        self.assertEqual(handoff.filling_warnings(self.summary(False)), [])

    def test_transcript_pointer_has_search_and_scroll_arguments(self) -> None:
        text = handoff.transcript_pointer("session-abc")
        self.assertIn("session-abc", text)
        self.assertIn("session_search", text)
        self.assertIn("around_message_id", text)
        self.assertEqual(handoff.transcript_pointer(""), "")


class LedgerTests(unittest.TestCase):
    def test_budget_drops_successes_before_failures(self) -> None:
        messages = [
            {"role": "user", "content": "run"},
            *tool_round("bad", "python bad.py", {"exit_code": 2, "output": "Traceback: failure"}),
            *tool_round("ok", "python ok.py", {"exit_code": 0, "output": "done"}),
        ]
        full = ledger.build(messages)
        reduced = ledger.build(messages, max_tokens=max(1, estimate_tokens(full) - 1))
        self.assertIn("python bad.py", reduced)
        self.assertIn("exit 2", reduced)
        self.assertNotIn("python ok.py", reduced)

    def test_nonzero_exits_are_never_dropped_to_fit(self) -> None:
        messages = [{"role": "user", "content": "run"}]
        for index in range(4):
            messages += tool_round(f"bad-{index}", f"python bad{index}.py",
                                   {"exit_code": index + 1, "output": "failure"})
        reduced = ledger.build(messages, max_tokens=1)
        for index in range(4):
            self.assertIn(f"python bad{index}.py", reduced)
            self.assertIn(f"exit {index + 1}", reduced)

    def test_full_output_path_is_copied_only_when_exposed(self) -> None:
        messages = [{"role": "user", "content": "run"},
                    *tool_round("long", "python long.py",
                                {"exit_code": 0, "output": "cut", "full_output_path": "C:/tmp/full-output.log"})]
        text = ledger.build(messages)
        self.assertIn("full output: C:/tmp/full-output.log", text)
        without_path = [{"role": "user", "content": "run"},
                        *tool_round("short", "python short.py",
                                    {"exit_code": 0, "output": "C:/tmp/not-a-result-field.log"})]
        self.assertNotIn("full output:", ledger.build(without_path))

    def test_traceback_keeps_only_its_final_error_line(self) -> None:
        output = "Traceback (most recent call last):\n  File \"bad.py\", line 1\nValueError: final detail"
        messages = [*tool_round("bad", "python bad.py", {"exit_code": 1, "output": output})]
        text = ledger.build(messages)
        self.assertIn("ValueError: final detail", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn('File "bad.py"', text)

    def test_command_text_is_capped_at_120_characters(self) -> None:
        messages = tool_round("long-command", "python " + "x" * 150, {"exit_code": 0, "output": "done"})
        line = next(line for line in ledger.build(messages).splitlines() if line.startswith("- `"))
        self.assertLessEqual(len(line.split("`")[1]), 120)
        self.assertTrue(line.split("`")[1].endswith("..."))

    def test_identical_command_results_are_deduplicated(self) -> None:
        messages = [
            *tool_round("first", "python same.py", {"exit_code": 1, "output": "Error: same failure"}),
            *tool_round("second", "python same.py", {"exit_code": 1, "output": "Error: same failure"}),
        ]
        lines = [line for line in ledger.build(messages).splitlines() if line.startswith("- `python same.py`")]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].endswith("(x2)"))

    def test_command_heading_counts_total_and_failed_invocations(self) -> None:
        messages = [
            *tool_round("first", "python same.py", {"exit_code": 1, "output": "Error: same failure"}),
            *tool_round("second", "python same.py", {"exit_code": 1, "output": "Error: same failure"}),
            *tool_round("third", "python ok.py", {"exit_code": 0, "output": "done"}),
        ]
        self.assertIn("### Commands: 3 total, 2 failed", ledger.build(messages))

    def test_prior_legacy_command_heading_is_preserved(self) -> None:
        previous = "\n".join([ledger.HEADING, ledger.NOTE, ledger.COMMANDS_HEADING, "- `python old.py`: exit 0"])
        messages = [{"role": "user", "content": previous, "_compressed_summary": True}]
        self.assertIn("- `python old.py`: exit 0", ledger.build(messages))

    def test_prior_and_new_identical_commands_share_the_repeat_count(self) -> None:
        previous = ledger.build(tool_round("first", "python same.py", {"exit_code": 1, "output": "Error: same"}))
        messages = [{"role": "user", "content": previous, "_compressed_summary": True},
                    *tool_round("second", "python same.py", {"exit_code": 1, "output": "Error: same"})]
        text = ledger.build(messages)
        lines = [line for line in text.splitlines() if line.startswith("- `python same.py`")]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].endswith("(x2)"))
        self.assertIn("### Commands: 2 total, 2 failed", text)


class PruneTests(unittest.TestCase):
    def setUp(self) -> None:
        wc_hermes_stub.install(self)
        from warm_compaction.engine import WarmCompactionEngine
        self.engine_class = WarmCompactionEngine
        self.engine = self.engine_class(settings={"prune_tokens": 1000, "prune_min_result_chars": 100,
                                                  "prune_min_reclaim_tokens": 10})
        self.engine.protect_last_n = 2
        self.engine.on_session_start("session-prune")
        self.engine.update_model("test", 100_000)

    def messages(self) -> list[dict]:
        return [
            {"role": "user", "content": "old"},
            *tool_round("large", "python large.py", {"exit_code": 0, "output": "x" * 20_000}),
            {"role": "user", "content": "latest"},
            {"role": "assistant", "content": "working"},
        ]

    @staticmethod
    def archived(messages, pruned, session_id):
        rows = [dict(row) for row in pruned]
        changed = 0
        for index, (old, new) in enumerate(zip(messages, rows)):
            if old.get("content") != new.get("content"):
                rows[index]["content"] = new["content"] + " — full result: ~/.hermes/cache/pruned/test.txt"
                changed += 1
        return rows, (["archive"] if changed else []), 0

    def test_prunes_old_large_result_only_on_cold_cache(self) -> None:
        original = self.messages()
        with patch("tools.results.archive_pruned_originals", side_effect=self.archived):
            pruned, count = self.engine.prune_tool_results_only(original, current_tokens=2000, cold_cache=True)
        self.assertIsNot(pruned, original)
        self.assertEqual(count, 1)
        self.assertEqual(len(original[2]["content"]), len(json.dumps({"exit_code": 0, "output": "x" * 20_000})))
        self.assertIn("exit 0", pruned[2]["content"])
        self.assertIn("cache/pruned/test.txt", pruned[2]["content"])
        self.assertEqual(pruned[-2:], original[-2:])

    def test_warm_cache_and_below_trigger_are_noops(self) -> None:
        for tokens, cold in ((2000, False), (999, True)):
            with self.subTest(tokens=tokens, cold=cold):
                messages = self.messages()
                with patch("tools.results.archive_pruned_originals") as archive:
                    pruned, count = self.engine.prune_tool_results_only(
                        messages, current_tokens=tokens, cold_cache=cold)
                self.assertIs(pruned, messages)
                self.assertEqual(count, 0)
                archive.assert_not_called()

    def test_running_turn_is_never_pruned(self) -> None:
        self.engine.protect_last_n = 0
        messages = [{"role": "user", "content": "old"},
                    *tool_round("new", "python new.py", {"exit_code": 0, "output": "x" * 20_000})]
        pruned, count = self.engine.prune_tool_results_only(
            messages, current_tokens=2000, cold_cache=True, turn_start=0)
        self.assertIs(pruned, messages)
        self.assertEqual(count, 0)

    def test_rearm_prevents_repeated_cache_breaks(self) -> None:
        messages = self.messages()
        with patch("tools.results.archive_pruned_originals", side_effect=self.archived):
            first, count = self.engine.prune_tool_results_only(messages, current_tokens=2000, cold_cache=True)
            second, second_count = self.engine.prune_tool_results_only(first, current_tokens=2500, cold_cache=True)
        self.assertEqual(count, 1)
        self.assertIs(second, first)
        self.assertEqual(second_count, 0)

    def test_only_a_committed_prune_invalidates_the_capture(self) -> None:
        messages = self.messages()
        with patch.object(self.engine._store, "forget") as forget:
            with patch("tools.results.archive_pruned_originals", side_effect=self.archived):
                pruned, count = self.engine.prune_tool_results_only(messages, current_tokens=2000, cold_cache=True)
            self.assertEqual(count, 1)
            self.assertIsNot(pruned, messages)
            forget.assert_called_once_with(session_id="session-prune", reason="prune")
            forget.reset_mock()
            unchanged, count = self.engine.prune_tool_results_only(messages, current_tokens=2000, cold_cache=False)
            self.assertEqual(count, 0)
            self.assertIs(unchanged, messages)
            forget.assert_not_called()

    def test_threshold_015_and_default_prune_precede_compaction(self) -> None:
        engine = self.engine_class(settings={"threshold": 0.15})
        engine.update_model("test", 1_048_576)
        self.assertEqual(engine.threshold_tokens, 157_286)
        self.assertEqual(engine.prune_trigger_tokens, 100_000)
        self.assertFalse(engine.should_compress(150_000))
        self.assertTrue(engine.should_compress(157_286))

    def test_zero_tail_protection_does_not_index_past_the_history(self) -> None:
        self.engine.protect_last_n = 0
        messages = self.messages()
        with patch("tools.results.archive_pruned_originals", side_effect=self.archived):
            pruned, count = self.engine.prune_tool_results_only(messages, current_tokens=2000, cold_cache=True)
        self.assertEqual(count, 1)
        self.assertIsNot(pruned, messages)

    @unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
    def test_real_host_archive_round_trip(self) -> None:
        # setUp installed the stand-in modules; run this round trip against the real host modules.
        with patch.dict(sys.modules):
            for name in wc_hermes_stub.MODULES:
                sys.modules.pop(name, None)
            messages = self.messages()
            original = messages[2]["content"]
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
                home = Path(temp)
                with patch("hermes_constants.get_hermes_home", return_value=home), \
                        patch("hermes_constants.display_hermes_home", return_value="~/.hermes"):
                    pruned, count = self.engine.prune_tool_results_only(messages, current_tokens=2000, cold_cache=True)
                archives = list((home / "cache" / "pruned").glob("*"))
                self.assertEqual(count, 1)
                self.assertEqual(len(archives), 1)
                self.assertEqual(archives[0].read_text(encoding="utf-8"), original)
                self.assertIn("cache/pruned/" + archives[0].name, pruned[2]["content"])
                self.assertEqual(messages[2]["content"], original)


class EngineIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        wc_hermes_stub.install(self)
        from warm_compaction.engine import WarmCompactionEngine
        self.engine_class = WarmCompactionEngine

    def test_compress_appends_recovery_pointer_and_records_filler_warning(self) -> None:
        engine = self.engine_class()
        engine.on_session_start("session-pointer")
        engine.update_model("test", 100_000)
        headings = [heading for heading in handoff.HEADINGS if heading not in handoff.OPTIONAL_HEADINGS]
        summary = "\n".join(f"{heading}\n- concrete fact" for heading in headings)
        summary = summary.replace("## User instructions\n- concrete fact", '## User instructions\n- "concrete fact"')
        summary = summary.replace("- concrete fact", "- unknown", 1)

        def fake_warm(_messages, _capture, _focus, _memory, _prefixes, record, _attempt):
            record.update(path="warm", prompt_tokens=10, cached_tokens=5)
            return summary

        messages = [{"role": "user", "content": "old request"},
                    {"role": "user", "content": "latest request"},
                    {"role": "assistant", "content": "working"}]
        with patch.object(engine, "_warm_summary", side_effect=fake_warm), \
                patch("warm_compaction.engine.layout.tail_start", return_value=(1, None)):
            compacted = engine.compress(messages)
        self.assertIsNot(compacted, messages)
        text = "\n".join(str(row.get("content") or "") for row in compacted)
        self.assertIn("## Transcript recovery", text)
        self.assertIn("session-pointer", text)
        self.assertIn("around_message_id", text)
        self.assertEqual(engine.warm_last["quality_warnings"], ["goal_placeholder"])


class SessionBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        wc_hermes_stub.install(self)
        from warm_compaction.engine import WarmCompactionEngine
        self.engine_class = WarmCompactionEngine

    def test_compression_boundary_forgets_old_and_new_session_captures(self) -> None:
        engine = self.engine_class()
        with patch.object(engine._store, "forget") as forget:
            engine.on_session_start("new-session", boundary_reason="compression", old_session_id="old-session")
        self.assertEqual([call.kwargs["session_id"] for call in forget.call_args_list],
                         ["old-session", "new-session"])


class NoticeTests(unittest.TestCase):
    def setUp(self) -> None:
        wc_hermes_stub.install(self)
        from warm_compaction.engine import WarmCompactionEngine
        self.engine_class = WarmCompactionEngine

    def test_status_uses_host_supplied_values(self) -> None:
        engine = self.engine_class()
        engine._native_notice_pending = False
        message = engine.get_automatic_compaction_status_message(
            phase="pre_api", default_message="generic", approx_tokens=150_000, threshold_tokens=157_286)
        self.assertIn("150,000", message)
        self.assertIn("157,286", message)
        self.assertIn("warm_compaction", message)


if __name__ == "__main__":
    unittest.main()

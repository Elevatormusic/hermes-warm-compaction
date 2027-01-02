"""Regression tests for user intent, copies, and handoff language."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import wc_hermes_stub
from warm_compaction import fallback, handoff, layout


class UserCopyTests(unittest.TestCase):
    def test_newer_real_user_in_tail_suppresses_stale_prepend(self) -> None:
        messages = [
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old work " + "x" * 4000},
            {"role": "assistant", "content": "latest completion"},
            {"role": "user", "content": "newest request"},
            {"role": "assistant", "content": "new work"},
        ]
        tail_tokens = sum(layout.sent_tokens(row) for row in messages[2:]) + layout.sent_tokens(messages[0])
        start, prepend = layout.tail_start(messages, tail_tokens, ())
        self.assertEqual(start, 2)
        self.assertIsNone(prepend)
        compressed = layout.build(
            messages, "## Goal\n- current\n## Current state\n- [OPEN] work\n## Next step\n- continue",
            start=start, prepend=prepend, copy_chars=1000, header_prefix="[CONTEXT SUMMARY]:",
            prefixes=(), end_marker=handoff.END_MARKER,
        )
        self.assertIsNotNone(compressed)
        self.assertIn("> old request", compressed[0]["content"])
        self.assertNotIn("old request\n\nlatest completion", compressed[0]["content"])
        self.assertEqual(compressed[-2]["content"], "newest request")

    def test_required_prepend_preserves_user_identity_and_display_kind(self) -> None:
        source = {
            "role": "user", "content": "run this", "timestamp": 123.0,
            "message_uid": "uid-user", "display_kind": "steer", "api_content": "run this",
        }
        messages = [source, {"role": "assistant", "content": "old " + "x" * 4000},
                    {"role": "assistant", "content": "working"}]
        start, prepend = layout.tail_start(messages, layout.sent_tokens(messages[-1]) + layout.sent_tokens(source), ())
        self.assertEqual(start, 2)
        self.assertIsNotNone(prepend)
        self.assertEqual(prepend["timestamp"], 123.0)
        self.assertEqual(prepend["message_uid"], "uid-user")
        self.assertEqual(prepend["display_kind"], "steer")
        self.assertEqual(source, {"role": "user", "content": "run this", "timestamp": 123.0,
                                  "message_uid": "uid-user", "display_kind": "steer", "api_content": "run this"})

    def test_copies_use_verbatim_display_text_not_sent_scaffolding(self) -> None:
        row = {"role": "user", "content": "do X",
               "api_content": "<memory-context>private scaffold</memory-context>\ndo X"}
        self.assertEqual(layout.copied_user_messages([row], 1000, ()), ["do X"])


class FallbackIntentTests(unittest.TestCase):
    def setUp(self) -> None:
        wc_hermes_stub.install(self)
        from warm_compaction.engine import WarmCompactionEngine
        self.engine_class = WarmCompactionEngine

    def test_transcript_includes_bounded_latest_tail_intent_and_completion(self) -> None:
        earlier = [{"role": "user", "content": "old request"}, {"role": "assistant", "content": "old reply"}]
        tail = [{"role": "assistant", "content": "latest completion"},
                {"role": "user", "content": "newest request"}, {"role": "assistant", "tool_calls": []}]
        content: list[str] = []
        text = fallback.transcript(earlier, (), tail_messages=tail, _content=content)
        self.assertIn("[latest user message - kept in tail]\nnewest request", text)
        self.assertIn("[latest assistant reply - kept in tail]\nlatest completion", text)
        self.assertLessEqual(len(text), fallback.TRANSCRIPT_CHARS)
        self.assertLessEqual(fallback.estimate_tokens(text), fallback.TRANSCRIPT_TOKENS)
        source = fallback._SourceTable(text, content=content)
        self.assertEqual(source.resolve("newest request"), "newest request")
        self.assertEqual(source.resolve("latest completion"), "latest completion")

    def test_engine_passes_tail_evidence_without_pretending_it_was_folded(self) -> None:
        engine = self.engine_class()
        engine.on_session_start("tail-evidence")
        engine.update_model("test", 100_000)
        messages = [{"role": "user", "content": "old request"},
                    {"role": "assistant", "content": "latest completion"},
                    {"role": "user", "content": "newest request"},
                    {"role": "assistant", "content": "working"}]
        summary = "\n".join(f"{heading}\n- concrete fact" for heading in handoff.HEADINGS
                            if heading not in handoff.OPTIONAL_HEADINGS)
        seen = {}

        def fake_summary(_llm, folded, _prefixes, **kwargs):
            seen["folded"] = folded
            seen["tail_messages"] = kwargs.get("tail_messages")
            return summary, None

        with patch.object(engine, "_warm_summary", return_value=None), \
                patch("warm_compaction.engine.layout.tail_start", return_value=(1, None)), \
                patch("warm_compaction.engine.fallback.llm_summary", side_effect=fake_summary):
            engine.compress(messages)
        self.assertEqual(seen["folded"], messages[:1])
        self.assertEqual(seen["tail_messages"], messages[1:])


class HandoffLanguageTests(unittest.TestCase):
    def summary(self, user_instructions='- "Reply in Italian."', next_step="- run the remaining check") -> str:
        values = {
            "## Goal": "- finish the requested work",
            "## User instructions": user_instructions,
            "## Current state": '- [COMPLETE] Fix "MthaRunPose"\n- [OPEN] Run the remaining check',
            "## Key facts": "- command: python -m unittest",
            "## Next step": next_step,
        }
        return "\n".join(f"{heading}\n{values[heading]}" for heading in values)

    def test_all_model_facing_structure_is_english_with_verbatim_user_quotes(self) -> None:
        self.assertIn("## Unverified", handoff.HEADINGS)
        self.assertNotIn("## Non verificato", handoff.HEADINGS)
        for text in (handoff.INSTRUCTION_TEMPLATE, fallback.FALLBACK_INSTRUCTION_TEMPLATE,
                     fallback.RELAXED_INSTRUCTION_TEMPLATE):
            self.assertIn("Write all headings, status tags, and structural prose in English.", text)
            self.assertIn("Quote user messages verbatim in their original language.", text)
            self.assertNotIn("## Non verificato", text)
        self.assertIn("latest non-cancelled user message", handoff.INSTRUCTION_TEMPLATE)
        self.assertIn('Write "- none" when no requested action remains.', handoff.INSTRUCTION_TEMPLATE)

    def test_next_step_none_is_explicitly_not_a_placeholder_warning(self) -> None:
        self.assertEqual(handoff.filling_warnings(self.summary(next_step="- none")), [])
        self.assertIn("next_step_placeholder", handoff.filling_warnings(self.summary(next_step="- unknown")))

    def test_unquoted_user_instruction_and_completed_next_step_warn(self) -> None:
        warnings = handoff.filling_warnings(self.summary(
            user_instructions="- Reply in Italian.", next_step='- Fix "MthaRunPose" again'))
        self.assertIn("user_instructions_unquoted", warnings)
        self.assertIn("next_step_overlaps_completed", warnings)
        self.assertEqual(handoff.filling_warnings(self.summary()), [])


if __name__ == "__main__":
    unittest.main()

"""Integration with Hermes's just-delivered-reply anchor guard."""
from __future__ import annotations

import unittest

from wc_fork_host import HOST_AVAILABLE, HOST_SKIP
from warm_compaction import fallback, layout

if HOST_AVAILABLE:
    from agent.conversation_compression_reply_anchor import _ensure_compressed_keeps_last_assistant_reply
    from agent.context_compressor import _SUMMARY_END_MARKER
    from session_rules.turns import split_user_originated_turn


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class ReplyAnchorTests(unittest.TestCase):
    def test_single_user_carrier_preserves_live_turn_and_allows_reply_reinsertion(self) -> None:
        original = [
            {"role": "user", "content": "finish this", "message_uid": "uid-task", "timestamp": 123.0,
             "_db_persisted": True},
            {"role": "assistant", "content": "The requested work is complete."},
        ]
        summary = "## Goal\n- finish\n## Current state\n- [COMPLETE] requested work\n## Next step\n- none"
        compressed = layout.build(
            original, summary, start=2, prepend=original[0].copy(), copy_chars=1000,
            header_prefix="[CONTEXT SUMMARY]:", prefixes=(), end_marker=_SUMMARY_END_MARKER,
        )
        self.assertIsNotNone(compressed)
        carriers = [row for row in compressed if row.get("_compressed_summary")]
        self.assertEqual(len(carriers), 1)
        self.assertEqual(carriers[0]["role"], "user")
        self.assertNotIn("_db_persisted", carriers[0])
        handoff_row, live_row = split_user_originated_turn(carriers[0])
        self.assertIsNotNone(handoff_row)
        self.assertIn("## Goal", handoff_row["content"])
        self.assertIsNotNone(live_row)
        self.assertEqual(live_row["content"], "finish this")
        self.assertEqual(live_row["message_uid"], "uid-task")
        self.assertEqual(live_row["timestamp"], 123.0)
        added = _ensure_compressed_keeps_last_assistant_reply(original, compressed, session_id="test")
        self.assertIsNotNone(added)
        self.assertEqual(added[-1]["content"], "The requested work is complete.")
        self.assertTrue(any(row.get("content") == "The requested work is complete." for row in compressed))

    def test_composite_carrier_exposes_only_its_live_user_turn(self) -> None:
        source = {"role": "user", "content": "Continue the current task", "message_uid": "uid-live"}
        compressed = layout.build(
            [{"role": "assistant", "content": "earlier"}, source], "## Goal\n- continue",
            start=1, prepend=None, copy_chars=1000, header_prefix="[CONTEXT SUMMARY]:",
            prefixes=(), end_marker=_SUMMARY_END_MARKER,
        )
        carrier = compressed[0]
        self.assertTrue(layout.is_real_user(carrier, ()))
        self.assertEqual(layout.live_user_row(carrier)["content"], "Continue the current task")
        copies = layout.copied_user_messages([carrier], total_chars=1000, prefixes=())
        self.assertEqual(copies, ["Continue the current task"])
        rendered = fallback.transcript([carrier], ())
        self.assertIn("Continue the current task", rendered)
        self.assertNotIn("[CONTEXT SUMMARY]", rendered)


if __name__ == "__main__":
    unittest.main()

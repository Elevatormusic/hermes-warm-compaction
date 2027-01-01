"""Chat Completions source diagnostics and fail-closed history anchors."""
from __future__ import annotations

import json
import unittest

from warm_compaction import warm


class ChatSourceDiagnosticTests(unittest.TestCase):
    def assert_refusal(self, body: dict, history: list, stage: str, subcode: str) -> dict:
        with self.assertRaises(warm.WarmRefusal) as caught:
            warm.check_source(body, history, "https://openrouter.ai/api/v1")
        self.assertEqual(caught.exception.code, "source_transform_unsupported")
        self.assertEqual(caught.exception.detail.get("stage"), stage)
        self.assertEqual(caught.exception.detail.get("subcode"), subcode)
        self.assertLess(len(json.dumps(caught.exception.detail)), 1500)
        return caught.exception.detail

    def test_non_system_prefix_reports_the_first_wire_row(self) -> None:
        body = {"messages": [
            {"role": "system", "content": "system"},
            {"role": "assistant", "content": "prefill"},
            {"role": "user", "content": "hello"},
        ]}
        detail = self.assert_refusal(body, [{"role": "user", "content": "hello"}],
                                     "prefix", "non_system_prefix")
        self.assertEqual(detail["wire_index"], 1)
        self.assertEqual(detail["wire_role"], "assistant")

    def test_leading_whitespace_reports_row_indices_and_lengths_not_text(self) -> None:
        secret = "PRIVATE-TEXT-MARKER"
        body = {"messages": [{"role": "user", "content": secret}]}
        detail = self.assert_refusal(body, [{"role": "user", "content": "  " + secret}],
                                     "row_match", "content")
        self.assertEqual(detail["hist_index"], 0)
        self.assertEqual(detail["wire_index"], 0)
        self.assertIs(detail["leading_ws_only"], True)
        self.assertNotIn(secret, json.dumps(detail))

    def test_reasoning_mismatch_names_only_the_extra_field(self) -> None:
        secret = "PRIVATE-REASONING-MARKER"
        history = [{"role": "assistant", "content": "answer", "reasoning_content": "shared",
                    "reasoning": "shared\n\n" + secret}]
        body = {"model": "test", "messages": [
            {"role": "assistant", "content": "answer", "reasoning_content": "shared", "reasoning": "shared"},
        ]}
        detail = self.assert_refusal(body, history, "extra_fields", "extra_fields")
        self.assertEqual(detail["hist_index"], 0)
        self.assertIn("reasoning", detail["fields"])
        self.assertNotIn(secret, json.dumps(detail))

    def test_clean_system_and_history_are_still_accepted(self) -> None:
        history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "answer"}]
        body = {"model": "test", "messages": [{"role": "system", "content": "system"}, *history]}
        self.assertIsNone(warm.check_source(body, history, "https://openrouter.ai/api/v1"))


if __name__ == "__main__":
    unittest.main()

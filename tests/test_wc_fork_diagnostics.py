"""Regression tests for bounded warm-refusal diagnostics."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import wc_hermes_stub
from warm_compaction import warm
from warm_compaction.capture import key_stamp


class RefusalTests(unittest.TestCase):
    def test_refusal_keeps_code_and_carries_structured_detail(self) -> None:
        refusal = warm.WarmRefusal(
            "source_transform_unsupported",
            detail={"stage": "row_match", "hist_index": 25, "leading_ws_only": True},
        )
        self.assertEqual(refusal.code, "source_transform_unsupported")
        self.assertEqual(refusal.args, ("source_transform_unsupported",))
        self.assertEqual(refusal.detail["hist_index"], 25)
        self.assertTrue(refusal.detail["leading_ws_only"])


class EngineDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        wc_hermes_stub.install(self)
        from warm_compaction.engine import WarmCompactionEngine
        self.engine_class = WarmCompactionEngine

    def test_refusal_detail_survives_to_status_and_log_without_content(self) -> None:
        engine = self.engine_class()
        attempt = (("model", "https://example.invalid/v1", "chat_completions"), None,
                   "openrouter", "diagnostic-session", 100_000, 15_000, 7)
        record = {"path": None, "reason": None, "prompt_tokens": None, "cached_tokens": None}
        refusal = warm.WarmRefusal("source_transform_unsupported", detail={
            "stage": "row_match", "subcode": "content", "hist_index": 25,
            "leading_ws_only": True, "content": "DO-NOT-LOG-RAW-CONTENT",
        })
        with patch("warm_compaction.engine.warm.build_request", side_effect=refusal):
            result = engine._warm_summary(
                [], {"key_stamp": key_stamp(warm.api_key_text(None))}, None, "", (), record, attempt)
        self.assertIsNone(result)
        self.assertEqual(record["reason"], "source_transform_unsupported")
        self.assertEqual(record["refusal_detail"]["hist_index"], 25)
        self.assertNotIn("content", record["refusal_detail"])

        engine._wc_attempt_serial = 7
        engine._clock = lambda: 1.25
        record["path"] = "fallback"
        with self.assertLogs("warm_compaction.engine", level="INFO") as logs:
            engine._finish(record, 0.0, 7)
        joined = "\n".join(logs.output)
        self.assertIn("refusal_detail=", joined)
        self.assertIn('"hist_index":25', joined)
        self.assertNotIn("DO-NOT-LOG-RAW-CONTENT", joined)
        self.assertEqual(engine.warm_last["refusal_detail"], record["refusal_detail"])


if __name__ == "__main__":
    unittest.main()

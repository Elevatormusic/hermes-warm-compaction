"""Diagnostics for source_transform_unsupported in the Responses and Anthropic adapters.

Hermetic unit tests: no network, no state.db. Captured wire bodies are built in memory
with the real host transports and pure host send-path helpers.
"""
from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import patch

from wc_fork_host import HOST_AVAILABLE, HOST_SKIP
from warm_compaction import anthropic, protocol, responses, warm
from warm_compaction.rows import row_digest

if HOST_AVAILABLE:
    from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
    from agent.transports.anthropic import AnthropicTransport
    from agent.transports.codex import ResponsesApiTransport

SENTINEL = "SECRET_MARKER_123"
R_BASE = "https://api.openai.com/v1"
R_CODEX_BASE = "https://chatgpt.com/backend-api/codex"
A_BASE = "https://api.anthropic.com"
R_ROUTE = ("openai", R_BASE, "codex_responses")
A_ROUTE = ("anthropic", A_BASE, "anthropic_messages")

STAGES = {"settings", "project_rows", "input_compare", "native_normalize", "native_compare", "build_append"}


def r_build(messages: list[dict], tools: list[dict] | None = None, **params) -> dict:
    params.setdefault("instructions", "You are a concise assistant.")
    return ResponsesApiTransport().build_kwargs(
        model=params.pop("model", "gpt-5.1"),
        messages=messages,
        tools=tools,
        base_url=params.pop("base_url", R_BASE),
        **params,
    )


def a_build(messages: list[dict], tools: list[dict] | None = None, **params) -> dict:
    return AnthropicTransport().build_kwargs(
        model=params.pop("model", "claude-sonnet-4-5"),
        messages=messages,
        tools=tools,
        base_url=params.pop("base_url", A_BASE),
        max_tokens=params.pop("max_tokens", 4096),
        **params,
    )


def fn_tool(name: str = "f") -> dict:
    return {"type": "function",
            "function": {"name": name, "description": "tool", "parameters": {"type": "object", "properties": {}}}}


def tool_round(call_id: str = "call_1", name: str = "f", arguments: str = "{}", output: str = "ok") -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ]},
        {"role": "tool", "tool_call_id": call_id, "content": output},
    ]


def strip_content_strings(rows: list[dict]) -> list[dict]:
    """The host assembly whitespace pass on string content (turn_request_assembly.py)."""
    return [
        {**row, "content": row["content"].strip()} if isinstance(row.get("content"), str) else dict(row)
        for row in rows
    ]


def make_capture(body: dict, history: list[dict], reply_row: dict, route: tuple) -> dict:
    return {
        "route": route,
        "body": copy.deepcopy(body),
        "digests": [row_digest(row) for row in history],
        "anchor": (id(history[0]), id(history[-1])) if history else None,
        "reply": {
            "content": reply_row.get("content") or "",
            "tool_calls": [
                [call["id"], call["function"]["name"]]
                for call in (reply_row.get("tool_calls") or [])
            ],
        },
        "prompt_tokens": 50,
    }


class DetailAssertMixin:
    def assert_detail_safe(self, detail: dict) -> None:
        self.assertIsInstance(detail, dict)
        encoded = json.dumps(detail)
        self.assertLess(len(encoded), 1500)
        for key, value in detail.items():
            self.assertIsInstance(key, str)
            if isinstance(value, list):
                self.assertLessEqual(len(value), 16)
                self.assertTrue(all(isinstance(item, str) for item in value), key)
            else:
                self.assertTrue(value is None or type(value) in (str, int, bool), (key, type(value)))
        self.assertNotIn(SENTINEL, encoded)
        self.assertNotIn("https://", encoded)
        self.assertNotIn("http://", encoded)


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class ResponseSettingsDiagnosticTests(DetailAssertMixin, unittest.TestCase):
    def clean(self) -> tuple[dict, list[dict]]:
        history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there"}]
        return r_build(history), history

    def test_temperature_int_reports_settings_stage_and_field(self) -> None:
        body, history = self.clean()
        body["temperature"] = 1
        route = ("openai", R_BASE, "codex_responses")
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*history, reply, {"role": "user", "content": "next"}]
        capture = make_capture(body, history, reply, route)

        for call in (
            lambda: responses.check_settings(body, R_BASE),
            lambda: responses.check_source(body, history, R_BASE),
            lambda: protocol.check_source(body, history, route),
            lambda: responses.build_request(capture, messages, route, 100_000, "Summarize"),
        ):
            with self.assertRaises(warm.WarmRefusal) as ctx:
                call()
            exc = ctx.exception
            self.assertEqual(exc.code, "source_transform_unsupported")
            self.assertEqual(exc.args, ("source_transform_unsupported",))
            self.assertEqual(exc.detail.get("stage"), "settings")
            self.assertEqual(exc.detail.get("field"), "temperature")
            self.assertIsInstance(exc.detail.get("subcode"), str)
            self.assert_detail_safe(exc.detail)

    def test_settings_field_shapes_report_field_names(self) -> None:
        base, history = self.clean()
        codex_base, codex_history = r_build(history, base_url=R_CODEX_BASE), history
        cases = [
            ("model", lambda b: b.__setitem__("model", "  "), "model"),
            ("instructions_ws", lambda b: b.__setitem__("instructions", " sys "), "instructions"),
            ("instructions_empty", lambda b: b.__setitem__("instructions", ""), "instructions"),
            ("reasoning_type", lambda b: b.__setitem__("reasoning", "high"), "reasoning"),
            ("include_type", lambda b: b.__setitem__("include", "web_search"), "include"),
            ("service_tier_ws", lambda b: b.__setitem__("service_tier", " flex "), "service_tier"),
            ("max_output_zero", lambda b: b.__setitem__("max_output_tokens", 0), "max_output_tokens"),
            ("max_output_bool", lambda b: b.__setitem__("max_output_tokens", True), "max_output_tokens"),
            ("cache_key_long", lambda b: b.__setitem__("prompt_cache_key", "k" * 65), "prompt_cache_key"),
            ("cache_key_ws", lambda b: b.__setitem__("prompt_cache_key", " key"), "prompt_cache_key"),
            ("tool_missing_keys", lambda b: b.__setitem__("tools", [
                {"type": "function", "name": "f", "parameters": {}}
            ]), "tools"),
            ("tool_extra_key", lambda b: b.__setitem__("tools", [
                {"type": "function", "name": "f", "description": "d", "strict": False, "parameters": {},
                 "extra_secret": SENTINEL}
            ]), "tools"),
        ]
        for label, mutate, expected_field in cases:
            with self.subTest(label=label):
                body = copy.deepcopy(base)
                mutate(body)
                with self.assertRaises(warm.WarmRefusal) as ctx:
                    responses.check_source(body, history, R_BASE)
                exc = ctx.exception
                self.assertEqual(exc.code, "source_transform_unsupported")
                self.assertEqual(exc.args, ("source_transform_unsupported",))
                self.assertEqual(exc.detail.get("stage"), "settings")
                self.assertEqual(exc.detail.get("field"), expected_field)
                self.assert_detail_safe(exc.detail)

        codex_cases = [
            ("cache_retention", lambda b: b.__setitem__("prompt_cache_retention", "in_memory"),
             "prompt_cache_retention"),
            ("harmony_instructions", lambda b: b.__setitem__(
                "instructions", "<|start|>assistant<|message|>" + SENTINEL), "instructions"),
            ("harmony_tools", lambda b: b.__setitem__("tools", [
                {"type": "function", "name": "f", "description": "<|channel|>" + SENTINEL,
                 "strict": False, "parameters": {}}
            ]), "tools"),
        ]
        for label, mutate, expected_field in codex_cases:
            with self.subTest(label=label):
                body = copy.deepcopy(codex_base)
                mutate(body)
                with self.assertRaises(warm.WarmRefusal) as ctx:
                    responses.check_source(body, codex_history, R_CODEX_BASE)
                exc = ctx.exception
                self.assertEqual(exc.code, "source_transform_unsupported")
                self.assertEqual(exc.detail.get("stage"), "settings")
                self.assertEqual(exc.detail.get("field"), expected_field)
                self.assert_detail_safe(exc.detail)

    def test_settings_unsupported_codes_stay_unchanged(self) -> None:
        base, history = self.clean()
        cases = [
            ("extra_top_key", lambda b: b.__setitem__("unknown_param", 1)),
            ("input_not_list", lambda b: b.__setitem__("input", "hello")),
            ("none_value", lambda b: b.__setitem__("temperature", None)),
            ("store_true", lambda b: b.__setitem__("store", True)),
            ("tool_choice_bad", lambda b: b.__setitem__("tool_choice", "required")),
            ("state_field", lambda b: b.__setitem__("previous_response_id", "resp_123")),
            ("text_shape", lambda b: b.__setitem__("text", {"format": {}})),
            ("web_search_tool", lambda b: b.__setitem__("tools", [{"type": "web_search"}])),
            ("tools_not_list", lambda b: b.__setitem__("tools", "none")),
        ]
        for label, mutate in cases:
            with self.subTest(label=label):
                body = copy.deepcopy(base)
                mutate(body)
                with self.assertRaises(warm.WarmRefusal) as ctx:
                    responses.check_source(body, history, R_BASE)
                exc = ctx.exception
                self.assertEqual(exc.code, "settings_unsupported")
                self.assertEqual(exc.args, ("settings_unsupported",))
                self.assertNotIn("stage", exc.detail)


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class ResponseProjectRowsDiagnosticTests(DetailAssertMixin, unittest.TestCase):
    def clean_body(self, history: list[dict]) -> dict:
        return r_build(history)

    def assert_project_refusal(self, body: dict, history: list[dict], base_url: str,
                               subcode: str, hist_index: int | None, row_role: str | None = None) -> dict:
        with self.assertRaises(warm.WarmRefusal) as ctx:
            responses.check_source(body, history, base_url)
        exc = ctx.exception
        self.assertEqual(exc.code, "source_transform_unsupported")
        self.assertEqual(exc.args, ("source_transform_unsupported",))
        self.assertEqual(exc.detail.get("stage"), "project_rows")
        self.assertEqual(exc.detail.get("subcode"), subcode)
        if hist_index is None:
            self.assertNotIn("hist_index", exc.detail)
        else:
            self.assertEqual(exc.detail.get("hist_index"), hist_index)
        if row_role is not None:
            self.assertEqual(exc.detail.get("row_role"), row_role)
        self.assert_detail_safe(exc.detail)
        return exc.detail

    def test_clean_source_still_accepted(self) -> None:
        history = [{"role": "user", "content": "hello"}, *tool_round(), {"role": "assistant", "content": "done"}]
        body = r_build(strip_content_strings(history))
        self.assertIsNone(responses.check_source(body, history, R_BASE))
        self.assertIsNone(protocol.check_source(body, history, R_ROUTE))

    def test_opaque_reasoning_details_reports_hist_index(self) -> None:
        history = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "reasoning_details": [{"type": "reasoning.text", "text": SENTINEL}]},
        ]
        body = self.clean_body([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
        self.assert_project_refusal(body, history, R_BASE, "opaque_reasoning_details", 1, "assistant")

        with self.assertRaises(warm.WarmRefusal) as ctx:
            responses.check_source(body, [123], R_BASE)
        exc = ctx.exception
        self.assertEqual(exc.code, "source_transform_unsupported")
        self.assertEqual(exc.detail.get("stage"), "project_rows")
        self.assertEqual(exc.detail.get("subcode"), "row_not_dict")
        self.assertEqual(exc.detail.get("hist_index"), 0)
        self.assert_detail_safe(exc.detail)

    def test_arguments_and_call_id_subcodes(self) -> None:
        h_args = [{"role": "user", "content": "run"}, *tool_round(arguments="{not json " + SENTINEL, output="ok")]
        body_args = r_build(strip_content_strings(h_args))
        self.assert_project_refusal(body_args, h_args, R_BASE, "args_not_json", 1, "assistant")

        clean_round = tool_round(arguments='{"a": 1}')
        h_nan = [{"role": "user", "content": "run"}, *clean_round]
        h_nan[1] = copy.deepcopy(h_nan[1])
        h_nan[1]["tool_calls"][0]["function"]["arguments"] = '{"a": NaN}'
        body_nan = r_build(strip_content_strings(h_nan))
        self.assert_project_refusal(body_nan, h_nan, R_BASE, "args_not_serializable", 1, "assistant")

        long_id = "call_" + "x" * 70
        h_long = [{"role": "user", "content": "run"}, *tool_round(call_id=long_id)]
        body_long = r_build(strip_content_strings(h_long))
        detail = self.assert_project_refusal(body_long, h_long, R_BASE, "call_id_length", 1, "assistant")
        self.assertEqual(detail.get("value_len"), len(long_id))
        self.assertNotIn(long_id, json.dumps(detail))

        h_empty_id = [
            {"role": "user", "content": "q"},
            {"role": "tool", "tool_call_id": "not a string", "content": "x"},
        ]
        # Force non-str via int id
        h_empty_id[1]["tool_call_id"] = 12345
        body_clean = self.clean_body([{"role": "user", "content": "q"}])
        self.assert_project_refusal(body_clean, h_empty_id, R_BASE, "call_id_empty_or_type", 1, "tool")

    def test_text_role_and_harmony_subcodes(self) -> None:
        body_clean = self.clean_body([{"role": "user", "content": "q"}])
        h_img = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/" + SENTINEL}}]}]
        self.assert_project_refusal(body_clean, h_img, R_BASE, "non_text_content", 0, "user")

        h_role = [{"role": "user", "content": "q"}, {"role": SENTINEL, "content": "sys"}]
        detail = self.assert_project_refusal(body_clean, h_role, R_BASE, "unsupported_role", 1)
        self.assertEqual(detail.get("row_role"), "other")

        codex_body = r_build([{"role": "user", "content": "q"}], base_url=R_CODEX_BASE)
        h_harm = [{"role": "user", "content": "<|start|>" + SENTINEL}, {"role": "user", "content": "ok"}]
        # First row trips harmony token at hist_index=0
        self.assert_project_refusal(codex_body, h_harm[:1], R_CODEX_BASE, "harmony_token", 0, "user")
        h_harm_second = [h_harm[1], h_harm[0]]
        self.assert_project_refusal(codex_body, h_harm_second, R_CODEX_BASE, "harmony_token", 1, "user")

    def test_tool_matching_subcodes(self) -> None:
        body_clean = self.clean_body([{"role": "user", "content": "q"}])
        h_orphan = [{"role": "user", "content": "q"}, {"role": "tool", "tool_call_id": "call_orphan", "content": "out"}]
        self.assert_project_refusal(body_clean, h_orphan, R_BASE, "orphan_tool_result", 1, "tool")

        h_user_calls = [{"role": "user", "content": "q", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ]}]
        self.assert_project_refusal(body_clean, h_user_calls, R_BASE, "user_tool_calls", 0, "user")

        h_user_replay = [{"role": "user", "content": "q", "codex_message_items": [{"type": "message"}]}]
        self.assert_project_refusal(body_clean, h_user_replay, R_BASE, "user_replay_items", 0, "user")

        h_calls_type = [{"role": "assistant", "content": "ok", "tool_calls": "oops"}]
        self.assert_project_refusal(body_clean, h_calls_type, R_BASE, "tool_calls_not_list", 0, "assistant")

        h_call_nt = [{"role": "assistant", "content": "ok", "tool_calls": ["nope"]}]
        self.assert_project_refusal(body_clean, h_call_nt, R_BASE, "tool_call_not_dict", 0, "assistant")

        h_call_custom = [{"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "call_1", "type": "custom", "function": {"name": "f", "arguments": "{}"}}
        ]}]
        self.assert_project_refusal(body_clean, h_call_custom, R_BASE, "tool_call_type", 0, "assistant")

        h_fn_bad = [{"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "call_1", "type": "function", "function": "bad"}
        ]}]
        self.assert_project_refusal(body_clean, h_fn_bad, R_BASE, "tool_function_shape", 0, "assistant")

        h_name_bad = [{"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "bad name " + SENTINEL, "arguments": "{}"}}
        ]}]
        self.assert_project_refusal(body_clean, h_name_bad, R_BASE, "tool_name_invalid", 0, "assistant")

        h_dup = [
            {"role": "assistant", "content": "a", "tool_calls": [
                {"id": "call_dup", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_dup", "content": "one"},
            {"role": "assistant", "content": "b", "tool_calls": [
                {"id": "call_dup", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
        ]
        self.assert_project_refusal(body_clean, h_dup, R_BASE, "duplicate_call_id", 2, "assistant")

        h_unclosed = [h_dup[0]]
        detail = self.assert_project_refusal(body_clean, h_unclosed, R_BASE, "pending_tool_at_end", 0)
        self.assertEqual(detail.get("pending_count"), 1)

    def test_replay_reasoning_subcodes(self) -> None:
        body_clean = self.clean_body([{"role": "user", "content": "q"}])

        def row_with(items):
            return [{"role": "user", "content": "q"}, {
                "role": "assistant", "content": "ok", "codex_reasoning_items": items,
            }]

        valid = {"type": "reasoning", "encrypted_content": "enc", "summary": []}
        cases = [
            ("reasoning_items_not_list", "not-a-list"),
            ("reasoning_item_shape", [{"type": "message"}]),
            ("reasoning_encrypted_missing", [{**valid, "encrypted_content": ""}]),
            ("reasoning_issuer", [{**valid, "_issuer_kind": "other:https://" + SENTINEL + ".example.com"}]),
            ("reasoning_model", [{**valid, "_issuer_model": "other-model-" + SENTINEL}]),
            ("reasoning_id_dup", [{**valid, "id": "rs_1"}, {**valid, "id": "rs_1"}]),
            ("reasoning_summary_shape", [{**valid, "summary": [{"type": "text", "text": SENTINEL}]}]),
        ]
        for subcode, items in cases:
            with self.subTest(subcode=subcode):
                self.assert_project_refusal(body_clean, row_with(items), R_BASE, subcode, 1, "assistant")

    def test_replay_message_subcodes(self) -> None:
        body_clean = self.clean_body([{"role": "user", "content": "q"}])
        valid = {"type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": "same"}]}

        def history_with(replay, content="same"):
            return [{"role": "user", "content": "q"}, {
                "role": "assistant", "content": content, "codex_message_items": replay,
            }]

        cases = [
            ("replay_messages_not_list", "bad", "same"),
            ("replay_message_shape", [{"type": "message", "role": "user"}], "same"),
            ("replay_content_shape", [{**valid, "content": []}], "same"),
            ("replay_status_or_phase", [{**valid, "status": "in_progress"}], "same"),
            ("replay_status_or_phase", [{**valid, "phase": SENTINEL}], "same"),
            ("replay_text_mismatch", [{**valid, "content": [{"type": "output_text", "text": SENTINEL + "xyz"}]}],
             "same"),
        ]
        for subcode, replay, content in cases:
            with self.subTest(subcode=subcode):
                detail = self.assert_project_refusal(
                    body_clean, history_with(replay, content), R_BASE, subcode, 1, "assistant")
                if subcode == "replay_text_mismatch":
                    self.assertIsInstance(detail.get("content_len"), int)
                    self.assertIsInstance(detail.get("replay_text_len"), int)

    def test_build_request_added_rows_report_build_append(self) -> None:
        history = [{"role": "user", "content": "q"}]
        body = r_build(history)
        reply_row = {"role": "assistant", "content": "reply text"}
        bad_trailing = {"role": "user", "content": "tail " + SENTINEL, "reasoning_details": [{"x": 1}]}
        messages = [*history, reply_row, bad_trailing]
        capture = make_capture(body, history, reply_row, R_ROUTE)

        with self.assertRaises(warm.WarmRefusal) as ctx:
            responses.build_request(capture, messages, R_ROUTE, 100_000, "Summarize")
        exc = ctx.exception
        self.assertEqual(exc.code, "source_transform_unsupported")
        self.assertEqual(exc.detail.get("stage"), "build_append")
        self.assertEqual(exc.detail.get("subcode"), "opaque_reasoning_details")
        self.assertEqual(exc.detail.get("append_index"), 1)
        self.assertNotIn("hist_index", exc.detail)
        self.assert_detail_safe(exc.detail)

        # require_provenance=True applies only to appended reasoning rows.
        prov_reply = {
            "role": "assistant", "content": "prov reply",
            "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "enc", "summary": []}],
        }
        prov_messages = [*history, prov_reply, {"role": "user", "content": "tail"}]
        prov_capture = make_capture(body, history, prov_reply, R_ROUTE)
        with self.assertRaises(warm.WarmRefusal) as ctx:
            responses.build_request(prov_capture, prov_messages, R_ROUTE, 100_000, "Summarize")
        exc = ctx.exception
        self.assertEqual(exc.code, "source_transform_unsupported")
        self.assertEqual(exc.detail.get("stage"), "build_append")
        self.assertEqual(exc.detail.get("subcode"), "reasoning_provenance")
        self.assertEqual(exc.detail.get("append_index"), 0)
        self.assert_detail_safe(exc.detail)


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class ResponseInputCompareDiagnosticTests(DetailAssertMixin, unittest.TestCase):
    def assert_input_compare(self, body: dict, history: list[dict], base_url: str = R_BASE) -> dict:
        route = ("openai", base_url, "codex_responses")
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*history, reply, {"role": "user", "content": "tail question"}]
        capture = make_capture(body, history, reply, route)
        details = []
        for call in (
            lambda: responses.check_source(body, history, base_url),
            lambda: protocol.check_source(body, history, route),
            lambda: responses.build_request(capture, messages, route, 100_000, "Summarize"),
        ):
            with self.assertRaises(warm.WarmRefusal) as ctx:
                call()
            exc = ctx.exception
            self.assertEqual(exc.code, "source_transform_unsupported")
            self.assertEqual(exc.args, ("source_transform_unsupported",))
            self.assertEqual(exc.detail.get("stage"), "input_compare")
            self.assertIsInstance(exc.detail.get("subcode"), str)
            self.assertIsInstance(exc.detail.get("first_diff_index"), int)
            self.assertEqual(exc.detail.get("hist_count"), len(history))
            self.assert_detail_safe(exc.detail)
            details.append(exc.detail)
        self.assertEqual(details[0], details[1])
        self.assertEqual(details[0], details[2])
        return details[0]

    def test_leading_newline_tool_output_reports_first_diff_and_lengths(self) -> None:
        history = [{"role": "user", "content": "run"}, *tool_round(output="\n" + SENTINEL)]
        body = r_build(strip_content_strings(history))
        detail = self.assert_input_compare(body, history)
        self.assertEqual(detail.get("first_diff_index"), 2)
        self.assertEqual(detail.get("input_count"), 3)
        self.assertEqual(detail.get("want_count"), 3)
        self.assertEqual(detail.get("got_item_type"), "function_call_output")
        self.assertEqual(detail.get("want_item_type"), "function_call_output")
        self.assertIn("output", detail.get("diff_fields", []))
        self.assertEqual(detail.get("output_len_got"), len(SENTINEL))
        self.assertEqual(detail.get("output_len_want"), len(SENTINEL) + 1)
        self.assertIs(detail.get("leading_ws_only"), True)

    def test_adjacent_users_merged_reports_count_diff(self) -> None:
        history = [
            {"role": "user", "content": "task"},
            {"role": "user", "content": "nudge " + SENTINEL},
            {"role": "assistant", "content": "ok"},
        ]
        merged = drop_thinking_only_and_merge_users(history)
        body = r_build(strip_content_strings(merged))
        detail = self.assert_input_compare(body, history)
        self.assertNotEqual(detail.get("input_count"), detail.get("want_count"))
        self.assertEqual(detail.get("input_count"), len(body["input"]))
        self.assertEqual(detail.get("first_diff_index"), 0)
        self.assertEqual(detail.get("got_item_type"), "message")
        self.assertIn("content", detail.get("diff_fields", []))

    def test_thinking_only_drop_reports_count_diff(self) -> None:
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "reasoning": SENTINEL},
            {"role": "user", "content": "next"},
        ]
        merged = drop_thinking_only_and_merge_users(history)
        body = r_build(strip_content_strings(merged))
        detail = self.assert_input_compare(body, history)
        self.assertNotEqual(detail.get("input_count"), detail.get("want_count"))
        self.assertIsInstance(detail.get("first_diff_index"), int)

    def test_truncated_input_reports_exhausted_side_and_index(self) -> None:
        history = [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ]
        body = r_build(history)
        body["input"] = body["input"][:-1]
        detail = self.assert_input_compare(body, history)
        self.assertEqual(detail.get("first_diff_index"), 2)
        self.assertEqual(detail.get("input_count"), 2)
        self.assertEqual(detail.get("want_count"), 3)
        self.assertIs(detail.get("got_exhausted"), True)

    def test_diff_fields_allowlist_and_type_allowlist(self) -> None:
        history = [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
        ]
        body = r_build(history)
        body["input"][1]["phase"] = "commentary"
        detail = self.assert_input_compare(body, history)
        self.assertEqual(detail.get("first_diff_index"), 1)
        self.assertIn("phase", detail.get("diff_fields", []))

        body2 = r_build(history)
        body2["input"][0]["type"] = "custom_" + SENTINEL
        body2["input"][0]["secret_field_" + SENTINEL] = 1
        detail2 = self.assert_input_compare(body2, history)
        self.assertEqual(detail2.get("got_item_type"), "other")
        self.assertNotIn("secret_field_" + SENTINEL, detail2.get("diff_fields", []))


def a_tool_blocks_history(call_id: str = "toolu_1", output: str = "ok") -> list[dict]:
    return [
        {"role": "user", "content": "run"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": call_id, "content": output},
    ]


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class AnthropicProjectRowsDiagnosticTests(DetailAssertMixin, unittest.TestCase):
    def assert_project_rows(self, history: list, subcode: str, hist_index: int | None,
                            base_url: str = A_BASE, row_role: str | None = None) -> dict:
        clean_prefix = [{"role": "user", "content": "clean prefix"}]
        body = a_build(clean_prefix)
        route = ("anthropic", base_url, "anthropic_messages")
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*history, reply, {"role": "user", "content": "tail question"}]
        capture = make_capture(body, history, reply, route)
        details = []
        for call in (
            lambda: anthropic.check_source(body, history, base_url),
            lambda: protocol.check_source(body, history, route),
            lambda: anthropic.build_request(capture, messages, route, 100_000, "Summarize"),
        ):
            with self.assertRaises(warm.WarmRefusal) as ctx:
                call()
            exc = ctx.exception
            self.assertEqual(exc.code, "source_transform_unsupported")
            self.assertEqual(exc.args, ("source_transform_unsupported",))
            self.assertEqual(exc.detail.get("stage"), "project_rows")
            self.assertEqual(exc.detail.get("subcode"), subcode)
            self.assertNotEqual(exc.detail.get("subcode"), "unspecified")
            if hist_index is not None:
                self.assertEqual(exc.detail.get("hist_index"), hist_index)
            if row_role is not None:
                self.assertEqual(exc.detail.get("row_role"), row_role)
            self.assert_detail_safe(exc.detail)
            details.append(exc.detail)
        self.assertEqual(details[0], details[1])
        self.assertEqual(details[0], details[2])
        return details[0]

    def test_non_ascii_tool_id_reports_charset_and_index_1(self) -> None:
        history = [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call.abc:1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call.abc:1", "content": "ok"},
        ]
        self.assert_project_rows(history, "tool_id_charset", 1, row_role="assistant")

        history2 = a_tool_blocks_history(call_id="toolu_1")
        history2[2]["tool_call_id"] = "toolu_1.bad"
        self.assert_project_rows(history2, "tool_id_charset", 2, row_role="tool")

        history3 = a_tool_blocks_history(call_id="toolu_1")
        history3[2]["tool_call_id"] = SENTINEL + " " + SENTINEL
        self.assert_project_rows(history3, "tool_id_charset", 2, row_role="tool")

    def test_empty_tool_id_subcode(self) -> None:
        history = [{"role": "user", "content": "run"},
                   {"role": "tool", "tool_call_id": "", "content": "ok"}]
        self.assert_project_rows(history, "tool_id_empty", 1)

    def test_multimodal_image_content_reports_non_text_part(self) -> None:
        history = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/" + SENTINEL + ".png"}}
        ]}]
        self.assert_project_rows(history, "non_text_part", 0, row_role="user")

    def test_citations_extra_keys_and_private_blocks(self) -> None:
        cited_text = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "hi", "anthropic_content_blocks": [
                {"type": "text", "text": "hi", "citations": [{"type": "char_location", "cited_text": SENTINEL}]}
            ]},
        ]
        self.assert_project_rows(cited_text, "non_text_part", 1)

        cited_tool = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ], "anthropic_content_blocks": [
                {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}, "citations": [SENTINEL]}
            ]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "ok"},
        ]
        self.assert_project_rows(cited_tool, "blocks_key_shape", 1)

        cited_thinking = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "hi", "reasoning_details": [
                {"type": "thinking", "thinking": "t", "signature": "sig", "citations": SENTINEL}
            ]},
        ]
        self.assert_project_rows(cited_thinking, "thinking_block_shape", 1)

        private_blocks = [
            {"role": "assistant", "content": "hi", "_anthropic_content_blocks": [{"type": "text", "text": SENTINEL}]},
        ]
        self.assert_project_rows(private_blocks, "private_anthropic_blocks", 0)

    def test_bedrock_thinking_reports_non_anthropic_host_without_url(self) -> None:
        base_url = "https://bedrock-runtime.us-east-1.amazonaws.com"
        history = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "ans", "reasoning_details": [
                {"type": "thinking", "thinking": "thought " + SENTINEL, "signature": "sig123"}
            ]},
        ]
        detail = self.assert_project_rows(history, "thinking_non_anthropic_host", 1, base_url=base_url)
        self.assertNotIn("amazonaws.com", json.dumps(detail))

    def test_pairing_and_tool_args_subcodes(self) -> None:
        self.assert_project_rows(
            [{"role": "user", "content": "u"},
             {"role": "tool", "tool_call_id": "toolu_orphan", "content": "out"}],
            "orphan_tool_result", 1, row_role="tool",
        )
        dup = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "toolu_dup", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "toolu_dup", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            ]},
        ]
        self.assert_project_rows(dup, "duplicate_tool_id", 1)

        pending_end = a_tool_blocks_history("toolu_end")[:2]
        self.assert_project_rows(pending_end, "pending_tool_at_end", 1)

        pending_open = [*a_tool_blocks_history("toolu_open")[:2], {"role": "user", "content": "next"}]
        self.assert_project_rows(pending_open, "pending_tool_open", 2)

        self.assert_project_rows(
            a_tool_blocks_history("toolu_arr")[:1] + [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "toolu_arr", "type": "function", "function": {"name": "f", "arguments": "[1, 2]"}}
                ]},
                {"role": "tool", "tool_call_id": "toolu_arr", "content": "ok"},
            ],
            "tool_args_not_object", 1,
        )
        self.assert_project_rows(
            [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "toolu_badjson", "type": "function", "function": {"name": "f", "arguments": '{"x":"' + SENTINEL}}
            ]}],
            "tool_args_not_json", 0,
        )
        not_str = a_tool_blocks_history("toolu_str")
        not_str[2]["content"] = [{"type": "text", "text": SENTINEL}]
        self.assert_project_rows(not_str, "tool_content_not_str", 2)

    def test_opaque_role_and_reasoning_mirror_subcodes(self) -> None:
        self.assert_project_rows(
            [{"role": "user", "content": "hi", "reasoning_content": SENTINEL}],
            "opaque_on_non_assistant", 0, row_role="user",
        )
        self.assert_project_rows(
            [{"role": "custom_" + SENTINEL, "content": "hi"}],
            "unsupported_role", 0, row_role="other",
        )
        self.assert_project_rows(
            [{"role": "user", "content": "u"},
             {"role": "assistant", "content": "ans", "reasoning_content": "other " + SENTINEL,
              "reasoning_details": [{"type": "thinking", "thinking": "t", "signature": "sig"}]}],
            "reasoning_mirror_mismatch", 1,
        )
        self.assert_project_rows(
            [{"role": "user", "content": "u"},
             {"role": "assistant", "content": "ans", "reasoning_details": [
                 {"type": "thinking", "thinking": "t", "signature": ""}
             ]}],
            "thinking_signature_missing", 1,
        )

    def test_system_row_in_new_direct_and_clean_source_accepted(self) -> None:
        with self.assertRaises(warm.WarmRefusal) as ctx:
            anthropic._rows([{"role": "system", "content": "sys " + SENTINEL}], new=True)
        self.assertEqual(ctx.exception.code, "source_transform_unsupported")
        self.assertEqual(ctx.exception.detail.get("subcode"), "system_row_in_new")
        self.assertEqual(ctx.exception.detail.get("hist_index"), 0)
        self.assert_detail_safe(ctx.exception.detail)

        clean = a_tool_blocks_history("toolu_clean", output="done")
        body = a_build(strip_content_strings(clean), tools=[fn_tool()])
        anthropic.check_source(body, clean, A_BASE)
        protocol.check_source(body, clean, A_ROUTE)
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*clean, reply, {"role": "user", "content": "tail"}]
        capture = make_capture(body, clean, reply, A_ROUTE)
        with patch.object(anthropic, "fits", return_value=True):
            out = anthropic.build_request(capture, messages, A_ROUTE, 100_000, "Summarize " + SENTINEL)
        self.assertIsInstance(out, dict)
        self.assertIs(out["stream"], False)
        self.assertGreater(len(out["messages"]), len(body["messages"]))


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class AnthropicNativeNormalizeDiagnosticTests(DetailAssertMixin, unittest.TestCase):
    def assert_native_normalize(self, body: dict, history: list, subcode: str,
                                wire_index: int | None) -> dict:
        route = A_ROUTE
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*history, reply, {"role": "user", "content": "tail question"}]
        capture = make_capture(body, history, reply, route)
        details = []
        for call in (
            lambda: anthropic.check_source(body, history, A_BASE),
            lambda: protocol.check_source(body, history, route),
            lambda: anthropic.build_request(capture, messages, route, 100_000, "Summarize"),
        ):
            with self.assertRaises(warm.WarmRefusal) as ctx:
                call()
            exc = ctx.exception
            self.assertEqual(exc.code, "source_transform_unsupported")
            self.assertEqual(exc.args, ("source_transform_unsupported",))
            self.assertEqual(exc.detail.get("stage"), "native_normalize")
            self.assertEqual(exc.detail.get("subcode"), subcode)
            if wire_index is not None:
                self.assertEqual(exc.detail.get("wire_index"), wire_index)
            self.assert_detail_safe(exc.detail)
            details.append(exc.detail)
        self.assertEqual(details[0], details[1])
        self.assertEqual(details[0], details[2])
        return details[0]

    def test_native_row_extra_key(self) -> None:
        history = [{"role": "user", "content": "hi"}]
        body = a_build(history)
        body["messages"][0]["name"] = SENTINEL
        self.assert_native_normalize(body, history, "native_row_shape", 0)

    def test_native_block_key_shape(self) -> None:
        history = [{"role": "user", "content": "hi"}]
        body = a_build(history)
        body["messages"][0]["content"] = [{"type": "text", "text": "hi", "citations": SENTINEL}]
        self.assert_native_normalize(body, history, "native_block_shape", 0)

    def test_native_thinking_bad_signature(self) -> None:
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "there"}]
        body = a_build(history)
        body["messages"][1]["content"] = [{"type": "thinking", "thinking": SENTINEL, "signature": ""}]
        self.assert_native_normalize(body, history, "thinking_signature_missing", 1)

    def test_native_messages_not_list(self) -> None:
        history = [{"role": "user", "content": "hi"}]
        body = a_build(history)
        body["messages"] = "not a list " + SENTINEL
        for call in (
            lambda: anthropic.check_source(body, history, A_BASE),
            lambda: protocol.check_source(body, history, A_ROUTE),
        ):
            with self.assertRaises(warm.WarmRefusal) as ctx:
                call()
            exc = ctx.exception
            self.assertEqual(exc.code, "source_transform_unsupported")
            self.assertEqual(exc.args, ("source_transform_unsupported",))
            self.assertEqual(exc.detail.get("stage"), "native_normalize")
            self.assertEqual(exc.detail.get("subcode"), "native_messages_not_list")
            self.assert_detail_safe(exc.detail)

        # build_request checks settings before check_source; its code/args must stay unchanged.
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*history, reply, {"role": "user", "content": "tail question"}]
        capture = make_capture(a_build(history), history, reply, A_ROUTE)
        capture["body"]["messages"] = "not a list " + SENTINEL
        with self.assertRaises(warm.WarmRefusal) as ctx:
            anthropic.build_request(capture, messages, A_ROUTE, 100_000, "Summarize")
        self.assertEqual(ctx.exception.code, "settings_unsupported")
        self.assertEqual(ctx.exception.args, ("settings_unsupported",))
        self.assert_detail_safe(ctx.exception.detail)


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class AnthropicNativeCompareDiagnosticTests(DetailAssertMixin, unittest.TestCase):
    def assert_native_compare(self, body: dict, history: list) -> dict:
        route = A_ROUTE
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*history, reply, {"role": "user", "content": "tail question"}]
        capture = make_capture(body, history, reply, route)
        details = []
        for call in (
            lambda: anthropic.check_source(body, history, A_BASE),
            lambda: protocol.check_source(body, history, route),
            lambda: anthropic.build_request(capture, messages, route, 100_000, "Summarize"),
        ):
            with self.assertRaises(warm.WarmRefusal) as ctx:
                call()
            exc = ctx.exception
            self.assertEqual(exc.code, "source_transform_unsupported")
            self.assertEqual(exc.args, ("source_transform_unsupported",))
            self.assertEqual(exc.detail.get("stage"), "native_compare")
            self.assertIsInstance(exc.detail.get("subcode"), str)
            self.assertNotEqual(exc.detail.get("subcode"), "unspecified")
            self.assertIsInstance(exc.detail.get("first_diff_index"), int)
            self.assertIsInstance(exc.detail.get("wire_index"), int)
            self.assert_detail_safe(exc.detail)
            details.append(exc.detail)
        self.assertEqual(details[0], details[1])
        self.assertEqual(details[0], details[2])
        return details[0]

    def test_leading_space_tool_content_reports_wire_index_2(self) -> None:
        history = a_tool_blocks_history("toolu_1", output="  " + SENTINEL)
        body = a_build(strip_content_strings(history), tools=[fn_tool()])
        detail = self.assert_native_compare(body, history)
        self.assertEqual(detail.get("wire_index"), 2)
        self.assertEqual(detail.get("first_diff_index"), 2)
        self.assertEqual(detail.get("wire_count"), 3)
        self.assertEqual(detail.get("expected_count"), 3)
        self.assertEqual(detail.get("got_types"), ["tool_result"])
        self.assertEqual(detail.get("want_types"), ["tool_result"])
        self.assertIs(detail.get("leading_ws_only"), True)
        self.assertEqual(detail.get("text_len_got"), len(SENTINEL))
        self.assertEqual(detail.get("text_len_want"), len(SENTINEL) + 2)

    def test_adjacent_users_merged_reports_index_0(self) -> None:
        history = [
            {"role": "user", "content": "task"},
            {"role": "user", "content": "nudge " + SENTINEL},
        ]
        body = a_build(drop_thinking_only_and_merge_users(history))
        detail = self.assert_native_compare(body, history)
        self.assertEqual(detail.get("first_diff_index"), 0)
        self.assertEqual(detail.get("wire_index"), 0)
        self.assertEqual(detail.get("got_types"), ["text"])
        self.assertEqual(detail.get("want_types"), ["text", "text"])
        self.assertEqual(detail.get("got_role"), "user")
        self.assertEqual(detail.get("want_role"), "user")

    def test_tools_empty_tool_history_rewrite_reports_indices(self) -> None:
        history = a_tool_blocks_history("toolu_1", output="done")
        body = a_build(strip_content_strings(history), tools=[])
        detail = self.assert_native_compare(body, history)
        self.assertEqual(detail.get("wire_index"), 1)
        self.assertEqual(detail.get("first_diff_index"), 1)
        self.assertNotEqual(detail.get("wire_count"), detail.get("expected_count"))

    def test_block_type_list_is_bounded(self) -> None:
        history = [{"role": "user", "content": "hi"}]
        body = a_build(history)
        body["messages"][0]["content"] = [{"type": "text", "text": f"p{i}"} for i in range(30)]
        detail = self.assert_native_compare(body, history)
        self.assertLessEqual(len(detail.get("got_types", [])), 16)
        self.assertEqual(detail.get("got_block_count"), 30)


@unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
class AnthropicBuildAppendAndSettingsTests(DetailAssertMixin, unittest.TestCase):
    def test_build_append_last_role_collision(self) -> None:
        history = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]
        body = a_build(history)
        self.assertEqual(body["messages"][-1]["role"], "assistant")
        reply = {"role": "assistant", "content": "captured reply " + SENTINEL}
        messages = [*history, reply, {"role": "user", "content": "tail"}]
        capture = make_capture(body, history, reply, A_ROUTE)
        with patch.object(anthropic, "check_source", return_value=None), \
                patch.object(anthropic, "fits", return_value=True):
            with self.assertRaises(warm.WarmRefusal) as ctx:
                anthropic.build_request(capture, messages, A_ROUTE, 100_000, "Summarize")
        exc = ctx.exception
        self.assertEqual(exc.code, "source_transform_unsupported")
        self.assertEqual(exc.args, ("source_transform_unsupported",))
        self.assertEqual(exc.detail.get("stage"), "build_append")
        self.assertEqual(exc.detail.get("subcode"), "merge_into_captured_last_row")
        self.assert_detail_safe(exc.detail)

    def test_settings_and_route_codes_unchanged(self) -> None:
        history = [{"role": "user", "content": "hi"}]
        body = a_build(history)
        reply = {"role": "assistant", "content": "captured reply"}
        messages = [*history, reply, {"role": "user", "content": "tail"}]
        capture = make_capture(body, history, reply, A_ROUTE)

        with self.assertRaises(warm.WarmRefusal) as ctx:
            anthropic.build_request(capture, messages, ("openai", A_BASE, "chat_completions"), 100_000, "S")
        self.assertEqual(ctx.exception.code, "api_mode_unsupported")
        self.assertEqual(ctx.exception.args, ("api_mode_unsupported",))

        with self.assertRaises(warm.WarmRefusal) as ctx:
            anthropic.build_request(capture, messages, ("anthropic", R_BASE, "anthropic_messages"), 100_000, "S")
        self.assertEqual(ctx.exception.code, "route_changed")
        self.assertEqual(ctx.exception.args, ("route_changed",))

        for mutate in (
            lambda b: b.update({"tool_choice": "required"}),
            lambda b: b.update({"bogus_top_level": SENTINEL}),
            lambda b: b.update({"thinking": {"type": "enabled", "budget_tokens": 0}}),
            lambda b: b.update({"tools": [{"type": "custom", "input_schema": {}}]}),
        ):
            bad_body = copy.deepcopy(body)
            mutate(bad_body)
            bad_capture = make_capture(bad_body, history, reply, A_ROUTE)
            with self.assertRaises(warm.WarmRefusal) as ctx:
                anthropic.build_request(bad_capture, messages, A_ROUTE, 100_000, "S")
            self.assertEqual(ctx.exception.code, "settings_unsupported")
            self.assertEqual(ctx.exception.args, ("settings_unsupported",))
            self.assert_detail_safe(ctx.exception.detail)


if __name__ == "__main__":
    unittest.main()

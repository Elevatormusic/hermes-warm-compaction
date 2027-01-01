"""Hermetic regression tests for capture lifecycle safeguards (digests, epochs, anchors, forks, stamps)."""
from __future__ import annotations

import copy
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import wc_hermes_stub
from wc_fork_host import HOST_AVAILABLE, HOST_SKIP
from warm_compaction import entry, warm
from warm_compaction.capture import (
    REVIEW_PROMPT_PREFIX, SIDE_QUESTION_PROMPT_PREFIX, CaptureStore, _is_fork_request,
)
from warm_compaction.rows import row_digest

SESSION = "session-lifecycle"


def run_request(store: CaptureStore, request_id: str, session_id: str = SESSION,
                history: list | None = None, user_message: str = "user prompt",
                reply_text: str = "assistant reply", finish_reason: str = "stop") -> None:
    if history is None:
        history = [{"role": "user", "content": user_message}]
    store.on_pre_api_request(
        api_request_id=request_id, session_id=session_id, conversation_history=history,
        model="test-model", base_url="https://example.invalid/v1", api_mode="chat_completions",
        user_message=user_message,
    )
    store.on_post_api_request(
        api_request_id=request_id, session_id=session_id, finish_reason=finish_reason,
        assistant_message={"role": "assistant", "content": reply_text}, usage={"prompt_tokens": 12},
    )


class DigestAlignmentTests(unittest.TestCase):
    @unittest.skipUnless(HOST_AVAILABLE, HOST_SKIP)
    def test_live_and_db_reloaded_tool_row_digests_match(self) -> None:
        from agent.tool_dispatch_helpers import make_tool_result_message

        live = make_tool_result_message("terminal", '{"exit_code": 0}', "call-1")
        reloaded = {
            "role": "tool",
            "tool_call_id": "call-1",
            "tool_name": "terminal",
            "content": '{"exit_code": 0}',
            "timestamp": 1700000000.5,
        }
        self.assertNotIn("name", reloaded)
        self.assertEqual(row_digest(live), row_digest(reloaded))
        as_object = SimpleNamespace(**reloaded)
        self.assertEqual(row_digest(live), row_digest(as_object))

    def test_tool_name_fallback_applies_only_to_tool_rows_with_none_name(self) -> None:
        base_user = {"role": "user", "content": "hello"}
        user_with_tool_name = {"role": "user", "content": "hello", "tool_name": "terminal"}
        self.assertEqual(row_digest(base_user), row_digest(user_with_tool_name))

        named = {"role": "tool", "tool_call_id": "c1", "name": "alpha", "tool_name": "beta", "content": "out"}
        named_only = {"role": "tool", "tool_call_id": "c1", "name": "alpha", "content": "out"}
        self.assertEqual(row_digest(named), row_digest(named_only))

        tool_a = {"role": "tool", "tool_call_id": "c1", "tool_name": "alpha", "content": "out"}
        tool_b = {"role": "tool", "tool_call_id": "c1", "tool_name": "beta", "content": "out"}
        self.assertNotEqual(row_digest(tool_a), row_digest(tool_b))

    def test_reasoning_field_is_part_of_digest(self) -> None:
        base = {"role": "assistant", "content": "answer", "reasoning_content": "shared content"}
        with_r1 = {**base, "reasoning": "reasoning one"}
        with_r2 = {**base, "reasoning": "reasoning two"}
        self.assertNotEqual(row_digest(base), row_digest(with_r1))
        self.assertNotEqual(row_digest(with_r1), row_digest(with_r2))
        obj_r1 = SimpleNamespace(role="assistant", content="answer", reasoning_content="shared content",
                                 reasoning="reasoning one")
        self.assertEqual(row_digest(obj_r1), row_digest(with_r1))

    def test_existing_digest_canonicalization_is_preserved(self) -> None:
        with_sidecar = {"role": "user", "content": "display text", "api_content": "wire text"}
        wire_only = {"role": "user", "content": "wire text"}
        self.assertEqual(row_digest(with_sidecar), row_digest(wire_only))
        details_a = {"role": "assistant", "content": "ok", "reasoning_details": [{"type": "text", "text": "a"}]}
        details_b = {"role": "assistant", "content": "ok", "reasoning_details": [{"type": "text", "text": "b"}]}
        self.assertNotEqual(row_digest(details_a), row_digest(details_b))


class EpochFenceAndAnchorTests(unittest.TestCase):
    def test_forget_inside_post_window_blocks_write_and_new_epoch_can_capture(self) -> None:
        holder: dict[str, CaptureStore] = {}
        calls: list[str] = []

        def clock() -> float:
            calls.append("clock")
            if len(calls) == 1:
                holder["store"].forget(session_id=SESSION, reason="compression")
            return 100.0 + len(calls)

        store = CaptureStore(clock=clock)
        holder["store"] = store
        history = [{"role": "user", "content": "before boundary"}]
        run_request(store, "req-stale", history=history)
        self.assertEqual(calls, ["clock"])
        self.assertIsNone(store.latest(SESSION))
        self.assertEqual(store._open, {})

        fresh = [{"role": "user", "content": "after boundary"}]
        run_request(store, "req-fresh", history=fresh, reply_text="fresh reply")
        capture = store.latest(SESSION)
        self.assertIsNotNone(capture)
        self.assertEqual(capture["digests"], [row_digest(fresh[0])])

    def test_forget_removes_open_entries_and_keeps_latest_consistent(self) -> None:
        store = CaptureStore()
        run_request(store, "req-done", history=[{"role": "user", "content": "done"}])
        self.assertIsNotNone(store.latest(SESSION))
        store.on_pre_api_request(
            api_request_id="req-pending", session_id=SESSION,
            conversation_history=[{"role": "user", "content": "pending"}],
            model="m", base_url="https://example.invalid", api_mode="chat_completions",
            user_message="pending",
        )
        store.forget(session_id=SESSION)
        self.assertIsNone(store.latest(SESSION))
        self.assertEqual(store._open, {})
        first_epoch = store._epochs.get(SESSION, 0)
        self.assertGreater(first_epoch, 0)
        store.forget(session_id=SESSION)
        self.assertGreater(store._epochs.get(SESSION, 0), first_epoch)
        store.on_post_api_request(
            api_request_id="req-pending", session_id=SESSION, finish_reason="stop",
            assistant_message={"role": "assistant", "content": "late"}, usage={},
        )
        self.assertIsNone(store.latest(SESSION))

    def test_concurrent_in_flight_posts_popped_before_forget_do_not_resurrect(self) -> None:
        workers = 8
        barrier = threading.Barrier(workers + 1)
        release = threading.Event()
        errors: list[BaseException] = []

        def clock() -> float:
            # Runs in on_post_api_request after _open.pop and outside self._lock.
            barrier.wait(timeout=10)
            if not release.wait(timeout=10):
                raise AssertionError("timed out waiting for forget to complete")
            return 50.0

        store = CaptureStore(clock=clock)
        history = [{"role": "user", "content": "shared history"}]
        for index in range(workers):
            store.on_pre_api_request(
                api_request_id=f"req-{index}", session_id=SESSION, conversation_history=history,
                model="m", base_url="https://example.invalid", api_mode="chat_completions",
                user_message="shared history",
            )

        def finish(index: int) -> None:
            try:
                store.on_post_api_request(
                    api_request_id=f"req-{index}", session_id=SESSION, finish_reason="stop",
                    assistant_message={"role": "assistant", "content": "reply"}, usage={},
                )
            except BaseException as exc:  # pragma: no cover - reported via errors below
                errors.append(exc)

        threads = [threading.Thread(target=finish, args=(index,)) for index in range(workers)]
        for thread in threads:
            thread.start()
        try:
            barrier.wait(timeout=10)
            self.assertEqual(store._open, {})
            store.forget(session_id=SESSION)
        finally:
            release.set()
        for thread in threads:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertIsNone(store.latest(SESSION))

    def test_zero_epochs_pruned_alongside_session_and_stamp_eviction(self) -> None:
        store = CaptureStore(max_open=3, max_sessions=3)
        for index in range(12):
            sid = f"session-{index}"
            store.on_pre_api_request(
                api_request_id=f"req-{index}", session_id=sid,
                conversation_history=[{"role": "user", "content": "x"}],
                model="m", base_url="https://example.invalid", api_mode="chat_completions",
                user_message="x",
            )
        self.assertLessEqual(len(store._open), 3)
        for index in range(12):
            store.set_stamp(f"session-{index}", lambda: "stamp")
        self.assertLessEqual(len(store._stamps), 3)
        self.assertLessEqual(len(store._epochs), 3)
        self.assertTrue(all(epoch == 0 for epoch in store._epochs.values()) or
                        len(store._epochs) <= 3)

    def test_capture_records_first_and_last_row_identity_anchor(self) -> None:
        r0 = {"role": "system", "content": "system prompt"}
        r1 = {"role": "user", "content": "first user"}
        r2 = {"role": "assistant", "content": "earlier reply"}
        r3 = {"role": "user", "content": "follow-up"}
        history = [r0, r1, r2]
        store = CaptureStore()
        run_request(store, "req-anchor", history=history)
        capture = store.latest(SESSION)
        self.assertIsNotNone(capture)
        self.assertEqual(tuple(capture["anchor"]), (id(r0), id(r2)))
        self.assertTrue(all(type(value) is int for value in capture["anchor"]))
        self.assertEqual(capture["digests"], [row_digest(r) for r in history])
        json.dumps(capture["anchor"])

        appended = [*history, r3]
        count = len(capture["digests"])
        self.assertEqual((id(appended[0]), id(appended[count - 1])), tuple(capture["anchor"]))
        copied = copy.deepcopy(history)
        self.assertEqual([row_digest(r) for r in copied], capture["digests"])
        self.assertNotEqual((id(copied[0]), id(copied[-1])), tuple(capture["anchor"]))

    def test_split_history_requires_live_identity_until_a_fresh_capture(self) -> None:
        store = CaptureStore()
        history = [{"role": "user", "content": "before"}]
        run_request(store, "req-live", history=history)
        capture = store.latest(SESSION)
        reply = {"role": "assistant", "content": "assistant reply"}
        appended = [*history, reply, {"role": "user", "content": "next"}]
        new_rows, trailing = warm.split_history(capture, appended)
        self.assertEqual(new_rows, [reply])
        self.assertEqual(trailing, [{"role": "user", "content": "next"}])

        rebuilt = copy.deepcopy(appended)
        with self.assertRaises(warm.WarmRefusal) as caught:
            warm.split_history(capture, rebuilt)
        self.assertEqual(caught.exception.code, "no_capture")
        legacy = dict(capture)
        legacy.pop("anchor", None)
        with self.assertRaises(warm.WarmRefusal) as caught:
            warm.split_history(legacy, appended)
        self.assertEqual(caught.exception.code, "no_capture")

        fresh_prefix = rebuilt[:1]
        run_request(store, "req-fresh", history=fresh_prefix, reply_text="fresh reply")
        fresh_capture = store.latest(SESSION)
        fresh_messages = [*fresh_prefix, {"role": "assistant", "content": "fresh reply"},
                          {"role": "user", "content": "after"}]
        new_rows, trailing = warm.split_history(fresh_capture, fresh_messages)
        self.assertEqual(new_rows[0]["content"], "fresh reply")
        self.assertEqual(trailing[0]["content"], "after")

    def test_digest_mismatch_reports_only_the_changed_row_metadata(self) -> None:
        store = CaptureStore()
        history = [{"role": "user", "content": "original"}]
        run_request(store, "req-digest", history=history)
        capture = store.latest(SESSION)
        messages = [*history, {"role": "assistant", "content": "assistant reply"},
                    {"role": "user", "content": "next"}]
        history[0]["content"] = "changed"
        with self.assertRaises(warm.WarmRefusal) as caught:
            warm.split_history(capture, messages)
        self.assertEqual(caught.exception.code, "history_changed:digest")
        self.assertEqual(caught.exception.detail["hist_index"], 0)
        self.assertEqual(caught.exception.detail["row_role"], "user")

    def test_empty_history_anchor_is_none_and_new_capture_realings_anchor(self) -> None:
        store = CaptureStore()
        run_request(store, "req-empty", history=[])
        empty_capture = store.latest(SESSION)
        self.assertIsNotNone(empty_capture)
        self.assertIsNone(empty_capture.get("anchor"))

        first_rows = [{"role": "user", "content": "old row"}, {"role": "assistant", "content": "old answer"}]
        run_request(store, "req-first", history=first_rows, reply_text="old answer")
        first_anchor = store.latest(SESSION)["anchor"]
        self.assertEqual(tuple(first_anchor), (id(first_rows[0]), id(first_rows[-1])))

        compacted_rows = [{"role": "user", "content": "summary row"},
                          {"role": "assistant", "content": "compacted answer"}]
        run_request(store, "req-second", history=compacted_rows, reply_text="compacted answer")
        second = store.latest(SESSION)
        self.assertEqual(tuple(second["anchor"]), (id(compacted_rows[0]), id(compacted_rows[-1])))
        self.assertNotEqual(tuple(second["anchor"]), tuple(first_anchor))


class FakePluginContext:
    def __init__(self, origin: str | None = "", with_fork_origin: bool = True) -> None:
        self.origin = origin
        self.llm = SimpleNamespace(complete=lambda **_: None)
        self.engine = None
        self.hooks: dict[str, list] = {}
        self.middleware: list = []
        if not with_fork_origin:
            return
        # Bind per instance so each fake context exposes its own fork_origin method.
        self.fork_origin = lambda: self.origin

    def get_config(self, _key: str, default=None):
        return default

    def register_auxiliary_task(self, *_args, **_kwargs):
        return None

    def register_context_engine(self, engine):
        self.engine = engine
        return engine

    def register_hook(self, name: str, callback) -> None:
        self.hooks.setdefault(name, []).append(callback)

    def register_middleware(self, _name: str, callback) -> None:
        self.middleware.append(callback)


class ForkOriginTests(unittest.TestCase):
    def setUp(self) -> None:
        wc_hermes_stub.install(self)

    def assert_not_captured(self, store: CaptureStore, request_id: str, user_message, turn_origin=None) -> None:
        store.on_pre_api_request(
            api_request_id=request_id, session_id=SESSION,
            conversation_history=[{"role": "user", "content": "history row"}],
            model="m", base_url="https://example.invalid", api_mode="chat_completions",
            user_message=user_message, turn_origin=turn_origin,
        )
        self.assertEqual(store._open, {})
        store.on_post_api_request(
            api_request_id=request_id, session_id=SESSION, finish_reason="stop",
            assistant_message={"role": "assistant", "content": "reply"}, usage={},
        )
        self.assertIsNone(store.latest(SESSION))

    def test_nonempty_fork_origin_blocks_pre_even_with_attachment_prefix_or_normal_text(self) -> None:
        store = CaptureStore(fork_origin=lambda: "side_question")
        attachment_text = "[Image at C:/tmp/shot.png is not visible on this route.]\n\n" + SIDE_QUESTION_PROMPT_PREFIX
        self.assert_not_captured(store, "req-att-text", attachment_text)
        multimodal = [
            {"type": "text", "text": "[Image at C:/tmp/shot.png]"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "side question"},
        ]
        self.assert_not_captured(store, "req-att-parts", multimodal)

        review_store = CaptureStore(fork_origin=lambda: "background_review")
        self.assert_not_captured(review_store, "req-review", "arbitrary reworded prompt")

    def test_plugin_fork_origin_blocks_plain_user_prompt(self) -> None:
        store = CaptureStore(fork_origin=lambda: "plugin_fork:demo")
        self.assert_not_captured(store, "req-plugin-fork", "A completely ordinary user question")

    def test_empty_fork_origin_is_authoritative_main_request_over_prompt_prefix(self) -> None:
        store = CaptureStore(fork_origin=lambda: "")
        for index, text in enumerate((REVIEW_PROMPT_PREFIX + " for mistakes",
                                      SIDE_QUESTION_PROMPT_PREFIX + " follow-up")):
            history = [{"role": "user", "content": text}]
            run_request(store, f"req-main-{index}", history=history, user_message=text)
            self.assertIsNotNone(store.latest(SESSION))

    def test_turn_origin_and_fork_origin_precedence(self) -> None:
        # turn_origin fork label is still honored when fork_origin reports no ContextVar fork.
        self.assert_not_captured(CaptureStore(fork_origin=lambda: ""), "req-to-fork", "normal text",
                                 turn_origin="background_review")
        # Non-empty fork_origin is authoritative even over a non-fork turn_origin.
        self.assert_not_captured(CaptureStore(fork_origin=lambda: "plugin_fork:x"), "req-fo-wins", "normal text",
                                 turn_origin="interactive")
        # Non-fork turn_origin is trusted over prompt prefix (with or without fork_origin callable).
        text = REVIEW_PROMPT_PREFIX + " in a real user turn"
        for fork_origin in (lambda: "", None):
            store = CaptureStore(fork_origin=fork_origin)
            history = [{"role": "user", "content": text}]
            store.on_pre_api_request(
                api_request_id="r", session_id=SESSION, conversation_history=history,
                model="m", base_url="https://example.invalid", api_mode="chat_completions",
                user_message=text, turn_origin="interactive",
            )
            store.on_post_api_request(
                api_request_id="r", session_id=SESSION, finish_reason="stop",
                assistant_message={"role": "assistant", "content": "reply"}, usage={},
            )
            self.assertIsNotNone(store.latest(SESSION))

    def test_unavailable_or_raising_fork_origin_falls_back_to_legacy_prefix_detection(self) -> None:
        for fork_origin in (None, lambda: (_ for _ in ()).throw(RuntimeError("boom")), lambda: None,
                            lambda: 123, "not-callable"):
            with self.subTest(fork_origin=fork_origin):
                store = CaptureStore(fork_origin=fork_origin)
                self.assert_not_captured(store, "req-prefix-fallback", "  " + REVIEW_PROMPT_PREFIX + " again")
                self.assert_not_captured(store, "req-side-fallback", SIDE_QUESTION_PROMPT_PREFIX + " again")
                normal = [{"role": "user", "content": "ordinary question"}]
                run_request(store, "req-normal-fallback", history=normal, user_message="ordinary question")
                self.assertIsNotNone(store.latest(SESSION))

    def test_fork_origin_at_post_drops_promotion_and_pops_open_entry(self) -> None:
        state = {"origin": ""}
        store = CaptureStore(fork_origin=lambda: state["origin"])
        store.on_pre_api_request(
            api_request_id="req-post-fork", session_id=SESSION,
            conversation_history=[{"role": "user", "content": "hello"}],
            model="m", base_url="https://example.invalid", api_mode="chat_completions",
            user_message="hello",
        )
        self.assertEqual(len(store._open), 1)
        state["origin"] = "side_question"
        store.on_post_api_request(
            api_request_id="req-post-fork", session_id=SESSION, finish_reason="stop",
            assistant_message={"role": "assistant", "content": "reply"}, usage={},
        )
        self.assertEqual(store._open, {})
        self.assertIsNone(store.latest(SESSION))

    def test_is_fork_request_backward_compatible_and_precedence(self) -> None:
        self.assertTrue(_is_fork_request(REVIEW_PROMPT_PREFIX + " x"))
        self.assertFalse(_is_fork_request(REVIEW_PROMPT_PREFIX + " x", "user"))
        self.assertTrue(_is_fork_request(REVIEW_PROMPT_PREFIX + " x", "side_question"))
        self.assertFalse(_is_fork_request(REVIEW_PROMPT_PREFIX + " x", None, ""))
        self.assertTrue(_is_fork_request("plain prompt", None, "plugin_fork:abc"))
        self.assertTrue(_is_fork_request(REVIEW_PROMPT_PREFIX + " x", None, None))

    def test_entry_register_wires_ctx_fork_origin_and_falls_back_when_missing(self) -> None:
        with patch.object(entry, "missing_apis", return_value=[]):
            ctx = FakePluginContext(origin="side_question", with_fork_origin=True)
            entry.register(ctx)
            self.assertIsNotNone(ctx.engine)
            store = ctx.engine._store
            pre = ctx.hooks["pre_api_request"][0]
            pre(api_request_id="r1", session_id=SESSION, conversation_history=[{"role": "user", "content": "x"}],
                model="m", base_url="https://example.invalid", api_mode="chat_completions",
                user_message="[Image at C:/tmp/a.png] attachment first", turn_origin=None)
            self.assertIsNone(store.latest(SESSION))

            legacy_ctx = FakePluginContext(with_fork_origin=False)
            self.assertFalse(hasattr(legacy_ctx, "fork_origin"))
            entry.register(legacy_ctx)
            legacy_store = legacy_ctx.engine._store
            legacy_pre = legacy_ctx.hooks["pre_api_request"][0]
            legacy_pre(api_request_id="r2", session_id=SESSION,
                       conversation_history=[{"role": "user", "content": "x"}],
                       model="m", base_url="https://example.invalid", api_mode="chat_completions",
                       user_message=REVIEW_PROMPT_PREFIX + " via legacy fallback")
            self.assertEqual(legacy_store._open, {})

            ctx_main = FakePluginContext(origin="", with_fork_origin=True)
            entry.register(ctx_main)
            main_store = ctx_main.engine._store
            main_pre = ctx_main.hooks["pre_api_request"][0]
            main_post = ctx_main.hooks["post_api_request"][0]
            text = REVIEW_PROMPT_PREFIX + " authoritative main"
            main_pre(api_request_id="r3", session_id=SESSION, conversation_history=[{"role": "user", "content": text}],
                     model="m", base_url="https://example.invalid", api_mode="chat_completions",
                     user_message=text, turn_origin=None)
            main_post(api_request_id="r3", session_id=SESSION, finish_reason="stop",
                      assistant_message={"role": "assistant", "content": "ok"}, usage={})
            self.assertIsNotNone(main_store.latest(SESSION))


class StampOwner:
    def __init__(self, value: str) -> None:
        self.value = value
        self.calls = 0

    def stamp(self) -> str:
        self.calls += 1
        return self.value


class StampMapTests(unittest.TestCase):
    def open_only(self, store: CaptureStore, request_id: str) -> None:
        store.on_pre_api_request(
            api_request_id=request_id, session_id=SESSION,
            conversation_history=[{"role": "user", "content": "prompt"}],
            model="m", base_url="https://example.invalid", api_mode="chat_completions",
            user_message="prompt",
        )

    def post_only(self, store: CaptureStore, request_id: str) -> None:
        store.on_post_api_request(
            api_request_id=request_id, session_id=SESSION, finish_reason="stop",
            assistant_message={"role": "assistant", "content": "reply"}, usage={"prompt_tokens": 5},
        )

    def test_second_engine_registration_does_not_invalidate_first_inflight_request(self) -> None:
        e1, e2 = StampOwner("stamp-engine-1"), StampOwner("stamp-engine-2")
        store = CaptureStore()
        store.set_stamp(SESSION, e1.stamp)
        self.open_only(store, "req-1")
        # A second engine (tmp_agent, fork clone) starts on the same session mid-request.
        store.set_stamp(SESSION, e2.stamp)
        self.post_only(store, "req-1")
        self.assertIsNotNone(store.latest(SESSION))

    def test_same_engine_reregistration_replaces_own_callable(self) -> None:
        e1 = StampOwner("stamp-v1")
        store = CaptureStore()
        store.set_stamp(SESSION, e1.stamp)
        e1.value = "stamp-v2"
        store.set_stamp(SESSION, e1.stamp)
        self.assertEqual(len(store._stamps[SESSION]), 1)
        self.assertEqual(store._stamp_values(SESSION), {"stamp-v2"})

        store.set_stamp(SESSION, lambda: "explicit-1", owner="named-owner")
        store.set_stamp(SESSION, lambda: "explicit-2", owner="named-owner")
        self.assertEqual(store._stamp_values(SESSION), {"stamp-v2", "explicit-2"})

    def test_coexisting_stamps_accept_unchanged_and_reject_when_all_rotate(self) -> None:
        e1, e2 = StampOwner("stamp-A"), StampOwner("stamp-B")
        store = CaptureStore()
        store.set_stamp(SESSION, e1.stamp)
        store.set_stamp(SESSION, e2.stamp)
        self.assertEqual(store._stamp_values(SESSION), {"stamp-A", "stamp-B"})

        self.open_only(store, "req-ok")
        self.post_only(store, "req-ok")
        self.assertIsNotNone(store.latest(SESSION))

        previous_capture = store.latest(SESSION)
        self.open_only(store, "req-rotate")
        e1.value, e2.value = "stamp-A-rotated", "stamp-B-rotated"
        self.post_only(store, "req-rotate")
        # Only the pre-rotation capture remains; the rotated request was not promoted.
        self.assertEqual(store.latest(SESSION), previous_capture)
        self.assertNotIn("stamp-A", store._stamp_values(SESSION))

    def test_rotated_single_request_does_not_replace_existing_capture(self) -> None:
        e1 = StampOwner("stamp-A")
        store = CaptureStore()
        store.set_stamp(SESSION, e1.stamp)
        self.open_only(store, "req-first")
        self.post_only(store, "req-first")
        first_capture = store.latest(SESSION)
        self.assertIsNotNone(first_capture)

        self.open_only(store, "req-second")
        e1.value = "stamp-A-rotated"
        self.post_only(store, "req-second")
        self.assertEqual(store.latest(SESSION), first_capture)

    def test_stamp_values_scoped_per_session_and_resilient_to_errors(self) -> None:
        def raising():
            raise ValueError("stamp failure")

        class NonStringStamp:
            __hash__ = None

            def __call__(self):
                return 123

        store = CaptureStore()
        e1 = StampOwner("only-s1")
        store.set_stamp("s1", e1.stamp)
        store.set_stamp("s2", lambda: "only-s2")
        store.set_stamp("s1", raising)
        store.set_stamp("s1", NonStringStamp())
        self.assertEqual(store._stamp_values("s1"), {"only-s1"})
        self.assertEqual(store._stamp_values("s2"), {"only-s2"})
        self.assertEqual(store._stamp_values("s3"), set())
        self.assertEqual(store._stamp("s1"), "only-s1")
        self.assertIsNone(store._stamp("s3"))

    def test_stamp_owner_map_bounded_per_session_and_across_sessions(self) -> None:
        store = CaptureStore(max_sessions=4)
        owners = [StampOwner(f"stamp-{index}") for index in range(20)]
        for owner in owners:
            store.set_stamp(SESSION, owner.stamp)
        self.assertLessEqual(len(store._stamps[SESSION]), 8)
        values = store._stamp_values(SESSION)
        self.assertLessEqual(len(values), 8)
        self.assertIn("stamp-19", values)
        self.assertNotIn("stamp-0", values)

        for index in range(10):
            store.set_stamp(f"session-{index}", owners[index].stamp)
        self.assertLessEqual(len(store._stamps), 4)

    def test_each_callable_evaluated_once_per_hook_call(self) -> None:
        e1, e2 = StampOwner("shared-stamp"), StampOwner("other-stamp")
        store = CaptureStore()
        store.set_stamp(SESSION, e1.stamp, owner="slot-a")
        store.set_stamp(SESSION, e1.stamp, owner="slot-b")  # same callable under two owner keys
        store.set_stamp(SESSION, e2.stamp)
        self.open_only(store, "req-once")
        e1.calls = 0
        e2.calls = 0
        self.post_only(store, "req-once")
        self.assertIsNotNone(store.latest(SESSION))
        self.assertEqual(e1.calls, 1)
        self.assertEqual(e2.calls, 1)

    def test_legacy_no_stamp_and_single_stamp_key_rotation_behavior(self) -> None:
        store = CaptureStore()
        run_request(store, "req-no-stamp")
        self.assertIsNotNone(store.latest(SESSION))

        e1 = StampOwner("k1")
        store.set_stamp(SESSION, e1.stamp)
        before = store.latest(SESSION)
        self.open_only(store, "req-key-change")
        e1.value = "k2"
        self.post_only(store, "req-key-change")
        self.assertEqual(store.latest(SESSION), before)
        store.on_pre_api_request(
            api_request_id="req-kc2", session_id="other-session",
            conversation_history=[{"role": "user", "content": "x"}],
            model="m", base_url="https://example.invalid", api_mode="chat_completions", user_message="x",
        )
        store.set_stamp("other-session", e1.stamp)
        e1.value = "k3"
        store.on_post_api_request(
            api_request_id="req-kc2", session_id="other-session", finish_reason="stop",
            assistant_message={"role": "assistant", "content": "y"}, usage={},
        )
        self.assertIsNone(store.latest("other-session"))


if __name__ == "__main__":
    unittest.main()

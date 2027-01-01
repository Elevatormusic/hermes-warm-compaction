"""Tests for the new history layout."""

import unittest

from warm_compaction.layout import (
    COPY_EACH, HEADER_TEXT, build, copied_user_messages, is_real_user, is_summary, tail_start, units,
)
from wc_fixtures import assistant, tool, user

PREFIXES = ("[HERMES PREFIX]", "[CONTEXT SUMMARY]:")
END = "--- END"


def build_with(rows, start, prepend=None, summary="S"):
    return build(rows, summary, start=start, prepend=prepend, copy_chars=1000, header_prefix="[HERMES PREFIX]",
                 prefixes=PREFIXES, end_marker=END)


DROPPED_TOOLS_TEXT = (
    "[System: Your previous tool call (write_file) was too large and the stream timed out before it could be "
    "delivered. Do NOT retry the same tool call with the same large content. Instead, break the content into "
    "multiple smaller tool calls (e.g. use multiple patch calls or write smaller files). Each tool call's arguments "
    "must be under ~8K tokens to avoid stream timeouts. The cut was a transport interruption, not a capability "
    "change \u2014 your tools remain fully available.]")


class PredicateTest(unittest.TestCase):
    def test_real_user_excludes_scaffolding_and_summaries(self):
        self.assertTrue(is_real_user(user("hi"), PREFIXES))
        self.assertTrue(is_real_user(user("x", display_kind="steer"), PREFIXES))
        for row in (user("x", _todo_snapshot_synthetic=True), user("x", _dropped_toolcall_nudge=True),
                    user("x", display_kind="hidden"), user("  "), user("[HERMES PREFIX]\n\n" + HEADER_TEXT),
                    user("x", _compressed_summary=True), user(DROPPED_TOOLS_TEXT),
                    assistant("hi")):
            with self.subTest(row=row):
                self.assertFalse(is_real_user(row, PREFIXES))

    def test_hermes_recovery_nudges_are_not_real_user_rows(self):
        for text in (
                "You've reached the maximum number of tool-calling iterations allowed. Please provide a final "
                "response summarizing what you've found and accomplished so far, without calling any more tools.",
                "You just executed tool calls but returned an empty response. Please process the tool results above "
                "and continue with the task.",
                "[System: Continue now. Execute the required tool calls and only send your final answer after "
                "completing the task.]",
                "Continue from the compressed conversation context above. This marker exists because no human user "
                "turn was available."):
            with self.subTest(text=text[:30]):
                self.assertFalse(is_real_user(user(text), PREFIXES))
                self.assertFalse(is_real_user(user("  " + text + "\n"), PREFIXES))
        self.assertTrue(is_real_user(user("Continue now."), PREFIXES))

    def test_hermes_scaffolding_rows_match_their_whole_template(self):
        # Hermes writes these rows from fixed templates. A user message that only starts like one (a pasted log,
        # for example) is a real request.
        scaffolding = (
            DROPPED_TOOLS_TEXT,
            "[IMPORTANT: Background process proc_1 completed normally (exit code 0).\nCommand: make\nOutput:\nok]",
            "[IMPORTANT: Background process proc_1 exited (exit code 2, SIGTERM).\nDelegated by task 7\n"
            "Command: make test\nOutput:\nline 1\nline 2]",
            "[IMPORTANT: Background process proc_2 matched watch pattern \"ERROR\".\nCommand: tail -f log\n"
            "Matched output:\nERROR x\n(2 earlier matches were suppressed by rate limit)]",
            "[Your active task list was preserved across context compression]\n- [>] 1. Fix the parser (in_progress)\n"
            "  - [ ] 2. Add a test (pending)",
        )
        for text in scaffolding:
            with self.subTest(text=text[:40]):
                self.assertFalse(is_real_user(user(text), PREFIXES))
        real = (
            "[IMPORTANT: Background process ids in this log are wrong. Please fix the parser.",
            "[System: Your previous tool call log follows; why did it fail?\n...",
            "[Your active task list was preserved across context compression] is shown twice; remove one.",
            "[System: Your previous response was truncated in the UI. Explain why.",
            "[System: The previous response was cut off at 4K. Is that the limit?",
        )
        for text in real:
            with self.subTest(text=text[:40]):
                self.assertTrue(is_real_user(user(text), PREFIXES))

    def test_summary_detection(self):
        # Without the flag (the Hermes session store drops it), only the whole carrier is a summary: a prefix and
        # the end marker, or the plugin header row.
        self.assertTrue(is_summary(assistant("[CONTEXT SUMMARY]: s\n\n--- END OF CONTEXT SUMMARY x ---"), PREFIXES))
        self.assertTrue(is_summary(user("[HERMES PREFIX]\n\n" + HEADER_TEXT), PREFIXES))
        self.assertTrue(is_summary(user("plain", _compressed_summary=True), PREFIXES))
        self.assertFalse(is_summary(user("plain"), PREFIXES))

    def test_a_user_message_that_starts_with_a_prefix_is_real(self):
        # "Analyze this summary" pasted by the user is the active request, not an earlier summary.
        row = user("[CONTEXT SUMMARY]: please check this text for errors.")
        self.assertFalse(is_summary(row, PREFIXES))
        self.assertTrue(is_real_user(row, PREFIXES))

    def test_the_end_marker_must_end_the_carrier(self):
        # The marker inside a request, or a marker line with the request after it, does not make a summary. A
        # carrier ends with its marker line, or Hermes restates the active request after it (the replay header).
        from warm_compaction.layout import INFLIGHT_REPLAY_HEADER
        marker = "--- END OF CONTEXT SUMMARY - respond to the message below ---"
        for text in ("[CONTEXT SUMMARY]: Please analyze this delimiter: --- END OF CONTEXT SUMMARY and then answer.",
                     "[CONTEXT SUMMARY]: s\n\n" + marker + "\n\nNow fix the parser.",
                     "[CONTEXT SUMMARY]: why does this end with\n" + marker + " in my log?"):
            with self.subTest(text=text):
                self.assertFalse(is_summary(user(text), PREFIXES))
                self.assertTrue(is_real_user(user(text), PREFIXES))
        for text in ("[CONTEXT SUMMARY]: s\n\n" + marker,
                     "[CONTEXT SUMMARY]: s\n\n" + marker + "\n\n" + INFLIGHT_REPLAY_HEADER + "\n\nfinish it"):
            with self.subTest(text=text):
                self.assertTrue(is_summary(user(text), PREFIXES))


class TailTest(unittest.TestCase):
    def test_units_keep_tool_groups_whole(self):
        rows = [user("u"), assistant("", [("c1", "f", "{}"), ("c2", "f", "{}")]), tool("c1", "a"), tool("c2", "b"),
                assistant("done")]
        self.assertEqual(units(rows), [(0, 1), (1, 4), (4, 5)])

    def test_tail_starts_at_the_first_real_user_row_in_the_budget(self):
        rows = [user("old " * 50), assistant("a " * 50), user("new"), assistant("b")]
        self.assertEqual(tail_start(rows, 30, PREFIXES), (2, None))

    def test_mid_task_tail_gets_a_copy_of_the_latest_user_row(self):
        rows = [user("first"), assistant("ok"), user("do it"), assistant("", [("c1", "f", "{}")]),
                tool("c1", "x" * 4000)]
        self.assertEqual(tail_start(rows, 10, PREFIXES), (3, {"role": "user", "content": "do it"}))

    def test_a_new_user_row_at_the_end_keeps_the_budget_tail(self):
        # A new request right before a compaction: the tail keeps the rows that fit in the budget, not only the
        # new request. Because the newer real user row ("new") already survives in that tail, no older request is
        # prepended before it (replaying an older request first would invert their priority).
        rows = [user("old " * 50), user("task"), assistant("", [("c1", "f", "{}")]), tool("c1", "r " * 20),
                assistant("", [("c2", "f", "{}")]), tool("c2", "s " * 20), user("new"), assistant("b")]
        self.assertEqual(tail_start(rows, 100, PREFIXES), (4, None))
        # Without that newer user row in the tail, the budget tail still starts at 4 and "task" is prepended.
        self.assertEqual(tail_start(rows[:6] + rows[7:], 100, PREFIXES), (4, {"role": "user", "content": "task"}))

    def test_no_row_before_the_tail(self):
        self.assertEqual(tail_start([user("only")], 10_000, PREFIXES), (0, None))


class CopyTest(unittest.TestCase):
    def test_copies_the_newest_messages_in_order_and_cuts_each(self):
        rows = [user("a" * 10), user("b" * (COPY_EACH + 50)), assistant("x"), user("c" * 10)]
        copies = copied_user_messages(rows, COPY_EACH + 15, PREFIXES)
        # The separators between the quotes count too: many short messages must stay in the token limit.
        from warm_compaction.layout import quote
        from warm_compaction.rows import estimate_tokens
        many = [user("abcd") for _ in range(5_000)]
        block = "\n\n".join(quote(text) for text in copied_user_messages(many, 1_000_000, PREFIXES, 10_000))
        self.assertLessEqual(estimate_tokens(block), 10_000)
        self.assertEqual((len(copies[0]), copies[1]), (COPY_EACH, "c" * 10))

    def test_a_long_copy_keeps_its_start_and_its_end(self):
        text = "start " + "x" * 5_000 + " the real question"
        [copy] = copied_user_messages([user(text)], 24_000, PREFIXES)
        self.assertTrue(copy.startswith("start ") and copy.endswith(" the real question"))
        self.assertLessEqual(len(copy), COPY_EACH)

    def test_copies_stay_inside_the_token_budget(self):
        # Six 4,000-character CJK messages are about 24,000 tokens. A 5,000-token budget keeps one.
        rows = [user("\u4f60" * 4_000) for _ in range(6)]
        self.assertEqual(len(copied_user_messages(rows, 24_000, PREFIXES)), 6)
        # The second copy is cut to the remaining 1,000 tokens or less.
        copies = copied_user_messages(rows, 24_000, PREFIXES, max_tokens=5_000)
        self.assertEqual(len(copies), 2)
        self.assertLess(len(copies[0]), COPY_EACH)
        # A remainder below MIN_COPY_CHARS characters gives no copy.
        self.assertEqual(copied_user_messages(rows, 24_000, PREFIXES, max_tokens=100), [])

    def test_a_message_larger_than_the_budget_is_cut_to_the_budget(self):
        from warm_compaction.layout import MIN_COPY_CHARS, quote
        from warm_compaction.rows import estimate_tokens
        text = "start " + "x" * 2_000 + " the real question"
        [copy] = copied_user_messages([user(text)], 1_000, PREFIXES)
        self.assertEqual(len(copy), 1_000)
        self.assertTrue(copy.startswith("start ") and copy.endswith(" the real question"))
        [copy] = copied_user_messages([user(text)], 24_000, PREFIXES, max_tokens=150)
        self.assertLessEqual(estimate_tokens(quote(copy)), 150)
        self.assertTrue(copy.endswith(" the real question"))
        self.assertEqual(copied_user_messages([user(text)], MIN_COPY_CHARS - 1, PREFIXES), [])


class CopyFormTest(unittest.TestCase):
    def test_copies_use_the_display_text_not_the_sent_api_content(self):
        # api_content can carry host-only scaffolding; copies quote what the person wrote (content).
        self.assertEqual(copied_user_messages([user("hi", api_content="[ctx]\n\nhi")], 1_000, PREFIXES), ["hi"])

    def test_the_token_budget_counts_the_quote_marks(self):
        from warm_compaction.layout import quote
        from warm_compaction.rows import estimate_tokens
        text = "a\n" * 1_000
        rows = [user(text)]
        # The quote marks make the full copy too large: the copy is cut to fit.
        [copy] = copied_user_messages(rows, 24_000, PREFIXES, max_tokens=estimate_tokens(text) + 10)
        self.assertLess(len(copy), len(text.strip()))
        self.assertLessEqual(estimate_tokens(quote(copy)), estimate_tokens(text) + 10)
        quoted = estimate_tokens(quote(text.strip()))
        self.assertEqual(len(copied_user_messages(rows, 24_000, PREFIXES, max_tokens=quoted)), 1)


class AttachmentAndPrependTest(unittest.TestCase):
    def test_an_image_only_user_row_is_real_and_copied_as_a_mark(self):
        row = user([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
        self.assertTrue(is_real_user(row, PREFIXES))
        self.assertEqual(copied_user_messages([row], 1_000, PREFIXES), ["[image attachment]"])

    def test_the_prepended_row_keeps_its_name(self):
        rows = [user("do it", name="alice"), assistant("", [("c1", "f", "{}")]), tool("c1", "r")]
        start, prepend = tail_start(rows, 1, PREFIXES)
        self.assertEqual((start, prepend), (1, {"role": "user", "content": "do it", "name": "alice"}))

    def test_the_prepended_row_keeps_its_api_content(self):
        rows = [user("do it", api_content="[ctx]\n\ndo it"), assistant("", [("c1", "f", "{}")]), tool("c1", "r")]
        _start, prepend = tail_start(rows, 1, PREFIXES)
        self.assertEqual(prepend, {"role": "user", "content": "do it", "api_content": "[ctx]\n\ndo it"})

    def test_an_end_marker_in_copied_text_is_escaped(self):
        from warm_compaction.layout import summary_live_content
        marker = "--- END OF CONTEXT SUMMARY - respond to the message below ---"
        rows = [user("quote: --- END OF CONTEXT SUMMARY here"), assistant("a"), user("next")]
        new = build(rows, "S", start=2, prepend=None, copy_chars=1000, header_prefix="[HERMES PREFIX]",
                    prefixes=PREFIXES, end_marker=marker)
        # The ordinary user row at the tail start is merged into the single summary carrier row.
        self.assertEqual([row["role"] for row in new], ["user"])
        merged = new[0]
        body = merged["content"]
        self.assertTrue(merged["_compressed_summary"] and merged["_compressed_summary_has_user_turn"])
        self.assertTrue(body.startswith("[HERMES PREFIX]\n\n" + HEADER_TEXT + "\n\n[CONTEXT SUMMARY]:\nS\n\n"))
        self.assertEqual(body.count("--- END OF CONTEXT SUMMARY"), 1)
        self.assertTrue(body.endswith("\n\n" + marker + "\n\nnext"))
        self.assertIn("END OF CONTEXT SUMMARY here", body)
        # Only the real end-marker line ends the summary half: the live turn after it is recovered intact.
        self.assertEqual(summary_live_content(merged), "next")

    def test_the_prepended_row_is_not_copied_and_counts_in_the_copy_budget(self):
        rows = [user("older ask"), assistant("a"), user("do it " + "x" * 400),
                assistant("", [("c1", "f", "{}")]), tool("c1", "r")]
        prepend = {"role": "user", "content": rows[2]["content"]}

        def summary_and_live(built):
            # The ordinary prepend merges into the carrier: summary body before END, prepended row after it.
            self.assertEqual([row["role"] for row in built], ["user", "assistant", "tool"])
            self.assertTrue(built[0]["_compressed_summary"] and built[0]["_compressed_summary_has_user_turn"])
            summary_part, sep, live = built[0]["content"].partition("\n\n" + END + "\n\n")
            self.assertTrue(sep)
            return summary_part, live

        new = build(rows, "S", start=3, prepend=prepend, copy_chars=10_000, header_prefix="[HERMES PREFIX]",
                    prefixes=PREFIXES, end_marker=END, copy_tokens=1_000)
        summary_part, live = summary_and_live(new)
        self.assertIn("> older ask", summary_part)
        self.assertNotIn("do it", summary_part)
        self.assertEqual(live, rows[2]["content"])
        self.assertEqual(new[0]["content"].count("do it "), 1)
        new = build(rows, "S", start=3, prepend=prepend, copy_chars=10_000, header_prefix="[HERMES PREFIX]",
                    prefixes=PREFIXES, end_marker=END, copy_tokens=105)
        summary_part, live = summary_and_live(new)
        self.assertNotIn("older ask", summary_part)
        self.assertEqual(live, rows[2]["content"])

    def test_the_prepended_row_counts_in_the_copy_budget_as_hermes_sends_it(self):
        # Hermes sends api_content in place of content: the prepended row's sent text is what counts in the copy
        # budget, so its 4,000-character display text does not crowd "older ask" out of the copies.
        rows = [user("older ask"), assistant("a"), user("shown " + "d" * 4_000, api_content="do it " + "x" * 400),
                assistant("", [("c1", "f", "{}")]), tool("c1", "r")]
        prepend = {"role": "user", "content": rows[2]["content"], "api_content": rows[2]["api_content"]}
        new = build(rows, "S", start=3, prepend=prepend, copy_chars=10_000, header_prefix="[HERMES PREFIX]",
                    prefixes=PREFIXES, end_marker=END, copy_tokens=1_000)
        summary_part, sep, live = new[0]["content"].partition("\n\n" + END + "\n\n")
        self.assertTrue(sep)
        self.assertIn("> older ask", summary_part)
        self.assertNotIn("shown", summary_part)
        self.assertEqual(live, prepend["content"])
        self.assertTrue(new[0]["api_content"].endswith("\n\n" + END + "\n\n" + prepend["api_content"]))


class FitUserRowTest(unittest.TestCase):
    def test_a_whitespace_sidecar_does_not_restore_the_large_display(self):
        import copy
        from warm_compaction.layout import fit_user_row
        from warm_compaction.rows import api_content, sent_tokens

        row = user("synthetic display " * 20_000, api_content=" \t\n " * 1000)
        before = copy.deepcopy(row)
        removed = []
        fitted = fit_user_row(row, 100, removed)
        self.assertEqual(fitted["content"], row["content"])
        self.assertIsInstance(fitted["api_content"], str)
        self.assertTrue(fitted["api_content"])
        self.assertFalse(api_content(fitted).strip())
        self.assertLessEqual(sent_tokens(fitted), 100)
        self.assertEqual(removed, [])
        self.assertEqual(row, before)

    def test_a_cut_sidecar_keeps_the_user_display_and_input(self):
        import copy
        from warm_compaction.layout import fit_user_row
        from warm_compaction.rows import MIDDLE_MARK, api_content, sent_tokens

        display = "  Synthetic user request.  "
        sent = display + "\n\n<memory-context>\n" + "synthetic memory " * 3000 + "\n</memory-context>"
        row = user(display, api_content=sent, name="synthetic-user", unrelated="not copied")
        before = copy.deepcopy(row)
        for budget in (2_000, 0):
            with self.subTest(budget=budget):
                fitted = fit_user_row(row, budget)
                self.assertEqual(fitted["content"], display)
                self.assertEqual(fitted["name"], "synthetic-user")
                self.assertNotIn("unrelated", fitted)
                self.assertEqual(api_content(fitted), fitted["api_content"])
                self.assertIn(MIDDLE_MARK, fitted["api_content"])
                self.assertLess(len(fitted["api_content"]), len(sent))
                if budget:
                    self.assertLessEqual(sent_tokens(fitted), budget)
                self.assertEqual(row, before)

    def test_the_cut_middle_comes_from_the_sent_text(self):
        from warm_compaction.layout import CUT_NOTE, fit_user_row

        display = "SYNTHETIC DISPLAY ONLY"
        sent = "sent start " + "s" * 20_000 + " SYNTHETIC SENT MIDDLE " + "s" * 20_000 + " sent end"
        removed = []
        fitted = fit_user_row(user(display, api_content=sent), 2_000, removed)
        self.assertEqual(fitted["content"], display)
        self.assertEqual(len(removed), 1)
        self.assertTrue(removed[0]["content"].startswith(CUT_NOTE))
        self.assertIn("SYNTHETIC SENT MIDDLE", removed[0]["content"])
        self.assertNotIn(display, removed[0]["content"])

    def test_only_the_sent_sidecar_counts_in_the_budget(self):
        from warm_compaction.layout import fit_user_row
        from warm_compaction.rows import sent_tokens

        display = "synthetic display " * 3000
        fitted = fit_user_row(user(display, api_content="synthetic sent text"), 100)
        self.assertEqual(fitted["content"], display)
        self.assertEqual(fitted["api_content"], "synthetic sent text")
        self.assertLessEqual(sent_tokens(fitted), 100)


class BoundTailTest(unittest.TestCase):
    def test_an_empty_sidecar_replacement_does_not_restore_the_large_display(self):
        from warm_compaction.layout import _set_parts, bound_tail
        from warm_compaction.rows import api_content, sent_tokens

        # Both helpers must keep a nonempty sidecar. An empty one replays the display text.
        for role in ("user", "assistant"):
            with self.subTest(role=role):
                row = {"role": role, "content": "synthetic display " * 20_000,
                       "api_content": "synthetic sent " * 2000}
                for fitted in (_set_parts(row, {("content",): ""}), bound_tail([row], 0)[0]):
                    self.assertEqual(fitted["content"], row["content"])
                    self.assertTrue(fitted["api_content"])
                    self.assertEqual(api_content(fitted), fitted["api_content"])
                    self.assertLessEqual(sent_tokens(fitted), 50)
                self.assertEqual(row["api_content"], "synthetic sent " * 2000)

    def test_a_newest_unit_larger_than_the_tail_is_cut(self):
        # A large user message or tool result alone above the tail budget would stay above the threshold after
        # the compaction. Its start and end stay.
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import MIDDLE_MARK, sent_tokens
        rows = [assistant("", [("c1", "read", "{}")]), tool("c1", "head " + "r" * 40_000 + " tail"),
                user("ask " + "u" * 20_000 + " end", api_content="[ctx]\n\nask " + "u" * 20_000 + " end")]
        bounded = bound_tail(rows, 2_000)
        # The budget is on what Hermes sends (the sent payload), not the stored display text.
        self.assertLessEqual(sum(sent_tokens(row) for row in bounded), 2_000)
        self.assertEqual(bounded[0], rows[0])
        self.assertTrue(bounded[1]["content"].startswith("head ") and bounded[1]["content"].endswith(" tail"))
        self.assertIn(MIDDLE_MARK, bounded[1]["content"])
        # The user row keeps its display content intact; the cut sent payload stays in the api_content sidecar,
        # so the stored display text is not replaced by the sent text (which carries <memory-context>).
        self.assertEqual(bounded[2]["content"], "ask " + "u" * 20_000 + " end")
        self.assertTrue(bounded[2]["api_content"].startswith("[ctx]") and bounded[2]["api_content"].endswith(" end"))
        self.assertIn(MIDDLE_MARK, bounded[2]["api_content"])
        self.assertIs(bound_tail(rows[:1], 2_000)[0], rows[0])

    def test_a_small_user_row_with_a_large_memory_context_sidecar_keeps_its_display(self):
        # Regression (the "my messages move" bug): a real user row whose display content is short but
        # whose sent payload (the api_content sidecar) is large because Hermes injected a <memory-context>
        # block. bound_tail must cut the SENT payload and keep the DISPLAY content intact — not replace the
        # display text with the cut sent text (which carries the <memory-context> block and a [cut] mark).
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import MIDDLE_MARK, sent_tokens
        display = "algó algo raro en el código"  # what the user actually typed (short, no sidecar)
        sent = display + "\n\n<memory-context>\n" + "recalled " * 3000 + "\n</memory-context>"  # large payload
        rows = [assistant("", [("c1", "read", "{}")]), tool("c1", "ok"), user(display, api_content=sent)]
        bounded = bound_tail(rows, 2_000)
        self.assertLessEqual(sum(sent_tokens(row) for row in bounded), 2_000)
        # Display content untouched: the exact text the user typed, no <memory-context>, no [cut] mark.
        self.assertEqual(bounded[2]["content"], display)
        self.assertNotIn("<memory-context>", bounded[2]["content"])
        self.assertNotIn(MIDDLE_MARK, bounded[2]["content"])
        # The cut sent payload stays in the sidecar (marked) and is what counts toward the budget.
        self.assertIn(MIDDLE_MARK, bounded[2]["api_content"])
        self.assertLess(len(bounded[2]["api_content"]), len(sent))

    def test_the_tail_is_sized_as_hermes_sends_it(self):
        # Hermes sends api_content in place of content: a row with both fields costs its sent text only.
        from warm_compaction.layout import bound_tail
        text = "t" * 4_000
        rows = [user("o" * 4_000), assistant("a"), user(text, api_content=text + " [ctx]"), assistant("b")]
        self.assertEqual(tail_start(rows, 1_500, PREFIXES), (2, None))
        self.assertIs(bound_tail(rows[2:], 1_500)[0], rows[2])

    def test_unsent_reasoning_does_not_move_the_tail(self):
        from warm_compaction.rows import SendPolicy
        rows = [user("o" * 4_000), assistant("a"), user("q"), assistant("b", reasoning="r" * 40_000)]
        self.assertEqual(tail_start(rows, 900, PREFIXES, SendPolicy(echo=False)), (2, None))

    def test_reasoning_is_not_cut_when_the_route_is_not_known_to_send_it(self):
        # Without a capture of this route, stored reasoning_content can be of an earlier route: it is counted, but
        # not cut and not given to the fallback.
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import SendPolicy
        rows = [user("go"), assistant("c" * 20_000, reasoning_content="r" * 30_000 + " SECRET " + "r" * 30_000)]
        removed = []
        bounded = bound_tail(rows, 2_000, removed, SendPolicy(echo=True, cut_reasoning=False))
        self.assertEqual(bounded[1]["reasoning_content"], rows[1]["reasoning_content"])
        self.assertNotIn("SECRET", str(removed))

    def test_unsent_reasoning_is_not_cut_or_given_back(self):
        # A route that does not send reasoning: the private reasoning must not go to the fallback model.
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import SendPolicy
        for key in ("reasoning", "reasoning_content"):
            with self.subTest(key=key):
                rows = [user("go"), assistant("c" * 20_000, **{key: "r" * 30_000 + " SECRET " + "r" * 30_000})]
                removed = []
                bounded = bound_tail(rows, 2_000, removed, SendPolicy(echo=False))
                self.assertEqual(bounded[1][key], rows[1][key])
                self.assertNotIn("SECRET", str(removed))
        # A route that needs reasoning back sends a stored reasoning field as reasoning_content: it is cut.
        rows = [user("go"), assistant("ok", reasoning="r" * 30_000 + " SENT " + "r" * 30_000)]
        removed = []
        bounded = bound_tail(rows, 2_000, removed, SendPolicy(echo=True))
        self.assertLess(len(bounded[1]["reasoning"]), 60_000)
        self.assertIn("SENT", str(removed))

    def test_a_row_with_many_parts_is_cut_in_few_rounds(self):
        # Each cut does not measure all rows again: a row with thousands of parts must not make the cut quadratic.
        from warm_compaction import layout
        from warm_compaction.rows import estimate_tokens, sent_tokens
        row = {"role": "user", "content": [{"type": "text", "text": f"part {index} " + "p" * 400}
                                           for index in range(3_000)]}
        calls = []
        real = layout.sent_tokens

        def counted(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)
        layout.sent_tokens = counted
        try:
            removed: list = []
            kept = layout.bound_tail([row], 20_000, removed)
        finally:
            layout.sent_tokens = real
        self.assertLess(len(calls), 50)
        self.assertLessEqual(sent_tokens(kept[0]), 20_000 + 3_000 * 8)
        self.assertLess(sent_tokens(kept[0]), estimate_tokens(row) // 4)
        self.assertTrue(removed)

    def test_a_signed_gemini_tool_call_stays_whole(self):
        # Gemini needs a function call with a thought signature back as it was: its arguments are not cut on a
        # route that sends the signature. On another route the signature is not sent, and the cut is safe.
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import SendPolicy
        arguments = '{"text": "' + "a" * 40_000 + '"}'
        call = {"id": "c1", "type": "function", "function": {"name": "write", "arguments": arguments},
                "extra_content": {"google": {"thought_signature": "sig"}}}
        rows = [user("go"), {"role": "assistant", "content": "", "tool_calls": [call]}, tool("c1", "ok")]
        kept = bound_tail(rows, 2_000, policy=SendPolicy(signatures=True))
        self.assertEqual(kept[1]["tool_calls"][0], call)
        cut = bound_tail(rows, 2_000, policy=SendPolicy(signatures=False))
        self.assertNotEqual(cut[1]["tool_calls"][0]["function"]["arguments"], arguments)

    def test_a_large_assistant_row_is_cut_and_keeps_its_tool_calls(self):
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import MIDDLE_MARK, estimate_tokens
        rows = [user("ask"), assistant("start " + "a" * 40_000 + " end", [("c1", "read", "{}")]), tool("c1", "r")]
        bounded = bound_tail(rows, 2_000)
        self.assertLessEqual(sum(estimate_tokens(row) for row in bounded), 2_000)
        self.assertEqual(bounded[1]["tool_calls"], rows[1]["tool_calls"])
        self.assertTrue(bounded[1]["content"].startswith("start ") and bounded[1]["content"].endswith(" end"))
        self.assertIn(MIDDLE_MARK, bounded[1]["content"])

    def test_large_tool_call_arguments_are_cut_to_valid_json(self):
        import json
        from warm_compaction.layout import CUT_NOTE, bound_tail
        from warm_compaction.rows import estimate_tokens
        arguments = json.dumps({"path": "a.txt", "text": "start " + "w" * 40_000 + " end"})
        rows = [user("write"), assistant("", [("c1", "write", arguments)]), tool("c1", "ok")]
        removed = []
        bounded = bound_tail(rows, 2_000, removed)
        self.assertLessEqual(sum(estimate_tokens(row) for row in bounded), 2_000)
        call = bounded[1]["tool_calls"][0]
        self.assertEqual((call["id"], call["function"]["name"]), ("c1", "write"))
        kept = json.loads(call["function"]["arguments"])["truncated_arguments"]
        self.assertTrue(kept.startswith('{"path": "a.txt"') and kept.endswith(' end"}'))
        self.assertEqual(rows[1]["tool_calls"][0]["function"]["arguments"], arguments)
        self.assertEqual(len(removed), 1)
        self.assertTrue(removed[0]["content"].startswith(CUT_NOTE) and "w" * 100 in removed[0]["content"])

    def test_large_reasoning_text_is_cut(self):
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import MIDDLE_MARK, estimate_tokens
        rows = [user("think"), assistant("ok", reasoning_content="r-start " + "t" * 40_000 + " r-end")]
        bounded = bound_tail(rows, 2_000)
        self.assertLessEqual(sum(estimate_tokens(row) for row in bounded), 2_000)
        self.assertIn(MIDDLE_MARK, bounded[1]["reasoning_content"])
        self.assertTrue(bounded[1]["reasoning_content"].endswith(" r-end"))

    def test_list_content_is_cut_and_a_large_image_is_replaced(self):
        from warm_compaction.layout import bound_tail
        from warm_compaction.rows import estimate_tokens
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 100_000}}
        rows = [user([{"type": "text", "text": "look " + "l" * 20_000 + " end"}, image]), assistant("ok")]
        bounded = bound_tail(rows, 2_000)
        self.assertLessEqual(sum(estimate_tokens(row) for row in bounded), 2_000)
        text, note = bounded[0]["content"]
        self.assertTrue(text["text"].startswith("look ") and text["text"].endswith(" end"))
        self.assertEqual(note, {"type": "text", "text": "[image attachment] (removed)"})
        self.assertIs(rows[0]["content"][1], image)

    def test_a_removed_media_part_keeps_its_reference(self):
        # A web URL or a file name stays in the tail and in the removed note; a data URL does not.
        from warm_compaction.layout import bound_tail
        url = "https://example.invalid/photo.png?" + "q" * 40_000
        image = {"type": "image_url", "image_url": {"url": url}}
        rows = [user([{"type": "text", "text": "see"}, image]), assistant("ok")]
        removed = []
        bounded = bound_tail(rows, 2_000, removed)
        note = bounded[0]["content"][1]["text"]
        self.assertTrue(note.startswith("[image attachment: https://example.invalid/photo.png?"))
        self.assertLess(len(note), 400)
        self.assertIn("https://example.invalid/photo.png?", removed[0]["content"])
        self.assertLess(len(removed[0]["content"]), 600)

    def test_raw_string_parts_and_untyped_text_parts_are_cut_as_text(self):
        # visible_text reads both shapes as text: the bound cuts them, and does not replace them with a note.
        from warm_compaction.layout import CUT_NOTE, bound_tail
        from warm_compaction.rows import estimate_tokens
        rows = [user(["raw " + "a" * 20_000 + " raw-end", {"text": "untyped " + "b" * 20_000 + " untyped-end"}]),
                assistant("ok")]
        removed = []
        bounded = bound_tail(rows, 2_000, removed)
        self.assertLessEqual(sum(estimate_tokens(row) for row in bounded), 2_000)
        raw, untyped = bounded[0]["content"]
        self.assertTrue(isinstance(raw, str) and raw.startswith("raw ") and raw.endswith(" raw-end"))
        self.assertEqual(set(untyped), {"text"})
        self.assertTrue(untyped["text"].startswith("untyped ") and untyped["text"].endswith(" untyped-end"))
        self.assertEqual(len(removed), 2)
        self.assertTrue(all(part["content"].startswith(CUT_NOTE) for part in removed))

    def test_a_cap_below_the_minimum_cut_drops_the_payloads(self):
        # Short rows, and many small parts: the minimum cut is not enough, so the payloads are dropped (the
        # fallback gets them whole). Only the row structure stays.
        from warm_compaction.layout import CUT_NOTE, DROPPED, bound_tail
        from warm_compaction.rows import estimate_tokens
        for rows, tokens, whole in (([user("x" * 150), assistant("y" * 150)], 20, "x" * 150),
                                    ([user(["p" * 100] * 20), assistant("ok")], 100, "p" * 100)):
            with self.subTest(tokens=tokens):
                removed = []
                bounded = bound_tail(rows, tokens, removed)
                self.assertLessEqual(sum(estimate_tokens(row) for row in bounded), tokens)
                self.assertIn(CUT_NOTE + whole, [part["content"] for part in removed])
                self.assertTrue(any(DROPPED in str(row["content"]) for row in bounded))

    def test_the_cut_middles_are_given_back(self):
        # The fallback summary gets the parts that the tail cuts: they are not lost.
        from warm_compaction.layout import CUT_NOTE, bound_tail
        from warm_compaction.rows import MIDDLE_MARK
        text = "head " + "".join(f"{index:06d}" for index in range(8_000)) + " tail"
        rows = [assistant("", [("c1", "read", "{}")]), tool("c1", text), user("short")]
        removed = []
        bounded = bound_tail(rows, 1_000, removed)
        self.assertEqual(len(removed), 1)
        self.assertEqual((removed[0]["role"], removed[0]["tool_call_id"]), ("tool", "c1"))
        self.assertTrue(removed[0]["content"].startswith(CUT_NOTE))
        head, end = bounded[1]["content"].split(MIDDLE_MARK)
        self.assertEqual(head + removed[0]["content"][len(CUT_NOTE):] + end, text)
        self.assertEqual(bound_tail(rows[2:], 1_000, removed), rows[2:])
        self.assertEqual(len(removed), 1)

    def test_build_bounds_the_tail(self):
        from warm_compaction.rows import MIDDLE_MARK, estimate_tokens
        rows = [user("old"), assistant("a"), user("huge " + "z" * 40_000 + " end")]
        new = build(rows, "S", start=2, prepend=None, copy_chars=1000, header_prefix="[HERMES PREFIX]",
                    prefixes=PREFIXES, end_marker=END, tail_tokens=1_000)
        # The tail row is bounded to tail_tokens before the summary carrier is joined in front of it.
        self.assertEqual([row["role"] for row in new], ["user"])
        merged = new[0]["content"]
        summary_part, sep, tail_part = merged.partition("\n\n" + END + "\n\n")
        self.assertTrue(sep)
        self.assertIn(HEADER_TEXT, summary_part)
        self.assertLessEqual(estimate_tokens(tail_part), 1_000)
        self.assertIn(MIDDLE_MARK, tail_part)
        self.assertTrue(tail_part.endswith(" end"))
        self.assertTrue(merged.endswith("\n\n" + tail_part))


class BuildTest(unittest.TestCase):
    def test_two_summary_rows_then_the_tail_without_the_marker(self):
        rows = [user("goal"), assistant("a1"), user("next", _db_persisted=True), assistant("a2", _db_persisted=True)]
        new = build_with(rows, 2, summary="## Goal\nG")
        # No summary row starts the tail: the ordinary user row merges with the carrier into one user row.
        self.assertEqual([row["role"] for row in new], ["user", "assistant"])
        merged = new[0]["content"]
        self.assertTrue(merged.startswith(
            "[HERMES PREFIX]\n\n" + HEADER_TEXT + "\n\n"
            "[CONTEXT SUMMARY]:\n## Goal\nG\n\n## Copied user messages\n\n> goal"))
        self.assertTrue(merged.endswith("\n\n" + END + "\n\nnext"))
        self.assertTrue(new[0]["_compressed_summary"] and new[0]["_compressed_summary_has_user_turn"])
        self.assertNotIn("_db_persisted", new[0])
        self.assertNotIn("_db_persisted", new[1])
        self.assertIn("_db_persisted", rows[2])
        self.assertIn("_db_persisted", rows[3])

    def test_prepend_row_follows_the_summary(self):
        rows = [user("do it"), assistant("", [("c1", "f", "{}")]), tool("c1", "r")]
        new = build_with(rows, 1, prepend={"role": "user", "content": "do it"})
        # An ordinary user prepend is joined to the summary carrier as its live user turn, ahead of the tail.
        self.assertEqual([row["role"] for row in new], ["user", "assistant", "tool"])
        self.assertTrue(new[0]["_compressed_summary"] and new[0]["_compressed_summary_has_user_turn"])
        summary_part, sep, live = new[0]["content"].partition("\n\n" + END + "\n\n")
        self.assertTrue(sep)
        self.assertTrue(summary_part.startswith("[HERMES PREFIX]\n\n" + HEADER_TEXT + "\n\n[CONTEXT SUMMARY]:\nS"))
        self.assertEqual(live, "do it")
        self.assertEqual(new[1:], rows[1:])
        # A typed prepend (e.g. /steer) stays a separate row after [carrier], not merged into the summary.
        typed = build_with(rows, 1, prepend={"role": "user", "content": "do it", "display_kind": "steer"})
        self.assertEqual([row["role"] for row in typed], ["user", "user", "assistant", "tool"])
        self.assertTrue(typed[0]["content"].endswith("\n\n" + END)
                        and not typed[0].get("_compressed_summary_has_user_turn"))
        self.assertEqual(typed[1], {"role": "user", "content": "do it", "display_kind": "steer"})

    def test_one_summary_row_when_the_tail_starts_without_a_user_row(self):
        rows = [assistant("a0"), assistant("", [("c1", "f", "{}")]), tool("c1", "r")]
        new = build_with(rows, 1)
        self.assertEqual([row["role"] for row in new], ["user", "assistant", "tool"])
        self.assertIn(HEADER_TEXT, new[0]["content"])
        self.assertIn("[CONTEXT SUMMARY]:", new[0]["content"])
        self.assertIn("(none)", new[0]["content"])

    def test_returns_none_without_rows_before_the_tail(self):
        self.assertIsNone(build_with([user("x")], 0))


if __name__ == "__main__":
    unittest.main()

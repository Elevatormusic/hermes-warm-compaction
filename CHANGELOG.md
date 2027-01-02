# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## Fork

Changes in the fork [giodavTheBigfootGuy/hermes-warm-compaction](https://github.com/giodavTheBigfootGuy/hermes-warm-compaction) of [Elevatormusic/hermes-warm-compaction](https://github.com/Elevatormusic/hermes-warm-compaction). Development of this fork was done with moonshotai/kimi-k3.1-pro, moonshotai/kimi-k3.2-flash, and deepseek/deepseek-v4.1-flash-1214. The upstream engine and its default settings are kept as they are: the fork recommends the defaults it ships (see [README](README.md#defaults-the-fork-recommends)).

### Added

- Cold-cache tool-result pruning: settings `prune_tokens` (default 100000), `prune_min_result_chars` (default 8000), and `prune_min_reclaim_tokens` (default 16000); module `warm_compaction/prune.py`; engine methods `would_proactively_prune(current_tokens=None)` and `prune_tool_results_only(messages, current_tokens=None, *, cold_cache=False, turn_start=None)`. The prune runs from the Hermes proactive-prune hook only when the cache is cold and the count is at or above the trigger. It stubs old tool results (Hermes `_summarize_tool_result`) with lossless host archives (`tools.results.archive_pruned_originals`, `discard_archives`), skips the last `protect_last_n` (6) rows, the running turn, `skill_view` and `skills_list`, `<persisted-output>` rows, and archive pointers, commits only at or above the minimum reclaim, re-arms above the trigger and the reclaim, invalidates the session capture, and logs `warm_compaction pruned N tool results; reclaimed ~T tokens`.
- A `## Transcript recovery` pointer appended to every stored summary after the gate (`handoff.transcript_pointer`): session ID and the `session_search` arguments (`query`, `around_message_id`, `role_filter: user,assistant,tool`). The summary budget, ledger budget, and reserve checks count the pointer.
- An optional `## Unverified` section in the warm handoff and the relaxed fallback, for claims, results, paths, or values that the conversation does not confirm, with the command or path that checks each one. A reply without it passes the gate. The handoff and fallback instructions ask for English headings and structural prose, verbatim user quotes in their own language, file paths instead of rewritten file content, retrieval commands instead of missing values, and `- none` in Next step when no requested action remains.
- Advisory handoff warnings (`handoff.filling_warnings`) recorded as `quality_warnings` in `warm_last` and in the log line: placeholder-only required sections (`goal_placeholder`, `current_state_placeholder`, `next_step_placeholder`), `user_instructions_unquoted`, and `next_step_overlaps_completed`. They never reject a reply; `- none` in Next step is valid.
- Structured refusal detail: `WarmRefusal(code, detail=...)` with a bounded, sanitized `.detail` dict (`warm.diagnostic_detail`: labels, field names, subcodes, indexes, counts; no message text, URLs, or values), reported as `refusal_detail` in the status and log line. The Responses and Anthropic Messages source checks report the failed stage and subcode, and the history checks report the changed row index, role, and counts.
- Progress text in automatic status: when Hermes supplies token values, a pending notice is followed by `⚠ Compacting context (~N tokens; threshold N) via warm_compaction.` (or the idle variant). Without token values the host text is returned as before.
- Detached-fork detection through `ctx.fork_origin()`: a non-empty value drops the request, an empty string is trusted as a main turn; an explicit `turn_origin` keeps its precedence and the prompt prefixes stay the fallback. `entry.py` passes `fork_origin` to the capture store.
- One key-stamp callable per engine owner: engines or clones that share a session ID keep separate callables (bounded to 8 per session); one engine's registration does not invalidate another engine's in-flight request. Zero-epoch session entries are pruned.
- `tests/test_wc_fork_*.py`, covering the fork's changes, and a `tests/wc_hermes_stub.py` host stand-in extended for the fork tests.

### Changed

- Layout: when the tail starts with an ordinary or hidden user row, `layout.build` merges the summary carrier and that row into one composite user row (`_compressed_summary`, `_compressed_summary_has_user_turn`), the shape Hermes's turn splitter unwraps. A `/steer` row, a typed user row, or a summary row stays separate (`[carrier, *rest]`). New helpers `layout.summary_live_content`, `layout.live_user_row`. The tail bound and `_db_persisted` stripping apply to the tail rows before the join.
- Copied user messages use the user's stored display text, not the host's `api_content` scaffolding. A prepended row keeps its `name`, `display_kind`, and `api_content`, copies only the live half of a composite row, and is not prepended when the tail already keeps a newer real user row. With `copy_tokens`, the sent tokens of the prepended row are deducted from the copy budget.
- Ledger: identical command results are deduplicated with a `(xN)` suffix (also across compactions); the kept error text is the final non-empty error line of a traceback; command text is capped at 120 characters; the command heading is `### Commands: N total, M failed` with invocation counts, including repeats; an earlier upstream `### Commands` heading is kept.
- Fallback transcript: the newest assistant reply and the newest real user message that stay in the live tail are included as `[latest assistant reply - kept in tail]` and `[latest user message - kept in tail]` evidence; the transcript strips the plugin headers of an earlier summary carrier and uses the live half of a composite row.
- Engine: a compression session boundary forgets the captures of both the old and the new session ID; a session reset clears the prune re-arm point; a committed prune forgets the session capture (`reason="prune"`).
- Entry point: `register(ctx)` and the missing-API check moved to `warm_compaction/entry.py`; `warm_compaction/__init__.py` only imports them. Hermes no longer loads the folder with its context engine loader, so the `Context engine 'warm_compaction' loaded but no engine instance found` warning no longer appears.
- `plugin.yaml`: new `prune_*` settings, and the `ledger` description now says deduplicated commands and final error lines.
- Digest: `rows.row_digest` reads `tool_name` when a tool row has no `name` (a live row and a DB-reloaded row hash equally) and includes `reasoning` among the native fields.

### Fixed

- Match a Hermes main deferred tool call after the host rewrites it to the `tool_call` bridge row: the capture keeps the sent call arguments and `split_history` accepts only the bridge envelope for the same call id, tool name, and arguments. Automatic tool-loop compactions no longer fall back with `history_changed:reply`.
- A live tool row (with `name` and `tool_name`) and its DB-reloaded form (with `tool_name` only) now produce the same digest.
- Concurrent engines or clones that share a session ID no longer invalidate each other's in-flight capture through the key stamp.

### Limits

- The fork keeps the upstream limits. Host-dependent fork tests skip when no importable Hermes Agent checkout is available (`HERMES_SOURCE` or `HERMES_WORKSPACE`).

## [Unreleased]

### Added

- Add a work ledger after the summary: the commands that ran, with their exit codes and first error lines, and the files that tools changed. Code writes it from the tool calls and results; no model writes it. A later compaction keeps the earlier ledger lines. Setting `ledger` (default true).
- Add a ledger-only summary when both model summaries fail and the rows before the tail have tool work (`path=ledger`). Setting `ledger_on_failure` (default true).
- Add the setting `timeout_s` (default 300 seconds, range 10 to 3600) for the warm request time limit and the fallback deadline. The old fixed limit was 120 seconds, which a slow local model could not meet. Hermes gives its own compression requests at least 300 seconds.

### Changed

- Keep the verbatim tail when a new user request is at the end of the history. Before, the tail started at the first user row in the tail budget, so a new request just before a compaction left only that request and its reply (2 rows, about 40 tokens, in the synthetic benchmark fixtures). The tail now keeps the rows that fit, and a copy of the request of the first tail turn goes first; the copy counts in the tail budget.
- Add an optional `## Decisions` section to the warm handoff and the relaxed fallback: each decision with its reason. A reply without it still passes the gate. The quoted fallback format keeps its five sections.
- The fallback summary uses the free handoff sections of the warm request by default (`fallback_format: relaxed`). The source-quote format stays available as `fallback_format: quoted`. A relaxed reply without its end marker passes when all headings are present and the reported output count is below the generation limit. Small local models could not write the quoted format: a local 4B model passed 0 of 16 quoted replies and 10 of 10 relaxed replies in one synthetic test.

- Give fallback generation an 8,192-token allowance while keeping the visible summary within 2,048 estimated tokens. Check a fresh end marker and the summary content instead of refusing a short reply because its reported output count can include thinking. Retry an invalid reply once from the original transcript, within a shared deadline and cancellation checks. The public API still cannot report the server stop reason or stop an in-flight call.
- Ask the fallback model to keep unreported progress unknown and keep rules separate from confirmed actions. Preserve approval conditions and do not add a goal from a prohibition. These prompt rules do not guarantee factual accuracy.
- Run CI checks automatically for pushes to `main` through the approval-free `ci-main` environment, which allows only the branch named `main`. Run CI checks automatically for pull requests from branches in this repository. Keep approval through `ci-approval` for pull requests from forks, scheduled runs, and manual dispatch. Local checks still need an explicit request.
- Keep separate Hermes compatibility concurrency groups for each event and ref. Scheduled and manual runs cannot cancel an automatic push run.
- Remove the fixed summary without a model. If the warm request and model-based fallback cannot produce a usable summary, stop the current compaction pass, preserve its input history, and report safe error codes. Hermes can retry an automatic failure; the plugin does not stop the entire host turn. This includes incomplete or oversized fallback replies and a retained-history layout that cannot fit safely.
- Keep the fallback on `auxiliary.warm_compaction`; `auto` follows the main chat route. This task stays separate from the built-in compressor's `auxiliary.compression` task.

### Limits

- Hermes controls automatic chat notices through `compression.progress_notices` (default `false`). Its current completion notice is generic. A notice that names the completed warm or model-based fallback path needs a public hook after a confirmed history commit, with no success notice for an error or cancellation. This host dependency is unmet; the plugin does not patch Hermes or use private callbacks.

### Fixed

- Report safe fallback reply metadata after success, including success after a retry. Keep the final reply counts, requested limit, attempt count, and end-marker status in the engine log and status. Do not report summary text or the random marker. The requested limit does not prove that the host sent it or that the server applied it.
- Require at least one verified source-content quote after fallback construction. Use the existing one retry for all-unknown or generated-label-only output, then preserve history if the second reply is also unusable. Keep actual text and argument provenance separate from generated labels. Give a recognized earlier summary core the existing share before its copied appendix uses any remainder; preserve the legacy whole-summary bound for unknown formats.
- Use the exact bounded focus and memory block sent to the fallback as a separate source block. Keep the existing request reserve and reject an encoded prior quote that also occurs inside an ordinary source line.
- Construct all five fallback sections from complete source lines. Restore the complete line for a unique exact quoted part. Decode one JSON layer from a recognized, bounded earlier summary without wrapping prior quotes again or decoding copied user messages as Next step. Keep Unicode separators inside valid JSON bullets. Drop ambiguous, malformed, cut, oversized, or changed evidence and report each field unknown. Deduplicate identical decoded quotes without reporting a loss. Each section has a 512-token bound; the complete body keeps its 2,048-token bound. Keep evidence in the order User instructions, Next step, Goal, Current state, Key facts. Repair that keeps source content needs no retry. Source support does not prove truth, applicability, evidence selection, or complete retention.
- Report safe fallback token counts, request limits, attempt counts, and end-marker status when a reply is refused. Keep summary text and random markers out of status and logs. Document a task configuration workaround for Hermes versions that omit the generation limit on custom Chat Completions routes; a general correction remains a Hermes dependency.
- Stop before both summary requests when a usable capture shows zero summary room below the compaction threshold or context limit. Report `summary_too_large` for both paths and preserve history. Keep the normal fallback when the request overhead is unknown.
- Match the blank-text rules of Hermes `6e7b83a` on Anthropic Messages routes: omit blank text blocks and use `(empty)` for an empty assistant turn. Keep nonblank text, signed thinking, tool data, and the captured prefix unchanged. Other unsupported transforms still use the fallback. This fixes a synthetic mismatch class; it does not establish the cause on a modified Hermes install.
- Accept unchanged stored `reasoning` text in captured Chat Completions assistant rows. Do not require reasoning padding on captured summary or notice rows that have no reasoning. Keep checks for changed text, reasoning details, and tool signatures, and keep the captured request prefix unchanged.
- Match captured content with the stored `api_content` text for context-injected rows. Keep role, tool, and native replay checks. Report each history refusal stage and use the fallback when the capture is ahead of the live history.
- Keep the original history when an indivisible native replay block exceeds the compaction budget. Check the threshold, reply reserve, and unknown request overhead before accepting the new history.
- Match Copilot hostnames at a domain boundary. A lookalike hostname no longer gets Copilot replay handling.
- Accept trailing whitespace removal by Hermes from complete text strings, including `api_content`, without a false `source_transform_unsupported` fallback. Keep the captured request prefix unchanged.
- Keep safe request refusal codes in status and logs, instead of the generic `settings_unsupported`.
- Keep the captured `x-opencode-session` header on warm requests, including the header that Hermes adds for OpenCode routes. Refuse unknown headers and header rewrites; send the session value only as an HTTP header.
- Report `missing_end_marker` or `body_token_limit` when a fallback reply fails the completion or size check. Incomplete replies stop the current compaction pass and preserve its input history.

### Added

- Warm request adapters for Responses and Anthropic Messages. Keep native input prefixes, cache controls, and verified encrypted or signed reasoning. Unsupported request shapes and authentication routes use the fallback. See [Provider support](docs/provider-support.md) for limits.
- Native reply completion checks, token counters, and a synthetic real-Hermes provider integration check. Native replay blocks count in tail estimates and cannot be cut apart.
- Native provider and conversation checks in CI against the minimum Hermes version and upstream `main`. The conversation checks cover manual and automatic compaction, tools, and saved-session reload.
- Hypothesis tests for native histories, stream events, and capture changes, plus branch coverage reports. These tools are test dependencies only.
- A WARNING for each saved compaction that Hermes confirms without the warm path, with its reason (Hermes copies it to `errors.log`).
- After 3 confirmed compactions in a row without the warm path, one notice with a hint for each distinct reason, in the logs and at the next automatic compaction when engine status is enabled. The notice has no routine progress text. Later confirmed failures update the pending notice until Hermes shows it. Aborted attempts do not count as confirmed compactions.

### Security

- Use PBKDF2-HMAC-SHA-256 with a random salt for each plugin load to check API key changes. Captures keep only the digest in memory.

## [0.2.0] - 2026-10-06

First public release. This section records historical behavior; the unreleased changes above remove the fixed summary.

### Added

- `warm_compaction` context engine for unpatched Hermes Agent (`45871e10` or later), with documented plugin APIs only.
- Warm request: at each compaction, the main model writes the handoff on the cached prefix of the last main-model request. Manual `/compress` and automatic compaction.
- Fallback summary through the Hermes auxiliary model route, and a fixed-format summary without a model request when that also fails.
- Checks before the warm request is sent: route, key, and session identity; middleware rewrites; capacity; the five-heading handoff gate.
- Settings: `threshold`, `tail_tokens`, `user_copy_chars`, `warm`.
- Integration check against real Hermes code and a loopback fake server, and live results on DGX and LM Studio.

[Unreleased]: https://github.com/Elevatormusic/hermes-warm-compaction/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Elevatormusic/hermes-warm-compaction/releases/tag/v0.2.0

# Middle-truncation (`A...B`) unmasking — batch path

## Problem

The proxy restores minted fakes on the response leg. Trailing truncation —
`<fake-prefix><ellipsis>`, e.g. `1234...` — is already handled (see
`2026-06-10-truncation-aware-unmasking-design.md`). But Claude very commonly
echoes a value showing *both* ends with an ellipsis in the middle:
`sk-ant-...IEt3J`, `cqt_fW6P...qmP3g`. This is **middle truncation**: `A...B`.

Today an `A...B` echo is handled *partially and wrongly*. The existing trailing
matcher fires on the leading `A...`, rewrites it to the original's prefix, then
scanning resumes at `B` — which is the **fake's** suffix, not a fake-prefix or a
full fake, so it passes through verbatim. The result is a Frankenstein:

```
echoed:   your key cqt_fW6P...qmP3g is set      (qmP3g is the fake's tail)
unmasked: your key cqt_rQfV...qmP3g is set
                   └ real prefix ┘   └ FAKE suffix leaks; real suffix lost ┘
```

Two failures: the fake's suffix **leaks** to the user, and the real suffix is
**not restored**.

## Goal

Recognize `<fake-prefix><marker><fake-suffix>` belonging to the *same* fake and
rewrite it to `<orig-prefix><marker><orig-suffix>`, mapping the shown prefix and
suffix character-counts to the original's prefix and suffix.

```
your key cqt_fW6P...qmP3g is set  ->  your key cqt_rQfV...vYTcT is set
```

## Scope

- **Batch unmask only (targeted).** Applies to `unmask()` — the non-streaming
  response path (`tool_use` input JSON via `content.unmask_response`, and
  `stream:false` Messages responses). Streaming is **not targeted**: the typical
  streamed `A...B` still produces the Frankenstein above, because the streaming
  path commits the `A...` rewrite and flushes it before the suffix arrives;
  fully fixing that would require deferring the decision and adding a
  suffix-accumulation hold mode (out of scope here).
- The middle matcher is inserted into the shared `_scan` *before* the
  partial-hold probe, so it **never** holds and **never** regresses streaming.
  Where a complete `A...B` happens to land within a single streaming buffer (the
  fake's true tail fully present), it is restored at both ends — strictly an
  improvement. Where the suffix is split across chunks or incomplete, the
  matcher returns `None` and behavior is identical to today. So streaming is
  *never made worse*, and is incidentally improved in the buffered-whole case.
- `flush_hold` → `unmask`, so an `A...B` fully contained in a stream's final
  flushed tail also gets fixed; this is incidental and not
  relied upon or advertised.

## Key design principle: purely additive

Middle-match fires **only when a single fake is consistent with both the shown
prefix and the shown suffix.** When it cannot uniquely identify the fake it
returns `None`, and behavior falls back to exactly what happens today (the
trailing matcher rewrites the prefix; the suffix is untouched). The feature
therefore never makes any input worse — it only improves the cases where it can
confidently identify the one truncated fake. The suffix is what makes this work:
a prefix alone often matches many fakes, but prefix+suffix together almost always
pin exactly one.

## Configuration

No new env var. The existing `CLAUDE_REDACT_TRUNCATION_MIN_PREFIX` (default 3)
is reused as the minimum length floor for **both** the shown prefix and the
shown suffix. Same rationale (reject coincidental short matches); one fewer knob.
`0` disables truncation rewriting (trailing and middle) entirely.

## Algorithm

New helper in `masking.py`:

```
_middle_truncation_match(text_lower, text, i, fakes_lower) -> tuple[str, int] | None
```

returning `(emit, consumed)` or `None`, with the same `(text_lower, text, i,
fakes_lower)` contract as `_truncation_match`.

At position `i`:

1. **Prefix anchor + marker.** Reuse the trailing matcher's prefix logic: find
   `Lmax` (longest run at `i` that is a prefix of some fake), then scan candidate
   prefix lengths downward from `Lmax` to the configured minimum, taking the
   largest `P_len` immediately followed by a complete marker (`_marker_len` > 0;
   the downward scan handles fakes containing single dots, exactly as trailing
   does). Let `mlen` be the marker length and `post = text_lower[i + P_len +
   mlen :]` the text right after the marker. If `post` is empty, return `None`
   (pure trailing truncation — not our case).
2. **Prefix-candidate fakes.** `cands = [f for f in fakes_lower if
   f.startswith(prefix_lower)]` where `prefix_lower = text_lower[i : i + P_len]`.
3. **Suffix match per candidate.** For each `f` in `cands`, find the largest `j`
   with `min ≤ j ≤ len(f) − P_len` such that `post[:j] == f[len(f) − j :]` (the
   post-marker text begins with `f`'s last `j` characters). The `j ≤ len(f) −
   P_len` cap prevents the suffix from overlapping the prefix in a short fake.
   Keep `f` only if such a `j` exists. (Note: for a genuine truncation `post`
   starts with `f`'s true tail, so per fake there is effectively a single valid
   `j`; the scan just discovers it.)
4. **Uniqueness gate.** If exactly **one** candidate fake `f` survives step 3,
   emit `orig[:P_len] + marker + orig[-j:]` and consume `P_len + mlen + j`, where
   `orig = _reverse_lower[f]` and `marker = text[i + P_len : i + P_len + mlen]`
   (verbatim). Otherwise (zero or ≥2 survivors) return `None`.

### Placement in `_scan`

Per-position priority becomes:

1. Full-fake longest match (existing) — a complete fake wins.
2. **`_middle_truncation_match`** (new) — `A...B` with a unique fake.
3. `_truncation_match` (existing trailing) — `A...` / the fallback when middle
   returns `None`.
4. Partial-hold probe (streaming only).
5. Emit one character.

Middle is tried before trailing so `A...B` is preferred over `A...` when a unique
fake exists; when it doesn't, trailing runs and produces today's behavior.

### Case-insensitivity

All matching uses the lowercased text and lowercased fakes (consistent with the
rest of `_scan`). The emitted prefix/suffix are sliced from the stored original,
preserving its true case.

## Safety / leak review

- Never reveals more than Claude showed: emits exactly `P_len` original-prefix
  chars and `j` original-suffix chars, matching the shown counts. `orig[:P_len]`
  / `orig[-j:]` cap naturally if the original is shorter than the fake.
- Never guesses: a rewrite happens only when a *single* fake matches both prefix
  and suffix; otherwise falls back (no new leak beyond today's trailing
  behavior).
- False-positive risk (prose after the marker coincidentally equals a fake's
  tail) is negligible: it requires a fake that both starts with the exact shown
  prefix run AND ends with the following prose for ≥ min chars AND is unique.
  Random high-entropy fakes plus the min floor make this astronomically
  unlikely.

## Performance

`_middle_truncation_match` is O(num_fakes × (prefix_len + suffix_len)) and runs
only at positions where the full-fake match already failed (same gating as the
trailing matcher). Negligible for proxy-scale bodies with dozens-to-hundreds of
fakes; the dominant cost remains the existing per-position full-match scan.

## Files touched

- `src/claude_redact/masking.py` — add `_middle_truncation_match`; call it in
  `_scan` between the full-fake match and the trailing `_truncation_match`.
- `tests/test_masking.py` — new "Middle-truncation unmask" test section.
- `docs/...` — this spec.

No changes to `content.py`, `streaming.py`, `detection.py`, or the env-var
documentation (no new knob).

## Testing

`_middle_truncation_match` unit tests:
- Unique fake: `A...B` → `(orig[:P_len] + marker + orig[-j:], P_len+mlen+j)`.
- Both markers (`...`, `…`) and longer dot runs; marker preserved verbatim.
- Suffix below `min` (e.g. 2 chars after the marker) → `None`.
- Ambiguous: two fakes share the prefix and both match the following text's tail
  → `None` (fall back).
- Suffix followed by prose stops at the correct boundary (consumes only the
  fake-tail chars, not the prose).
- Suffix would overlap a short fake's prefix (`j > len(f) − P_len`) → not
  counted.

`unmask` integration tests:
- End-to-end `A...B` round-trips to `orig-prefix...orig-suffix`.
- Middle takes priority over trailing when a unique fake exists.
- Ambiguous / no-suffix case yields exactly today's trailing behavior
  (regression guard — the prefix is still rewritten, nothing crashes).
- `monkeypatch` `_TRUNCATION_MIN_PREFIX = 0` disables both trailing and middle.
- Mask → unmask round trip for a value the model returns middle-truncated.

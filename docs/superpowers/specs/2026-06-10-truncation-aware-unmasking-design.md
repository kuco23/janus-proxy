# Truncation-aware unmasking

## Problem

The proxy masks each detected secret with a freshly-minted, same-shape fake and
restores it on the response leg. Restoration (`_scan` in `masking.py`) only
matches *complete* fakes. But Claude sometimes echoes a value in truncated form
with an ellipsis — e.g. a fake `123456` comes back as `1234...`. Today that
truncated prefix is emitted verbatim, leaking the fake's leading characters to
the user instead of the corresponding leading characters of the real secret.

We want: when the text contains `<fake-prefix><ellipsis>`, rewrite it to
`<original-prefix><ellipsis>`, mapping the same number of characters. Example:
`abcdef` masked to `123456`, response truncates to `1234...`, we emit `abcd...`.

## Assumptions

- Claude does not modify the *body* of a minted fake; the only mutation we
  handle here is truncation via a trailing ellipsis. (Case-normalization is
  already handled by the existing case-insensitive scan.)
- A truncation marker — a run of 3+ ASCII dots, or the Unicode ellipsis `…` —
  never appears inside a minted fake. (No generator emits three consecutive
  dots; emails/IPs contain only single dots.)

## Configuration

- New env var `CLAUDE_REDACT_TRUNCATION_MIN_PREFIX`, default `3`.
  - Minimum number of leading fake characters required before a `<prefix>...`
    pattern is treated as a truncation. Guards against rewriting on a 1–2 char
    coincidence.
  - `0` disables the feature entirely (no truncation rewriting).
- Read once at module import in `masking.py`, matching the existing
  `CLAUDE_REDACT_*` convention. Documented in `.env.template`.

## Marker definition

A marker at position `p` is either:
- the Unicode ellipsis `…` (one code point), or
- a run of 3 or more consecutive ASCII `.` characters (`\.{3,}`).

On rewrite the marker is preserved **verbatim** (whatever Claude wrote — `...`,
`....`, or `…`).

## Algorithm

All restoration flows through `_scan(text, *, hold_partials)` in `masking.py`,
which backs both `unmask` (batch / non-streaming JSON) and
`scan_with_hold` + `flush_hold` (streaming SSE). Adding truncation handling
there covers both legs in one place.

A new step is inserted into `_scan`'s per-position loop, **after** the existing
full-fake match and **before** the partial-hold probe:

1. **Full-fake match (existing, wins first).** If a complete fake is present at
   `i`, restore it in full. A trailing `...` after a complete fake is then
   unrelated prose and left alone (e.g. `123456...` → `abcdef...`).

2. **Truncation match at position `i`.**
   - Let `Lmax` = the length of the longest run such that
     `text_lower[i : i+Lmax]` is a prefix of *some* known fake.
   - Scan `L'` downward from `Lmax` to `min_prefix`. Take the largest `L'` such
     that a complete marker begins exactly at `i + L'`.
   - The downward scan (rather than just testing `L' = Lmax`) is required
     because fakes can contain single dots. Example: an email fake
     `ab@cd.com` truncated as `mgit@iwmo...` — the run `mgit@iwmo.`
     (with one dot) is still a valid fake-prefix, so `Lmax` overshoots the real
     truncation point by one. `L' = Lmax` would see only `..` after it (not a
     marker); `L' = Lmax-1` sees `...`.

3. **Ambiguity resolution (leave untouched).**
   - `P = text[i : i+L']`. Gather every fake `f` with
     `f.lower().startswith(P.lower())`; map each to `original[:L']`.
   - If all candidate original-prefixes are equal (or there is exactly one
     fake), emit `original_prefix + marker`.
   - If they disagree, emit `P + marker` **verbatim** (never reveal a guessed
     secret).
   - Either way, advance the cursor past `P + marker`, so a sub-suffix of the
     prefix is not re-probed on the next iteration.

   `original[:L']` naturally caps at the original's length: if Claude showed
   more characters than the real secret is long (fake longer than original),
   the whole original is emitted. Accepted.

### Loop order at each position `i`

1. Full-fake longest match → emit original, advance.
2. Truncation match (steps 2–3 above) → emit rewrite or verbatim, advance past
   `P + marker`.
3. If `hold_partials`: partial-hold probe (below).
4. Otherwise emit one character, advance by 1.

## Streaming hold extension

`_scan(hold_partials=True)` currently holds the tail when `text[i:]` is a strict
prefix of some fake (the fake may still be arriving in a later chunk). A
truncation marker's ASCII dots can arrive one chunk at a time, so the buffer can
momentarily read `1234.` or `1234..` — neither a fake-prefix nor a complete
marker — and would be wrongly flushed verbatim before the third dot arrives.

Extend the partial-hold probe: also hold the tail when `text[i:]` matches
`<fake-prefix><1-2 ASCII dots>`, i.e. the tail is `P + ("." or "..")` where `P`
is a prefix of some known fake and `len(P) >= min_prefix`. This waits for a
possible third dot.

- The Unicode `…` is a single code point delivered whole (JSON/text decoding
  yields complete code points), so it needs no partial-hold handling — the
  truncation match in step 2 fires as soon as it is present.
- If the dots never complete (`..` at stream end), `flush_hold` → `unmask`
  re-scans with `hold_partials=False`; the truncation match finds no complete
  marker and emits `1234..` verbatim. Correct.

## Files touched

- `src/claude_redact/masking.py` — read new env var; add marker detection
  helper; add truncation step to `_scan`; extend the partial-hold probe.
- `.env.template` — document `CLAUDE_REDACT_TRUNCATION_MIN_PREFIX`.
- `tests/test_masking.py` — new tests (below).

## Testing

Batch (`unmask`):
- Basic prefix rewrite: fake `123456`→ original known; `1234...` → `<orig[:4]>...`.
- Both markers: `...` (and longer dot runs) and `…` both rewrite; marker
  preserved verbatim.
- `min_prefix` honored: a 2-char prefix (with default 3) is left untouched;
  `min_prefix=0` disables rewriting.
- Ambiguity: two fakes sharing a `>=min` prefix that map to different original
  prefixes → tail left verbatim.
- Email-with-dots boundary: an email fake truncated mid-domain rewrites at the
  correct character count.
- Full-fake-then-ellipsis: a complete fake followed by `...` restores the full
  original and leaves the `...`.
- Case-insensitive truncated prefix still rewrites.
- No-known-fake / empty reverse map: pass-through unchanged.

Streaming (`scan_with_hold` / `flush_hold`):
- `...` split across chunks (`1234` held, then `.`, `.`, `.`) ultimately
  rewrites once the marker completes.
- A held fake-prefix that completes into the *full* fake still restores fully
  (truncation logic does not pre-empt completion).
- Orphan `1234..` at stream end flushes verbatim via `flush_hold`.

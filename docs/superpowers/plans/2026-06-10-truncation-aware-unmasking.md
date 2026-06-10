# Truncation-aware Unmasking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore secrets even when Claude echoes a minted fake in truncated form (`1234...` → `abcd...`), in both the batch and streaming unmask paths.

**Architecture:** All restoration runs through `_scan(text, *, hold_partials)` in `masking.py`. We add (1) a configurable minimum-prefix length, (2) a marker detector for `...`/`…`, (3) a truncation-rewrite step inside `_scan`'s per-position loop placed after full-fake matching and before the partial-hold probe, and (4) an extension to the partial-hold probe so an ASCII ellipsis arriving dot-by-dot across stream chunks is held until complete.

**Tech Stack:** Python 3, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-06-10-truncation-aware-unmasking-design.md`

---

## File Structure

- `src/claude_redact/masking.py` — add `_TRUNCATION_MIN_PREFIX` module constant (env-driven); add `_marker_len` helper; add `_truncation_match` helper; wire both into `_scan`; extend the partial-hold probe.
- `.env.template` — document `CLAUDE_REDACT_TRUNCATION_MIN_PREFIX` under a new section.
- `tests/test_masking.py` — append a "Truncation-aware unmask" test section.

All new logic lives in `masking.py` so a single file owns the mask/unmask round trip end-to-end, matching the existing layout. No call sites in `content.py` or `streaming.py` change — they already route through `unmask` / `scan_with_hold` / `flush_hold`.

---

## Task 1: Add the min-prefix config constant

**Files:**
- Modify: `src/claude_redact/masking.py` (imports block ~line 19-25, and the module-globals block ~line 33-44)

- [ ] **Step 1: Add `import os` and the config constant**

In `src/claude_redact/masking.py`, add `import os` to the stdlib import group (it currently imports `logging` and `from collections import Counter`):

```python
import logging
import os
from collections import Counter
```

Then, immediately after the `_MAX_REGEN_ATTEMPTS = 16` block (around line 44), add:

```python
# Minimum number of leading fake characters that must appear before a trailing
# ellipsis for the run to be treated as a *truncated* fake (Claude echoing a
# value as `1234...`). Below this we leave the text alone — a 1-2 char prefix
# is too likely to be a coincidence. 0 disables truncation rewriting entirely.
_TRUNCATION_MIN_PREFIX = int(os.environ.get("CLAUDE_REDACT_TRUNCATION_MIN_PREFIX", "3"))
```

- [ ] **Step 2: Verify the module still imports**

Run: `python -c "import claude_redact.masking as m; print(m._TRUNCATION_MIN_PREFIX)"`
Expected: prints `3`

- [ ] **Step 3: Commit**

```bash
git add src/claude_redact/masking.py
git commit -m "Add CLAUDE_REDACT_TRUNCATION_MIN_PREFIX config knob"
```

---

## Task 2: Marker detector helper

A "marker" is what Claude writes in place of the truncated tail: a run of 3+ ASCII dots, or the single Unicode ellipsis code point `…` (U+2026).

**Files:**
- Modify: `src/claude_redact/masking.py` (add helper near the other private helpers, e.g. just above `_short` at the end of the file)
- Test: `tests/test_masking.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_masking.py`:

```python
# --- Truncation-aware unmask --------------------------------------------

from claude_redact.masking import _marker_len  # noqa: E402


@pytest.mark.parametrize("text,pos,expected", [
    ("abc...", 3, 3),        # exactly three ASCII dots
    ("abc....", 3, 4),       # longer dot run consumed whole
    ("abc.....x", 3, 5),     # stops at non-dot
    ("abc…", 3, 1),          # unicode ellipsis is one code point
    ("abc..", 3, 0),         # only two dots -> not a marker
    ("abc.", 3, 0),          # one dot -> not a marker
    ("abcx", 3, 0),          # no marker
    ("...", 0, 3),           # marker at start of string
])
def test_marker_len(text, pos, expected):
    assert _marker_len(text, pos) == expected
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_masking.py::test_marker_len -v`
Expected: FAIL with `ImportError: cannot import name '_marker_len'`

- [ ] **Step 3: Implement `_marker_len`**

In `src/claude_redact/masking.py`, add just above the `_short` function:

```python
def _marker_len(text: str, pos: int) -> int:
    """Length of a truncation marker starting at `pos`, or 0 if none.

    A marker is the Unicode ellipsis `…` (one code point) or a run of 3 or
    more ASCII dots. A run of 3+ dots is consumed in full so `....` and `…`
    are both preserved verbatim on rewrite."""
    if pos >= len(text):
        return 0
    if text[pos] == "…":  # …
        return 1
    n = 0
    while pos + n < len(text) and text[pos + n] == ".":
        n += 1
    return n if n >= 3 else 0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_masking.py::test_marker_len -v`
Expected: PASS (8 cases)

- [ ] **Step 5: Commit**

```bash
git add src/claude_redact/masking.py tests/test_masking.py
git commit -m "Add truncation marker detector"
```

---

## Task 3: Truncation match helper

Given the text and a position `i`, decide whether a truncated fake starts there and, if so, what to emit and how far to advance. This isolates the trickiest logic (longest-prefix run, downward scan past in-fake dots, ambiguity) from `_scan`'s control flow.

**Contract:** `_truncation_match(text_lower, text, i, fakes_lower) -> tuple[str, int] | None`
- `text_lower` — `text.lower()` (precomputed by `_scan`).
- `fakes_lower` — the length-desc sorted list of `_reverse_lower` keys (already built by `_scan`).
- Returns `(emit, consumed)` where `emit` is the string to append to the output and `consumed` is the number of characters of `text` covered (the prefix plus the marker), or `None` if there is no truncated fake at `i`.
- When the prefix is ambiguous (maps to different original prefixes), returns the prefix+marker **verbatim** with the consumed length, so `_scan` advances past it rather than re-probing a sub-suffix.

**Files:**
- Modify: `src/claude_redact/masking.py` (add helper above `_marker_len`)
- Test: `tests/test_masking.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_masking.py`:

```python
from claude_redact.masking import _truncation_match  # noqa: E402


def _setup_fakes():
    """Mint a couple of fakes and return the sorted-lower list _scan would build."""
    fakes_lower = sorted(masking._reverse_lower.keys(), key=len, reverse=True)
    return fakes_lower


def test_truncation_match_basic_prefix():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-AAAAAAAAAAAAAAAAAAAA")
    text = fake[:8] + "..."
    res = _truncation_match(text.lower(), text, 0, _setup_fakes())
    assert res is not None
    emit, consumed = res
    # emit is original[:8] + the marker, verbatim. Original head is "sk-orig-".
    assert emit == "sk-orig-" + "..."
    assert consumed == 8 + 3


def test_truncation_match_below_min_prefix_returns_none():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-BBBBBBBBBBBBBBBBBBBB")
    text = fake[:2] + "..."  # only 2 chars, default min is 3
    assert _truncation_match(text.lower(), text, 0, _setup_fakes()) is None


def test_truncation_match_unicode_marker():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-CCCCCCCCCCCCCCCCCCCC")
    text = fake[:6] + "…"
    res = _truncation_match(text.lower(), text, 0, _setup_fakes())
    assert res is not None
    emit, consumed = res
    assert emit == "sk-ori" + "…"
    assert consumed == 6 + 1


def test_truncation_match_no_marker_returns_none():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-DDDDDDDDDDDDDDDDDDDD")
    text = fake[:8] + " rest"  # prefix but no ellipsis
    assert _truncation_match(text.lower(), text, 0, _setup_fakes()) is None


def test_truncation_match_ambiguous_returns_verbatim():
    """Two fakes share a >=min prefix mapping to different originals -> verbatim."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    # Hand-build two fakes sharing a 5-char prefix whose originals DIFFER in
    # their first 5 chars (so original[:5] is genuinely ambiguous).
    masking._reverse_lower["zzzzzAAAA".lower()] = "alpha-secret"
    masking._reverse_lower["zzzzzBBBB".lower()] = "bravo-secret"
    text = "zzzzz..."
    res = _truncation_match(text.lower(), text, 0, _setup_fakes())
    assert res is not None
    emit, consumed = res
    assert emit == "zzzzz..."   # verbatim — never guess which original
    assert consumed == 5 + 3


def test_truncation_match_email_with_dot_boundary():
    """An email fake contains a single dot; the run overshoots by one, the
    downward scan must land on the real truncation point."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("EMAIL_ADDRESS", "person@orig-domain.com")
    # Use the fake's first 10 chars (which for an email fake may include a
    # single dot — assert against the ORIGINAL prefix length regardless).
    p = 10
    assert len(fake) > p  # guard: fake must be long enough to truncate at p
    text = fake[:p] + "..."
    res = _truncation_match(text.lower(), text, 0, _setup_fakes())
    assert res is not None
    emit, consumed = res
    assert emit == "person@orig-domain.com"[:p] + "..."
    assert consumed == p + 3
```

Note: `_truncation_match` maps `len(prefix)` characters of the *original*. The
basic test uses an `API_KEY` whose original (`sk-orig-secret-...`) has a known
8-char head `sk-orig-`, so the expected emit is deterministic.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_masking.py -k truncation_match -v`
Expected: FAIL with `ImportError: cannot import name '_truncation_match'`

- [ ] **Step 3: Implement `_truncation_match`**

In `src/claude_redact/masking.py`, add just above `_marker_len`:

```python
def _truncation_match(
    text_lower: str,
    text: str,
    i: int,
    fakes_lower: list[str],
) -> tuple[str, int] | None:
    """Detect a truncated fake (`<fake-prefix><marker>`) starting at `i`.

    Returns `(emit, consumed)` — the text to output and how many characters of
    `text` it covers — or None if there is no truncated fake here.

    Strategy: find `Lmax`, the longest run at `i` that is a prefix of some
    known fake. Scan candidate prefix lengths downward from `Lmax` to the
    configured minimum, taking the largest length immediately followed by a
    complete marker. (The downward scan matters because fakes can contain
    single dots — e.g. an email fake — so the prefix run can absorb one dot
    and overshoot the real truncation point by one.)

    Ambiguity: if the chosen prefix maps to more than one distinct original
    prefix, the prefix+marker is returned verbatim — we never guess which
    secret was meant.
    """
    if _TRUNCATION_MIN_PREFIX <= 0 or not fakes_lower:
        return None
    n = len(text)
    rem = text_lower[i:]
    # Longest run at i that is a prefix of some fake.
    lmax = 0
    for f in fakes_lower:
        if f.startswith(rem):
            lmax = max(lmax, len(rem))  # whole remainder is a prefix
            continue
        # common-prefix length between f and rem
        cap = min(len(f), len(rem))
        k = 0
        while k < cap and f[k] == rem[k]:
            k += 1
        if k > lmax:
            lmax = k
    if lmax < _TRUNCATION_MIN_PREFIX:
        return None
    # Largest prefix length (>= min) that is immediately followed by a marker.
    for length in range(lmax, _TRUNCATION_MIN_PREFIX - 1, -1):
        mlen = _marker_len(text, i + length)
        if mlen == 0:
            continue
        prefix_lower = text_lower[i : i + length]
        marker = text[i + length : i + length + mlen]
        # Collect every fake that has this exact prefix; map to original[:length].
        origins = {
            _reverse_lower[f][:length]
            for f in fakes_lower
            if f.startswith(prefix_lower)
        }
        consumed = length + mlen
        if len(origins) == 1:
            return next(iter(origins)) + marker, consumed
        # Ambiguous -> emit the shown prefix + marker verbatim, but consume it
        # so _scan advances past the whole run instead of re-probing a suffix.
        return text[i : i + length] + marker, consumed
    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_masking.py -k truncation_match -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Run the full masking suite (nothing else broke)**

Run: `pytest tests/test_masking.py -v`
Expected: PASS (all prior tests still green)

- [ ] **Step 6: Commit**

```bash
git add src/claude_redact/masking.py tests/test_masking.py
git commit -m "Add truncation-match helper for unmask"
```

---

## Task 4: Wire truncation match into `_scan` (batch path)

`_scan` is the shared walker. Insert the truncation step after the full-fake
match and before the partial-hold probe. This task covers the non-streaming
(`hold_partials=False`) behavior used by `unmask`.

**Files:**
- Modify: `src/claude_redact/masking.py` — `_scan`, the per-position loop body (currently lines ~258-285)
- Test: `tests/test_masking.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_masking.py`:

```python
def test_unmask_rewrites_truncated_fake():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-EEEEEEEEEEEEEEEEEEEE")
    out = unmask(f"your key {fake[:8]}... is set")
    assert out == "your key sk-orig-... is set"


def test_unmask_truncated_unicode_ellipsis():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-FFFFFFFFFFFFFFFFFFFF")
    out = unmask(f"key {fake[:6]}… done")
    assert out == "key sk-ori… done"


def test_unmask_full_fake_then_ellipsis_restores_fully():
    """A *complete* fake followed by '...' restores the whole original; the
    ellipsis is unrelated prose and stays."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-GGGGGGGGGGGGGGGGGGGG")
    out = unmask(f"{fake}... and more")
    assert out == "sk-orig-secret-GGGGGGGGGGGGGGGGGGGG... and more"


def test_unmask_truncation_below_min_left_untouched():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-HHHHHHHHHHHHHHHHHHHH")
    text = f"x {fake[:2]}... y"
    assert unmask(text) == text  # 2-char prefix < min 3


def test_unmask_truncation_disabled_when_min_zero(monkeypatch):
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    monkeypatch.setattr(masking, "_TRUNCATION_MIN_PREFIX", 0)
    fake = fake_for("API_KEY", "sk-orig-secret-IIIIIIIIIIIIIIIIIIII")
    text = f"key {fake[:8]}... end"
    assert unmask(text) == text  # feature off -> verbatim


def test_unmask_truncated_prefix_case_insensitive():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("EMAIL_ADDRESS", "person@orig.com")
    out = unmask(f"{fake[:6].upper()}...")
    assert out == "person@orig.com"[:6] + "..."
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_masking.py -k "truncated or truncation_below or truncation_disabled" -v`
Expected: FAIL — truncated fakes currently pass through verbatim (assertions mismatch)

- [ ] **Step 3: Insert the truncation step into `_scan`**

In `src/claude_redact/masking.py`, find this block inside `_scan` (after the
full-match `if matched_orig is not None:` branch, before the partial-hold probe):

```python
        if matched_orig is not None:
            out.append(matched_orig)
            if debug:
                values_logger.debug("unmasked %r -> %r",
                                    _short(text[i : i + matched_len]),
                                    _short(matched_orig))
            i += matched_len
            continue
        # Partial-match probe: if text[i:] is a strict prefix of any fake
```

Insert the truncation step between the `continue` and the `# Partial-match probe`
comment:

```python
        if matched_orig is not None:
            out.append(matched_orig)
            if debug:
                values_logger.debug("unmasked %r -> %r",
                                    _short(text[i : i + matched_len]),
                                    _short(matched_orig))
            i += matched_len
            continue
        # Truncation: a fake echoed as `<prefix>...` / `<prefix>…`.
        trunc = _truncation_match(text_lower, text, i, fakes_lower)
        if trunc is not None:
            emit, consumed = trunc
            out.append(emit)
            i += consumed
            continue
        # Partial-match probe: if text[i:] is a strict prefix of any fake
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_masking.py -k "truncated or truncation_below or truncation_disabled" -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Run the full masking suite**

Run: `pytest tests/test_masking.py -v`
Expected: PASS (all tests, including the existing round-trip ones)

- [ ] **Step 6: Commit**

```bash
git add src/claude_redact/masking.py tests/test_masking.py
git commit -m "Rewrite truncated fakes in unmask (batch path)"
```

---

## Task 5: Extend the streaming partial-hold probe

In `_scan(hold_partials=True)` an ASCII ellipsis can arrive dot-by-dot across
chunks. The tail `1234.` / `1234..` is neither a fake-prefix nor a complete
marker, so today it would be flushed verbatim before the third dot arrives.
Hold it until the marker can complete.

**Files:**
- Modify: `src/claude_redact/masking.py` — the partial-hold probe in `_scan` (currently lines ~279-282)
- Test: `tests/test_masking.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_masking.py`:

```python
def test_streaming_truncation_dots_split_across_chunks():
    """`1234` held as a fake-prefix; then '.', '.', '.' arrive one per chunk.
    The marker completes and the buffer rewrites to <orig-prefix>..."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-JJJJJJJJJJJJJJJJJJJJ")
    pre = fake[:8]
    chunks = [f"key {pre}", ".", ".", "."]
    held = ""
    flushed_all = ""
    for c in chunks:
        flushed, held = scan_with_hold(held + c)
        flushed_all += flushed
    flushed_all += flush_hold(held)
    assert flushed_all == "key sk-orig-..."


def test_streaming_partial_dots_then_full_fake_completes():
    """A held fake-prefix that ultimately completes into the FULL fake (no
    truncation) still restores fully — truncation logic must not pre-empt it."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-KKKKKKKKKKKKKKKKKKKK")
    half = len(fake) // 2
    flushed1, held = scan_with_hold(f"v {fake[:half]}")
    flushed2, held2 = scan_with_hold(held + fake[half:] + " end")
    assert (flushed1 + flushed2) == "v sk-orig-secret-KKKKKKKKKKKKKKKKKKKK end"
    assert held2 == ""


def test_streaming_orphan_two_dots_flushed_verbatim():
    """If only two dots ever arrive, flush_hold emits the tail verbatim."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-LLLLLLLLLLLLLLLLLLLL")
    pre = fake[:8]
    flushed, held = scan_with_hold(f"key {pre}..")  # two dots, stream ends
    out = flushed + flush_hold(held)
    assert out == f"key {pre}.."
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_masking.py -k "streaming_truncation or streaming_partial_dots or streaming_orphan" -v`
Expected: `test_streaming_truncation_dots_split_across_chunks` FAILs (dots flushed
verbatim before completing). The other two may already pass; that's fine — they
guard against regressions from this change.

- [ ] **Step 3: Extend the partial-hold probe**

In `src/claude_redact/masking.py`, find the partial-hold probe in `_scan`:

```python
        # Partial-match probe: if text[i:] is a strict prefix of any fake
        # longer than (n - i), we don't know yet whether that fake is
        # actually arriving. Hold from here.
        if hold_partials and i < n:
            remaining = text_lower[i:]
            if any(len(f) > len(remaining) and f.startswith(remaining) for f in fakes_lower):
                return "".join(out), text[i:]
```

Replace it with:

```python
        # Partial-match probe: if text[i:] is a strict prefix of any fake
        # longer than (n - i), we don't know yet whether that fake is
        # actually arriving. Hold from here.
        if hold_partials and i < n:
            remaining = text_lower[i:]
            if any(len(f) > len(remaining) and f.startswith(remaining) for f in fakes_lower):
                return "".join(out), text[i:]
            # A truncation marker's ASCII dots can arrive one chunk at a time:
            # `<fake-prefix>.` or `<fake-prefix>..` may still grow a third dot
            # next chunk. Hold so we don't flush a forming `...` verbatim.
            stripped = remaining.rstrip(".")
            trailing_dots = len(remaining) - len(stripped)
            if (
                1 <= trailing_dots <= 2
                and len(stripped) >= _TRUNCATION_MIN_PREFIX
                and any(f.startswith(stripped) for f in fakes_lower)
            ):
                return "".join(out), text[i:]
```

Note: `trailing_dots` counts only the *trailing* dots (`remaining.rstrip(".")`
removes them), so an email-style prefix with an internal dot — e.g. a tail like
`ab@cd.ef..` — still works: `stripped` retains the in-prefix dot (`ab@cd.ef`) and
matches the fake via `f.startswith(stripped)`, while `trailing_dots` correctly
sees the 2 forming-marker dots.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_masking.py -k "streaming_truncation or streaming_partial_dots or streaming_orphan" -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Run the full masking suite**

Run: `pytest tests/test_masking.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/claude_redact/masking.py tests/test_masking.py
git commit -m "Hold forming truncation ellipsis across stream chunks"
```

---

## Task 6: Document the env var

**Files:**
- Modify: `.env.template`

- [ ] **Step 1: Add a documented section**

In `.env.template`, after the `# --- Privacy ---` block (the `CLAUDE_REDACT_AUDIT=0`
line and before the `# --- ` Keying section), add:

```
# --- Response handling -----------------------------------------------------

# When Claude echoes a masked value in truncated form (e.g. `1234...`), the
# proxy rewrites the shown prefix back to the matching prefix of the real
# secret (`abcd...`). This is the minimum number of leading characters that
# must appear before the ellipsis for the rewrite to fire — shorter runs are
# left untouched to avoid coincidental matches. Set to 0 to disable entirely.
# CLAUDE_REDACT_TRUNCATION_MIN_PREFIX=3
```

(If the Privacy and Keying sections are adjacent with no gap, insert this block
between them so the section ordering stays logical.)

- [ ] **Step 2: Verify the file reads sensibly**

Run: `grep -n "TRUNCATION" .env.template`
Expected: prints the new commented `CLAUDE_REDACT_TRUNCATION_MIN_PREFIX=3` line

- [ ] **Step 3: Commit**

```bash
git add .env.template
git commit -m "Document CLAUDE_REDACT_TRUNCATION_MIN_PREFIX"
```

---

## Task 7: Final full-suite verification

**Files:** none (verification only)

- [ ] **Step 1: Run the entire test suite**

Run: `pytest -q`
Expected: all tests pass (including `test_content.py`, `test_streaming.py`,
`test_detection.py`). No regressions in the mask/unmask round-trip tests.

- [ ] **Step 2: Sanity-check idempotence is untouched**

Run: `pytest tests/test_masking.py -k "idempotent or round_trip" -v`
Expected: PASS — truncation handling only adds rewrites for `<prefix><marker>`
runs and never alters the existing full-fake round trip.

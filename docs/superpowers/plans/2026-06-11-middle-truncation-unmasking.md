# Middle-truncation (A...B) Unmasking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore secrets when Claude echoes a minted fake showing both ends with an ellipsis in the middle (`cqt_fW6P...qmP3g` → `cqt_rQfV...vYTcT`), in the batch `unmask` path.

**Architecture:** Add a self-contained `_middle_truncation_match` helper to `masking.py` that recognizes `<fake-prefix><marker><fake-suffix>` belonging to a *single* fake (the suffix disambiguates) and rewrites it to the original's prefix + marker + suffix. Wire it into `_scan` between the full-fake match and the existing trailing `_truncation_match`. It fires only when exactly one fake is consistent with both ends; otherwise it returns `None` and behavior falls back to today's trailing matcher — purely additive, never worse.

**Tech Stack:** Python 3, pytest. No new dependencies, no new env var.

**Spec:** `docs/superpowers/specs/2026-06-11-middle-truncation-unmasking-design.md`

---

## File Structure

- `src/claude_redact/masking.py` — add `_middle_truncation_match` (above `_truncation_match`); add one call in `_scan`. Reuses the existing `_marker_len`, `_reverse_lower`, and `_TRUNCATION_MIN_PREFIX`. The existing `_truncation_match` is **not modified** (the new helper duplicates the small prefix-anchor/marker scan rather than refactoring the working trailing matcher — deliberate isolation).
- `tests/test_masking.py` — append a "Middle-truncation unmask" test section.

No changes to `content.py`, `streaming.py`, `detection.py`, or `.env.template`.

---

## Task 1: `_middle_truncation_match` helper

**Files:**
- Modify: `src/claude_redact/masking.py` (add helper immediately above `_truncation_match`, currently at line 318)
- Test: `tests/test_masking.py`

The helper signature mirrors `_truncation_match`:
`_middle_truncation_match(text_lower, text, i, fakes_lower) -> tuple[str, int] | None`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_masking.py`:

```python
# --- Middle-truncation unmask -------------------------------------------

from claude_redact.masking import _middle_truncation_match  # noqa: E402


def _fakes_lower():
    return sorted(masking._reverse_lower.keys(), key=len, reverse=True)


def test_middle_match_unique_fake():
    """A...B where one fake matches both ends -> orig prefix + marker + orig suffix."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzzz"] = "ORIGINAL_ONE"
    text = "abc...zzz"
    res = _middle_truncation_match(text.lower(), text, 0, _fakes_lower())
    assert res is not None
    emit, consumed = res
    assert emit == "ORI" + "..." + "ONE"   # orig[:3] + marker + orig[-3:]
    assert consumed == 3 + 3 + 3


def test_middle_match_unicode_marker():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzzz"] = "ORIGINAL_ONE"
    text = "abc…zzz"
    res = _middle_truncation_match(text.lower(), text, 0, _fakes_lower())
    assert res is not None
    emit, consumed = res
    assert emit == "ORI" + "…" + "ONE"
    assert consumed == 3 + 1 + 3


def test_middle_match_suffix_below_min_returns_none():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzz"] = "ORIGINAL_ONE"  # tail "zz" only 2 chars
    text = "abc...zz"
    assert _middle_truncation_match(text.lower(), text, 0, _fakes_lower()) is None


def test_middle_match_ambiguous_returns_none():
    """Two fakes share the prefix AND end with the same suffix -> not unique."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzzz"] = "ALPHA1secret"
    masking._reverse_lower["abcqqqzzz"] = "BRAVO2secret"
    text = "abc...zzz"
    assert _middle_truncation_match(text.lower(), text, 0, _fakes_lower()) is None


def test_middle_match_suffix_followed_by_prose_stops_at_boundary():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzzz"] = "ORIGINAL_ONE"
    text = "abc...zzz and more"
    res = _middle_truncation_match(text.lower(), text, 0, _fakes_lower())
    assert res is not None
    emit, consumed = res
    assert emit == "ORI...ONE"
    assert consumed == 3 + 3 + 3        # only the fake tail consumed, not " and more"


def test_middle_match_no_marker_returns_none():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzzz"] = "ORIGINAL_ONE"
    text = "abcpppzzz tail"   # full fake, no ellipsis
    assert _middle_truncation_match(text.lower(), text, 0, _fakes_lower()) is None


def test_middle_match_disabled_when_min_zero(monkeypatch):
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    monkeypatch.setattr(masking, "_TRUNCATION_MIN_PREFIX", 0)
    masking._reverse_lower["abcpppzzz"] = "ORIGINAL_ONE"
    text = "abc...zzz"
    assert _middle_truncation_match(text.lower(), text, 0, _fakes_lower()) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_masking.py -k middle_match -v`
Expected: FAIL with `ImportError: cannot import name '_middle_truncation_match'`

- [ ] **Step 3: Implement `_middle_truncation_match`**

In `src/claude_redact/masking.py`, add immediately above `def _truncation_match(`:

```python
def _middle_truncation_match(
    text_lower: str,
    text: str,
    i: int,
    fakes_lower: list[str],
) -> tuple[str, int] | None:
    """Detect a *middle*-truncated fake (`<fake-prefix><marker><fake-suffix>`)
    starting at `i`, e.g. `cqt_fW6P...qmP3g`.

    Returns `(emit, consumed)` — `orig-prefix + marker + orig-suffix` and the
    number of `text` chars covered — or None if there is no uniquely-identified
    middle-truncated fake here.

    The shown suffix is what disambiguates: a prefix alone usually matches many
    fakes, but prefix + suffix almost always pin exactly one. This fires ONLY
    when a single fake is consistent with both ends; otherwise it returns None
    and the caller falls back to the trailing matcher (today's behavior). It is
    therefore purely additive — it never makes any input worse.

    `_TRUNCATION_MIN_PREFIX` is the minimum length for BOTH the shown prefix and
    the shown suffix. 0 disables.
    """
    if _TRUNCATION_MIN_PREFIX <= 0 or not fakes_lower:
        return None
    rem = text_lower[i:]
    # Longest run at i that is a prefix of some fake (same as the trailing matcher).
    lmax = 0
    for f in fakes_lower:
        if f.startswith(rem):
            lmax = max(lmax, len(rem))
            continue
        cap = min(len(f), len(rem))
        k = 0
        while k < cap and f[k] == rem[k]:
            k += 1
        if k > lmax:
            lmax = k
    if lmax < _TRUNCATION_MIN_PREFIX:
        return None
    # Anchor on the largest prefix length (>= min) immediately followed by a
    # marker, then look at the text right after the marker for a fake suffix.
    for length in range(lmax, _TRUNCATION_MIN_PREFIX - 1, -1):
        mlen = _marker_len(text, i + length)
        if mlen == 0:
            continue
        prefix_lower = text_lower[i : i + length]
        post = text_lower[i + length + mlen :]
        if not post:
            return None  # nothing after the marker -> pure trailing truncation
        survivors: list[tuple[str, int]] = []
        for f in fakes_lower:
            if not f.startswith(prefix_lower):
                continue
            # Longest suffix length j (>= min, not overlapping the prefix) such
            # that `post` begins with f's last j characters.
            j_cap = min(len(post), len(f) - length)
            for j in range(j_cap, _TRUNCATION_MIN_PREFIX - 1, -1):
                if post[:j] == f[len(f) - j :]:
                    survivors.append((f, j))
                    break
        if len(survivors) == 1:
            f, j = survivors[0]
            orig = _reverse_lower[f]
            marker = text[i + length : i + length + mlen]
            return orig[:length] + marker + orig[-j:], length + mlen + j
        # Anchor found but not a unique middle match -> let the trailing matcher
        # (and normal flow) handle this position.
        return None
    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_masking.py -k middle_match -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Run the full masking suite (nothing else broke)**

Run: `pytest tests/test_masking.py -v`
Expected: PASS (all prior tests still green)

- [ ] **Step 6: Commit**

```bash
git add src/claude_redact/masking.py tests/test_masking.py
git commit -m "Add middle-truncation match helper for unmask"
```

---

## Task 2: Wire `_middle_truncation_match` into `_scan`

Insert the middle matcher in `_scan`'s per-position loop, after the full-fake
match and **before** the existing trailing `_truncation_match`, so `A...B` is
preferred over `A...` when a unique fake exists.

**Files:**
- Modify: `src/claude_redact/masking.py` — `_scan`, currently lines 283-288
- Test: `tests/test_masking.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_masking.py`:

```python
def test_unmask_rewrites_middle_truncated_fake():
    """End-to-end: a middle-truncated fake round-trips to orig prefix + suffix."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "sk-orig-secret-MIDDLEZZZZ"
    fake = fake_for("API_KEY", orig)
    echoed = f"your key {fake[:8]}...{fake[-5:]} is set"
    assert unmask(echoed) == f"your key {orig[:8]}...{orig[-5:]} is set"


def test_unmask_middle_preferred_over_trailing():
    """When a unique fake matches both ends, the suffix is restored too — not
    left as the fake's tail (the bug this feature fixes)."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "sk-orig-secret-PREFERAAAA"
    fake = fake_for("API_KEY", orig)
    out = unmask(f"{fake[:8]}...{fake[-5:]}")
    assert out == f"{orig[:8]}...{orig[-5:]}"
    assert fake[-5:] not in out          # the fake suffix must NOT leak


def test_unmask_middle_unicode_marker_round_trip():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "sk-orig-secret-UNICODEBBB"
    fake = fake_for("API_KEY", orig)
    out = unmask(f"key {fake[:8]}…{fake[-4:]} end")
    assert out == f"key {orig[:8]}…{orig[-4:]} end"


def test_unmask_ambiguous_middle_falls_back_to_trailing():
    """No unique fake for both ends -> behaves like today's trailing matcher:
    the prefix is rewritten, the suffix is left as-is. (Regression guard: the
    new middle step must not crash or change trailing behavior here.)"""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzzz"] = "ALPHA1secret"
    masking._reverse_lower["abcqqqzzz"] = "BRAVO2secret"
    # "abc" maps to two different original prefixes -> trailing emits prefix
    # verbatim; "zzz" passes through. Net: text unchanged.
    text = "abc...zzz"
    assert unmask(text) == "abc...zzz"


def test_unmask_full_fake_still_wins_over_middle():
    """A complete fake present in the text is restored fully even if a '...x'
    follows (full-fake match runs before the middle matcher)."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "sk-orig-secret-FULLWINSCC"
    fake = fake_for("API_KEY", orig)
    out = unmask(f"{fake}...xyz")
    assert out == f"{orig}...xyz"


def test_unmask_middle_round_trip_through_mask():
    """Mask a GoldRush-shaped value, then simulate the model returning it
    middle-truncated. Synthetic 'A'*26 body (real keys stay out of fixtures)."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "cqt_" + "A" * 26   # GoldRush-shaped, 30 chars, synthetic body
    fake = fake_for("API_KEY", orig)
    echoed = f"token {fake[:10]}...{fake[-6:]}"
    assert unmask(echoed) == f"token {orig[:10]}...{orig[-6:]}"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_masking.py -k "middle_truncated or middle_preferred or middle_unicode or middle_round_trip" -v`
Expected: FAIL — `unmask` currently leaks the fake suffix (the middle step isn't wired in yet), so the assertions mismatch.

- [ ] **Step 3: Insert the middle step into `_scan`**

In `src/claude_redact/masking.py`, find this block in `_scan`:

```python
        # Truncation: a fake echoed as `<prefix>...` / `<prefix>…`.
        trunc = _truncation_match(text_lower, text, i, fakes_lower)
        if trunc is not None:
            emit, consumed = trunc
            out.append(emit)
            i += consumed
            continue
```

Insert the middle step immediately before it, so the two read:

```python
        # Middle truncation: `<prefix>...<suffix>` of a single fake (the suffix
        # disambiguates). Tried before trailing so A...B wins over A... .
        mid = _middle_truncation_match(text_lower, text, i, fakes_lower)
        if mid is not None:
            emit, consumed = mid
            out.append(emit)
            i += consumed
            continue
        # Truncation: a fake echoed as `<prefix>...` / `<prefix>…`.
        trunc = _truncation_match(text_lower, text, i, fakes_lower)
        if trunc is not None:
            emit, consumed = trunc
            out.append(emit)
            i += consumed
            continue
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_masking.py -k "middle_truncated or middle_preferred or middle_unicode or middle_round_trip or ambiguous_middle or full_fake_still_wins" -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Run the full masking suite**

Run: `pytest tests/test_masking.py -v`
Expected: PASS (all tests, including existing trailing-truncation and round-trip tests)

- [ ] **Step 6: Commit**

```bash
git add src/claude_redact/masking.py tests/test_masking.py
git commit -m "Rewrite middle-truncated fakes in unmask (batch path)"
```

---

## Task 3: Final verification

**Files:** none (verification only)

- [ ] **Step 1: Run the entire test suite**

Run: `pytest -q`
Expected: all tests pass (`test_masking.py`, `test_streaming.py`, `test_content.py`, `test_detection.py`). No regressions.

- [ ] **Step 2: Confirm streaming is untouched and trailing still works**

Run: `pytest tests/test_masking.py tests/test_streaming.py -k "streaming or truncat or round_trip or idempotent" -v`
Expected: PASS — middle truncation is batch-only; trailing-truncation, streaming hold, idempotence, and round-trip behavior are unchanged.

- [ ] **Step 3: Sanity-check the original motivating case**

Run:
```bash
python -c "
from claude_redact import masking
masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
orig = 'cqt_rQfVkvCkyjypW3hCKWmYKtkvYTcT'
fake = masking.fake_for('API_KEY', orig)
echoed = f'your key {fake[:8]}...{fake[-5:]} is set'
print('echoed  :', echoed)
print('unmasked:', masking.unmask(echoed))
print('OK:', masking.unmask(echoed) == f'your key {orig[:8]}...{orig[-5:]} is set')
"
```
Expected: prints `OK: True` — the real suffix is restored and the fake suffix no longer leaks.

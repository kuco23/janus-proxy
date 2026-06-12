"""mask/unmask round-trip, fake-shape invariants, dedup, streaming hold."""
from __future__ import annotations

import re

import pytest

from claude_redact import generators, masking
from claude_redact.detection import Match, _luhn_ok, _valid_ipv4
from claude_redact.masking import (
    _dedupe_overlaps,
    fake_for,
    flush_hold,
    mask,
    scan_with_hold,
    snapshot,
    splice,
    unmask,
)


# --- Round trip ----------------------------------------------------------

@pytest.mark.parametrize("text", [
    "",
    "no secrets here at all",
    "email me at jane.doe@example.com today",
    "API key sk-ant-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA here",
    "card 4242-4242-4242-4242 and SSN 123-45-6789 together",
    "ETH 0xAbCdEf1234567890abcdef1234567890ABCDEF12 followed by text",
    "multiline\nemail one@two.com\nip 10.20.30.40\nend",
])
def test_round_trip(text):
    assert unmask(mask(text)) == text


def test_unmask_unknown_string_passes_through():
    """unmask() must leave text containing no known fake untouched."""
    assert unmask("hello world with no fakes") == "hello world with no fakes"


# --- Fake shape ----------------------------------------------------------

def test_email_fake_is_an_email():
    fake = fake_for("EMAIL_ADDRESS", "alice@example.com")
    assert "@" in fake and "." in fake.split("@", 1)[1]
    assert fake != "alice@example.com"


def test_ipv4_fake_is_valid_ipv4():
    fake = fake_for("IP_ADDRESS", "192.168.1.42")
    assert _valid_ipv4(fake)
    assert fake.count(".") == 3
    assert fake != "192.168.1.42"


def test_credit_card_fake_is_luhn_valid():
    fake = fake_for("CREDIT_CARD", "4242424242424242")
    assert _luhn_ok(fake)
    assert fake != "4242424242424242"


def test_credit_card_fake_preserves_separator_pattern():
    """A dashed CC input gets a dashed CC fake (and stays Luhn-valid)."""
    fake = fake_for("CREDIT_CARD", "4242-4242-4242-4242")
    assert fake.count("-") == 3
    assert _luhn_ok(fake)


def test_ssn_fake_passes_ssn_constraints():
    """Area not 000/666/9XX; group not 00; serial not 0000."""
    for orig in ["123-45-6789", "555-12-3456"]:
        fake = fake_for("US_SSN", orig)
        m = re.fullmatch(r"(\d{3})-(\d{2})-(\d{4})", fake)
        assert m
        area, group, serial = m.groups()
        assert area != "000" and area != "666" and not area.startswith("9")
        assert group != "00"
        assert serial != "0000"


def test_uuid_fake_is_uuid_shape():
    fake = fake_for("UUID", "550e8400-e29b-41d4-a716-446655440000")
    assert re.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", fake)


def test_eth_fake_keeps_0x_prefix():
    fake = fake_for("ETH_ADDRESS", "0x" + "a" * 40)
    assert fake.startswith("0x")
    assert re.fullmatch(r"0x[0-9a-fA-F]{40}", fake)


def test_hex_fake_preserves_0x_prefix():
    """0x-prefixed digests (MD5 / SHA-512 in 0x form, etc.) feed into the
    HASH entity, so gen_hex must preserve the prefix instead of producing
    a 34/130-char raw hex run that no longer round-trips by shape."""
    for orig in [
        "0x9e107d9d372bb6826bd81d3542a419d6",  # 0x + 32 hex
        "0x" + "abcdef0123456789" * 8,         # 0x + 128 hex
    ]:
        fake = fake_for("HASH", orig)
        assert fake.startswith("0x"), f"lost 0x prefix on {orig!r} -> {fake!r}"
        assert len(fake) == len(orig)
        assert re.fullmatch(r"0x[0-9a-fA-F]+", fake)
        assert fake != orig


def test_mask_catches_0x_prefixed_md5_and_sha512():
    """End-to-end: 0x-prefixed digests in surrounding text get redacted and
    round-trip cleanly."""
    md5 = "0x9e107d9d372bb6826bd81d3542a419d6"
    sha512 = "0x" + "abcdef0123456789" * 8
    text = f'digest {md5} signature {sha512} done'
    masked = mask(text)
    assert md5 not in masked
    assert sha512 not in masked
    assert unmask(masked) == text


def test_eth_private_key_fake_is_0x_plus_64_hex():
    """Regression: 0x + 64 hex (canonical secp256k1 / EVM private key) is its
    own entity. Neither ETH_ADDRESS (only 40 hex) nor HASH (`\\b`-anchored,
    can't latch past the `0x` prefix since `x` is a word char) caught it
    before, so every EVM private key in a JSON blob passed through
    unmasked."""
    orig = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    fake = fake_for("ETH_PRIVATE_KEY", orig)
    assert fake.startswith("0x")
    assert re.fullmatch(r"0x[0-9a-fA-F]{64}", fake)
    assert fake != orig


def test_mask_catches_0x_prefixed_private_key_in_context():
    """End-to-end: a private key embedded in JSON-like text must be redacted
    and the round trip must restore the original."""
    text = (
        '"private_key": '
        '"0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"'
    )
    masked = mask(text)
    assert "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" not in masked
    assert unmask(masked) == text


def test_sentry_dsn_fake_preserves_shape_and_redacts_project_id():
    """A Sentry DSN packs three credentials into one URL: the 32-hex public
    key, an optional secret, and the trailing project ID. All three must be
    randomized, but `.sentry.io` and the `https://` scheme stay so the fake
    still round-trips through the recognizer."""
    orig = "https://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa@o1234567890.ingest.sentry.io/1234567890"
    fake = fake_for("SENTRY_DSN", orig)
    assert fake.startswith("https://")
    assert fake.endswith(".sentry.io/" + "1" * 0 + fake.rsplit("/", 1)[1])  # path is some digits
    # Public key (32 hex) replaced.
    head = fake[len("https://"):].split("@", 1)[0]
    assert re.fullmatch(r"[a-f0-9]{32}", head)
    assert head != "a" * 32
    # Project ID replaced (digits, same length as original).
    project = fake.rsplit("/", 1)[1]
    assert project.isdigit() and len(project) == 10
    assert project != "1234567890"
    # No part of the original key survives.
    assert "a" * 32 not in fake
    assert "1234567890" not in fake


def test_sentry_dsn_with_secret_preserves_both_credentials():
    """When the DSN includes a `:secret` after the public key, the secret
    must also be randomized."""
    orig = "https://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb@o1234567890.ingest.sentry.io/1234567890"
    fake = fake_for("SENTRY_DSN", orig)
    userinfo = fake[len("https://"):].split("@", 1)[0]
    assert ":" in userinfo
    pub, _, sec = userinfo.partition(":")
    assert pub != "a" * 32
    assert sec != "b" * 32
    assert len(sec) == 32


def test_xrp_seed_fake_preserves_prefix_and_alphabet():
    """secp256k1 seeds start with `s`, Ed25519 with `sEd`. The fake must
    keep the prefix (so the recognizer still matches on a second pass)
    and use only base58 chars (excludes 0, O, I, l)."""
    for orig in [
        "snoPBrXtMeMyMHUVTgbuqAfg1SUTb",       # secp256k1
        "sEdTESTaabbccddeeffgghhiijjkkmm1",     # Ed25519
    ]:
        fake = fake_for("XRP_SEED", orig)
        assert len(fake) == len(orig)
        if orig.startswith("sEd"):
            assert fake.startswith("sEd")
        else:
            assert fake.startswith("s")
        assert not any(c in fake for c in "0OIl"), f"base58 violation in {fake!r}"
        assert fake != orig


def test_bip39_fake_is_valid_bip39_phrase_of_same_length():
    """The fake must be a phrase of the same word count drawn from the
    BIP39 list, so the recognizer re-matches on a second pass and the
    model sees something structurally identical to the original."""
    from claude_redact.bip39_wordlist import BIP39_WORDS
    orig = "legal winner thank year wave sausage worth useful legal winner thank yellow"
    fake = fake_for("BIP39_MNEMONIC", orig)
    fake_words = fake.split()
    assert len(fake_words) == 12
    assert all(w in BIP39_WORDS for w in fake_words)
    assert fake != orig


def test_telegram_bot_token_fake_preserves_id_colon_body_shape():
    """A Telegram bot token (`{id}:{body}`) needs both halves redacted
    *and* the structural separator preserved so the fake still matches
    the recognizer on a second pass (idempotence)."""
    orig = "1234567890:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    fake = fake_for("API_KEY", orig)
    assert ":" in fake
    head, _, tail = fake.partition(":")
    assert head.isdigit() and len(head) == 10  # same digit count
    assert len(tail) == 35
    assert re.fullmatch(r"[A-Za-z0-9_\-]+", tail)
    assert fake != orig
    # Neither half leaks the original.
    assert head != "1234567890"
    assert tail != "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"


def test_api_key_fake_keeps_provider_prefix():
    """The generator sniffs the provider prefix so the fake re-matches the
    same recognizer (and Claude still gets a hint that it's an Anthropic key,
    not a Stripe one)."""
    orig = "sk-ant-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    fake = fake_for("API_KEY", orig)
    assert fake.startswith("sk-ant-")
    assert len(fake) == len(orig)


def test_hex_fake_matches_length():
    orig = "abcdef" * 6 + "1234"  # 40 hex chars
    fake = fake_for("HASH", orig)
    assert len(fake) == len(orig)
    assert re.fullmatch(r"[0-9a-f]{40}", fake)


def test_fake_deterministic_for_same_value():
    a = fake_for("API_KEY", "sk-shared-secret-AAAAAAAAAAAAAAAA")
    b = fake_for("API_KEY", "sk-shared-secret-AAAAAAAAAAAAAAAA")
    assert a == b


def test_fake_differs_for_different_values():
    a = fake_for("API_KEY", "sk-one-AAAAAAAAAAAAAAAAAAAAAAAA")
    b = fake_for("API_KEY", "sk-two-AAAAAAAAAAAAAAAAAAAAAAAA")
    assert a != b


def test_fake_never_equals_original():
    """The generator never returns the input verbatim — that would mean the
    secret isn't actually being redacted."""
    for entity, val in [
        ("EMAIL_ADDRESS", "user@example.com"),
        ("IP_ADDRESS", "192.168.1.1"),
        ("UUID", "550e8400-e29b-41d4-a716-446655440000"),
        ("HASH", "deadbeef" * 5),
    ]:
        assert fake_for(entity, val) != val


def test_keyed_determinism_across_fresh_maps():
    """With a fixed seed (set by conftest), wiping the in-memory maps and
    re-minting the same secret must produce the same fake. This is the
    cross-process / cross-restart guarantee — a new process is functionally
    indistinguishable from "same process, maps cleared"."""
    first = fake_for("API_KEY", "sk-some-secret-XXXXXXXXXXXXXXXXXXXXXX")
    masking._forward.clear()
    masking._reverse.clear()
    masking._reverse_lower.clear()
    masking._max_fake_len = 0
    second = fake_for("API_KEY", "sk-some-secret-XXXXXXXXXXXXXXXXXXXXXX")
    assert first == second


def test_keyed_different_seeds_produce_different_fakes():
    """Same value + different seed = different fake."""
    val = "alice@example.com"
    generators._SEED = b"seed-A"
    masking._forward.clear()
    masking._reverse.clear()
    masking._reverse_lower.clear()
    fake_a = fake_for("EMAIL_ADDRESS", val)
    generators._SEED = b"seed-B"
    masking._forward.clear()
    masking._reverse.clear()
    masking._reverse_lower.clear()
    fake_b = fake_for("EMAIL_ADDRESS", val)
    assert fake_a != fake_b


def test_unkeyed_mode_still_works_and_is_random():
    """When the seed is unset, the generator falls back to OS-random per
    process. Re-minting after a map wipe gives a different fake."""
    generators._SEED = None
    val = "bob@example.com"
    first = fake_for("EMAIL_ADDRESS", val)
    masking._forward.clear()
    masking._reverse.clear()
    masking._reverse_lower.clear()
    second = fake_for("EMAIL_ADDRESS", val)
    # No determinism guarantee here — two random fakes are overwhelmingly
    # likely to differ. (If this flakes once in a generation, treat it as
    # a lottery win and rerun.)
    assert first != second


# --- Splice + dedup ------------------------------------------------------

def test_splice_replaces_matches():
    text = "ab CDEF gh IJKL mn"
    # Use entity types that have generators; values are just the matched substrings.
    matches = [Match(3, 7, "HEX_SECRET"), Match(11, 15, "HEX_SECRET")]
    out, ranges = splice(text, matches)
    assert "CDEF" not in out and "IJKL" not in out
    assert len(ranges) == 2


def test_splice_returns_post_substitution_ranges():
    """The entropy pass needs the ranges in the post-splice text, not in the
    input — fakes can change length."""
    text = "X" * 10  # placeholder, won't actually match
    matches = [Match(2, 5, "HEX_SECRET")]
    out, ranges = splice(text, matches)
    s, e = ranges[0]
    # The range in the new text points at the inserted fake.
    assert out[s:e] == fake_for("HEX_SECRET", text[2:5])


def test_dedupe_longest_wins_on_overlap():
    long = Match(0, 10, "LONG")
    short = Match(0, 5, "SHORT")
    kept = _dedupe_overlaps([short, long])
    assert kept == [long]


def test_dedupe_keeps_disjoint_ranges():
    a = Match(0, 5, "A")
    b = Match(5, 10, "B")
    c = Match(11, 15, "C")
    kept = _dedupe_overlaps([a, b, c])
    assert kept == [a, b, c]


def test_dedupe_drops_inner_overlap():
    outer = Match(0, 20, "OUTER")
    inner = Match(5, 10, "INNER")
    kept = _dedupe_overlaps([outer, inner])
    assert kept == [outer]


# --- Pipeline integration -----------------------------------------------

def test_mask_entropy_pass_skips_just_minted_fakes():
    """A HEX_SECRET-shaped fake minted in pass 1 looks like a HEX_SECRET to
    the entropy scanner — pass 2 must skip the ranges it just produced or
    the substitution would be unstable."""
    text = "api key abcdef1234567890abcdef1234567890abcdef done"
    masked = mask(text)
    # Re-running mask on the result should change nothing.
    assert mask(masked) == masked


def test_mask_is_idempotent_on_already_masked_text():
    text = "ETH 0xAbCdEf1234567890abcdef1234567890ABCDEF12 and email a@b.com"
    once = mask(text)
    twice = mask(once)
    assert once == twice


def test_unmask_is_case_insensitive():
    """Claude sometimes case-normalizes quoted values. The unmask scan should
    still restore the original even if the fake comes back uppercased."""
    fake = fake_for("EMAIL_ADDRESS", "alice@example.com")
    out = unmask(f"contact {fake.upper()} please")
    assert "alice@example.com" in out


def test_snapshot_returns_live_pairs():
    fake_for("API_KEY", "sk-some-secret-AAAAAAAAAAAAAAAAAAAAAA")
    snap = snapshot()
    assert any(v == "sk-some-secret-AAAAAAAAAAAAAAAAAAAAAA" for v in snap.values())
    # snapshot is a copy — mutating it must not affect the live map.
    snap.clear()
    assert snapshot() != {}


def test_mask_empty_string():
    assert mask("") == ""
    assert unmask("") == ""


def test_unmask_short_circuits_on_empty_reverse_map():
    """With no fakes minted, unmask is a no-op and returns the input by value
    equality (no full scan needed)."""
    masking._reverse.clear()
    masking._reverse_lower.clear()
    s = "plain text with no fakes"
    assert unmask(s) == s


# --- Streaming-aware scan -----------------------------------------------

def test_scan_with_hold_no_fakes_flushes_everything():
    """With an empty reverse map, scan_with_hold returns everything in flush."""
    flushed, held = scan_with_hold("just some text")
    assert flushed == "just some text"
    assert held == ""


def test_scan_with_hold_complete_fake_in_buffer_unmasks():
    fake = fake_for("EMAIL_ADDRESS", "alice@example.com")
    flushed, held = scan_with_hold(f"hi {fake} bye")
    assert "alice@example.com" in flushed
    assert held == ""


def test_scan_with_hold_partial_fake_tail_held():
    """If the tail of the buffer is a strict prefix of a known fake, hold it."""
    fake = fake_for("EMAIL_ADDRESS", "alice@example.com")
    # Cut the fake roughly in half — the tail half should be held.
    half = len(fake) // 2
    flushed, held = scan_with_hold(f"prefix {fake[:half]}")
    # The held portion is exactly what was the tail of the input.
    assert held == fake[:half]
    assert "alice@example.com" not in flushed


def test_scan_with_hold_then_completion_unmasks():
    """Two-step: hold a partial fake, then feed the rest — the combined
    buffer must round-trip."""
    fake = fake_for("EMAIL_ADDRESS", "bob@example.com")
    half = len(fake) // 2
    flushed1, held = scan_with_hold(f"hi {fake[:half]}")
    flushed2, held2 = scan_with_hold(held + fake[half:] + " bye")
    assert "bob@example.com" in (flushed1 + flushed2)
    assert held2 == ""


def test_flush_hold_emits_verbatim_on_orphan_tail():
    """If the stream ends mid-fake-prefix, flush_hold returns the tail
    unchanged (no fake to substitute since it never finished arriving)."""
    fake = fake_for("EMAIL_ADDRESS", "carol@example.com")
    half = len(fake) // 2
    assert flush_hold(fake[:half]) == fake[:half]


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


from claude_redact.masking import _truncation_match  # noqa: E402


def _setup_fakes():
    """Return the length-descending fakes list that _scan would build from _reverse_lower."""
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
    """An email fake contains a single dot. When the fake is truncated exactly
    at that dot, the lmax run absorbs the marker's first dot and overshoots by
    one; the downward scan must retreat to the real truncation point."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "person@orig-domain.com"
    fake = fake_for("EMAIL_ADDRESS", orig)
    p = fake.index(".")              # truncate right at the fake's dot
    assert p >= masking._TRUNCATION_MIN_PREFIX  # guard: prefix long enough to match
    text = fake[:p] + "..."
    res = _truncation_match(text.lower(), text, 0, _setup_fakes())
    assert res is not None
    emit, consumed = res
    assert emit == orig[:p] + "..."
    assert consumed == p + 3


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


def test_streaming_dots_not_held_when_disabled(monkeypatch):
    """With the feature off (min=0), a forming-marker tail is NOT held — it
    flushes verbatim immediately rather than buffering for a third dot."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    fake = fake_for("API_KEY", "sk-orig-secret-NNNNNNNNNNNNNNNNNNNN")
    monkeypatch.setattr(masking, "_TRUNCATION_MIN_PREFIX", 0)
    pre = fake[:8]
    # The full fake-prefix is still held by the existing strict-prefix probe,
    # but the trailing dot must NOT trigger the (disabled) truncation hold.
    flushed, held = scan_with_hold(f"key {pre}.")
    assert held == ""  # nothing held back for a forming marker
    assert flushed == f"key {pre}."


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


def test_middle_match_at_nonzero_offset():
    """The helper is called mid-scan, so all slicing must honor `i`."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    masking._reverse_lower["abcpppzzz"] = "ORIGINAL_ONE"
    text = "noise abc...zzz"
    i = text.index("abc")            # 6
    res = _middle_truncation_match(text.lower(), text, i, _fakes_lower())
    assert res is not None
    emit, consumed = res
    assert emit == "ORI...ONE"
    assert consumed == 3 + 3 + 3


# --- End-to-end middle-truncation unmask (wired into _scan) ---------------

def test_unmask_rewrites_middle_truncated_fake():
    """End-to-end: a middle-truncated fake round-trips to orig prefix + suffix."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "sk-orig-secret-MIDDLEZZZZ"
    fake = fake_for("API_KEY", orig)
    assert len(fake) > 13           # prefix[:8] + suffix[-5:] must not be the whole fake
    echoed = f"your key {fake[:8]}...{fake[-5:]} is set"
    assert unmask(echoed) == f"your key {orig[:8]}...{orig[-5:]} is set"


def test_unmask_middle_preferred_over_trailing():
    """When a unique fake matches both ends, the suffix is restored too — not
    left as the fake's tail (the bug this feature fixes)."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "sk-orig-secret-PREFERAAAA"
    fake = fake_for("API_KEY", orig)
    assert len(fake) > 13
    out = unmask(f"{fake[:8]}...{fake[-5:]}")
    assert out == f"{orig[:8]}...{orig[-5:]}"
    assert fake[-5:] not in out          # the fake suffix must NOT leak


def test_unmask_middle_unicode_marker_round_trip():
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    orig = "sk-orig-secret-UNICODEBBB"
    fake = fake_for("API_KEY", orig)
    assert len(fake) > 12
    out = unmask(f"key {fake[:8]}…{fake[-4:]} end")
    assert out == f"key {orig[:8]}…{orig[-4:]} end"


def test_unmask_ambiguous_middle_falls_back_to_trailing():
    """No unique fake for both ends -> behaves like today's trailing matcher.
    Here the prefix is itself ambiguous (two originals), so trailing emits it
    verbatim and the suffix passes through: the text is unchanged. (Regression
    guard: the new middle step must not crash or alter trailing behavior.)"""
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
    assert len(fake) > 16           # prefix[:10] + suffix[-6:] must not be the whole fake
    echoed = f"token {fake[:10]}...{fake[-6:]}"
    assert unmask(echoed) == f"token {orig[:10]}...{orig[-6:]}"


def test_unmask_middle_suffix_disambiguates_shared_prefix():
    """The core value claim: when many fakes share the shown prefix, the shown
    suffix pins exactly one — and that one is restored at both ends."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    # All three share the "sk-ant-" provider prefix in their fakes, so the shown
    # prefix alone is ambiguous; only the suffix distinguishes the target.
    target = "sk-ant-secret-TARGETZZZZ"
    fake = fake_for("API_KEY", target)
    fake_for("API_KEY", "sk-ant-secret-OTHERAAAAA")
    fake_for("API_KEY", "sk-ant-secret-OTHERBBBBB")
    assert len(fake) > 13
    out = unmask(f"the {fake[:8]}...{fake[-5:]} one")
    assert out == f"the {target[:8]}...{target[-5:]} one"


def test_unmask_two_middle_truncations_in_one_string():
    """Two independent A...B echoes in one string are both restored."""
    masking._forward.clear(); masking._reverse.clear(); masking._reverse_lower.clear()
    o1 = "sk-orig-secret-FIRSTAAAAAA"
    o2 = "sk-orig-secret-SECONDBBBBB"
    f1 = fake_for("API_KEY", o1)
    f2 = fake_for("API_KEY", o2)
    assert len(f1) > 13 and len(f2) > 13
    out = unmask(f"a {f1[:8]}...{f1[-5:]} b {f2[:8]}...{f2[-5:]} c")
    assert out == f"a {o1[:8]}...{o1[-5:]} b {o2[:8]}...{o2[-5:]} c"

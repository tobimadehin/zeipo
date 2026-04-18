#!/usr/bin/env python3
"""
test_yoruba_ipa.py — Unit tests for Yorùbá → IPA mapping.

This is a CRITICAL validation step. Every model in the pipeline consumes
the output of yoruba_to_ipa(). 

Run:
    python test_yoruba_ipa.py

After passing, have 2-3 native Yorùbá speakers review the "Verification
Sheet" printed at the end. They should confirm each IPA output matches
the expected pronunciation.

Usage with pytest:
    pytest test_yoruba_ipa.py -v
"""

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts._03_prepare_text import yoruba_to_ipa, check_diacritic_coverage


BASIC_VOWELS = [
    ("a", "a", "mid tone a"),
    ("á", "á", "high tone a"),
    ("à", "à", "low tone a"),
    ("e", "e", "mid tone e"),
    ("é", "é", "high tone e"),
    ("è", "è", "low tone e"),
    ("ẹ", "ɛ", "mid tone open-e"),
    ("ẹ́", "ɛ́", "high tone open-e"),
    ("ẹ̀", "ɛ̀", "low tone open-e"),
    ("i", "i", "mid tone i"),
    ("í", "í", "high tone i"),
    ("ì", "ì", "low tone i"),
    ("o", "o", "mid tone o"),
    ("ó", "ó", "high tone o"),
    ("ò", "ò", "low tone o"),
    ("ọ", "ɔ", "mid tone open-o"),
    ("ọ́", "ɔ́", "high tone open-o"),
    ("ọ̀", "ɔ̀", "low tone open-o"),
    ("u", "u", "mid tone u"),
    ("ú", "ú", "high tone u"),
    ("ù", "ù", "low tone u"),
]

CONSONANTS = [
    ("b", "b", "b"),
    ("d", "d", "d"),
    ("f", "f", "f"),
    ("g", "ɡ", "g → ɡ (IPA g)"),
    ("h", "h", "h"),
    ("j", "dʒ", "j → dʒ (affricate)"),
    ("k", "k", "k"),
    ("l", "l", "l"),
    ("p", "kp", "p → kp (labial-velar)"),
    ("r", "ɾ", "r → ɾ (tap)"),
    ("s", "s", "s"),
    ("ṣ", "ʃ", "ṣ → ʃ (voiceless postalveolar)"),
    ("t", "t", "t"),
    ("w", "w", "w"),
    ("y", "j", "y → j (palatal approximant)"),
]

DIGRAPHS = [
    ("gb", "ɡ͡b", "gb digraph → labial-velar stop"),
    ("Gb", "ɡ͡b", "Gb uppercase → same IPA"),
    ("GB", "ɡ͡b", "GB all-caps → same IPA"),
]

NASALS = [
    ("n", "n", "plain n"),
    ("ń", "ŋ́", "high tone syllabic nasal"),
    ("ǹ", "ŋ̀", "low tone syllabic nasal"),
    ("m", "m", "plain m"),
]

# Real Yorùbá words 
WORDS = [
    ("owó", "owó", "money (HH)"),
    ("òwò", "òwò", "respect (LL)"),
    ("ọjọ́", "ɔdʒɔ́", "day"),
    ("ọmọ", "ɔmɔ", "child"),
    ("ẹṣẹ́", "ɛʃɛ́", "sin/foot"),
    ("àgbà", "àɡ͡bà", "elder — tests digraph + tone"),
    ("gbogbo", "ɡ͡boɡ͡bo", "all — double digraph"),
    ("jẹ́", "dʒɛ́", "to eat — j + open-e + high tone"),
    ("ṣe", "ʃe", "to do — ṣ mapping"),
    ("kí", "kí", "to greet — simple high tone"),
    ("ilé", "ilé", "house"),
    ("ilẹ̀", "ilɛ̀", "land/ground"),
    ("àkàrà", "àkàɾà", "bean cake — r → tap"),
    ("pátákó", "kpátákó", "plank — p → kp"),
    ("wá", "wá", "to come"),
    ("yára", "jáɾa", "room — y → j, r → tap"),
]

# Full sentences
SENTENCES = [
    (
        "Ọjọ́ kan",
        "ɔdʒɔ́ kan",
        "One day"
    ),
    (
        "Ẹ kú àárọ̀",
        "ɛ kú àáɾɔ̀",
        "Good morning"
    ),
    (
        "Ṣé o gbọ́?",
        "ʃé o ɡ͡bɔ́?",
        "Did you hear?"
    ),
    (
        "Gbogbo ènìyàn",
        "ɡ͡boɡ͡bo ènìjàn",
        "Everybody"
    ),
]

# Edge cases
EDGE_CASES = [
    ("", "", "empty string"),
    (" ", " ", "single space"),
    ("...", "...", "punctuation only"),
    ("Ọjọ́ 25", "ɔdʒɔ́ 25", "mixed text and digits"),
    ("A! B?", "a! b?", "punctuation preserved"),
]

# Unicode normalization tests — same word in NFC vs NFD
UNICODE_TESTS = [
    # NFC form
    ("ẹ́", "ɛ́", "ẹ́ in NFC"),
    # NFD form (e + combining dot below + combining acute)
    ("e\u0323\u0301", "ɛ́", "ẹ́ in NFD (decomposed)"),
    # Ensure both produce identical output
]


def nfc(s):
    return unicodedata.normalize("NFC", s)


def run_test_group(name, cases, verbose=True):
    """Run a group of test cases. Returns (passed, failed, failures)."""
    passed = 0
    failed = 0
    failures = []

    for yoruba, expected, description in cases:
        # Normalize both to NFC for fair comparison
        result = nfc(yoruba_to_ipa(yoruba))
        expected_nfc = nfc(expected)

        if result == expected_nfc:
            passed += 1
        else:
            failed += 1
            failures.append({
                "input": yoruba,
                "expected": expected,
                "got": result,
                "description": description,
            })
            if verbose:
                print(f"  FAIL: {description}")
                print(f"    Input:    '{yoruba}'")
                print(f"    Expected: '{expected}'")
                print(f"    Got:      '{result}'")
                # Show codepoints for debugging
                print(f"    Expected codepoints: {[hex(ord(c)) for c in expected]}")
                print(f"    Got codepoints:      {[hex(ord(c)) for c in result]}")

    return passed, failed, failures


def test_basic_vowels():
    _, failed, _ = run_test_group("Basic Vowels", BASIC_VOWELS, verbose=True)
    assert failed == 0, f"{failed} vowel mapping(s) failed"


def test_consonants():
    _, failed, _ = run_test_group("Consonants", CONSONANTS, verbose=True)
    assert failed == 0, f"{failed} consonant mapping(s) failed"


def test_digraphs():
    _, failed, _ = run_test_group("Digraphs", DIGRAPHS, verbose=True)
    assert failed == 0, f"{failed} digraph mapping(s) failed"


def test_nasals():
    _, failed, _ = run_test_group("Nasals", NASALS, verbose=True)
    assert failed == 0, f"{failed} nasal mapping(s) failed"


def test_words():
    _, failed, _ = run_test_group("Words", WORDS, verbose=True)
    assert failed == 0, f"{failed} word mapping(s) failed"


def test_sentences():
    _, failed, _ = run_test_group("Sentences", SENTENCES, verbose=True)
    assert failed == 0, f"{failed} sentence mapping(s) failed"


def test_edge_cases():
    _, failed, _ = run_test_group("Edge Cases", EDGE_CASES, verbose=True)
    assert failed == 0, f"{failed} edge case(s) failed"


def test_unicode_normalization():
    """Ensure NFC and NFD inputs produce identical output."""
    nfc_input = "ẹ́"
    nfd_input = "e\u0323\u0301"
    nfc_result = nfc(yoruba_to_ipa(nfc_input))
    nfd_result = nfc(yoruba_to_ipa(nfd_input))
    assert nfc_result == nfd_result, (
        f"NFC/NFD mismatch: NFC→'{nfc_result}', NFD→'{nfd_result}'"
    )


def test_diacritic_coverage():
    """Test the diacritic coverage checker."""
    assert check_diacritic_coverage("ọjọ́ kan") > 0.3
    assert check_diacritic_coverage("ojo kan") == 0.0
    assert check_diacritic_coverage("Ọ̀jọ́ kàn") > 0.5


def main():
    """Run all tests and print verification sheet."""
    all_groups = [
        ("Basic Vowels (21)", BASIC_VOWELS),
        ("Consonants (15)", CONSONANTS),
        ("Digraphs (3)", DIGRAPHS),
        ("Nasals (4)", NASALS),
        ("Words (16)", WORDS),
        ("Sentences (4)", SENTENCES),
        ("Edge Cases (5)", EDGE_CASES),
        ("Unicode Normalization (2)", UNICODE_TESTS),
    ]

    total_passed = 0
    total_failed = 0
    all_failures = []

    print("=" * 60)
    print("YORÙBÁ → IPA MAPPING TEST SUITE")
    print("=" * 60)

    for group_name, cases in all_groups:
        print(f"\n--- {group_name} ---")
        passed, failed, failures = run_test_group(group_name, cases)
        total_passed += passed
        total_failed += failed
        all_failures.extend(failures)
        status = "✓ ALL PASSED" if failed == 0 else f"✗ {failed} FAILED"
        print(f"  {passed}/{passed + failed} passed  {status}")

    print(f"\n{'=' * 60}")
    print(f"TOTAL: {total_passed} passed, {total_failed} failed")
    print(f"{'=' * 60}")

    if total_failed > 0:
        print(f"\n⚠ {total_failed} test(s) failed. Fix yoruba_to_ipa() before training.")
        sys.exit(1)

    # ---- Verification sheet for native speakers ----
    print(f"\n{'=' * 60}")
    print("NATIVE SPEAKER VERIFICATION SHEET")
    print("Show this to 2-3 native Yorùbá speakers.")
    print("Ask: 'Does the IPA column match how you would pronounce")
    print("the Yorùbá column?'")
    print(f"{'=' * 60}")
    print(f"\n{'Yorùbá':<20} {'IPA':<20} {'Meaning'}")
    print("-" * 55)
    for yoruba, expected, description in WORDS:
        result = yoruba_to_ipa(yoruba)
        print(f"{yoruba:<20} {result:<20} {description}")
    print()
    for yoruba, expected, description in SENTENCES:
        result = yoruba_to_ipa(yoruba)
        print(f"{yoruba:<25} → {result}")
    print()
    print("If any row sounds wrong, the mapping table in")
    print("03_prepare_text.py needs correction BEFORE training.")


if __name__ == "__main__":
    main()
    
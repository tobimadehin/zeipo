#!/usr/bin/env python3
"""
prepare_text.py
Prepares Yoruba text for TTS training:
  - Validates diacritics are present
  - Generates IPA transcription (rule-based, no ML)
  - Outputs cleaned text ready for StyleTTS2

Usage:
    python scripts/prepare_text.py \
        --transcript data/raw/transcript.tsv \
        --output data/processed/metadata.csv \
        --speakers data/raw/speakers.json
"""

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path


# ── Yoruba Grapheme → IPA mapping ──
# Yoruba orthography with full diacritics is nearly phonemic.
# This is a deterministic lookup, NOT a trained model.

YORUBA_G2P = {
    # Vowels with tones (NFC forms)
    'a': 'a', 'á': 'á', 'à': 'à',
    'e': 'e', 'é': 'é', 'è': 'è',
    'ẹ': 'ɛ', 'ẹ́': 'ɛ́', 'ẹ̀': 'ɛ̀',
    'i': 'i', 'í': 'í', 'ì': 'ì',
    'o': 'o', 'ó': 'ó', 'ò': 'ò',
    'ọ': 'ɔ', 'ọ́': 'ɔ́', 'ọ̀': 'ɔ̀',
    'u': 'u', 'ú': 'ú', 'ù': 'ù',
    # Syllabic nasals
    'ń': 'ŋ́', 'ǹ': 'ŋ̀', 'n': 'n',
    'm': 'm', 'ḿ': 'ḿ̩', 'm̀': 'm̩̀',
    # Consonants
    'b': 'b', 'd': 'd', 'f': 'f', 'g': 'ɡ',
    'h': 'h', 'j': 'dʒ', 'k': 'k', 'l': 'l',
    'p': 'kp', 'r': 'ɾ', 's': 's', 'ṣ': 'ʃ',
    't': 't', 'w': 'w', 'y': 'j',
}

# Digraph: gb → ɡ͡b (must be checked before individual g, b)
DIGRAPHS = {
    'gb': 'ɡ͡b',
}


def yoruba_to_ipa(text):
    """Convert diacritized Yoruba text to IPA."""
    text = unicodedata.normalize('NFC', text.lower())
    result = []
    i = 0
    while i < len(text):
        # Check digraphs first
        matched = False
        for dg, ipa in DIGRAPHS.items():
            if text[i:i+len(dg)] == dg:
                result.append(ipa)
                i += len(dg)
                matched = True
                break
        if matched:
            continue

        # Check multi-codepoint characters (e.g. ẹ́ = ẹ + combining acute)
        # Try longest match first (up to 3 codepoints)
        found = False
        for length in [3, 2, 1]:
            chunk = text[i:i+length]
            nfc_chunk = unicodedata.normalize('NFC', chunk)
            if nfc_chunk in YORUBA_G2P:
                result.append(YORUBA_G2P[nfc_chunk])
                i += length
                found = True
                break
        if found:
            continue

        # Single char lookup
        ch = text[i]
        if ch in YORUBA_G2P:
            result.append(YORUBA_G2P[ch])
        elif ch == ' ':
            result.append(' ')
        elif ch in '.,;:!?-–—\'\"()[]{}':
            result.append(ch)  # Keep punctuation
        elif ch.isdigit():
            result.append(ch)
        # Skip unknown characters silently

        i += 1

    return ''.join(result)


def check_diacritic_coverage(text):
    """Check what percentage of vowels have tone marks."""
    vowels = 'aeiouẹọAEIOUẸỌ'
    text_nfd = unicodedata.normalize('NFD', text)
    total_vowels = 0
    marked_vowels = 0
    i = 0
    while i < len(text_nfd):
        ch = text_nfd[i]
        if ch.lower() in vowels or ch.lower() in 'ẹọ':
            total_vowels += 1
            # Check if next char is a combining tone mark
            if i + 1 < len(text_nfd) and unicodedata.category(text_nfd[i + 1]) == 'Mn':
                marked_vowels += 1
        i += 1
    return marked_vowels / max(total_vowels, 1)


def load_transcript(path):
    """Load transcript TSV."""
    entries = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        header = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            uid = row[0].strip()
            text = row[1].strip()
            if not uid or uid.startswith('%') or uid.startswith('#'):
                continue
            entries.append({"utterance_id": uid, "text": text})
    return entries


def extract_section(utterance_id):
    """Extract section prefix: s1_body_001 → s1_body"""
    parts = utterance_id.rsplit('_', 1)
    return parts[0] if len(parts) > 1 else utterance_id


def main():
    parser = argparse.ArgumentParser(description="Prepare Yoruba text for TTS")
    parser.add_argument("--transcript", type=str, default="data/raw/transcript.tsv")
    parser.add_argument("--speakers", type=str, default="data/raw/speakers.json")
    parser.add_argument("--output", type=str, default="data/processed/metadata.csv")
    parser.add_argument("--audio_dir", type=str, default="data/processed/audio_24k",
                        help="Processed audio directory (for verifying file existence)")
    args = parser.parse_args()

    entries = load_transcript(args.transcript)
    print(f"Loaded {len(entries)} utterances")

    # Load speakers
    speakers_data = {"speakers": []}
    speakers_path = Path(args.speakers)
    if speakers_path.exists():
        with open(speakers_path) as f:
            speakers_data = json.load(f)
    speaker_ids = [s["id"] for s in speakers_data.get("speakers", [])]
    print(f"Speakers: {speaker_ids or '(none configured yet)'}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    audio_dir = Path(args.audio_dir)

    fields = ["utterance_id", "speaker_id", "section", "text", "ipa",
              "tone_coverage", "char_count", "audio_path"]

    results = []
    sections_seen = set()

    for entry in entries:
        uid = entry["utterance_id"]
        text = entry["text"]
        section = extract_section(uid)
        sections_seen.add(section)

        ipa = yoruba_to_ipa(text)
        tone_cov = check_diacritic_coverage(text)

        # For each speaker, create a row
        # If no speakers configured yet, create a placeholder
        spk_list = speaker_ids if speaker_ids else ["_placeholder"]

        for spk in spk_list:
            audio_path = f"{spk}/{uid}.wav"
            exists = (audio_dir / audio_path).exists() if audio_dir.exists() else False

            results.append({
                "utterance_id": uid,
                "speaker_id": spk if spk != "_placeholder" else "",
                "section": section,
                "text": text,
                "ipa": ipa,
                "tone_coverage": round(tone_cov, 3),
                "char_count": len(text),
                "audio_path": audio_path if exists else f"(pending) {audio_path}",
            })

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="|")
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'='*50}")
    print(f"TEXT PREPARATION REPORT")
    print(f"{'='*50}")
    print(f"Utterances:    {len(entries)}")
    print(f"Sections:      {len(sections_seen)}")
    print(f"  Sections:    {', '.join(sorted(sections_seen))}")
    print(f"Rows (×spk):   {len(results)}")
    print(f"\nSample IPA conversions:")
    for entry in entries[:5]:
        ipa = yoruba_to_ipa(entry["text"])
        print(f"  {entry['text']}")
        print(f"  → {ipa}\n")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()

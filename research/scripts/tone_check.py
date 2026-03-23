#!/usr/bin/env python3
"""
tone_check.py
Cross-references your diacritized transcript against iranlowo's ADR model.
Flags disagreements for human review.

Usage:
    python scripts/tone_check.py \
        --transcript data/raw/transcript.tsv \
        --output data/quality/tone_flags.csv

Requirements:
    pip install iranlowo
"""

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path
import iranlowo.adr as adr

try:
    import iranlowo.adr as adr
    HAS_IRANLOWO = True
except ImportError:
    HAS_IRANLOWO = False
    print("WARNING: iranlowo not installed. pip install iranlowo")
    print("Running in dry-run mode (structure check only)\n")


# ── Diacritic stripping ──

YORUBA_TONE_CHARS = set("àáèéẹ̀ẹ́ìíòóọ̀ọ́ùúÀÁÈÉẸ̀Ẹ́ÌÍÒÓỌ̀Ọ́ÙÚ")

def strip_diacritics(text):
    """Remove all tone marks and underdots, returning plain ASCII-ish Yoruba."""
    # Decompose unicode: é → e + combining acute
    decomposed = unicodedata.normalize('NFD', text)
    # Remove combining marks (category M)
    stripped = ''.join(c for c in decomposed if unicodedata.category(c) != 'Mn')
    # Handle underdot: ẹ/ọ/ṣ remain as composed after NFD, need manual mapping
    stripped = stripped.replace('ẹ', 'e').replace('Ẹ', 'E')
    stripped = stripped.replace('ọ', 'o').replace('Ọ', 'O')
    stripped = stripped.replace('ṣ', 's').replace('Ṣ', 'S')
    return stripped


def normalize_for_compare(text):
    """Normalize text for comparison: lowercase, collapse whitespace."""
    text = unicodedata.normalize('NFC', text.strip().lower())
    text = re.sub(r'\s+', ' ', text)
    return text


def word_level_diff(original, restored):
    """Compare two diacritized strings word by word. Return list of disagreements."""
    orig_words = original.split()
    rest_words = restored.split()
    diffs = []

    # Align by position (simple; both should have same word count)
    max_len = max(len(orig_words), len(rest_words))
    for i in range(max_len):
        ow = normalize_for_compare(orig_words[i]) if i < len(orig_words) else "<MISSING>"
        rw = normalize_for_compare(rest_words[i]) if i < len(rest_words) else "<MISSING>"
        if ow != rw:
            orig_display = orig_words[i] if i < len(orig_words) else "<MISSING>"
            rest_display = rest_words[i] if i < len(rest_words) else "<MISSING>"
            diffs.append({
                "position": i,
                "original": orig_display,
                "restored": rest_display,
            })
    return diffs


def load_transcript(path):
    """Load transcript TSV: utterance_id\ttext"""
    entries = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        header = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            uid = row[0].strip()
            text = row[1].strip()
            if not uid or not text or uid.startswith('%') or uid.startswith('#'):
                continue
            entries.append({"utterance_id": uid, "text": text})
    return entries


def main():
    parser = argparse.ArgumentParser(description="Cross-check Yoruba tone marks")
    parser.add_argument("--transcript", type=str, default="data/raw/transcript.tsv")
    parser.add_argument("--output", type=str, default="data/quality/tone_flags.csv")
    parser.add_argument("--skip_prefixes", type=str, default="s1_calib",
                        help="Comma-separated section prefixes to skip (e.g. calibration)")
    args = parser.parse_args()

    entries = load_transcript(args.transcript)
    skip = set(args.skip_prefixes.split(",")) if args.skip_prefixes else set()

    print(f"Loaded {len(entries)} utterances from {args.transcript}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fields = ["utterance_id", "status", "original_text", "restored_text",
              "diff_count", "diff_details"]
    results = []
    flagged = 0
    errors = 0

    for i, entry in enumerate(entries):
        uid = entry["utterance_id"]

        # Skip calibration / non-text sections
        section = "_".join(uid.split("_")[:-1])  # e.g. s1_calib from s1_calib_001
        if any(section.startswith(s) for s in skip):
            results.append({
                "utterance_id": uid, "status": "SKIPPED",
                "original_text": entry["text"], "restored_text": "",
                "diff_count": 0, "diff_details": ""
            })
            continue

        original = entry["text"]

        if not HAS_IRANLOWO:
            results.append({
                "utterance_id": uid, "status": "DRY_RUN",
                "original_text": original, "restored_text": "",
                "diff_count": 0, "diff_details": ""
            })
            continue

        # Strip diacritics, then restore with iranlowo
        try:
            plain = strip_diacritics(original)
            restored = adr.diacritize_text(plain)

            diffs = word_level_diff(original, restored)

            if diffs:
                flagged += 1
                details = "; ".join(
                    f"[{d['position']}] {d['original']}→{d['restored']}"
                    for d in diffs
                )
                status = "FLAG"
            else:
                details = ""
                status = "OK"

            results.append({
                "utterance_id": uid,
                "status": status,
                "original_text": original,
                "restored_text": restored,
                "diff_count": len(diffs),
                "diff_details": details,
            })

        except Exception as e:
            errors += 1
            results.append({
                "utterance_id": uid, "status": f"ERROR:{e}",
                "original_text": original, "restored_text": "",
                "diff_count": 0, "diff_details": ""
            })

        if (i + 1) % 50 == 0 or (i + 1) == len(entries):
            print(f"  [{i+1}/{len(entries)}] checked ({flagged} flagged)")

    # Write CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    # Summary
    total = len(results)
    ok = sum(1 for r in results if r["status"] == "OK")
    skipped = sum(1 for r in results if r["status"] == "SKIPPED")

    print(f"\n{'='*50}")
    print(f"TONE CHECK REPORT")
    print(f"{'='*50}")
    print(f"Total utterances:  {total}")
    print(f"Clean (OK):        {ok}")
    print(f"Flagged for review:{flagged}")
    print(f"Errors:            {errors}")
    print(f"Skipped:           {skipped}")
    print(f"\nFlags saved to: {output_path}")
    if flagged:
        print(f"\n→ Review the FLAG rows in {output_path}")
        print(f"  Each flag shows: [word_position] your_version → iranlowo_version")
        print(f"  YOUR version may be correct — iranlowo is ~95% accurate.")
        print(f"  Use this as a guide, not gospel.")


if __name__ == "__main__":
    main()

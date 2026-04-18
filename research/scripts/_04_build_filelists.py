#!/usr/bin/env python3
"""
_04_build_filelists.py
Generates train/val/test splits for StyleTTS2, stratified by section and speaker.

Usage:
    python scripts/_04_build_filelists.py \
        --metadata data/processed/metadata.csv \
        --audio_dir data/processed/audio_24k \
        --output_dir data/processed \
        --val_ratio 0.05 --test_ratio 0.05
"""

# NOTE: Ensure that the calib section ends up in the training set
#       Ensure random selections are seeded, so they can be replicated on different servers with same structure 

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path


def load_metadata(path):
    """Load pipe-delimited metadata CSV."""
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Build StyleTTS2 filelists")
    parser.add_argument("--metadata", type=str, default="data/processed/metadata.csv")
    parser.add_argument("--audio_dir", type=str, default="data/processed/audio_24k")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--test_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    audio_dir = Path(args.audio_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_metadata(args.metadata)
    print(f"Loaded {len(rows)} rows from metadata")

    # Filter to rows with existing audio
    available = []
    missing = 0
    for row in rows:
        audio_path = row.get("audio_path", "")
        if audio_path.startswith("(pending)"):
            missing += 1
            continue
        full_path = audio_dir / audio_path
        if full_path.exists():
            available.append(row)
        else:
            missing += 1

    print(f"Available audio: {len(available)}, Missing: {missing}")

    if not available:
        print("No audio files found. Generating placeholder filelists from metadata...")
        available = [r for r in rows if not r.get("audio_path", "").startswith("(pending)")]
        if not available:
            available = rows  # Use all as placeholders

    # Group by section for stratified splitting
    by_section = defaultdict(list)
    for row in available:
        section = row.get("section", "unknown")
        by_section[section].append(row)

    train, val, test = [], [], []

    for section, section_rows in sorted(by_section.items()):
        # Group by utterance_id within section (all speakers for same utterance go together)
        by_utterance = defaultdict(list)
        for row in section_rows:
            by_utterance[row["utterance_id"]].append(row)

        utterance_ids = sorted(by_utterance.keys())
        random.shuffle(utterance_ids)

        n = len(utterance_ids)
        n_test = max(1, int(n * args.test_ratio))
        n_val = max(1, int(n * args.val_ratio))

        test_ids = utterance_ids[:n_test]
        val_ids = utterance_ids[n_test:n_test + n_val]
        train_ids = utterance_ids[n_test + n_val:]

        for uid in train_ids:
            train.extend(by_utterance[uid])
        for uid in val_ids:
            val.extend(by_utterance[uid])
        for uid in test_ids:
            test.extend(by_utterance[uid])

    # Write filelists in StyleTTS2 format: path|speaker|text
    def write_filelist(rows, path):
        with open(path, 'w', encoding='utf-8') as f:
            for row in rows:
                audio_path = row.get("audio_path", "")
                speaker = row.get("speaker_id", "")
                text = row.get("text", "")
                f.write(f"{audio_path}|{speaker}|{text}\n")

    write_filelist(train, output_dir / "train.txt")
    write_filelist(val, output_dir / "val.txt")
    write_filelist(test, output_dir / "test.txt")

    # Summary
    print(f"\n{'='*50}")
    print(f"FILELIST SPLIT REPORT")
    print(f"{'='*50}")
    print(f"Train: {len(train)} rows")
    print(f"Val:   {len(val)} rows")
    print(f"Test:  {len(test)} rows")
    print(f"\nBy section:")
    for section in sorted(by_section.keys()):
        n = len(by_section[section])
        print(f"  {section}: {n} rows")
    print(f"\nFiles written to {output_dir}/{{train,val,test}}.txt")

    # Speaker distribution
    speakers = set(r.get("speaker_id", "") for r in available)
    print(f"\nSpeakers: {sorted(speakers)}")


if __name__ == "__main__":
    main()

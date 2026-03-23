#!/usr/bin/env python3
"""
prepare_plbert_corpus.py
Collects Yoruba text from public sources for PL-BERT training.

Usage:
    python scripts/prepare_plbert_corpus.py \
        --output_dir plbert/corpus \
        --transcript data/raw/transcript.tsv

Requirements:
    pip install requests beautifulsoup4 tqdm
"""

import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(x, **kw): return x


# ── Text cleaning ──

def clean_text(text):
    """Clean scraped text: remove HTML artifacts, normalize whitespace."""
    # Remove common wiki markup leftovers
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\[(?:https?://[^\]]*)\]', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'={2,}.*?={2,}', '', text)  # Section headers
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def is_yoruba_sentence(text):
    """Basic heuristic: contains Yoruba-specific characters."""
    yoruba_chars = set('ẹọṣẸỌṢàáèéìíòóùúÀÁÈÉÌÍÒÓÙÚ')
    has_yoruba = any(c in yoruba_chars for c in text)
    # Skip very short or very long lines
    word_count = len(text.split())
    return has_yoruba and 3 <= word_count <= 100


def split_sentences(text):
    """Split text into sentences on . ! ? and newlines."""
    # Split on sentence-ending punctuation
    parts = re.split(r'(?<=[.!?])\s+', text)
    sentences = []
    for p in parts:
        for line in p.split('\n'):
            line = line.strip()
            if line:
                sentences.append(line)
    return sentences


def fetch_nigervolta_corpus():
    pass

# ── Merge all sources ──

def merge_corpus(output_dir):
    """Merge all source files into one combined corpus."""
    combined_file = output_dir / "yoruba_combined.txt"
    all_sentences = set()

    for txt_file in sorted(output_dir.glob("*.txt")):
        if txt_file.name == "yoruba_combined.txt":
            continue
        with open(txt_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    all_sentences.add(line)

    sorted_sents = sorted(all_sentences)
    with open(combined_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(sorted_sents))

    total_words = sum(len(s.split()) for s in sorted_sents)
    print(f"\nCombined corpus: {len(sorted_sents)} sentences, ~{total_words:,} words")
    print(f"  → {combined_file}")

    # Estimate tokens (rough: 1.3 tokens per word for Yoruba)
    est_tokens = int(total_words * 1.3)
    print(f"  Estimated tokens: ~{est_tokens:,}")
    if est_tokens < 1_000_000:
        print(f"  ⚠ This is below the recommended 5M+ tokens for PL-BERT.")
        print(f"    Consider adding more sources (BBC Yoruba, JW.org, etc.)")
    else:
        print(f"  ✓ Should be sufficient for PL-BERT training.")

    return len(sorted_sents)


def main():
    parser = argparse.ArgumentParser(description="Collect Yoruba text for PL-BERT")
    parser.add_argument("--output_dir", type=str, default="plbert/corpus")
    parser.add_argument("--transcript", type=str, default="data/raw/transcript.tsv")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'='*50}")
    print(f"YORUBA PL-BERT CORPUS BUILDER")
    print(f"{'='*50}\n")

    total = 0

    # Source 1: Niger-Volta
    print()
    total += fetch_nigervolta_corpus(output_dir)

    # Source 2: Own transcript
    print()
    transcript_path = Path(args.transcript)
    if transcript_path.exists():
        total += extract_from_transcript(transcript_path, output_dir)
    else:
        print(f"Transcript not found at {transcript_path}, skipping")

    # Merge
    print()
    merge_corpus(output_dir)

    print(f"\n{'='*50}")
    print(f"ADDITIONAL SOURCES (manual download):")
    print(f"{'='*50}")
    print(f"  BBC Yoruba:     https://www.bbc.com/yoruba")
    print(f"  Global Voices:  https://yo.globalvoices.org/")
    print(f"  JW.org:         https://www.jw.org/yo/")
    print(f"  Yoruba blog:    https://www.theyorubablog.com/")
    print(f"\n  Save scraped text as .txt files in {output_dir}/")
    print(f"  Then re-run this script to merge everything.")


if __name__ == "__main__":
    main()

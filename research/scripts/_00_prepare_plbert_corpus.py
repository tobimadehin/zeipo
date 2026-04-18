#!/usr/bin/env python3
"""
_00_prepare_plbert_corpus.py 
Assemble & clean Yorùbá corpus for PL-BERT training.

Sources:
  1. Yankari (acflp/YANKARI, Apache-2.0)     — ~408K lines, ~30M tokens
  2. ÌròyìnSpeech asr_20k.txt (CC-BY-4.0)   — ~20K lines, high-purity anchor
  3. Project transcript.tsv (own work)        — ~4K lines, optional

Pipeline:
  Load → NFC normalize → strip junk → English filter → diacritic density
  scoring → ADR on medium bucket → tag sources → deduplicate → sentence
  split → write corpus.txt + stats

Usage:
  python _00_prepare_plbert_corpus.py [--data-dir data/plbert]
  python _00_prepare_plbert_corpus.py --skip-adr        # fast run, HIGH bucket only
  python _00_prepare_plbert_corpus.py --max-adr 5000    # cap ADR for testing

Requires:
  pip install datasets
  pip install iranlowo six   # only if running ADR (no --skip-adr)

Outputs:
  <data-dir>/corpus.txt          — one sentence per line
  <data-dir>/corpus_stats.json   — detailed counts
  <data-dir>/sources/            — cached raw downloads
"""

import argparse
import json
import logging
import re
import sys
import time
import unicodedata
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_adr_module = None

def get_adr():
    """Lazy-load iranlowo ADR module."""
    global _adr_module
    if _adr_module is None:
        try:
            import iranlowo.adr as adr
            _adr_module = adr
        except ImportError:
            log.error("ADR requires: pip install iranlowo six")
            sys.exit(1)
    return _adr_module

IROYINSPEECH_URL = (
    "https://raw.githubusercontent.com/Niger-Volta-LTI/yoruba-voice/"
    "main/metadata/compute_overlap/asr_20k.txt"
)

# English stopwords for filtering pure-English lines.
# Intentionally common function words unlikely to appear in Yorùbá.
ENGLISH_STOPWORDS = {
    "the", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did",
    "will", "would", "could", "should", "shall", "might",
    "can", "may",
    "with", "from", "into", "about", "between", "during",
    "after", "before", "above", "below",
    "this", "that", "these", "those",
    "which", "where", "when", "what", "how", "who", "whom",
    "their", "there", "than", "then",
    "other", "also", "more", "most",
    "not", "but", "and", "for",
}

# Yorùbá characters that CAN carry diacritics (tones or dot-below).
# Used to compute diacritic density.
_DIACRITIZABLE = set("aeiouAEIOUsSnN")

# Combining marks used in Yorùbá orthography.
_YORUBA_COMBINING = {
    "\u0300",  # grave accent (low tone)
    "\u0301",  # acute accent (high tone)
    "\u0304",  # macron (sometimes mid tone)
    "\u0323",  # dot below (ẹ, ọ, ṣ)
    "\u0329",  # vertical line below (syllabic nasal)
}

# URL pattern
_URL_RE = re.compile(r"https?://\S+")

# Emoji / non-Latin non-whitespace junk
_JUNK_CHAR_RE = re.compile(
    r"[\U00010000-\U0010FFFF]"  # supplementary plane (emoji, symbols)
    r"|[\u2600-\u27BF]"         # misc symbols, dingbats
    r"|[\uFE00-\uFE0F]"         # variation selectors
    r"|[\u200B-\u200D]"         # zero-width chars
)


def normalize_line(text: str) -> str:
    """NFC normalize, collapse multi-spaces (fixes mid-word corruption), strip."""
    text = unicodedata.normalize("NFC", text)
    # Collapse runs of whitespace to single space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_junk_chars(text: str) -> str:
    """Remove URLs, emoji, and non-text characters."""
    text = _URL_RE.sub("", text)
    text = _JUNK_CHAR_RE.sub("", text)
    # Remove stray pipe separators (common in scraped tables)
    text = re.sub(r"\|", " ", text)
    return text.strip()


def count_tokens(text: str) -> int:
    """Whitespace token count."""
    return len(text.split())


def count_english_stopwords(text: str) -> int:
    """Count English stopwords (whole-word, case-insensitive)."""
    words = text.lower().split()
    return sum(1 for w in words if w in ENGLISH_STOPWORDS)


def diacritic_density(text: str) -> float:
    """Compute ratio of diacritized chars to diacritizable chars.

    Decomposes to NFD and checks if base characters that could carry
    Yorùbá diacritics actually do.
    """
    nfd = unicodedata.normalize("NFD", text)
    diacritizable_count = 0
    diacritized_count = 0
    i = 0
    while i < len(nfd):
        ch = nfd[i]
        if ch in _DIACRITIZABLE:
            diacritizable_count += 1
            # Check if next char(s) are combining marks
            j = i + 1
            has_mark = False
            while j < len(nfd) and unicodedata.category(nfd[j]) == "Mn":
                if nfd[j] in _YORUBA_COMBINING:
                    has_mark = True
                j += 1
            if has_mark:
                diacritized_count += 1
            i = j
        else:
            i += 1

    if diacritizable_count == 0:
        return 0.0
    return diacritized_count / diacritizable_count


def sentence_split(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def deduplicate(sentences: list[str]) -> list[str]:
    """Exact deduplication (case-insensitive), preserving insertion order."""
    seen: set[str] = set()
    unique: list[str] = []
    for s in sentences:
        key = s.lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    dupes = len(sentences) - len(unique)
    log.info("Deduplication: %d removed, %d unique", dupes, len(unique))
    return unique


def diacritize_safe(text: str) -> tuple[str, bool]:
    """Run ADR with error handling. Returns (result, success)."""
    text = text.strip()
    if not text:
        return text, True
    try:
        adr = get_adr()
        result = adr.diacritize_text(text)
        if isinstance(result, str):
            result = result.strip().strip("'\"")
        return normalize_line(result), True
    except Exception:
        return text, False


def load_yankari(cache_dir: Path) -> list[str]:
    """Load Yankari from HuggingFace, return raw lines."""
    cache_file = cache_dir / "yankari_raw.txt"
    if cache_file.exists():
        log.info("Yankari cache found (%s)", cache_file)
        return cache_file.read_text(encoding="utf-8").splitlines()

    log.info("Loading Yankari from HuggingFace (acflp/YANKARI)...")
    try:
        from datasets import load_dataset
    except ImportError:
        log.error("Missing 'datasets' library. Install: pip install datasets")
        sys.exit(1)

    try:
        ds = load_dataset("acflp/YANKARI", split="train")
    except Exception as e:
        log.error(
            "Failed to load Yankari. Have you been granted access?\n"
            "  Request at: https://huggingface.co/datasets/acflp/YANKARI\n"
            "  Then: huggingface-cli login\n"
            "  Error: %s", e,
        )
        sys.exit(1)

    # Auto-detect text column
    text_col = None
    for candidate in ["text", "content", "document", "sentence"]:
        if candidate in ds.column_names:
            text_col = candidate
            break
    if text_col is None:
        for col in ds.column_names:
            if isinstance(ds[0][col], str) and len(ds[0][col]) > 20:
                text_col = col
                break
    if text_col is None:
        log.error("No text column found. Columns: %s", ds.column_names)
        sys.exit(1)

    log.info("Using column '%s' (%d documents)", text_col, len(ds))
    lines = []
    for row in ds:
        raw = row[text_col]
        if raw and isinstance(raw, str):
            lines.append(raw.strip())

    cache_file.write_text("\n".join(lines), encoding="utf-8")
    log.info("Yankari: %d raw lines cached", len(lines))
    return lines


def load_iroyinspeech(cache_dir: Path) -> list[str]:
    """Download ÌròyìnSpeech asr_20k.txt."""
    cache_file = cache_dir / "iroyinspeech_raw.txt"
    if cache_file.exists():
        log.info("ÌròyìnSpeech cache found (%s)", cache_file)
        return cache_file.read_text(encoding="utf-8").splitlines()

    log.info("Downloading ÌròyìnSpeech asr_20k.txt...")
    try:
        import urllib.request
        resp = urllib.request.urlopen(IROYINSPEECH_URL)
        raw = resp.read().decode("utf-8")
    except Exception as e:
        log.error("Failed to download ÌròyìnSpeech: %s", e)
        return []

    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    cache_file.write_text("\n".join(lines), encoding="utf-8")
    log.info("ÌròyìnSpeech: %d raw lines cached", len(lines))
    return lines


def load_transcript(path: Path) -> list[str]:
    """Load project transcript.tsv."""
    if not path.exists():
        log.info("No transcript at %s — skipping.", path)
        return []

    lines = []
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "\t" in line:
                parts = line.split("\t", maxsplit=1)
            elif "|" in line:
                parts = [p.strip() for p in line.split("|")]
            else:
                continue
            if len(parts) < 2:
                continue
            uid, text = parts[0].strip(), parts[1].strip()
            if "_calib_" in uid:
                skipped += 1
                continue
            text = re.sub(r"\[.*?\]", "", text).strip()
            if text:
                lines.append(text)

    log.info("Transcript: %d lines, %d calibration skipped", len(lines), skipped)
    return lines


def clean_and_classify(
    raw_lines: list[str],
    source_tag: str,
) -> tuple[list[dict], dict]:
    """Steps 2-5: normalize, strip junk, sentence split, English filter,
    diacritic density.

    Sentence splitting happens BEFORE length filtering so that full documents
    (e.g. Yankari articles) are broken into individual sentences first.

    Returns:
      classified: list of {text, source, bucket} dicts
      drop_stats: counts of dropped lines by reason
    """
    classified: list[dict] = []
    drops = {
        "empty": 0,
        "too_short": 0,
        "too_long": 0,
        "low_alpha": 0,
        "english": 0,
        "low_diacritic": 0,
    }

    for raw in raw_lines:
        text = normalize_line(raw)
        text = strip_junk_chars(text)
        text = normalize_line(text)  # re-collapse after stripping

        if not text:
            drops["empty"] += 1
            continue

        # Sentence-split BEFORE length filter — split long essays to sentences
        sentences = sentence_split(text)
        if not sentences:
            # No sentence-ending punctuation — treat whole text as one unit
            sentences = [text]

        for sent in sentences:
            sent = normalize_line(sent)
            if not sent:
                drops["empty"] += 1
                continue

            tokens = count_tokens(sent)
            if tokens < 3:
                drops["too_short"] += 1
                continue
            if tokens > 150:
                drops["too_long"] += 1
                continue

            alpha_ratio = sum(c.isalpha() for c in sent) / max(len(sent), 1)
            if alpha_ratio < 0.5:
                drops["low_alpha"] += 1
                continue

            # Step 4: English filter
            eng_count = count_english_stopwords(sent)
            density = diacritic_density(sent)

            if eng_count >= 4 and density < 0.1:
                drops["english"] += 1
                continue

            # Step 5: Diacritic density buckets
            if density >= 0.4:
                bucket = "HIGH"
            elif density >= 0.1:
                bucket = "MEDIUM"
            else:
                # Low density — undiacritized text teaches wrong representations.
                drops["low_diacritic"] += 1
                continue

            classified.append({"text": sent, "source": source_tag, "bucket": bucket})

    return classified, drops


def run_adr_on_medium(
    classified: list[dict],
    max_adr: int | None = None,
) -> tuple[list[dict], dict]:
    """Step 6: Run iranlowo ADR on MEDIUM-bucket lines.

    Returns updated classified list and ADR stats.
    """
    medium_indices = [i for i, r in enumerate(classified) if r["bucket"] == "MEDIUM"]
    if max_adr is not None:
        medium_indices = medium_indices[:max_adr]

    total = len(medium_indices)
    if total == 0:
        log.info("No MEDIUM-bucket lines to restore.")
        return classified, {"attempted": 0, "success": 0, "failed": 0}

    log.info("Running ADR on %d MEDIUM-bucket lines...", total)
    success = 0
    failed = 0
    t0 = time.time()

    for count, idx in enumerate(medium_indices):
        text = classified[idx]["text"]
        restored, ok = diacritize_safe(text)
        if ok:
            classified[idx]["text"] = restored
            classified[idx]["bucket"] = "MEDIUM_RESTORED"
            success += 1
        else:
            # ADR failed — drop this line
            classified[idx]["bucket"] = "ADR_FAILED"
            failed += 1

        if (count + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (count + 1) / elapsed
            log.info(
                "  ADR: %d / %d (%.1f/sec) — %d ok, %d failed",
                count + 1, total, rate, success, failed,
            )

    elapsed = time.time() - t0
    log.info("ADR done: %d success, %d failed in %.1fs", success, failed, elapsed)

    # Remove ADR failures
    classified = [r for r in classified if r["bucket"] != "ADR_FAILED"]

    return classified, {"attempted": total, "success": success, "failed": failed}


def main():
    parser = argparse.ArgumentParser(
        description="Assemble & clean Yorùbá PL-BERT corpus."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/plbert"),
        help="Output directory (default: data/plbert)",
    )
    parser.add_argument(
        "--transcript", type=Path, default=Path("data/raw/transcript.tsv"),
        help="Path to project transcript.tsv",
    )
    parser.add_argument(
        "--no-iroyinspeech", action="store_true",
        help="Skip ÌròyìnSpeech download",
    )
    parser.add_argument(
        "--no-transcript", action="store_true",
        help="Skip project transcript",
    )
    parser.add_argument(
        "--skip-adr", action="store_true",
        help="Skip ADR step (fast run, HIGH bucket only)",
    )
    parser.add_argument(
        "--max-adr", type=int, default=None,
        help="Max lines to ADR (for testing)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    cache_dir = data_dir / "sources"
    cache_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", data_dir)

    all_raw: list[tuple[str, list[str]]] = []  

    if not args.no_iroyinspeech:
        iroyinspeech = load_iroyinspeech(cache_dir)
        if iroyinspeech:
            all_raw.append(("iroyinspeech", iroyinspeech))

    if not args.no_transcript:
        transcript = load_transcript(args.transcript.resolve())
        if transcript:
            all_raw.append(("transcript", transcript))

    # Yankari loaded last
    yankari = load_yankari(cache_dir)
    all_raw.append(("yankari", yankari))

    all_classified: list[dict] = []
    source_stats: dict[str, dict] = {}
    total_drop_stats: dict[str, int] = {}

    for source_tag, lines in all_raw:
        log.info("Cleaning '%s' (%d raw lines)...", source_tag, len(lines))
        classified, drops = clean_and_classify(lines, source_tag)
        all_classified.extend(classified)

        buckets = {}
        for r in classified:
            buckets[r["bucket"]] = buckets.get(r["bucket"], 0) + 1

        source_stats[source_tag] = {
            "raw_lines": len(lines),
            "kept": len(classified),
            "dropped": sum(drops.values()),
            "drops": drops,
            "buckets": buckets,
        }
        for k, v in drops.items():
            total_drop_stats[k] = total_drop_stats.get(k, 0) + v

        log.info(
            "  %s: %d → %d kept (dropped: %s) buckets: %s",
            source_tag, len(lines), len(classified), drops, buckets,
        )

    high_count = sum(1 for r in all_classified if r["bucket"] == "HIGH")
    med_count = sum(1 for r in all_classified if r["bucket"] == "MEDIUM")
    log.info("After cleaning: %d total (%d HIGH, %d MEDIUM)", len(all_classified), high_count, med_count)

    adr_stats = {"attempted": 0, "success": 0, "failed": 0, "skipped": False}
    if args.skip_adr:
        log.info("--skip-adr: dropping %d MEDIUM-bucket lines", med_count)
        all_classified = [r for r in all_classified if r["bucket"] == "HIGH"]
        adr_stats["skipped"] = True
    else:
        all_classified, adr_stats = run_adr_on_medium(all_classified, args.max_adr)

    texts_with_source = [(r["text"], r["source"]) for r in all_classified]
    # Dedup on text only, keeping first occurrence (ÌròyìnSpeech wins)
    seen: set[str] = set()
    deduped: list[str] = []
    dedup_source_counts: dict[str, int] = {}
    dupes = 0
    for text, source in texts_with_source:
        key = text.lower().strip()
        if key not in seen:
            seen.add(key)
            deduped.append(text)
            dedup_source_counts[source] = dedup_source_counts.get(source, 0) + 1
        else:
            dupes += 1
    log.info("Deduplication: %d removed, %d unique", dupes, len(deduped))

    sentences = deduped

    total_tokens = sum(count_tokens(s) for s in sentences)
    log.info("Final corpus: %d sentences, %d tokens", len(sentences), total_tokens)

    corpus_path = data_dir / "corpus.txt"
    corpus_path.write_text("\n".join(sentences), encoding="utf-8")
    log.info("Wrote %s", corpus_path)

    stats = {
        "total_sentences": len(sentences),
        "total_tokens": total_tokens,
        "duplicates_removed": dupes,
        "sources": source_stats,
        "source_contribution": dedup_source_counts,
        "total_drops": total_drop_stats,
        "adr": adr_stats,
    }
    stats_path = data_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Wrote %s", stats_path)

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("PL-BERT CORPUS SUMMARY")
    print("=" * 60)
    print(f"  Total sentences : {len(sentences):,}")
    print(f"  Total tokens    : {total_tokens:,}")
    print(f"  Output          : {corpus_path}")
    print()
    for src, count in dedup_source_counts.items():
        print(f"  {src:20s}  {count:>8,} lines kept")
    print()
    print(f"  Drops: {total_drop_stats}")
    if not adr_stats.get("skipped"):
        print(f"  ADR: {adr_stats['success']} restored, {adr_stats['failed']} failed")
    else:
        print("  ADR: skipped (--skip-adr)")
    print("=" * 60)


if __name__ == "__main__":
    main()
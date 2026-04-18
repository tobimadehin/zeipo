#!/usr/bin/env python3
"""
fetch_waxal.py  
Download WAXAL Yorùbá TTS data from HuggingFace.

Source: google/WaxalNLP, config "yor_tts"

Usage:
  python fetch_waxal.py \
    --data-dir data/waxal
"""

import argparse
import io
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def save_wav(path: Path, audio_array: np.ndarray, sample_rate: int) -> None:
    """Write a numpy audio array to WAV."""
    import soundfile as sf
    sf.write(str(path), audio_array, sample_rate, subtype="PCM_16")


def main():
    parser = argparse.ArgumentParser(
        description="Download WAXAL Yorùbá TTS data from HuggingFace."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/waxal"),
        help="Output directory (default: data/waxal)",
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "validation", "test"],
        help="Splits to download (default: all three)",
    )
    parser.add_argument(
        "--skip-audio", action="store_true",
        help="Only generate transcript + speakers.json, skip WAV export",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    log.info("Output directory: %s", data_dir)

    # ---- Load dependencies ----
    try:
        from datasets import load_dataset, Audio
    except ImportError:
        log.error("Missing 'datasets' library. Install: pip install datasets soundfile")
        sys.exit(1)

    if not args.skip_audio:
        try:
            import soundfile as sf  # noqa: F401
        except ImportError:
            log.error("Missing 'soundfile' library. Install: pip install soundfile")
            sys.exit(1)

    # ---- Load dataset ----
    log.info("Loading google/WaxalNLP config=yor_tts ...")
    ds = load_dataset("google/WaxalNLP", "yor_tts")

    # Disable torchcodec — decode manually via soundfile
    for split_name in ds:
        ds[split_name] = ds[split_name].cast_column("audio", Audio(decode=False))

    # ---- Process each split ----
    transcript_rows: list[dict] = []
    speaker_info: dict[str, dict] = defaultdict(lambda: {
        "count": 0, "duration_s": 0.0, "gender": "",
    })
    total_duration = 0.0
    total_files = 0
    errors = 0

    for split_name in args.splits:
        if split_name not in ds:
            log.warning("Split '%s' not found. Available: %s", split_name, list(ds.keys()))
            continue

        split = ds[split_name]
        log.info("Processing split '%s' (%d examples)...", split_name, len(split))

        for i, row in enumerate(split):
            uid = row["id"]
            speaker_id = str(row.get("speaker_id", "unknown"))
            gender = (row.get("gender", "") or "").strip().lower()
            text = (row.get("text", "") or "").strip()
            audio_data = row.get("audio")

            if audio_data is None:
                log.warning("No audio for %s — skipping", uid)
                errors += 1
                continue

            # Decode audio manually via soundfile (bypasses torchcodec)
            try:
                import soundfile as sf
                audio_bytes = audio_data["bytes"]
                audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
            except Exception as e:
                log.error("Failed to decode audio for %s: %s", uid, e)
                errors += 1
                continue

            # Mono
            if audio_array.ndim > 1:
                audio_array = audio_array.mean(axis=1)

            duration = len(audio_array) / sample_rate
            total_duration += duration
            total_files += 1

            # Track speaker info
            speaker_info[speaker_id]["count"] += 1
            speaker_info[speaker_id]["duration_s"] += duration
            speaker_info[speaker_id]["gender"] = gender

            # Save WAV: audio/<speaker_id>/<utterance_id>.wav
            if not args.skip_audio:
                speaker_dir = audio_dir / speaker_id
                speaker_dir.mkdir(exist_ok=True)
                wav_path = speaker_dir / f"{uid}.wav"
                try:
                    save_wav(wav_path, np.array(audio_array, dtype=np.float32), sample_rate)
                except Exception as e:
                    log.error("Failed to save %s: %s", wav_path, e)
                    errors += 1
                    continue

            # Unified transcript row
            transcript_rows.append({
                "utterance_id": uid,
                "speaker_id": speaker_id,
                "gender": gender,
                "text": text,
            })

            if (i + 1) % 500 == 0:
                log.info("  %s: %d / %d", split_name, i + 1, len(split))

    # ---- Write transcript.tsv (unified format) ----
    transcript_path = data_dir / "transcript.tsv"
    lines = ["utterance_id\tspeaker_id\tgender\ttext"]
    for row in transcript_rows:
        lines.append(
            f"{row['utterance_id']}\t{row['speaker_id']}\t{row['gender']}\t{row['text']}"
        )
    transcript_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote %s (%d rows)", transcript_path, len(transcript_rows))

    # ---- Write speakers.json (unified format) ----
    speakers_list = []
    for sid in sorted(speaker_info.keys(), key=lambda x: int(x) if x.isdigit() else x):
        info = speaker_info[sid]
        speakers_list.append({
            "id": sid,
            "gender": info["gender"],
            "notes": f"WAXAL speaker, {info['count']} utterances, "
                     f"{info['duration_s']/3600:.2f}h",
        })

    speakers_json = {"speakers": speakers_list}
    speakers_path = data_dir / "speakers.json"
    speakers_path.write_text(
        json.dumps(speakers_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("Wrote %s", speakers_path)

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("WAXAL YORÙBÁ TTS — DOWNLOAD SUMMARY")
    print("=" * 60)
    print(f"  Total files    : {total_files:,}")
    print(f"  Total duration : {total_duration/3600:.2f} hours")
    print(f"  Errors         : {errors}")
    print(f"  Speakers       : {len(speaker_info)}")
    print()
    for sid in sorted(speaker_info.keys(), key=lambda x: int(x) if x.isdigit() else x):
        info = speaker_info[sid]
        print(f"    {sid:>10s}  {info['count']:>5} files  {info['duration_s']/3600:.2f}h  {info['gender']}")
    print()
    print(f"  Transcript     : {transcript_path}")
    print(f"  Speakers       : {speakers_path}")
    if not args.skip_audio:
        print(f"  Audio          : {audio_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
    
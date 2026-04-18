#!/usr/bin/env python3
"""
_01_validate_audio.py
Validates raw audio files: checks SNR, clipping, silence ratio, duration.
Outputs a quality report CSV for review.

Usage:
    python scripts/_01_validate_audio.py \
        --audio_dir data/raw/audio \
        --output data/quality/audio_quality.csv
"""

# TODO: ensure calib sections all end up in the training set

import argparse
import csv
import sys
import numpy as np
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sys.exit("Install soundfile: pip install soundfile")


def analyze_audio(filepath):
    """Analyze a single audio file and return quality metrics."""
    try:
        data, sr = sf.read(filepath, dtype='float32')
    except Exception as e:
        return {"error": str(e)}

    # Mono mixdown if stereo
    if data.ndim > 1:
        data = data.mean(axis=1)

    duration = len(data) / sr
    if duration < 0.1:
        return {"error": "too_short", "duration_s": duration}

    # Peak and RMS
    peak = np.max(np.abs(data))
    rms = np.sqrt(np.mean(data ** 2))
    rms_db = 20 * np.log10(rms + 1e-10)

    # Clipping: samples at or near ±1.0
    clip_threshold = 0.99
    clipped_samples = np.sum(np.abs(data) >= clip_threshold)
    clip_ratio = clipped_samples / len(data)

    # Silence detection (frames below -40dB)
    frame_size = int(sr * 0.02)  # 20ms frames
    n_frames = len(data) // frame_size
    silent_frames = 0
    for i in range(n_frames):
        frame = data[i * frame_size : (i + 1) * frame_size]
        frame_rms = np.sqrt(np.mean(frame ** 2))
        if frame_rms < 1e-4:  # ~-80dB
            silent_frames += 1
    silence_ratio = silent_frames / max(n_frames, 1)

    # SNR estimate: signal RMS vs bottom 5th percentile RMS (noise floor)
    frame_rms_list = []
    for i in range(n_frames):
        frame = data[i * frame_size : (i + 1) * frame_size]
        frame_rms_list.append(np.sqrt(np.mean(frame ** 2)))
    frame_rms_arr = np.array(frame_rms_list)
    noise_floor = np.percentile(frame_rms_arr[frame_rms_arr > 0], 5) if np.any(frame_rms_arr > 0) else 1e-10
    signal_level = np.percentile(frame_rms_arr, 95)
    snr_db = 20 * np.log10((signal_level + 1e-10) / (noise_floor + 1e-10))

    # DC offset
    dc_offset = abs(np.mean(data))

    return {
        "duration_s": round(duration, 3),
        "sample_rate": sr,
        "peak": round(peak, 4),
        "rms_db": round(rms_db, 1),
        "snr_db": round(snr_db, 1),
        "clip_ratio": round(clip_ratio, 6),
        "silence_ratio": round(silence_ratio, 3),
        "dc_offset": round(dc_offset, 5),
        "error": None,
    }


def flag_issues(metrics):
    """Return list of issue flags based on metrics."""
    flags = []
    if metrics.get("error"):
        return [f"ERROR:{metrics['error']}"]
    if metrics["snr_db"] < 15:
        flags.append("LOW_SNR")
    if metrics["clip_ratio"] > 0.001:
        flags.append("CLIPPING")
    if metrics["silence_ratio"] > 0.8:
        flags.append("MOSTLY_SILENCE")
    if metrics["silence_ratio"] < 0.05 and metrics["duration_s"] > 5:
        flags.append("NO_SILENCE_GAPS")
    if metrics["dc_offset"] > 0.01:
        flags.append("DC_OFFSET")
    if metrics["rms_db"] < -35:
        flags.append("TOO_QUIET")
    if metrics["rms_db"] > -5:
        flags.append("TOO_LOUD")
    if metrics["duration_s"] < 0.5:
        flags.append("VERY_SHORT")
    if metrics["duration_s"] > 30:
        flags.append("VERY_LONG")
    return flags


def main():
    parser = argparse.ArgumentParser(description="Validate audio files for TTS training")
    parser.add_argument("--audio_dir", type=str, default="data/raw/audio",
                        help="Root directory containing speaker folders with wav files")
    parser.add_argument("--output", type=str, default="data/quality/audio_quality.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(audio_dir.rglob("*.wav"))
    if not wav_files:
        print(f"No .wav files found in {audio_dir}")
        sys.exit(1)

    print(f"Found {len(wav_files)} audio files")

    fields = ["filepath", "speaker_id", "utterance_id", "duration_s", "sample_rate",
              "peak", "rms_db", "snr_db", "clip_ratio", "silence_ratio", "dc_offset", "flags"]

    results = []
    issues_count = 0

    for i, wav_path in enumerate(wav_files):
        rel_path = wav_path.relative_to(audio_dir)
        parts = rel_path.parts
        speaker_id = parts[0] if len(parts) > 1 else "unknown"
        utterance_id = wav_path.stem

        metrics = analyze_audio(str(wav_path))
        flags = flag_issues(metrics)
        if flags:
            issues_count += 1

        row = {
            "filepath": str(rel_path),
            "speaker_id": speaker_id,
            "utterance_id": utterance_id,
            "flags": "|".join(flags) if flags else "OK",
        }
        for k in ["duration_s", "sample_rate", "peak", "rms_db", "snr_db",
                   "clip_ratio", "silence_ratio", "dc_offset"]:
            row[k] = metrics.get(k, "")

        results.append(row)

        if (i + 1) % 100 == 0 or (i + 1) == len(wav_files):
            print(f"  [{i+1}/{len(wav_files)}] processed")

    # Write CSV
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    # Summary
    total = len(results)
    ok = sum(1 for r in results if r["flags"] == "OK")
    durations = [r["duration_s"] for r in results if isinstance(r["duration_s"], (int, float))]
    total_hrs = sum(durations) / 3600 if durations else 0

    print(f"\n{'='*50}")
    print(f"AUDIO VALIDATION REPORT")
    print(f"{'='*50}")
    print(f"Total files:     {total}")
    print(f"Clean (OK):      {ok} ({100*ok/max(total,1):.1f}%)")
    print(f"With issues:     {issues_count}")
    print(f"Total duration:  {total_hrs:.2f} hours")
    if durations:
        print(f"Avg duration:    {np.mean(durations):.2f}s")
        print(f"Min duration:    {np.min(durations):.2f}s")
        print(f"Max duration:    {np.max(durations):.2f}s")
    print(f"\nReport saved to: {output_path}")

    # Flag breakdown
    all_flags = {}
    for r in results:
        if r["flags"] != "OK":
            for f in r["flags"].split("|"):
                all_flags[f] = all_flags.get(f, 0) + 1
    if all_flags:
        print(f"\nIssue breakdown:")
        for flag, count in sorted(all_flags.items(), key=lambda x: -x[1]):
            print(f"  {flag}: {count}")


if __name__ == "__main__":
    main()
    
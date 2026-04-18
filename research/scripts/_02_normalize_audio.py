#!/usr/bin/env python3
"""
_02_normalize_audio.py
Resamples audio to 24kHz mono, applies loudness normalization.

Usage:
    python scripts/_02_normalize_audio.py \
        --input_dir data/raw/audio \
        --output_dir data/processed/audio_24k \
        --target_sr 24000 \
        --target_db -23
"""

import argparse
import sys
import numpy as np
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sys.exit("pip install soundfile")

try:
    import librosa
except ImportError:
    sys.exit("pip install librosa")


def normalize_loudness(audio, target_db=-23.0):
    """Normalize RMS loudness to target dB."""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-10:
        return audio
    current_db = 20 * np.log10(rms)
    gain_db = target_db - current_db
    gain = 10 ** (gain_db / 20)
    normalized = audio * gain
    # Soft clip to prevent overflow
    peak = np.max(np.abs(normalized))
    if peak > 0.99:
        normalized = normalized * (0.99 / peak)
    return normalized


def remove_dc_offset(audio):
    """Remove DC offset."""
    return audio - np.mean(audio)


def trim_silence(audio, sr, top_db=30, margin_s=0.05):
    """Trim leading/trailing silence with a small margin."""
    trimmed, index = librosa.effects.trim(audio, top_db=top_db)
    # Add margin back
    margin_samples = int(margin_s * sr)
    start = max(0, index[0] - margin_samples)
    end = min(len(audio), index[1] + margin_samples)
    return audio[start:end]


def process_file(input_path, output_path, target_sr=24000, target_db=-23.0):
    """Process a single audio file."""
    audio, sr = sf.read(str(input_path), dtype='float32')

    # Mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # DC offset removal
    audio = remove_dc_offset(audio)

    # Resample
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    # Trim silence
    audio = trim_silence(audio, target_sr)

    # Loudness normalize
    audio = normalize_loudness(audio, target_db)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, target_sr, subtype='PCM_16')

    return len(audio) / target_sr


def main():
    parser = argparse.ArgumentParser(description="Normalize audio for TTS training")
    parser.add_argument("--input_dir", type=str, default="data/raw/audio")
    parser.add_argument("--output_dir", type=str, default="data/processed/audio_24k")
    parser.add_argument("--target_sr", type=int, default=24000)
    parser.add_argument("--target_db", type=float, default=-23.0,
                        help="Target RMS loudness in dB (EBU R128 ~= -23)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    wav_files = sorted(input_dir.rglob("*.wav"))
    if not wav_files:
        print(f"No .wav files found in {input_dir}")
        sys.exit(1)

    print(f"Processing {len(wav_files)} files: {args.target_sr}Hz, {args.target_db}dB")

    total_duration = 0
    errors = []

    for i, wav_path in enumerate(wav_files):
        rel_path = wav_path.relative_to(input_dir)
        out_path = output_dir / rel_path

        try:
            dur = process_file(wav_path, out_path, args.target_sr, args.target_db)
            total_duration += dur
        except Exception as e:
            errors.append((str(rel_path), str(e)))
            print(f"  ERROR: {rel_path}: {e}")

        if (i + 1) % 100 == 0 or (i + 1) == len(wav_files):
            print(f"  [{i+1}/{len(wav_files)}] {total_duration/3600:.2f}h processed")

    print(f"\nDone. {len(wav_files) - len(errors)} files → {output_dir}")
    print(f"Total duration: {total_duration/3600:.2f} hours")
    if errors:
        print(f"\n{len(errors)} errors:")
        for path, err in errors:
            print(f"  {path}: {err}")


if __name__ == "__main__":
    main()

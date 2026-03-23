# African TTS Research — Yoruba

StyleTTS2-based multi-speaker TTS for Yoruba language.  
10 speakers (5M/5F), ~50-60 hours target data, trained from scratch on A100.

## Pipeline

```
Step  Script                        What it does
───── ───────────────────────────── ──────────────────────────────────────
 01   01_validate_audio.py          Check SNR, clipping, silence, duration
 02   02_normalize_audio.py         Resample 44.1→24kHz, loudness normalize
 03   03_tone_check.py              Cross-check diacritics via iranlowo ADR
 04   04_prepare_text.py            Char tokenization + rule-based IPA
 05   05_build_filelists.py         Stratified train/val/test split
 06   06_scrape_plbert_corpus.py    Collect Yoruba text for PL-BERT
 07   07_train_plbert.py            Train Yoruba PL-BERT (TODO)
 08   08_train_styletts2.py         Main TTS training (TODO)
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Validate raw audio
python scripts/01_validate_audio.py --audio_dir data/raw/audio

# 2. Normalize audio
python scripts/02_normalize_audio.py --input_dir data/raw/audio --output_dir data/processed/audio_24k

# 3. Cross-check tone marks (install iranlowo first)
python scripts/03_tone_check.py --transcript data/raw/transcript.tsv

# 4. Prepare text + IPA
python scripts/04_prepare_text.py --transcript data/raw/transcript.tsv

# 5. Build train/val/test splits
python scripts/05_build_filelists.py --metadata data/processed/metadata.csv

# 6. Collect PL-BERT training corpus
python scripts/06_scrape_plbert_corpus.py --transcript data/raw/transcript.tsv
```

## Data layout

```
data/raw/audio/{speaker_id}/{utterance_id}.wav   — raw studio recordings
data/raw/transcript.tsv                           — utterance_id \t text
data/raw/speakers.json                            — speaker metadata
data/processed/audio_24k/                         — normalized 24kHz wav
data/processed/metadata.csv                       — full metadata (pipe-delimited)
data/processed/train.txt                          — StyleTTS2 filelist
data/quality/                                     — QA reports
```

## Speaker IDs

Short Yoruba names: `wale`, `femi`, `tunde`, `kayode`, `segun`, `ope`, `bola`, `shade`, `nike`, `funke`  
More information: `speakers.json`

## Architecture

- **Model**: StyleTTS2 (from scratch, multi-speaker)
- **Text encoder**: PL-BERT trained on Yoruba corpus
- **Phonemization**: Rule-based Yoruba → IPA (not ML — Yoruba orthography is phonemic)
- **Audio**: 24kHz, 16-bit PCM
- **Speakers**: 10 (5M/5F), speaker embeddings

## Key decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Architecture | StyleTTS2 | Explicit style/prosody modeling via diffusion — critical for tonal language |
| Base model | From scratch | 50-60hrs is enough; avoids inherited robotic prosody from MMS/VITS |
| Speaker config | Multi-speaker | Research shows MOS 4.50 vs 4.28 single-speaker (Chen et al. 2018) |
| Phonemizer | Rule-based | Yoruba with diacritics is already phonemic — no ML needed |
| PL-BERT | Train Yoruba-specific | Not in the 14-lang multilingual PL-BERT |

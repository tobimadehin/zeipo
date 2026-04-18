#!/usr/bin/env python3
"""
_05_train_plbert.py 
Train a Yorùbá PL-BERT for StyleTTS2.

Trains a small phoneme-level BERT with two objectives:
  1. Masked phoneme prediction (standard MLM)
  2. Grapheme prediction (predict original grapheme from phoneme repr)

Designed for easy hyperparameter sweeps on parallel A100 instances.

Usage:
    # Default config
    python _05_train_plbert.py --corpus data/plbert/corpus.txt

    # Custom hyperparameters (for parallel sweep)
    python _05_train_plbert.py \
        --corpus data/plbert/corpus.txt \
        --run_name run_A \
        --n_layers 4 --n_heads 4 --hidden_dim 256 \
        --lr 1e-4 --epochs 50 --batch_size 64

    # Different config on another GPU
    python _05_train_plbert.py \
        --corpus data/plbert/corpus.txt \
        --run_name run_B \
        --n_layers 6 --n_heads 8 --hidden_dim 512 \
        --lr 5e-5 --epochs 40 --batch_size 32

Requires:
    pip install torch

Outputs:
    <output_dir>/<run_name>/
        config.json       — architecture + training config
        vocab.json        — phoneme vocabulary
        model_best.pt     — best validation loss checkpoint
        model_final.pt    — final epoch checkpoint
        training_log.json — per-epoch loss history
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scripts._03_prepare_text import YORUBA_G2P, DIGRAPHS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def yoruba_to_ipa(text: str) -> str:
    """Convert diacritized Yorùbá text to IPA."""
    text = unicodedata.normalize('NFC', text.lower())
    result = []
    i = 0
    while i < len(text):
        matched = False
        for dg, ipa in DIGRAPHS.items():
            if text[i:i+len(dg)] == dg:
                result.append(ipa)
                i += len(dg)
                matched = True
                break
        if matched:
            continue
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
        ch = text[i]
        if ch in YORUBA_G2P:
            result.append(YORUBA_G2P[ch])
        elif ch == ' ':
            result.append(' ')
        elif ch in '.,;:!?-–—\'\"()[]{}':
            result.append(ch)
        elif ch.isdigit():
            result.append(ch)
        i += 1
    return ''.join(result)


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[WORD_BOUNDARY]"]


def build_vocab(phoneme_sentences: list[str]) -> dict:
    """Build phoneme vocabulary from corpus."""
    token_set = set()
    for sent in phoneme_sentences:
        for ch in sent:
            token_set.add(ch)

    # Sort for determinism
    tokens = SPECIAL_TOKENS + sorted(token_set)
    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    return vocab


def tokenize_sentence(
    phoneme_str: str,
    vocab: dict,
    max_len: int,
) -> tuple[list[int], list[int]]:
    """Tokenize a phoneme string into integer IDs.

    Returns:
        token_ids: list of vocab indices
        word_ids:  list of word indices (for word-level masking)
    """
    unk_id = vocab["[UNK]"]
    wb_id = vocab["[WORD_BOUNDARY]"]
    cls_id = vocab["[CLS]"]
    sep_id = vocab["[SEP]"]

    token_ids = [cls_id]
    word_ids = [0]  # CLS belongs to "word 0"
    current_word = 1

    for ch in phoneme_str:
        if ch == ' ':
            token_ids.append(wb_id)
            word_ids.append(0)  # boundary belongs to no word
            current_word += 1
        else:
            token_ids.append(vocab.get(ch, unk_id))
            word_ids.append(current_word)

    token_ids.append(sep_id)
    word_ids.append(0)

    # Truncate or pad
    if len(token_ids) > max_len:
        token_ids = token_ids[:max_len]
        word_ids = word_ids[:max_len]
    else:
        pad_len = max_len - len(token_ids)
        token_ids.extend([vocab["[PAD]"]] * pad_len)
        word_ids.extend([0] * pad_len)

    return token_ids, word_ids


class PLBERTDataset(Dataset):
    """Dataset for PL-BERT training with word-level masking."""

    def __init__(
        self,
        phoneme_sentences: list[str],
        grapheme_sentences: list[str],
        vocab: dict,
        grapheme_vocab: dict,
        max_len: int = 256,
        mask_prob: float = 0.15,
    ):
        self.phoneme_sentences = phoneme_sentences
        self.grapheme_sentences = grapheme_sentences
        self.vocab = vocab
        self.grapheme_vocab = grapheme_vocab
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.mask_id = vocab["[MASK]"]
        self.pad_id = vocab["[PAD]"]
        self.cls_id = vocab["[CLS]"]
        self.sep_id = vocab["[SEP]"]
        self.special_ids = {vocab[t] for t in SPECIAL_TOKENS}

    def __len__(self):
        return len(self.phoneme_sentences)

    def __getitem__(self, idx):
        phoneme_str = self.phoneme_sentences[idx]
        grapheme_str = self.grapheme_sentences[idx]

        token_ids, word_ids = tokenize_sentence(phoneme_str, self.vocab, self.max_len)

        # Build grapheme targets (aligned to phoneme tokens)
        grapheme_ids = self._align_graphemes(grapheme_str)

        input_ids = torch.tensor(token_ids, dtype=torch.long)
        word_ids_t = torch.tensor(word_ids, dtype=torch.long)
        grapheme_targets = torch.tensor(grapheme_ids, dtype=torch.long)

        # Word-level masking: mask entire words, not individual tokens
        masked_ids, mlm_labels = self._word_mask(input_ids, word_ids_t)

        attention_mask = (input_ids != self.pad_id).long()

        return {
            "input_ids": masked_ids,
            "attention_mask": attention_mask,
            "mlm_labels": mlm_labels,
            "grapheme_labels": grapheme_targets,
        }

    def _align_graphemes(self, grapheme_str: str) -> list[int]:
        """Create grapheme target sequence aligned to phoneme tokens."""
        unk_id = self.grapheme_vocab.get("[UNK]", 0)
        cls_id = self.grapheme_vocab.get("[CLS]", 0)
        sep_id = self.grapheme_vocab.get("[SEP]", 0)
        pad_id = self.grapheme_vocab.get("[PAD]", 0)

        ids = [cls_id]
        for ch in grapheme_str:
            if ch == ' ':
                ids.append(self.grapheme_vocab.get("[WORD_BOUNDARY]", unk_id))
            else:
                ids.append(self.grapheme_vocab.get(ch, unk_id))
        ids.append(sep_id)

        # Pad/truncate
        if len(ids) > self.max_len:
            ids = ids[:self.max_len]
        else:
            ids.extend([pad_id] * (self.max_len - len(ids)))

        return ids

    def _word_mask(
        self,
        input_ids: torch.Tensor,
        word_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mask entire words with probability self.mask_prob."""
        masked = input_ids.clone()
        labels = torch.full_like(input_ids, -100)  # -100 = ignore in loss

        # Find unique word IDs (excluding 0 = special tokens / boundaries)
        unique_words = set(word_ids.tolist()) - {0}
        if not unique_words:
            return masked, labels

        # Select words to mask
        n_to_mask = max(1, int(len(unique_words) * self.mask_prob))
        words_to_mask = set(random.sample(sorted(unique_words), n_to_mask))

        for i in range(len(input_ids)):
            if word_ids[i].item() in words_to_mask:
                labels[i] = input_ids[i]
                # 80% mask, 10% random, 10% keep (standard BERT)
                r = random.random()
                if r < 0.8:
                    masked[i] = self.mask_id
                elif r < 0.9:
                    masked[i] = random.randint(
                        len(SPECIAL_TOKENS),
                        len(self.vocab) - 1,
                    )
                # else: keep original

        return masked, labels


class PLBERT(nn.Module):
    """Small phoneme-level BERT with dual prediction heads."""

    def __init__(
        self,
        vocab_size: int,
        grapheme_vocab_size: int,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        ff_dim: int = 1024,
        max_len: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, hidden_dim)
        self.embed_norm = nn.LayerNorm(hidden_dim)
        self.embed_dropout = nn.Dropout(dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Prediction heads
        self.mlm_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, vocab_size),
        )
        self.grapheme_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, grapheme_vocab_size),
        )

    def forward(self, input_ids, attention_mask=None):
        seq_len = input_ids.size(1)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embed_norm(x)
        x = self.embed_dropout(x)

        # Transformer expects mask where True = ignore
        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        hidden = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        mlm_logits = self.mlm_head(hidden)
        grapheme_logits = self.grapheme_head(hidden)

        return hidden, mlm_logits, grapheme_logits


def set_seed(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    """Linear warmup then cosine decay."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_epoch(model, dataloader, optimizer, scheduler, device, grad_clip=1.0):
    """Train one epoch. Returns average loss."""
    model.train()
    total_loss = 0
    total_mlm_loss = 0
    total_grapheme_loss = 0
    n_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        mlm_labels = batch["mlm_labels"].to(device)
        grapheme_labels = batch["grapheme_labels"].to(device)

        _, mlm_logits, grapheme_logits = model(input_ids, attention_mask)

        # MLM loss (only on masked positions, label=-100 is ignored)
        mlm_loss = F.cross_entropy(
            mlm_logits.view(-1, mlm_logits.size(-1)),
            mlm_labels.view(-1),
            ignore_index=-100,
        )

        # Grapheme loss (on all non-padding positions)
        grapheme_mask = (attention_mask == 1)
        grapheme_loss = F.cross_entropy(
            grapheme_logits.view(-1, grapheme_logits.size(-1)),
            grapheme_labels.view(-1),
            ignore_index=0,  # PAD index
        )

        loss = mlm_loss + 0.5 * grapheme_loss  # Weight grapheme lower

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        total_mlm_loss += mlm_loss.item()
        total_grapheme_loss += grapheme_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        "mlm_loss": total_mlm_loss / n_batches,
        "grapheme_loss": total_grapheme_loss / n_batches,
    }


@torch.no_grad()
def eval_epoch(model, dataloader, device):
    """Evaluate one epoch. Returns average loss."""
    model.eval()
    total_loss = 0
    total_mlm_loss = 0
    total_grapheme_loss = 0
    n_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        mlm_labels = batch["mlm_labels"].to(device)
        grapheme_labels = batch["grapheme_labels"].to(device)

        _, mlm_logits, grapheme_logits = model(input_ids, attention_mask)

        mlm_loss = F.cross_entropy(
            mlm_logits.view(-1, mlm_logits.size(-1)),
            mlm_labels.view(-1),
            ignore_index=-100,
        )
        grapheme_loss = F.cross_entropy(
            grapheme_logits.view(-1, grapheme_logits.size(-1)),
            grapheme_labels.view(-1),
            ignore_index=0,
        )

        loss = mlm_loss + 0.5 * grapheme_loss
        total_loss += loss.item()
        total_mlm_loss += mlm_loss.item()
        total_grapheme_loss += grapheme_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "mlm_loss": total_mlm_loss / max(n_batches, 1),
        "grapheme_loss": total_grapheme_loss / max(n_batches, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Yorùbá PL-BERT")

    # Data
    parser.add_argument("--corpus", type=Path, default=Path("data/plbert/corpus.txt"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/plbert/models"))
    parser.add_argument("--run_name", type=str, default="default",
                        help="Name for this run (for parallel sweeps)")

    # Model architecture
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--ff_dim", type=int, default=1024)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_pct", type=float, default=0.05,
                        help="Fraction of training steps for warmup")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--mask_prob", type=float, default=0.15)
    parser.add_argument("--val_split", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()

    # Setup
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)
    if torch.cuda.is_available():
        log.info("GPU: %s", torch.cuda.get_device_name(0))

    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log.info("Run directory: %s", run_dir)

    # Step 1: Load and phonemize corpus
    log.info("Loading corpus from %s", args.corpus)
    if not args.corpus.exists():
        log.error("Corpus not found: %s", args.corpus)
        sys.exit(1)

    grapheme_sentences = args.corpus.read_text(encoding="utf-8").strip().splitlines()
    grapheme_sentences = [s.strip() for s in grapheme_sentences if s.strip()]
    log.info("Loaded %d sentences", len(grapheme_sentences))

    log.info("Phonemizing corpus (rule-based Yorùbá → IPA)...")
    phoneme_sentences = [yoruba_to_ipa(s) for s in grapheme_sentences]
    log.info("Phonemization complete")

    for i in range(min(3, len(grapheme_sentences))):
        log.info("  '%s' → '%s'", grapheme_sentences[i][:60], phoneme_sentences[i][:60])

    log.info("Building vocabularies...")
    phoneme_vocab = build_vocab(phoneme_sentences)
    grapheme_vocab = build_vocab(grapheme_sentences)

    log.info("Phoneme vocab: %d tokens", len(phoneme_vocab))
    log.info("Grapheme vocab: %d tokens", len(grapheme_vocab))

    # Save vocabs
    vocab_path = run_dir / "vocab.json"
    vocab_data = {
        "phoneme_vocab": phoneme_vocab,
        "grapheme_vocab": grapheme_vocab,
    }
    vocab_path.write_text(json.dumps(vocab_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 3: Create datasets
    n_val = max(1, int(len(phoneme_sentences) * args.val_split))
    n_train = len(phoneme_sentences) - n_val

    # Shuffle before splitting
    indices = list(range(len(phoneme_sentences)))
    random.shuffle(indices)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_phonemes = [phoneme_sentences[i] for i in train_indices]
    train_graphemes = [grapheme_sentences[i] for i in train_indices]
    val_phonemes = [phoneme_sentences[i] for i in val_indices]
    val_graphemes = [grapheme_sentences[i] for i in val_indices]

    log.info("Train: %d sentences, Val: %d sentences", n_train, n_val)

    train_dataset = PLBERTDataset(
        train_phonemes, train_graphemes,
        phoneme_vocab, grapheme_vocab,
        max_len=args.max_len, mask_prob=args.mask_prob,
    )
    val_dataset = PLBERTDataset(
        val_phonemes, val_graphemes,
        phoneme_vocab, grapheme_vocab,
        max_len=args.max_len, mask_prob=args.mask_prob,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True,
    )

    # Step 4: Initialize model
    model = PLBERT(
        vocab_size=len(phoneme_vocab),
        grapheme_vocab_size=len(grapheme_vocab),
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Model: %d parameters (%d trainable)", n_params, n_trainable)
    log.info("  Layers=%d, Heads=%d, Hidden=%d, FF=%d",
             args.n_layers, args.n_heads, args.hidden_dim, args.ff_dim)

    # Parameter-to-token ratio check
    n_tokens = sum(len(s.split()) for s in grapheme_sentences)
    ratio = n_params / max(n_tokens, 1)
    log.info("  Param/token ratio: %.1f:1 (target: 1-5:1)", ratio)
    if ratio > 10:
        log.warning("  ⚠ Ratio >10:1 — model may overfit. Consider smaller architecture.")
    elif ratio < 0.5:
        log.warning("  ⚠ Ratio <0.5:1 — model may underfit. Consider larger architecture.")

    # Step 5: Training
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_pct)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    log.info("Training: %d epochs, %d steps, %d warmup steps", args.epochs, total_steps, warmup_steps)

    # Save full config
    config = {
        "model": {
            "vocab_size": len(phoneme_vocab),
            "grapheme_vocab_size": len(grapheme_vocab),
            "hidden_dim": args.hidden_dim,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "ff_dim": args.ff_dim,
            "max_len": args.max_len,
            "dropout": args.dropout,
        },
        "training": {
            "corpus": str(args.corpus),
            "n_sentences": len(grapheme_sentences),
            "n_train": n_train,
            "n_val": n_val,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_pct": args.warmup_pct,
            "grad_clip": args.grad_clip,
            "mask_prob": args.mask_prob,
            "seed": args.seed,
        },
        "n_params": n_params,
        "device": str(device),
    }
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Training loop
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, device, args.grad_clip
        )
        val_metrics = eval_epoch(model, val_loader, device)

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        log.info(
            "Epoch %3d/%d | train_loss=%.4f (mlm=%.4f gra=%.4f) | "
            "val_loss=%.4f (mlm=%.4f gra=%.4f) | lr=%.2e | %.1fs",
            epoch, args.epochs,
            train_metrics["loss"], train_metrics["mlm_loss"], train_metrics["grapheme_loss"],
            val_metrics["loss"], val_metrics["mlm_loss"], val_metrics["grapheme_loss"],
            lr, elapsed,
        )

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "lr": lr,
            "elapsed_s": round(elapsed, 1),
        })

        # Save best model
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), run_dir / "model_best.pt")
            log.info("  → New best val_loss: %.4f (saved)", best_val_loss)

        # Periodic checkpoint
        if epoch % args.save_every == 0:
            torch.save(model.state_dict(), run_dir / f"model_epoch{epoch}.pt")

        # Save training log after each epoch (crash-safe)
        log_path = run_dir / "training_log.json"
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Step 6: Save final model
    torch.save(model.state_dict(), run_dir / "model_final.pt")
    log.info("Saved final model to %s", run_dir / "model_final.pt")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"PL-BERT TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Run:              {args.run_name}")
    print(f"  Epochs:           {args.epochs}")
    print(f"  Parameters:       {n_params:,}")
    print(f"  Best val loss:    {best_val_loss:.4f}")
    print(f"  Final train loss: {history[-1]['train']['loss']:.4f}")
    print(f"  Final val loss:   {history[-1]['val']['loss']:.4f}")
    print(f"  Output:           {run_dir}")
    print(f"{'=' * 60}")

    # Overfit check
    final_train = history[-1]["train"]["loss"]
    final_val = history[-1]["val"]["loss"]
    if final_train < 0.1 and final_val > final_train * 3:
        print("\n⚠ Warning: Possible overfitting detected.")
        print(f"  Train loss ({final_train:.4f}) << Val loss ({final_val:.4f})")
        print("  Consider: smaller model, more dropout, or more data.")
    elif final_val > 2.0:
        print("\n⚠ Warning: Val loss still high — model may be underfitting.")
        print("  Consider: larger model, higher lr, or more epochs.")


if __name__ == "__main__":
    main()
    
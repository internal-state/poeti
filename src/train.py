#!/usr/bin/env python3
"""
train.py - Portable single-pass training script for Poeti (600,480-parameter Transformer).

Expects JSONL files (`poems_train.jsonl`, `poems_val.jsonl`) where each line is:
  {"turns": [{"user": "optional prompt or empty string", "poeti": "poem text"}]}

Usage:
  python3 src/train.py --data-dir ./data --out-dir ./checkpoints
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from model import PoetiConfig, PoetiLM, export_fp16_bin, export_int8_bin


class PoetiBPE:
    """Self-contained prompt-weighted ByteLevel BPE matching talk.py and web/poeti.js."""

    CHUNK_RE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    def __init__(self, vocab: dict[str, int], merges: list[list[str]], id_to_bytes: list[list[int]]):
        self.vocab = vocab
        self.merges = merges
        self.id_to_bytes = [bytes(b) for b in id_to_bytes]
        self.ranks = {(a, b): i for i, (a, b) in enumerate(merges)}
        self.bos_id = vocab["<|bos|>"]
        self.eos_id = vocab["<|eos|>"]
        self.pad_id = vocab["<|pad|>"]
        self.reply_id = vocab["<|reply|>"]
        self.user_id = vocab["<|user|>"]
        self.b2u, self.u2b = self._byte_maps()
        self._cache: dict[str, list[int]] = {}

    @staticmethod
    def _byte_maps():
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("\xa1"), ord("\xac") + 1))
            + list(range(ord("\xae"), ord("\xff") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return {b: chr(c) for b, c in zip(bs, cs)}, {chr(c): b for b, c in zip(bs, cs)}

    @classmethod
    def train(cls, weighted_texts: list[tuple[str, int]], vocab_size: int) -> "PoetiBPE":
        b2u, u2b = cls._byte_maps()
        word_counts: Counter[tuple[str, ...]] = Counter()
        for t, weight in weighted_texts:
            for ch in cls.CHUNK_RE.findall(t):
                sym = tuple(b2u[b] for b in ch.encode("utf-8"))
                word_counts[sym] += weight

        vocab: dict[str, int] = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2, "<|reply|>": 3, "<|user|>": 4}
        id_to_bytes: list[list[int]] = [[], [], [], [], []]
        for b in range(256):
            u = b2u[b]
            vocab[u] = len(vocab)
            id_to_bytes.append([b])

        merges: list[list[str]] = []
        n_merges = max(0, vocab_size - len(vocab))
        words = list(word_counts.keys())
        counts = [word_counts[w] for w in words]

        for _ in range(n_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for w, c in zip(words, counts):
                if len(w) < 2:
                    continue
                for i in range(len(w) - 1):
                    pair_counts[(w[i], w[i + 1])] += c
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            a, b = best_pair
            merged = a + b
            merges.append([a, b])
            vocab[merged] = len(vocab)
            id_to_bytes.append([u2b[ch] for ch in merged])

            new_words = []
            for w in words:
                if len(w) < 2 or a not in w:
                    new_words.append(w)
                    continue
                out = []
                i = 0
                lw = len(w)
                while i < lw:
                    if i < lw - 1 and w[i] == a and w[i + 1] == b:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                new_words.append(tuple(out))
            words = new_words

        return cls(vocab, merges, id_to_bytes)

    def get_vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids = []
        for ch in self.CHUNK_RE.findall(text):
            cached = self._cache.get(ch)
            if cached is not None:
                ids.extend(cached)
                continue
            word = [self.b2u[b] for b in ch.encode("utf-8")]
            while len(word) > 1:
                best_pair = None
                best_rank = 10**9
                for i in range(len(word) - 1):
                    r = self.ranks.get((word[i], word[i + 1]))
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_pair = (word[i], word[i + 1])
                if best_pair is None:
                    break
                a, b = best_pair
                merged = a + b
                nxt = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        nxt.append(merged)
                        i += 2
                    else:
                        nxt.append(word[i])
                        i += 1
                word = nxt
            tok_ids = [self.vocab[t] for t in word]
            self._cache[ch] = tok_ids
            ids.extend(tok_ids)
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < len(self.id_to_bytes))
        return raw.decode("utf-8", errors="replace")

    def save(self, path: Path):
        portable = {
            "vocab_size": len(self.vocab),
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "pad_id": self.pad_id,
            "reply_id": self.reply_id,
            "user_id": self.user_id,
            "vocab": self.vocab,
            "merges": self.merges,
            "id_to_bytes": [list(b) for b in self.id_to_bytes],
        }
        path.write_text(json.dumps(portable), encoding="utf-8")


def encode_rows(rows: list[dict], tok: PoetiBPE, max_len: int):
    items, reply_bytes = [], 0
    for r in rows:
        seq, loss_mask = [], []
        for ti, turn in enumerate(r["turns"]):
            u_txt = turn.get("user", "").strip()
            p_txt = turn["poeti"]
            u_ids = tok.encode(u_txt)[:48] if u_txt else []
            p_ids = tok.encode(p_txt)
            prefix = ([tok.bos_id] if ti == 0 else [tok.user_id]) + u_ids + [tok.reply_id]
            body = p_ids + [tok.eos_id]
            if len(seq) + len(prefix) + len(body) > max_len:
                if ti == 0:
                    body = p_ids[: max(8, max_len - len(prefix) - 1)] + [tok.eos_id]
                else:
                    break
            seq.extend(prefix)
            loss_mask.extend([False] * len(prefix))
            seq.extend(body)
            loss_mask.extend([True] * len(body))
            reply_bytes += len(tok.decode(body[:-1]).encode("utf-8"))
        if len(seq) >= 4:
            x = seq[:-1]
            y = [seq[i + 1] if loss_mask[i + 1] else tok.pad_id for i in range(len(seq) - 1)]
            items.append((x, y))
    return items, reply_bytes


def make_batches(items, batch_size: int, pad_id: int, shuffle: bool = True):
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
        mega = batch_size * 8
        for i in range(0, len(order), mega):
            order[i : i + mega] = sorted(order[i : i + mega], key=lambda idx: len(items[idx][0]))
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(batches)
    for idxs in batches:
        batch = [items[i] for i in idxs]
        max_l = max(len(x) for x, _ in batch)
        xb = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        yb = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        for row_i, (x, y) in enumerate(batch):
            xb[row_i, : len(x)] = torch.tensor(x, dtype=torch.long)
            yb[row_i, : len(y)] = torch.tensor(y, dtype=torch.long)
        yield xb, yb


def main():
    parser = argparse.ArgumentParser(description="Train Poeti (600,480-parameter Transformer)")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with poems_train.jsonl and poems_val.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"), help="Output checkpoint directory")
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.8e-3)
    parser.add_argument("--min-lr", type=float, default=6.0e-5)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=0.10)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = [json.loads(l) for l in (args.data_dir / "poems_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (args.data_dir / "poems_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    weighted_bpe = []
    for r in train_rows:
        for t in r["turns"]:
            if t.get("user"):
                weighted_bpe.append((t["user"], 3))
            weighted_bpe.append((t["poeti"], 1))
    tok = PoetiBPE.train(weighted_bpe, vocab_size=1024)
    tok.save(args.out_dir / "poeti_tokenizer.json")

    cfg = PoetiConfig(
        vocab_size=tok.get_vocab_size(),
        n_layer=5,
        n_head=4,
        d_model=96,
        d_ff=220,
        max_seq_len=256,
        dropout=args.dropout,
        bos_token_id=tok.bos_id,
        eos_token_id=tok.eos_id,
        pad_token_id=tok.pad_id,
        reply_token_id=tok.reply_id,
        user_token_id=tok.user_id,
    )
    model = PoetiLM(cfg).to(device)
    print(f"PoetiLM initialized on {device} | exact params: {model.count_parameters():,}")

    train_items, _ = encode_rows(train_rows, tok, cfg.max_seq_len)
    val_items, val_bytes = encode_rows(val_rows, tok, cfg.max_seq_len)

    decay_p = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_p = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    steps_ep = math.ceil(len(train_items) / args.batch_size)
    tot_steps = steps_ep * args.epochs
    warm = min(300, tot_steps // 10)
    step = 0
    best_bpb = float("inf")
    best_state = None
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for x, y in make_batches(train_items, args.batch_size, tok.pad_id, shuffle=True):
            if step < warm:
                lr = args.lr * (step + 1) / max(1, warm)
            else:
                prog = (step - warm) / max(1, tot_steps - warm)
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=tok.pad_id,
                label_smoothing=args.label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += float(loss.item())
            tr_n += 1
            step += 1

        model.eval()
        with torch.no_grad():
            nll_sum, tok_sum = 0.0, 0
            for x, y in make_batches(val_items, args.batch_size, tok.pad_id, shuffle=False):
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                nll_sum += float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=tok.pad_id, reduction="sum").item())
                tok_sum += int((y != tok.pad_id).sum().item())
            vl = nll_sum / max(1, tok_sum)
            vbpb = nll_sum / (val_bytes * math.log(2.0))

        print(f"ep {ep:2d}/{args.epochs} | train={tr_sum/max(1,tr_n):.4f} | val={vl:.4f} | val_bpb={vbpb:.4f} | {time.time()-t0:.1f}s")
        if vbpb < best_bpb:
            best_bpb = vbpb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(args.out_dir / "poeti.safetensors"))
    export_fp16_bin(model, args.out_dir / "poeti_f16.bin")
    export_int8_bin(model, args.out_dir / "poeti_q8.bin")
    (args.out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"Saved Poeti checkpoint (best val_bpb={best_bpb:.4f}) to {args.out_dir}")


if __name__ == "__main__":
    main()

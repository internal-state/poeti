#!/usr/bin/env python3
"""
talk.py - Sit quietly with Poeti in your terminal.
Zero external Python dependencies (compiles src/poeti_infer.c on first run).

Press Enter to let her speak a poem on her own, or type a few words and let her answer.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "checkpoints"
SRC_C = ROOT / "src" / "poeti_infer.c"


def _lib_ext() -> str:
    return ".dylib" if sys.platform == "darwin" else ".so"


def _compile_lib(out_path: Path) -> Path:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError(
            "No C compiler (cc/gcc/clang) found. Install a C compiler or run: python3 -m http.server 8080 --directory web"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-dynamiclib", "-fPIC"] if sys.platform == "darwin" else ["-O3", "-shared", "-fPIC"]
    cmd = [cc, *flags, str(SRC_C), "-lm", "-o", str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path


def ensure_lib() -> ctypes.CDLL:
    arch_tag = f"{sys.platform}-{platform.machine()}"
    uid = getattr(os, "getuid", lambda: "user")()
    default_lib = ROOT / "src" / f"libpoeti_{arch_tag}{_lib_ext()}"
    cache_lib = Path(tempfile.gettempdir()) / f"libpoeti_{arch_tag}_{uid}{_lib_ext()}"

    lib = None
    for candidate in (default_lib, cache_lib):
        if candidate.exists() and candidate.stat().st_mtime >= SRC_C.stat().st_mtime:
            try:
                lib = ctypes.CDLL(str(candidate))
                break
            except OSError:
                continue

    if lib is None:
        if os.access(default_lib.parent, os.W_OK):
            try:
                lib_path = _compile_lib(default_lib)
            except (OSError, PermissionError, subprocess.CalledProcessError):
                lib_path = _compile_lib(cache_lib)
        else:
            lib_path = _compile_lib(cache_lib)
        lib = ctypes.CDLL(str(lib_path))

    lib.poeti_load.argtypes = [ctypes.c_char_p]
    lib.poeti_load.restype = ctypes.c_void_p
    lib.poeti_free.argtypes = [ctypes.c_void_p]
    lib.poeti_free.restype = None
    lib.poeti_forward.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.poeti_forward.restype = ctypes.POINTER(ctypes.c_float)
    lib.poeti_vocab_size.argtypes = [ctypes.c_void_p]
    lib.poeti_vocab_size.restype = ctypes.c_uint32
    lib.poeti_max_seq_len.argtypes = [ctypes.c_void_p]
    lib.poeti_max_seq_len.restype = ctypes.c_uint32
    return lib


class ByteLevelBPE:
    """Zero-dependency ByteLevel BPE encoder/decoder matching Poeti's portable tokenizer."""

    CHUNK_RE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.vocab_size = data["vocab_size"]
        self.bos_id = data["bos_id"]
        self.eos_id = data["eos_id"]
        self.pad_id = data["pad_id"]
        self.reply_id = data.get("reply_id", None)
        self.user_id = data.get("user_id", None)
        self.vocab = data["vocab"]
        self.id_to_bytes = [bytes(b) for b in data["id_to_bytes"]]
        self.ranks = {(a, b): i for i, (a, b) in enumerate(data["merges"])}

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
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}

    @staticmethod
    def _safe_utf8_bytes(chunk: str) -> bytes:
        try:
            return chunk.encode("utf-8", errors="surrogateescape")
        except UnicodeEncodeError:
            return chunk.encode("utf-8", errors="replace")

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids = []
        for ch in self.CHUNK_RE.findall(text):
            word = [self.b2u[b] for b in self._safe_utf8_bytes(ch)]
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
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        new_word.append(merged)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                word = new_word
            for tok in word:
                if tok in self.vocab:
                    ids.append(self.vocab[tok])
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < self.vocab_size)
        return raw.decode("utf-8", errors="replace")


def sample_next(
    logits_ptr,
    vocab_size: int,
    recent_ids: list[int],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    reply_id: int | None = None,
    user_id: int | None = None,
    temperature: float = 0.58,
    min_p: float = 0.12,
    top_k: int = 28,
    rep_pen: float = 1.16,
    ban_ids: tuple[int, ...] = (),
) -> int:
    logits = [logits_ptr[i] for i in range(vocab_size)]
    logits[bos_id] = -1e30
    logits[pad_id] = -1e30
    if reply_id is not None:
        logits[reply_id] = -1e30
    if user_id is not None:
        logits[user_id] = -1e30
    for bid in ban_ids:
        if 0 <= bid < vocab_size:
            logits[bid] = -1e30

    if rep_pen != 1.0 and recent_ids:
        for tid in set(recent_ids[-48:]):
            if tid in (bos_id, eos_id, pad_id, reply_id, user_id):
                continue
            if logits[tid] > 0:
                logits[tid] /= rep_pen
            else:
                logits[tid] *= rep_pen

    if temperature <= 0:
        return max(range(vocab_size), key=lambda i: logits[i])

    scaled = [(logits[i] / temperature, i) for i in range(vocab_size)]
    scaled.sort(key=lambda x: x[0], reverse=True)
    if top_k > 0:
        scaled = scaled[:top_k]

    max_l = scaled[0][0]
    exps = [(math.exp(v - max_l), idx) for v, idx in scaled]
    total = sum(e for e, _ in exps)
    probs = [(e / total, idx) for e, idx in exps]

    # min_p sampling: dynamically trims noisy low-probability tail tokens while keeping creative peaks
    if 0.0 < min_p < 1.0:
        thresh = probs[0][0] * min_p
        kept = [(p, idx) for p, idx in probs if p >= thresh]
        if kept:
            probs = kept

    s = sum(p for p, _ in probs)
    r = random.random() * s
    acc = 0.0
    for p, idx in probs:
        acc += p
        if acc >= r:
            return idx
    return probs[-1][1]


def speak(
    lib,
    ctx,
    tok: ByteLevelBPE,
    seed_text: str = "",
    stream: bool = True,
    pace: float = 0.018,
):
    max_seq = lib.poeti_max_seq_len(ctx)
    if max_seq < 2:
        return ""

    user_ids = tok.encode(seed_text.strip())[:48] if seed_text.strip() else []
    if tok.reply_id is not None:
        max_user = max(0, max_seq - 3)
        prompt_ids = [tok.bos_id] + user_ids[:max_user] + [tok.reply_id]
        reply_start = len(prompt_ids)
    else:
        max_user = max(0, max_seq - 2)
        prompt_ids = [tok.bos_id] + user_ids[:max_user]
        reply_start = 1

    if len(prompt_ids) >= max_seq:
        prompt_ids = prompt_ids[: max(1, max_seq - 1)]
        reply_start = min(reply_start, len(prompt_ids))

    logits_ptr = None
    for pos, tid in enumerate(prompt_ids):
        logits_ptr = lib.poeti_forward(ctx, tid, pos)
        if not logits_ptr:
            return ""

    if not logits_ptr:
        return ""

    generated = list(prompt_ids)
    printed_len = 0
    if tok.reply_id is None and seed_text and stream:
        sys.stdout.write(seed_text)
        sys.stdout.flush()
        printed_len = len(tok.decode(prompt_ids[1:]))

    # Guard against rare accidental BPE splice ("co" + "ck" / "C"+"o"+"ck") without affecting "clock"/"knock"/"pocket"
    ck_id = tok.vocab.get("ck")

    for pos in range(len(prompt_ids), max_seq - 1):
        ban = ()
        reply_toks = generated[reply_start:]
        if ck_id is not None and reply_toks and tok.decode(reply_toks[-2:]).lower().strip().endswith("co"):
            ban = (ck_id,)
        next_id = sample_next(
            logits_ptr,
            tok.vocab_size,
            reply_toks,
            tok.bos_id,
            tok.eos_id,
            tok.pad_id,
            tok.reply_id,
            tok.user_id,
            ban_ids=ban,
        )
        if next_id == tok.eos_id:
            break
        generated.append(next_id)
        if stream:
            full_text = tok.decode(generated[reply_start:])
            # Hold back incomplete trailing multi-byte UTF-8 sequence until next byte arrives
            safe_text = full_text[:-1] if full_text.endswith("\ufffd") else full_text
            delta = safe_text[printed_len:]
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
                printed_len = len(safe_text)
                if pace > 0:
                    time.sleep(pace)
        logits_ptr = lib.poeti_forward(ctx, next_id, pos)
        if not logits_ptr:
            break

    final_text = tok.decode(generated[reply_start:])
    if stream:
        if len(final_text) > printed_len:
            sys.stdout.write(final_text[printed_len:])
        sys.stdout.write("\n")
        sys.stdout.flush()
    return final_text.strip()


def main():
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    model_path = CKPT_DIR / "poeti_f16.bin"
    tok_path = CKPT_DIR / "poeti_tokenizer.json"
    if not model_path.exists() or not tok_path.exists():
        print(f"Missing trained weights in {CKPT_DIR}.")
        sys.exit(1)

    try:
        lib = ensure_lib()
    except Exception as exc:
        print(f"Could not initialize C inference library: {exc}")
        sys.exit(1)

    try:
        tok = ByteLevelBPE(tok_path)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        print(f"Tokenizer file is missing or malformed ({tok_path}): {exc}")
        sys.exit(1)

    ctx = lib.poeti_load(str(model_path).encode("utf-8"))
    if not ctx:
        print("Failed to load poeti_f16.bin")
        sys.exit(1)

    try:
        # One-shot mode if arguments provided (note: all args are treated as poem seed text)
        if len(sys.argv) > 1:
            seed = " ".join(sys.argv[1:])
            try:
                speak(lib, ctx, tok, seed, stream=True, pace=0.0)
            except (KeyboardInterrupt, BrokenPipeError):
                pass
            return

        print("\n  Poeti is here.")
        print("  Press Enter to listen, or offer a few words. (Ctrl+C to leave)\n")
        while True:
            try:
                line = input("  > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n")
                break
            print()
            try:
                speak(lib, ctx, tok, line, stream=True, pace=0.018)
            except (KeyboardInterrupt, BrokenPipeError):
                print("\n")
                break
            print()
    finally:
        lib.poeti_free(ctx)


if __name__ == "__main__":
    main()

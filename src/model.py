"""
Poeti: A ~600,000-parameter modern decoder-only Transformer made purely of poems.

Architecture:
  - Tied input/output token embeddings (zero wasted parameters)
  - Rotary Positional Embeddings (RoPE, zero learned positional parameters)
  - Pre-norm RMSNorm
  - SwiGLU Feed-Forward Network
  - Causal Multi-Head Self-Attention (no bias terms)
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PoetiConfig:
    vocab_size: int = 1024
    n_layer: int = 5
    n_head: int = 4
    d_model: int = 96
    d_ff: int = 220
    max_seq_len: int = 256
    dropout: float = 0.10
    rope_theta: float = 10000.0
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    reply_token_id: int | None = 3
    user_token_id: int | None = 4
    model_type: str = "poeti"
    architectures: list[str] = field(default_factory=lambda: ["PoetiLM"])
    torch_dtype: str = "float16"

    def __post_init__(self):
        if self.vocab_size < 1 or self.n_layer < 1 or self.n_head < 1 or self.d_model < 2 or self.d_ff < 1 or self.max_seq_len < 1:
            raise ValueError("Invalid PoetiConfig dimensions")
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError(f"head_dim ({self.d_model // self.n_head}) must be even for RoPE")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta ({self.rope_theta}) must be positive and finite")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PoetiConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_json(cls, path: str | Path) -> "PoetiConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: PoetiConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.wo(y))


class SwiGLU(nn.Module):
    def __init__(self, cfg: PoetiConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: PoetiConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class PoetiLM(nn.Module):
    def __init__(self, cfg: PoetiConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model)

        cos, sin = precompute_rope(cfg.d_model // cfg.n_head, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer)
        res_scale = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=res_scale)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=res_scale)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.emb_drop(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.norm_f(x)
        # Weight-tied output head
        logits = F.linear(x, self.tok_emb.weight)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=self.cfg.pad_token_id,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 180,
        temperature: float = 0.85,
        top_k: int = 40,
        top_p: float = 0.92,
        repetition_penalty: float = 1.08,
        device: str | torch.device = "cpu",
    ) -> list[int]:
        self.eval()
        ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            ctx = ids[-self.cfg.max_seq_len :]
            x = torch.tensor([ctx], dtype=torch.long, device=device)
            logits, _ = self(x)
            logits = logits[0, -1, :].float()

            # Block pad and bos from being sampled
            logits[self.cfg.pad_token_id] = -float("inf")
            logits[self.cfg.bos_token_id] = -float("inf")

            if repetition_penalty != 1.0 and len(ids) > 1:
                recent = set(ids[-48:])
                for tid in recent:
                    if tid in (self.cfg.eos_token_id, self.cfg.bos_token_id, self.cfg.pad_token_id):
                        continue
                    if logits[tid] > 0:
                        logits[tid] /= repetition_penalty
                    else:
                        logits[tid] *= repetition_penalty

            if temperature <= 0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k > 0:
                    k = min(top_k, logits.size(-1))
                    v, _ = torch.topk(logits, k)
                    logits[logits < v[-1]] = -float("inf")
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs, dim=-1)
                    remove = cum_probs > top_p
                    remove[1:] = remove[:-1].clone()
                    remove[0] = False
                    logits[sorted_idx[remove]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            if next_id == self.cfg.eos_token_id:
                break
            ids.append(next_id)
        return ids


def ordered_weight_tensors(model: PoetiLM) -> list[tuple[str, torch.Tensor]]:
    """Canonical deterministic tensor ordering shared by Python, C, and JS runtimes."""
    tensors = [("tok_emb.weight", model.tok_emb.weight.detach().cpu().float())]
    for i, b in enumerate(model.blocks):
        tensors.extend([
            (f"blocks.{i}.norm1.weight", b.norm1.weight.detach().cpu().float()),
            (f"blocks.{i}.attn.wq.weight", b.attn.wq.weight.detach().cpu().float()),
            (f"blocks.{i}.attn.wk.weight", b.attn.wk.weight.detach().cpu().float()),
            (f"blocks.{i}.attn.wv.weight", b.attn.wv.weight.detach().cpu().float()),
            (f"blocks.{i}.attn.wo.weight", b.attn.wo.weight.detach().cpu().float()),
            (f"blocks.{i}.norm2.weight", b.norm2.weight.detach().cpu().float()),
            (f"blocks.{i}.mlp.w_gate.weight", b.mlp.w_gate.weight.detach().cpu().float()),
            (f"blocks.{i}.mlp.w_up.weight", b.mlp.w_up.weight.detach().cpu().float()),
            (f"blocks.{i}.mlp.w_down.weight", b.mlp.w_down.weight.detach().cpu().float()),
        ])
    tensors.append(("norm_f.weight", model.norm_f.weight.detach().cpu().float()))
    return tensors


def export_fp16_bin(model: PoetiLM, path: Path) -> int:
    """
    Export compact FP16 binary:
      Header: magic b'POET' (4B), version=1 (u32), quant_mode=16 (u32),
              vocab, n_layer, n_head, d_model, d_ff, max_seq_len (6 x u32),
              rope_theta (f32) -> 40 bytes total.
      Body: IEEE-754 float16 weights in canonical `ordered_weight_tensors` order.
    """
    cfg = model.cfg
    header = struct.pack(
        "<4s8If",
        b"POET",
        1,
        16,
        cfg.vocab_size,
        cfg.n_layer,
        cfg.n_head,
        cfg.d_model,
        cfg.d_ff,
        cfg.max_seq_len,
        cfg.rope_theta,
    )
    with open(path, "wb") as f:
        f.write(header)
        for _, t in ordered_weight_tensors(model):
            f.write(t.half().numpy().tobytes())
    return path.stat().st_size


def export_int8_bin(model: PoetiLM, path: Path) -> int:
    """
    Export ultra-compact per-row symmetric INT8 binary (~600 KB):
      Same 40-byte header with quant_mode=8.
      1D norm vectors stored as float32; 2D matrices stored as:
        [row_scales: float32 x rows] followed by [qweights: int8 x (rows * cols)].
    """
    import numpy as np

    cfg = model.cfg
    header = struct.pack(
        "<4s8If",
        b"POET",
        1,
        8,
        cfg.vocab_size,
        cfg.n_layer,
        cfg.n_head,
        cfg.d_model,
        cfg.d_ff,
        cfg.max_seq_len,
        cfg.rope_theta,
    )
    with open(path, "wb") as f:
        f.write(header)
        for _, t in ordered_weight_tensors(model):
            arr = t.numpy().astype(np.float32)
            if arr.ndim == 1:
                f.write(arr.tobytes())
            else:
                max_abs = np.max(np.abs(arr), axis=1, keepdims=True)
                scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
                q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
                f.write(scales.squeeze(1).tobytes())
                f.write(q.tobytes())
    return path.stat().st_size

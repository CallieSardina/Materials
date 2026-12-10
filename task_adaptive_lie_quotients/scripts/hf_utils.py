"""Shared helpers for the feature-extraction scripts (frozen HF backbones -> per-layer features).

Every script accepts --smoke: a tiny randomly-initialised backbone and synthetic inputs, so the
whole pipeline (extraction -> cached features -> adapter training) can be tested offline.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def dtype_of(name: str):
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


class CharTokenizer:
    """Offline stand-in tokenizer for --smoke runs."""

    def __init__(self, vocab: int = 256, max_len: int = 64):
        self.vocab, self.max_len = vocab, max_len

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, **kw):
        ids = [[min(ord(c), self.vocab - 1) for c in t[: self.max_len]] for t in texts]
        L = max(len(i) for i in ids)
        input_ids = torch.zeros(len(ids), L, dtype=torch.long)
        mask = torch.zeros(len(ids), L, dtype=torch.long)
        for k, i in enumerate(ids):
            input_ids[k, : len(i)] = torch.tensor(i)
            mask[k, : len(i)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}


def load_text_backbone(name: str, smoke: bool = False, dtype: str = "bf16", trust_remote_code: bool = False):
    from transformers import AutoModel, AutoTokenizer
    if smoke:
        from transformers import GPT2Config, GPT2Model
        model = GPT2Model(GPT2Config(n_layer=3, n_embd=32, n_head=2, vocab_size=256, n_positions=128))
        return model.eval(), CharTokenizer()
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "right"
    model = AutoModel.from_pretrained(name, torch_dtype=dtype_of(dtype), trust_remote_code=trust_remote_code)
    return model.eval().to(device()), tok


@torch.no_grad()
def text_hidden_states(model, tok, texts: Sequence[str], batch_size: int = 64, pool: str = "mean",
                       layers: Optional[Sequence[int]] = None, max_length: int = 128) -> List[np.ndarray]:
    """Per-layer pooled hidden states: list over layers of (N, D) float16 arrays.
    pool = 'mean' (over non-pad tokens) or 'last' (last non-pad token)."""
    dev = next(model.parameters()).device
    chunks: List[List[np.ndarray]] = []
    for s in range(0, len(texts), batch_size):
        enc = tok(list(texts[s:s + batch_size]), return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states
        use = range(len(hs)) if layers is None else layers
        m = enc["attention_mask"].unsqueeze(-1).float()
        pooled = []
        for l in use:
            h = hs[l].float()
            if pool == "mean":
                p = (h * m).sum(1) / m.sum(1).clamp_min(1)
            else:
                last = enc["attention_mask"].sum(1) - 1
                p = h[torch.arange(h.shape[0], device=dev), last]
            pooled.append(p.cpu().numpy().astype(np.float16))
        if not chunks:
            chunks = [[] for _ in pooled]
        for c, p in zip(chunks, pooled):
            c.append(p)
        if (s // batch_size) % 20 == 0:
            print(f"  {s + len(enc['input_ids'])}/{len(texts)}", flush=True)
    return [np.concatenate(c) for c in chunks]


def random_split(n: int, frac=(0.8, 0.1, 0.1), seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    split = np.zeros(n, dtype=np.int64)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    split[perm[a:b]] = 1
    split[perm[b:]] = 2
    return split

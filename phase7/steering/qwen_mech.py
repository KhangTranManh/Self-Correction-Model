"""Residual-stream hooks, logit lens and additive steering for Qwen2-family decoders.

State 0 is the embedding output; state s (1..L) is the output of decoder block s.
The lens applies the model's final RMSNorm and unembedding to a raw residual state, so the
lens at state L equals the model's logits.
"""

from __future__ import annotations

import contextlib

import torch


def blocks(model):
    return model.model.layers


def num_states(model) -> int:
    return len(blocks(model)) + 1


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


@contextlib.contextmanager
def capture(model, store: dict, attention: dict | None = None, attn_fn=None):
    """Fill `store[s]` with residual state s; with `attention`, fill `attention[s]` with
    the attention probabilities of block s, or `attn_fn(probs)` to reduce them on the fly
    (requires eager attention)."""
    reduce = attn_fn or (lambda w: w)
    handles = [model.model.embed_tokens.register_forward_hook(lambda m, i, o: store.__setitem__(0, o))]
    for s, block in enumerate(blocks(model), 1):
        handles.append(block.register_forward_hook(
            lambda m, i, o, s=s: store.__setitem__(s, _hidden(o))))
        if attention is not None:
            handles.append(block.self_attn.register_forward_hook(
                lambda m, i, o, s=s: attention.__setitem__(s, reduce(o[1]))))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def steer(model, state: int, vector: torch.Tensor | None, alpha: float = 1.0):
    """Add alpha * vector to the output of block `state` at every position."""
    if vector is None or alpha == 0 or state < 1:
        yield
        return
    block = blocks(model)[state - 1]
    cache = {}

    def hook(module, inputs, out):
        h = _hidden(out)
        key = (h.device, h.dtype)
        if key not in cache:
            cache[key] = (alpha * vector.float()).to(device=h.device, dtype=h.dtype)
        h = h + cache[key]
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def eager_attention(model):
    """Temporarily switch to eager attention so attention probabilities are returned."""
    old = model.config._attn_implementation
    model.config._attn_implementation = "eager"
    try:
        yield
    finally:
        model.config._attn_implementation = old


def lens_logits(model, h: torch.Tensor) -> torch.Tensor:
    """FP32 lens logits for raw residual rows h [T, d]."""
    head = model.lm_head
    return head(model.model.norm(h.to(head.weight.device))).float()


@torch.no_grad()
def lens_on_targets(model, h: torch.Tensor, targets: torch.Tensor, chunk: int = 256):
    """Per row: log-probability of the target token and the top-1 token id under the lens."""
    logps, tops = [], []
    for k in range(0, h.shape[0], chunk):
        logits = lens_logits(model, h[k:k + chunk])
        t = targets[k:k + chunk].to(logits.device)
        logps.append((logits.gather(-1, t[:, None])[:, 0] - logits.logsumexp(-1)).cpu())
        tops.append(logits.argmax(-1).cpu())
    return torch.cat(logps), torch.cat(tops)

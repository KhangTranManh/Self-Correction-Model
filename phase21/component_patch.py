"""Paired replacement of one attention-head context or one MLP branch output."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product

import torch

from phase20.multi_signal_conflict.window_path_patch import columns


@dataclass(frozen=True)
class ComponentSite:
    """Use one-based block numbers and zero-based heads and token positions."""

    block: int
    positions: tuple[int, ...]
    head: int | None = None


@contextmanager
def component_hook(model, site, operation):
    """Pass the selected slice to an observer or a replacement function."""
    layers = model.gpt_neox.layers
    if (not 1 <= site.block <= len(layers) or not site.positions or min(site.positions) < 0
            or len(set(site.positions)) != len(site.positions)):
        raise ValueError("Invalid component block or token positions")
    layer = layers[site.block - 1]

    def edit(tensor, region):
        if tensor.ndim != 3 or tensor.shape[0] != 1 or max(site.positions) >= tensor.shape[1]:
            raise ValueError("Use a single aligned sequence with valid token positions")
        positions = list(site.positions)
        selected = tensor[:, positions, region]
        replacement = operation(selected)
        if replacement is None:
            return None
        if replacement.shape != selected.shape or not torch.isfinite(replacement).all():
            raise ValueError("Component replacement has the wrong shape or non-finite values")
        patched = tensor.clone()
        patched[:, positions, region] = replacement.to(device=selected.device, dtype=selected.dtype)
        return patched

    if site.head is None:
        def mlp_hook(_module, _inputs, output):
            return edit(output, slice(None))

        handle = layer.post_mlp_dropout.register_forward_hook(mlp_hook)
    else:
        attention = layer.attention
        if not 0 <= site.head < model.config.num_attention_heads:
            raise ValueError("Invalid attention head")
        region = columns(attention, site.head)

        def head_hook(_module, inputs):
            replacement = edit(inputs[0], region)
            return None if replacement is None else (replacement, *inputs[1:])

        handle = attention.dense.register_forward_pre_hook(head_hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def paired_replacement(model, inputs, candidates, site):
    """Return both directions, self-shams and half-dose replacements for one site."""
    first, second = inputs
    if first.ndim != 2 or first.shape[0] != 1 or first.shape != second.shape:
        raise ValueError("A component swap requires two aligned single-sequence tensors")
    if len(candidates) != 2 or len(set(candidates)) != 2:
        raise ValueError("Supply two distinct candidate token IDs")

    def logits(tokens):
        result = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1, candidates].float()
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite candidate logits")
        return result

    activations, baseline = [], []
    for tokens in inputs:
        captured = []

        def save(value):
            captured.append(value.detach().clone())

        with component_hook(model, site, save):
            baseline.append(logits(tokens))
        if len(captured) != 1:
            raise ValueError("Expected one component activation per forward pass")
        activations.append(captured[0])

    records = []
    for index, tokens in enumerate(inputs):
        with component_hook(model, site, lambda _value: activations[index]):
            sham = logits(tokens)
        if not torch.equal(sham, baseline[index]):
            raise ValueError("A self-replacement changed the candidate logits")
        with component_hook(model, site, lambda _value: activations[1 - index]):
            swapped = logits(tokens)
        with component_hook(model, site, lambda value: (value.float() + activations[1 - index].float()) * .5):
            half_dose = logits(tokens)
        records.append({"native": baseline[index].tolist(), "self_sham": sham.tolist(),
                        "donor": baseline[1 - index].tolist(), "swapped": swapped.tolist(),
                        "half_dose": half_dose.tolist()})
    return records


@contextmanager
def block_input_site(model, block, position, operation):
    """Observe or replace the incoming residual at one token in one block."""
    layer = model.gpt_neox.layers[block - 1]

    def hook(_module, args, kwargs):
        residual = args[0] if args else kwargs["hidden_states"]
        value = residual[:, position:position + 1]
        if value.shape[:2] != (1, 1):
            raise ValueError("Use an aligned single sequence and a valid token position")
        replacement = operation(value)
        if replacement is None:
            return None
        if replacement.shape != value.shape or not torch.isfinite(replacement).all():
            raise ValueError("Residual replacement differs in shape or contains non-finite values")
        patched = residual.clone()
        patched[:, position:position + 1] = replacement.to(device=value.device, dtype=value.dtype)
        return ((patched, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": patched})

    handle = layer.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def late_factorial(model, inputs, candidates, site):
    """Cross the incoming residual and MLP write at one token in both directions."""
    first, second = inputs
    if (first.ndim != 2 or first.shape[0] != 1 or first.shape != second.shape or site.head is not None
            or len(site.positions) != 1 or not 1 <= site.block <= len(model.gpt_neox.layers)
            or not 0 <= site.positions[0] < first.shape[1] or len(candidates) != 2 or len(set(candidates)) != 2):
        raise ValueError("Use two aligned prompts, two candidates and a single MLP token site")
    pos = site.positions[0]

    def logits(tokens):
        result = model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1, candidates].float()
        if not torch.isfinite(result).all():
            raise ValueError("Non-finite native candidate logits")
        return result

    def save_into(records):
        def save(value):
            records.append(value.detach().clone())
        return save

    base = []
    for tokens in inputs:
        residuals, writes = [], []
        with block_input_site(model, site.block, pos, save_into(residuals)), component_hook(model, site, save_into(writes)):
            scores = logits(tokens)
        if len(residuals) != 1 or len(writes) != 1:
            raise ValueError("Expected one residual and one MLP capture per forward pass")
        base.append((residuals[0], writes[0], scores))
    output = []
    for recipient, tokens in enumerate(inputs):
        cells = {}
        donor = 1 - recipient
        for residual_source, mlp_source in product((0, 1), repeat=2):
            chosen_residual = base[recipient ^ residual_source][0]
            chosen_write = base[recipient ^ mlp_source][1]
            with block_input_site(model, site.block, pos, lambda _value: chosen_residual), \
                    component_hook(model, site, lambda _value: chosen_write):
                trial = logits(tokens)
            if (residual_source, mlp_source) == (0, 0) and not torch.equal(trial, base[recipient][2]):
                raise ValueError("The 00 factorial control differs from its native logits")
            cells[f"{residual_source}{mlp_source}"] = trial.tolist()
        output.append({"native": base[recipient][2].tolist(), "donor_native": base[donor][2].tolist(), "cells": cells})
    return output

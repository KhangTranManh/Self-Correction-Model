"""Residual-stream readout and patching for GPT-NeoX (Pythia) models.

State index 0 is the embedding output. State i (1..L) is the output of transformer block i-1.
The logit lens applies the model's own final layer norm and unembedding to a state.
"""

from contextlib import contextmanager

import torch


def blocks(model):
    return model.gpt_neox.layers


def state_count(model):
    return len(blocks(model)) + 1


def _modules(model):
    return [model.gpt_neox.embed_in, *blocks(model)]


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def hooks(model, fn_by_state):
    """Register forward hooks. fn_by_state maps state index to fn(hidden) run in place."""
    handles = []
    modules = _modules(model)
    for state, fn in fn_by_state.items():
        def hook(_module, _inputs, output, fn=fn):
            fn(_hidden(output))
        handles.append(modules[state].register_forward_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def encode(tokenizer, prompt, candidates):
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    ids = []
    for candidate in candidates:
        full = tokenizer.encode(f"{prompt} {candidate}", add_special_tokens=False)
        if len(full) != len(prefix) + 1 or full[:-1] != prefix:
            raise ValueError(f"{candidate!r} is not one continuation token after {prompt!r}")
        ids.append(full[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate tokens must differ")
    return prefix, ids


@torch.no_grad()
def lens_batch(model, sequences, candidate_ids, device):
    """Run right-padded sequences and return lens margins per state at the last real token.

    Returns final logits (n, 2) and margins (n, states) where margin = logit[c0] - logit[c1].
    """
    count = state_count(model)
    lengths = [len(seq) for seq in sequences]
    width = max(lengths)
    pad = model.config.eos_token_id
    ids = torch.full((len(sequences), width), pad, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, seq in enumerate(sequences):
        ids[row, :len(seq)] = torch.tensor(seq)
        mask[row, :len(seq)] = 1
    last = torch.tensor(lengths, device=device) - 1
    rows = torch.arange(len(sequences), device=device)
    captured = {}

    def grab(state):
        def fn(hidden):
            captured[state] = hidden[rows, last].clone()
        return fn

    with hooks(model, {state: grab(state) for state in range(count)}):
        hidden = model.gpt_neox(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
    final = model.embed_out(hidden[rows, last]).float()
    cand = torch.tensor(candidate_ids, device=device)
    final_pair = torch.stack([final[rows, cand[:, 0]], final[rows, cand[:, 1]]], dim=1)
    weight = model.embed_out.weight[cand].float()
    margins = []
    for state in range(count):
        normed = model.gpt_neox.final_layer_norm(captured[state]).float()
        pair = torch.einsum("nd,nkd->nk", normed, weight)
        margins.append(pair[:, 0] - pair[:, 1])
    return final_pair.cpu(), torch.stack(margins, dim=1).cpu()


@torch.no_grad()
def all_states(model, sequence, device, candidate_ids):
    """Return every residual state (states, length, d) and the FP32 candidate margin for one sequence."""
    count = state_count(model)
    captured = {}

    def grab(state):
        def fn(hidden):
            captured[state] = hidden[0].clone()
        return fn

    with hooks(model, {state: grab(state) for state in range(count)}):
        hidden = model.gpt_neox(input_ids=torch.tensor([sequence], device=device)).last_hidden_state
        pair = model.embed_out.weight[list(candidate_ids)].float() @ hidden[0, -1].float()
    return torch.stack([captured[state] for state in range(count)]), float(pair[0] - pair[1])


@torch.no_grad()
def patched_margins(model, sequence, cells, sources, candidate_ids, device, batch_size):
    """Patch one corrupted sequence at many cells and return the final-token margin for each.

    cells: list of (state, position). sources: tensor (len(cells), d) giving the replacement vector.
    The margin is logit[candidate_ids[0]] - logit[candidate_ids[1]] at the last position.
    """
    results = []
    base = torch.tensor(sequence, device=device)
    weight = model.embed_out.weight[list(candidate_ids)].float()
    for start in range(0, len(cells), batch_size):
        chunk = cells[start:start + batch_size]
        vectors = sources[start:start + batch_size].to(device)
        by_state = {}
        for row, (state, position) in enumerate(chunk):
            by_state.setdefault(state, []).append((row, position))

        def patcher(entries):
            index_rows = torch.tensor([row for row, _ in entries], device=device)
            index_pos = torch.tensor([pos for _, pos in entries], device=device)

            def fn(hidden):
                hidden[index_rows, index_pos] = vectors[index_rows].to(hidden.dtype)
            return fn

        with hooks(model, {state: patcher(entries) for state, entries in by_state.items()}):
            hidden = model.gpt_neox(input_ids=base.unsqueeze(0).expand(len(chunk), -1)).last_hidden_state
        # Candidate logits in FP32 so small patch effects are not lost to FP16 output rounding.
        pair = hidden[:, -1].float() @ weight.T
        results.append(pair[:, 0] - pair[:, 1])
    return torch.cat(results).cpu()

"""Check the output hook and parallel residual identity on CPU in FP32."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from phase20.conflict_map.design import write
from phase20.multi_signal_conflict.window_path_patch import columns
from phase21.component_patch import ComponentSite, component_hook


def branch_terms(previous, attention, mlp, direction, eps):
    """Split one raw margin change into its two writes and normalization."""
    current = previous + attention + mlp
    before = (previous.var(correction=0) + eps).rsqrt()
    after = (current.var(correction=0) + eps).rsqrt()
    return torch.stack((attention @ direction * after, mlp @ direction * after,
                        previous @ direction * (after - before)))


def check_branches():
    rng = torch.Generator().manual_seed(22)
    before, attention, mlp, delta, ln_weight, ln_bias, unembedding = torch.randn(7, 16, generator=rng) / 4
    epsilon = 1e-5
    direction = ln_weight * unembedding
    direction -= direction.mean()

    def margin(residual):
        return F.layer_norm(residual, residual.shape, ln_weight, ln_bias, epsilon) @ unembedding

    observed, components = [], []
    for incoming, attn, feedforward in ((before, attention, mlp), (before + delta, attention - delta / 2, mlp + delta / 5),
                                        (before, attention, mlp)):
        observed.append(margin(incoming + attn + feedforward) - margin(incoming))
        components.append(branch_terms(incoming, attn, feedforward, direction, epsilon))
    raw = torch.stack(observed)
    terms = torch.stack(components)
    closure = (raw - terms.sum(dim=-1)).abs().max().item()
    paired_closure = ((raw[1] - raw[2]) - (terms[1] - terms[2]).sum()).abs().item()
    if max(closure, paired_closure) > 1e-6:
        raise ValueError("FP32 branch decomposition failed")
    return {"raw_margin_reconstruction_max_error": closure, "paired_branch_reconstruction_error": paired_closure}


@torch.inference_mode()
def check_hook():
    torch.manual_seed(22)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=64, hidden_size=64, num_attention_heads=32,
                                            intermediate_size=128, num_hidden_layers=18, rotary_pct=1.,
                                            attn_implementation="sdpa")).eval()
    inputs = (torch.tensor([[1, 5, 8, 3, 9]]), torch.tensor([[1, 4, 7, 3, 9]]))
    site = ComponentSite(18, (inputs[0].shape[1] - 1,), head=21)
    module = model.gpt_neox.layers[site.block - 1].attention
    region = columns(module, site.head)

    def forward(x, operation=lambda _: None):
        captured = []
        with component_hook(model, site, operation), sdpa_kernel(SDPBackend.MATH):
            hook = module.dense.register_forward_pre_hook(lambda _module, args: captured.append(args[0].clone()))
            try:
                scores = model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1]
            finally:
                hook.remove()
        context, = captured
        return scores, context

    baselines = [forward(x) for x in inputs]
    deltas = []
    for i, x in enumerate(inputs):
        native, context = baselines[i]
        donor = baselines[1 - i][1][:, list(site.positions), region]
        for dose in (0., .5, 1.):
            target = context[:, list(site.positions), region].lerp(donor, dose)
            actual, edited = forward(x, lambda _: target)
            expected = context.clone()
            expected[:, list(site.positions), region] = target
            if not torch.equal(edited, expected):
                raise ValueError("Hook touched an unselected token or head")
            difference = (actual - native).abs().max().item()
            if dose == 0. and difference > 1e-6:
                raise ValueError("FP32 hook sham failed")
            deltas.append(difference)
    if min(deltas[2], deltas[5]) <= 1e-6:
        raise ValueError("Full-dose fixture should exercise both swap directions")
    return {"dtype": "float32", "self_sham_logit_max_error": max(deltas[0], deltas[3]),
            "full_dose_logit_change_by_direction": [deltas[2], deltas[5]], "checked_doses": [0., .5, 1.]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase22/iip/r22-0"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    write(args.output / "fixture.json", {"hook": check_hook(), "branch_math": check_branches()})
    print("FP32 hook and branch fixtures verified.")


if __name__ == "__main__":
    main()

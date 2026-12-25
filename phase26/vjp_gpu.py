"""One-block-at-a-time pullbacks and finite patch checks."""
import torch


def trajectory(model, reference, start, state):
    states = {start: state}
    with torch.no_grad():
        for i, layer in enumerate(model.gpt_neox.layers[start:], start):
            state = layer(state, **reference[i][1])[0]
            states[i + 1] = state
    return states


def margin_at(model, state, pair):
    # The native unembedding rounds two logits separately before subtraction.
    z = readout(model, state)
    return z[pair[0]] - z[pair[1]]


def pullbacks(model, reference, states, pair, start):
    final = len(model.gpt_neox.layers)
    with torch.enable_grad():
        point = states[final].detach().requires_grad_(True)
        gradient, = torch.autograd.grad(margin_at(model, point, pair), point)
        result = {final: gradient}
        for i in range(final - 1, start - 1, -1):
            point = states[i].detach().requires_grad_(True)
            output = model.gpt_neox.layers[i](point, **reference[i][1])[0]
            gradient, = torch.autograd.grad(output, point, grad_outputs=gradient)
            result[i] = gradient
    assert all(torch.isfinite(g).all() for g in result.values()), "non-finite residual derivative"
    return result


def evaluate_direction(model, reference, boundary, base, delta, gradient, pair, doses):
    dot = (gradient.float() * delta).sum().item()
    norm, sensitivity = delta.norm().item(), gradient.float().norm().item()
    with torch.no_grad():
        native = replay_suffix(model, reference, boundary, base)
        margin = (native[pair[0]] - native[pair[1]]).item()
        values = {}
        for dose in doses:
            patch = (base.float() + dose * delta).to(base.dtype)
            changed = replay_suffix(model, reference, boundary, patch)
            after = (changed[pair[0]] - changed[pair[1]]).item()
            realized = patch.float() - base.float()
            values[str(dose)] = dict(
                margin=after, exact=after-margin, nominal=dose*dot,
                realized=(gradient.float()*realized).sum().item(),
                changed_elements=int(torch.count_nonzero(realized)),
            )
    return dict(boundary=boundary, margin=margin, norm=norm, sensitivity=sensitivity,
                cosine=dot/(norm*sensitivity) if norm and sensitivity else None,
                derivative=dot, doses=values)


def sensitivity_trial(model, ref, donor, native, arm, options, doses):
    final = len(model.gpt_neox.layers)
    pair = [options[i] for i in arm["margin"]]
    base = ref[9][0]
    cue_transfer = base.clone()
    cue_transfer[0, arm["cue"]] = donor[9][0][0, arm["cue"]]
    clean = trajectory(model, ref, 9, base)
    treated = trajectory(model, ref, 9, cue_transfer)
    original = readout(model, clean[final])
    shifted = readout(model, treated[final])
    assert torch.equal(original, native), "native VJP trajectory replay"
    for output, name in ((original, "m00"), (shifted, "m10")):
        expected = torch.tensor(arm["reference"][name], device=output.device)
        assert torch.equal(output[options], expected), "frozen 26A candidate parity"
    gradient = pullbacks(model, ref, clean, pair, 9)
    treated_gradient = pullbacks(model, ref, treated, pair, 18)[18]
    results = {}

    def evaluate(name, boundary, delta, anchor=clean, derivative=None):
        g = gradient[boundary] if derivative is None else derivative
        result = evaluate_direction(model, ref, boundary, anchor[boundary], delta, g, pair, doses)
        results[name] = result

    evaluate("cue", 9, cue_transfer.float() - base.float())
    for s in (18, 26, 27, 28, 29, 30, 31, 32):
        query_delta = torch.zeros_like(clean[s], dtype=torch.float32)
        query_delta[0, -1] = treated[s][0, -1].float() - clean[s][0, -1].float()
        evaluate(f"query_S{s}", s, query_delta)

    full = treated[19].float() - clean[19].float()
    with torch.enable_grad():
        x = clean[19].detach().requires_grad_(True)
        lens_gradient, = torch.autograd.grad(margin_at(model, x, pair), x)
    axis = lens_gradient.float()
    direct = axis * ((full * axis).sum() / axis.square().sum().clamp_min(1e-20))
    remainder = full - direct
    for label, vector in (("full", full), ("direct", direct), ("remainder", remainder)):
        evaluate(f"S19_{label}", 19, vector)
        results[f"S19_{label}"]["local_lens_slope"] = (axis*vector).sum().item()

    with torch.no_grad():
        _, clean_cache = receiver_run(model, ref, 17, clean[17], 18, with_local=True)
        _, treated_cache = receiver_run(model, ref, 17, treated[17], 18, with_local=True)
        assert torch.equal(treated_cache["local"], treated[18][0, -1])
        width = model.config.hidden_size // model.config.num_attention_heads
        for op in ("head", "Q"):
            value = component(clean_cache, op, [-1], 21, width)
            clamped, cache = receiver_run(model, ref, 17, treated[17], 18,
                                          (op, value, [-1], 21), with_local=True)
            expected = torch.tensor(arm["reference"]["arms"][op]["m11"], device=clamped.device)
            assert torch.equal(clamped[options], expected), "frozen 26A receiver parity"
            delta = torch.zeros_like(treated[18], dtype=torch.float32)
            delta[0, -1] = cache["local"].float() - treated_cache["local"].float()
            evaluate(f"B18H21_{op}", 18, delta, treated, treated_gradient)
            target = (clamped[pair[0]] - clamped[pair[1]]).item()
            assert results[f"B18H21_{op}"]["doses"]["1.0"]["margin"] == target, "receiver residual equivalence"
    return results

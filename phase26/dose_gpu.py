"""Locked Phase 26 dose, reversal, restoration and matched-noise replay."""
import torch


def locked_s19(model, clean, treated, pair):
    x = clean[19].detach().requires_grad_(True)
    axis, = torch.autograd.grad(margin_at(model, x, pair), x)
    axis = axis.float()
    full = treated[19].float() - clean[19].float()
    direct = axis * ((full * axis).sum() / axis.square().sum().clamp_min(1e-20))
    return {"full": full, "direct": direct, "remainder": full - direct}


def receiver_vectors(model, ref, clean, treated):
    vectors = {}
    width = model.config.hidden_size // model.config.num_attention_heads
    with torch.no_grad():
        _, home = receiver_run(model, ref, 17, clean[17], 18, with_local=True)
        for op in ("head", "Q"):
            slot = component(home, op, [-1], 21, width)
            final, cache = receiver_run(model, ref, 17, treated[17], 18, (op, slot, [-1], 21), with_local=True)
            delta = torch.zeros_like(treated[18], dtype=torch.float32)
            delta[0, -1] = cache["local"].float() - treated[18][0, -1].float()
            vectors[op] = (delta, final)
    return vectors


def dose_noise(delta, seed):
    generator = torch.Generator(device=delta.device).manual_seed(seed)
    support = delta.ne(0).any(dim=-1, keepdim=True)
    noise = torch.randn(delta.shape, device=delta.device, dtype=delta.dtype, generator=generator) * support
    noise -= delta * ((noise * delta).sum() / delta.square().sum().clamp_min(1e-20))
    return noise * (delta.norm() / noise.norm().clamp_min(1e-20))


def dose_trial(model, ref, donor, native, arm, options, doses, seed):
    pair = [options[i] for i in arm["margin"]]
    base = ref[9][0]
    cue = base.clone()
    cue[0, arm["cue"]] = donor[9][0][0, arm["cue"]]
    clean = trajectory(model, ref, 9, base)
    treated = trajectory(model, ref, 9, cue)
    g = pullbacks(model, ref, clean, pair, 9)
    g18 = pullbacks(model, ref, treated, pair, 18)[18]
    assert torch.equal(readout(model, clean[32]), native), "native exact replay"
    routes = {"cue": (9, base, cue.float() - base.float(), g[9])}
    for name, vector in locked_s19(model, clean, treated, pair).items():
        routes["S19_"+name] = (19, clean[19], vector, g[19])
    for name, (vector, final) in receiver_vectors(model, ref, clean, treated).items():
        routes["B18H21_"+name] = (18, treated[18], vector, g18)
        assert final[options].tolist() == arm["reference"]["arms"][name]["m11"], "receiver replay"
    results = {}
    for j, (name, (boundary, state, vector, derivative)) in enumerate(routes.items()):
        outcome = evaluate_direction(model, ref, boundary, state, vector, derivative, pair, doses)
        control = dose_noise(vector, seed+j)
        with torch.no_grad():
            baseline = replay_suffix(model, ref, boundary, state)
            patch = (state.float()+control).to(state.dtype)
            z = replay_suffix(model, ref, boundary, patch)
            def difference(values):
                return (values[pair[0]]-values[pair[1]]).item()
            patch.copy_(state)
            assert torch.equal(replay_suffix(model, ref, boundary, patch), baseline), "exact restoration"
        assert outcome["doses"]["0.0"]["exact"] == 0., "zero-dose sham"
        expected = arm["dose_replay"][name]
        assert all(outcome["doses"][a]["exact"] == value for a,value in expected.items()), "26B endpoint replay"
        outcome.update(control=dict(exact=difference(z)-difference(baseline), norm=control.norm().item(),
                                    dot=(control*vector).sum().item()),
                       restored=True)
        results[name] = outcome
    return results

"""Trace matched finite and tangent changes across GPT-NeoX blocks."""
import torch


def step_writes(layer, state, kwargs, parameters=None):
    writes = {}

    def save(name):
        def hook(module, inputs, output):
            writes[name] = output[0] if isinstance(output, tuple) else output
        return hook

    hooks = (layer.attention.register_forward_hook(save("attention")),
             layer.mlp.register_forward_hook(save("mlp")))
    try:
        outputs = (layer(state, **kwargs) if parameters is None
                   else torch.func.functional_call(layer, parameters, (state,), kwargs))
    finally:
        for hook in hooks:
            hook.remove()
    return outputs[0], writes["attention"], writes["mlp"]


def tangent_step(layer, point, direction, kwargs):
    def cast(value):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.float()
        if isinstance(value, tuple):
            return tuple(cast(t) for t in value)
        return value

    parameters = {name: value.detach().float() for name, value in layer.named_parameters()}
    inputs = {k: cast(v) for k, v in kwargs.items()}
    with torch.no_grad():
        return torch.func.jvp(lambda h: step_writes(layer, h, inputs, parameters),
                              (point.float(),), (direction,))


def propagation_trial(model, ref, donor, native, arm, options, doses):
    start, final = 19, len(model.gpt_neox.layers)
    pair = [options[i] for i in arm["margin"]]
    with torch.no_grad():
        cue = ref[9][0].clone()
        cue[0, arm["cue"]] = donor[9][0][0, arm["cue"]]
        state = incoming_to(model, ref, 9, ref[9][0], start)
        transferred = incoming_to(model, ref, 9, cue, start)
        clean, writes = {start: state}, {}
        for i, layer in enumerate(model.gpt_neox.layers[start:], start):
            y, attention, mlp = step_writes(layer, clean[i], ref[i][1])
            clean[i+1], writes[i+1] = y, (attention, mlp)
        assert torch.equal(readout(model, clean[final]), native), "clean trace parity"

    x = state.detach().requires_grad_(True)
    local, = torch.autograd.grad(margin_at(model, x, pair), x)
    axis = local.float()
    full = transferred.float() - state.float()
    direct = axis * ((full*axis).sum() / axis.square().sum().clamp_min(1e-20))
    ln = model.gpt_neox.final_layer_norm
    weight = (model.embed_out.weight[pair[0]].float() - model.embed_out.weight[pair[1]].float()) * ln.weight.float()
    weight = weight - weight.mean()
    anchor_sigma = (state[0,-1].float().var(correction=0) + ln.eps).sqrt()

    def lens_inputs(h):
        query = h[0,-1].float()
        centered = query-query.mean()
        sigma = (centered.square().mean() + ln.eps).sqrt()
        return centered, sigma

    def lens(h):
        z, sigma = lens_inputs(h)
        return (weight*z).sum()/sigma

    result = {}
    for route, vector in (("full",full),("direct",direct),("remainder",full-direct)):
        tangents = {start:vector}
        shadow_query_drift = {start: 0.}
        tangent_branches = {}
        for i in range(start, final):
            layer = model.gpt_neox.layers[i]
            kwargs = ref[i][1]
            primal, derivatives = tangent_step(layer, clean[i], tangents[i], kwargs)
            shadow_query_drift[i+1] = (primal[0][0,-1]-clean[i+1][0,-1].float()).norm().item()
            tangents[i+1], tangent_branches[i+1] = derivatives[0], derivatives[1:]
            assert all(torch.isfinite(p).all() for p in derivatives), "non-finite JVP"

        cases = {}
        for dose in doses:
            with torch.no_grad():
                current = (state.float()+dose*vector).to(state.dtype)
                records = []
                previous_fixed = previous_dynamic = None
                for s in range(start, final+1):
                    point = clean[s]
                    delta = current.float()-point.float()
                    actual = delta[0,-1]
                    predicted = tangents[s][0,-1].float()*dose
                    fixed = (weight*actual).sum()/anchor_sigma
                    raw, sigma = lens_inputs(point)
                    lens_gradient = weight/sigma-raw*(weight*raw).sum()/(raw.numel()*sigma.pow(3))
                    dynamic = lens(current)-lens(point)
                    exact = margin_at(model,current,pair)-margin_at(model,point,pair)
                    a = m = rounding = scaling = a_jvp = m_jvp = None
                    if s > start:
                        a = (weight*(attention[0,-1].float()-writes[s][0][0,-1].float())).sum()/anchor_sigma
                        m = (weight*(mlp[0,-1].float()-writes[s][1][0,-1].float())).sum()/anchor_sigma
                        rounding = (fixed-previous_fixed)-a-m
                        scaling = (dynamic-previous_dynamic)-(fixed-previous_fixed)
                        a_jvp = (weight*tangent_branches[s][0][0,-1].float()).sum()*dose/anchor_sigma
                        m_jvp = (weight*tangent_branches[s][1][0,-1].float()).sum()*dose/anchor_sigma
                    records.append(dict(
                        state=s, exact=exact.item(), jvp=(lens_gradient*predicted).sum().item(),
                        fixed=fixed.item(), fixed_jvp=((weight*predicted).sum()/anchor_sigma).item(),
                        dynamic=dynamic.item(), residual_norm=delta.norm().item(),
                        query_norm=actual.norm().item(), query_jvp_norm=predicted.norm().item(),
                        query_error=(actual-predicted).norm().item(),
                        shadow_query_drift=shadow_query_drift[s],
                        attention=None if a is None else a.item(), mlp=None if m is None else m.item(),
                        rounding=None if rounding is None else rounding.item(),
                        scaling=None if scaling is None else scaling.item(),
                        attention_jvp=None if a_jvp is None else a_jvp.item(),
                        mlp_jvp=None if m_jvp is None else m_jvp.item(),
                    ))
                    previous_fixed, previous_dynamic = fixed, dynamic
                    if s < final:
                        current, attention, mlp = step_writes(model.gpt_neox.layers[s], current, ref[s][1])
            expected = arm["s19"][route]["doses"][str(dose)]["exact"]
            assert records[-1]["exact"] == expected, "26B S32 finite-patch replay"
            cases[str(dose)] = records
        result[route] = dict(archived_vjp=arm["s19"][route]["derivative"], doses=cases)
    return result

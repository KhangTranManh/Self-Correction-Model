"""Local directional effects on a frozen scalar margin."""
import torch


def directional_effect(margin, state, delta):
    point = state.detach().requires_grad_(True)
    gradient, = torch.autograd.grad(margin(point), point)
    magnitude = delta.norm()
    sensitivity = gradient.norm()
    effect = (gradient * delta).sum()
    scale = magnitude * sensitivity
    return dict(effect=effect.item(), norm=magnitude.item(), sensitivity=sensitivity.item(),
                cosine=(effect / scale).item() if scale.item() else None)


def fixture():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    with torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH):
        torch.manual_seed(26)
        config = GPTNeoXConfig(vocab_size=64, hidden_size=32, num_attention_heads=4,
                               intermediate_size=64, num_hidden_layers=3, rotary_pct=.5,
                               attn_implementation="sdpa", use_cache=False)
        model = GPTNeoXForCausalLM(config).double().eval().requires_grad_(False)
        layers = model.gpt_neox.layers
        entries = []

        def capture(module, args, kwargs):
            entries.append((args[0], dict(kwargs)))

        hooks = [layer.register_forward_pre_hook(capture, with_kwargs=True) for layer in layers]
        try:
            native = model(torch.tensor([[1, 4, 8, 9, 12, 5]])).logits[0, -1]
        finally:
            for hook in hooks:
                hook.remove()

        state = entries[1][0]
        delta = torch.zeros_like(state)
        delta[:, [1, 3, 5]] = torch.randn_like(delta[:, [1, 3, 5]])
        delta /= delta.norm()

        def block(i, x):
            return layers[i](x, **entries[i][1])[0]

        def margin_readout(x):
            values = model.embed_out(model.gpt_neox.final_layer_norm(x[:, -1]))[0]
            return values[17] - values[11]

        def margin(x):
            return margin_readout(block(2, block(1, x)))

        derivative = directional_effect(margin, state, delta)
        _, direct = torch.autograd.functional.jvp(margin, state, delta, strict=True)
        point, tangent = state, delta
        for i in (1, 2):
            point, tangent = torch.autograd.functional.jvp(lambda x: block(i, x), point, tangent, strict=True)
        _, chained = torch.autograd.functional.jvp(margin_readout, point, tangent, strict=True)
        step = 1e-5
        observed = (margin(state + step * delta) - margin(state - step * delta)) / (2 * step)
        parity = abs(margin(state).item() - (native[17] - native[11]).item())
        checks = dict(native_margin_error=parity, vjp_jvp_error=abs(derivative["effect"] - direct.item()),
                      chained_jvp_error=abs((direct - chained).item()),
                      finite_difference_error=abs((direct - observed).item()))
        if max(checks.values()) > 1e-7 or abs(direct.item()) < 1e-6:
            raise ValueError(f"Derivative fixture failed: {checks}")
        coarse_step = 1e-4
        coarse = (margin(state + coarse_step * delta) - margin(state - coarse_step * delta)) / (2 * coarse_step)
        return dict(dtype="float64", tokens=[1, 3, 5], step=step, finite_difference=observed.item(),
                    coarse_step=coarse_step, coarse_finite_difference_error=abs((direct - coarse).item()),
                    **derivative, **checks)

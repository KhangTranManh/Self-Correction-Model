"""Check query-only write replacement on a random, tiny GPT-NeoX CPU model."""
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM


@torch.no_grad()
def exercise():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        cfg = GPTNeoXConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=3, num_attention_heads=4, use_cache=False,
                            use_parallel_residual=True, max_position_embeddings=32, rotary_pct=0.5)
        model = GPTNeoXForCausalLM(cfg).float().eval()
    # Parallel MLP needs a preceding attention block to see the verdict.
    block = model.gpt_neox.layers[1]
    n = torch.tensor([[7, 12, 5, 11, 23]])
    v = torch.tensor([[7, 12, 5, 18, 23]])

    def run(ids, replacement=None):
        cache = {}

        def capture(module, args, result):
            cache["attention"] = result[0] if isinstance(result, tuple) else result

        def patch(module, args, result):
            cache["write"] = result[:, -1].clone()
            if replacement is not None:
                assert result[:, -1].shape == replacement.shape and replacement.dtype == result.dtype
                result = result.clone()
                result[:, -1] = replacement
            cache["used"] = result
            return result

        handles = [block.attention.register_forward_hook(capture), block.mlp.register_forward_hook(patch)]
        try:
            out = model(ids, output_hidden_states=True)
        finally:
            for handle in handles:
                handle.remove()
        residual = out.hidden_states[1] + cache["attention"] + cache["used"]
        error = (out.hidden_states[2] - residual).abs().max().item()
        if error > 1e-6:
            raise ValueError("residual mismatch")
        return out.logits[:, -1], cache["write"], error

    m00, wn, e0 = run(n)
    m10, wv, e1 = run(v)
    m01, _, e2 = run(n, wn)
    m11, _, e3 = run(v, wn)
    doses = [run(n, wn + d * (wv - wn))[0] for d in (0., .5, 1.)]
    if not all(torch.equal(a, b) for a, b in [(m00, m01), (m00, doses[0]), (m10, run(v)[0])]):
        raise ValueError("sham or restoration drift")
    torch.testing.assert_close(doses[-1], run(n, wv)[0], rtol=0, atol=1e-6)
    if torch.equal(m11, m10) or torch.equal(doses[0], doses[1]):
        raise ValueError("inactive patch")
    return dict(model="tiny random GPT-NeoX FP32", self_sham_exact=True, restored=True,
                max_residual_error=max(e0, e1, e2, e3), doses=[0, .5, 1])

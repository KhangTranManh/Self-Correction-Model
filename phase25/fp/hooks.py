"""B27-B32 functional profiling hooks, per-head/MLP decomposition, and causal interventions."""
import math
import torch

from phase24.hooks import collect, integrity, readout, replay


def lens_readout(model, state, fixed_scale=None):
    """Project a single-token or [1, T, D] residual state to vocab logits.

    Separates native final LayerNorm readout from fixed-scale unembedding so
    B32 computation is not conflated with final normalization gain.
    """
    net = model.gpt_neox
    vec = state[:, -1:] if state.ndim == 3 else state.view(1, 1, -1)
    if fixed_scale is None:
        return model.embed_out(net.final_layer_norm(vec))[0, -1].float()
    return model.embed_out(vec * fixed_scale)[0, -1].float()


def span_mean(tensor, span):
    """Return mean vector over token span [lo, hi) from a [1, T, D] tensor."""
    lo, hi = span
    return tensor[0, lo:hi].float().mean(dim=0)


def collect_b27_32(model, tokens, first=27):
    """Capture S(first-1)..S32 states and parallel attention/MLP branches."""
    return collect(model, tokens, first)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary(q, k, cos, sin):
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return torch.cat((q_embed, q_pass), dim=-1), torch.cat((k_embed, k_pass), dim=-1)


def inspect_attention_block(model, block, ln_input, kwargs, query_pos=-1):
    """Decompose GPT-NeoX attention at `block` (1-based) into per-head Q, K, V,
    attention weights from `query_pos`, and per-head OV write vectors.

    Verifies exact additive decomposition: sum(head_ov) + dense.bias == attention_out.
    """
    layer = model.gpt_neox.layers[block - 1]
    attn = layer.attention
    bsz, seq_len, hidden = ln_input.shape
    num_heads = model.config.num_attention_heads
    head_dim = hidden // num_heads

    qkv = attn.query_key_value(ln_input)
    qkv = qkv.view(bsz, seq_len, num_heads, 3 * head_dim)
    q = qkv[..., :head_dim].permute(0, 2, 1, 3)
    k = qkv[..., head_dim : 2 * head_dim].permute(0, 2, 1, 3)
    v = qkv[..., 2 * head_dim :].permute(0, 2, 1, 3)

    pos_emb = kwargs.get("position_embeddings")
    if pos_emb is not None:
        cos, sin = pos_emb
        q, k = _apply_rotary(q, k, cos, sin)

    q_idx = seq_len + query_pos if query_pos < 0 else query_pos
    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q[:, :, q_idx : q_idx + 1, :].float(), k.float().transpose(-2, -1)) * scale
    mask = torch.arange(seq_len, device=scores.device) > q_idx
    scores = scores.masked_fill(mask.view(1, 1, 1, seq_len), float("-inf"))
    weights = torch.softmax(scores, dim=-1)[0, :, 0, :]  # [H, T]

    # Per-head value context: [H, head_dim]
    ctx = torch.einsum("ht,htd->hd", weights, v[0].float())
    # dense.weight has shape [hidden, hidden]; columns [h*head_dim:(h+1)*head_dim] map head h
    w_o = attn.dense.weight.view(hidden, num_heads, head_dim)
    head_ov = torch.einsum("dhk,hk->hd", w_o, ctx.to(w_o.dtype)).float()  # [H, hidden]
    bias = attn.dense.bias.float() if attn.dense.bias is not None else torch.zeros(hidden, device=ln_input.device)
    reconstructed = head_ov.sum(dim=0) + bias
    return dict(
        q=q[0, :, q_idx, :].float(),
        k=k[0].float(),
        v=v[0].float(),
        weights=weights,
        head_ov=head_ov,
        reconstructed=reconstructed,
    )


def inspect_mlp_block(model, block, ln_input, pos=-1, direction=None):
    """Extract MLP hidden activations (16,384 neurons) and optional projected writes."""
    mlp = model.gpt_neox.layers[block - 1].mlp
    x = ln_input[0, pos].unsqueeze(0)
    hidden_act = mlp.act(mlp.dense_h_to_4h(x))[0].float()  # [intermediate]
    out_vec = mlp.dense_4h_to_h(hidden_act.to(mlp.dense_4h_to_h.weight.dtype)).float()
    result = dict(activations=hidden_act, reconstructed=out_vec)
    if direction is not None:
        w = mlp.dense_4h_to_h.weight
        d = direction.to(device=w.device, dtype=w.dtype)
        # dense_4h_to_h.weight is [hidden, intermediate]
        proj_weights = torch.matmul(d, w).float()
        neuron_writes = hidden_act * proj_weights
        bias_proj = float(torch.dot(direction.float().to(w.device), mlp.dense_4h_to_h.bias.float())) if mlp.dense_4h_to_h.bias is not None else 0.0
        result["neuron_writes"] = neuron_writes
        result["bias_proj"] = bias_proj
        result["total_proj"] = float(neuron_writes.sum().item() + bias_proj)
    return result


def patch_boundary(model, recipient, block, replacement, pos=-1):
    """C1 Receive test: replace boundary residual S(block-1) at `pos` and recompute block..32."""
    state = recipient[block, "input"].clone()
    state[0, pos] = replacement.to(state.dtype)
    for b, layer in enumerate(model.gpt_neox.layers[block - 1 :], block):
        state = layer(state, **recipient[b, "kwargs"])[0]
    return readout(model, state)


def edge_factorial(model, recipient, donor, sender_block, sender_branch, receiver_block, receiver_branch, pos=-1):
    """FP-D 2x2 factorial sender-receiver protocol (M00, M10, M01, M11).

    M00: native pass
    M10: sender branch write patched from donor, receiver free
    M01: sender native, receiver branch write clamped to native (exact sham)
    M11: sender patched from donor, receiver branch write clamped to native
    Returns native S32 logits and receiver-local S(receiver_block) lens logits for all 4 cells.
    """
    assert sender_block < receiver_block, "sender_block must precede receiver_block"
    assert sender_branch in ("attention", "mlp") and receiver_branch in ("attention", "mlp")

    def run(patch_sender, clamp_receiver):
        state = recipient[sender_block, "output"].clone()
        if patch_sender:
            a = donor[sender_block, "attention"][0, pos] if sender_branch == "attention" else recipient[sender_block, "attention"][0, pos]
            m = donor[sender_block, "mlp"][0, pos] if sender_branch == "mlp" else recipient[sender_block, "mlp"][0, pos]
            state[0, pos] = (m + a) + recipient[sender_block, "input"][0, pos]
        receiver_local = None
        for b in range(sender_block + 1, len(model.gpt_neox.layers) + 1):
            layer = model.gpt_neox.layers[b - 1]
            if b == receiver_block and clamp_receiver:
                # Recompute the unclamped parallel branch on current `state`, clamp the target branch to recipient native
                cur_in = state
                kwargs = recipient[b, "kwargs"]
                if receiver_branch == "attention":
                    mlp_out = layer.mlp(layer.post_attention_layernorm(cur_in))
                    attn_out = layer.attention(
                        layer.input_layernorm(cur_in),
                        attention_mask=kwargs.get("attention_mask"),
                        position_ids=kwargs.get("position_ids"),
                        position_embeddings=kwargs.get("position_embeddings"),
                    )[0]
                    attn_out = attn_out.clone()
                    attn_out[0, pos] = recipient[b, "attention"][0, pos]
                else:
                    attn_out = layer.attention(
                        layer.input_layernorm(cur_in),
                        attention_mask=kwargs.get("attention_mask"),
                        position_ids=kwargs.get("position_ids"),
                        position_embeddings=kwargs.get("position_embeddings"),
                    )[0]
                    mlp_out = layer.mlp(layer.post_attention_layernorm(cur_in)).clone()
                    mlp_out[0, pos] = recipient[b, "mlp"][0, pos]
                state = (mlp_out + attn_out) + cur_in
            else:
                state = layer(state, **recipient[b, "kwargs"])[0]
            if b == receiver_block:
                receiver_local = lens_readout(model, state)
        return dict(native=readout(model, state), receiver_local=receiver_local)

    return dict(
        M00=run(False, False),
        M10=run(True, False),
        M01=run(False, True),
        M11=run(True, True),
    )


@torch.inference_mode()
def cpu_fixture_fp(seed=25027):
    """FP0 CPU fixture verifying B27-B32 indexing, parallel residual, per-head/MLP
    exact decomposition, self-shams, and FP-D factorial sender-receiver symmetry.
    """
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = GPTNeoXConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=32,
            num_attention_heads=4,
            use_parallel_residual=True,
            use_cache=False,
            max_position_embeddings=32,
            rotary_pct=0.5,
        )
        model = GPTNeoXForCausalLM(cfg).float().eval()
        a, b = (collect_b27_32(model, torch.tensor([[1, 5, k, 8, 9]]), first=27) for k in (3, 4))
        base = integrity(model, a, b, 27)

        # Verify per-head OV and per-neuron MLP exactness across B27-B32
        max_attn_decomp = 0.0
        max_mlp_decomp = 0.0
        direction = torch.randn(32)
        for blk in range(27, 33):
            att = inspect_attention_block(model, blk, a[blk, "attention_ln"], a[blk, "kwargs"])
            err_a = float((att["reconstructed"] - a[blk, "attention"][0, -1].float()).abs().max())
            max_attn_decomp = max(max_attn_decomp, err_a)
            mlp = inspect_mlp_block(model, blk, a[blk, "mlp_ln"], direction=direction)
            err_m = float((mlp["reconstructed"] - a[blk, "mlp"][0, -1].float()).abs().max())
            proj_direct = float(torch.dot(direction, a[blk, "mlp"][0, -1].float()))
            err_p = abs(mlp["total_proj"] - proj_direct)
            max_mlp_decomp = max(max_mlp_decomp, err_m, err_p)

        # Verify C1 boundary patch self-sham == 0 and donor != native
        max_boundary_sham = 0.0
        boundary_active = 0
        for blk in range(27, 33):
            sham = patch_boundary(model, a, blk, a[blk, "input"][0, -1])
            alt = patch_boundary(model, a, blk, b[blk, "input"][0, -1])
            max_boundary_sham = max(max_boundary_sham, float((sham - a["native"]).abs().max()))
            boundary_active += int(not torch.equal(alt, a["native"]))

        # Verify FP-D edge factorial across all 5 adjacent edges
        max_edge_sham = 0.0
        max_k_sham = 0.0
        edge_active = 0
        for s_blk, r_blk in ((27, 28), (28, 29), (29, 30), (30, 31), (31, 32)):
            sham_f = edge_factorial(model, a, a, s_blk, "mlp", r_blk, "attention")
            k_sham = (sham_f["M11"]["native"] - sham_f["M10"]["native"]) - (sham_f["M01"]["native"] - sham_f["M00"]["native"])
            max_k_sham = max(max_k_sham, float(k_sham.abs().max()))
            max_edge_sham = max(max_edge_sham, float((sham_f["M01"]["native"] - a["native"]).abs().max()))
            real_f = edge_factorial(model, a, b, s_blk, "mlp", r_blk, "attention")
            edge_active += int(not torch.equal(real_f["M10"]["native"], real_f["M00"]["native"]))

    shams = [v for k in ("attention_sham", "mlp_sham", "residual_sham") for v in base[k].values()]
    assert len(shams) == 18 and max(shams) == 0.0, f"B27-32 sham failure: {max(shams)}"
    assert base["reconstruction"] <= 1e-6 and base["donor_active"] == 18
    assert max_attn_decomp <= 1e-5 and max_mlp_decomp <= 1e-5
    assert max_boundary_sham <= 1e-6 and boundary_active == 6
    assert max_edge_sham <= 1e-6 and max_k_sham <= 1e-6 and edge_active == 5

    return dict(
        blocks=list(range(27, 33)),
        shams=len(shams),
        max_sham=max(shams),
        parallel_error=base["reconstruction"],
        donor_active=base["donor_active"],
        max_attn_decomp=max_attn_decomp,
        max_mlp_decomp=max_mlp_decomp,
        max_boundary_sham=max_boundary_sham,
        boundary_active=boundary_active,
        max_edge_sham=max_edge_sham,
        max_k_sham=max_k_sham,
        edge_active=edge_active,
    )

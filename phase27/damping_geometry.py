"""Candidate-pair embedding, unembedding, and B18H21 readout geometry."""
import torch

_DG_QR_CACHE = None


def _dg_b18h21_basis(model):
    global _DG_QR_CACHE
    hidden = model.config.hidden_size
    heads = model.config.num_attention_heads
    if hidden % heads != 0:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    if model.config.num_hidden_layers <= 17 or heads <= 21:
        raise ValueError("model does not contain block 18 head 21")
    width = hidden // heads
    weight = model.gpt_neox.layers[17].attention.dense.weight[:, 21 * width : 22 * width]
    w_cpu = weight.detach().to(device="cpu", dtype=torch.float64)
    if _DG_QR_CACHE is not None:
        cached_w, cached_q = _DG_QR_CACHE
        if cached_w.shape == w_cpu.shape and torch.equal(cached_w, w_cpu):
            return cached_q
    q, _ = torch.linalg.qr(w_cpu, mode="reduced")
    _DG_QR_CACHE = (w_cpu, q)
    return q


def _dg_pair_stats(v0, v1, prefix):
    n0 = float(torch.linalg.vector_norm(v0).item())
    n1 = float(torch.linalg.vector_norm(v1).item())
    denom = n0 * n1
    if denom > 0.0:
        cos = max(-1.0, min(1.0, float(torch.dot(v0, v1).item() / denom)))
    else:
        cos = 0.0
    dist = float(torch.linalg.vector_norm(v0 - v1).item())
    return {
        prefix + "_mean_norm": 0.5 * (n0 + n1),
        prefix + "_abs_norm_gap": abs(n0 - n1),
        prefix + "_cosine": cos,
        prefix + "_distance": dist,
    }


def token_geometry(model, pair):
    """Return symmetric float64 geometry metrics for two candidate token ids."""
    if len(pair) != 2:
        raise ValueError("pair must contain exactly two token ids")
    i0 = int(pair[0])
    i1 = int(pair[1])
    with torch.no_grad():
        emb = model.gpt_neox.embed_in.weight
        unemb = model.embed_out.weight
        e0 = emb[i0].detach().to(device="cpu", dtype=torch.float64)
        e1 = emb[i1].detach().to(device="cpu", dtype=torch.float64)
        u0 = unemb[i0].detach().to(device="cpu", dtype=torch.float64)
        u1 = unemb[i1].detach().to(device="cpu", dtype=torch.float64)
        gamma = model.gpt_neox.final_layer_norm.weight.detach().to(device="cpu", dtype=torch.float64)

        q = _dg_b18h21_basis(model)
        diff = (u0 - u1) * gamma
        axis = diff - diff.mean()
        axis_sq = float(axis.square().sum().item())
        axis_norm = float(torch.linalg.vector_norm(axis).item())

        proj = q.T @ axis
        proj_sq = float(proj.square().sum().item())
        proj_norm = float(torch.linalg.vector_norm(proj).item())
        if axis_norm > 0.0 and axis_sq > 0.0:
            proj_norm_frac = min(1.0, proj_norm / axis_norm)
            proj_energy_frac = min(1.0, proj_sq / axis_sq)
        else:
            proj_norm_frac = 0.0
            proj_energy_frac = 0.0

    result = {}
    result.update(_dg_pair_stats(e0, e1, "embed_in"))
    result.update(_dg_pair_stats(u0, u1, "embed_out"))
    result["ln_readout_diff_norm"] = axis_norm
    result["b18h21_readout_proj_norm"] = proj_norm
    result["b18h21_readout_proj_norm_fraction"] = proj_norm_frac
    result["b18h21_readout_proj_energy_fraction"] = proj_energy_frac

    for key, value in result.items():
        if not isinstance(value, float) or value != value or abs(value) == float("inf"):
            raise ValueError("non-finite geometry value for " + key)
    return result

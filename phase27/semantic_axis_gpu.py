"""Virtual readouts are evaluated after forward passes. Model weights never change."""
import torch


def axis_basis(read, q, levels):
    # The QR basis spans mean-centered head writes, in the space seen by LayerNorm.
    read = read - read.mean()
    norm = read.norm()
    coords = q.T @ read
    inside = q @ coords
    outside = read - inside
    a = inside / inside.norm()
    b = outside / outside.norm()
    fractions = [float(coords.norm()/norm), *levels]
    probes = torch.stack([norm*(f*a + (1-f*f)**.5*b) for f in fractions])
    assert torch.allclose(probes[0], read, atol=1e-9)
    assert torch.allclose(probes.norm(dim=1), norm.expand(len(probes)))
    assert torch.allclose((probes @ q).norm(dim=1)/norm, read.new_tensor(fractions))
    return probes, fractions, coords / coords.norm()


def axis_case(model, row, home, q, r, plan):
    h = receiver_value(model, home, 18, 21)
    w = model.embed_out.weight
    ln = model.gpt_neox.final_layer_norm
    a, b = row["candidates"]
    read = (w[a].double()-w[b].double()) * ln.weight.double()
    probes, fractions, direction = axis_basis(read.cpu(), q, plan["levels"])
    u = h.cpu().double()
    def normalized(cache):
        x = cache["final"].cpu().double()
        scale = (x.var(unbiased=False)+ln.eps).rsqrt()
        return (x-x.mean())*scale, scale.item()
    base, scale = normalized(home)
    # Score differences so that the affine offset cancels, retaining the actual final scale.
    def observe(edits, fixed=None):
        z, cache = sender_capture(model, row, edits, record=True, fixed=fixed)
        y, factor = normalized(cache)
        return dict(logits=z[row["candidates"]].tolist(), scores=(probes@(y-base)).tolist(), scale=factor)
    result = []
    gains = (probes @ q @ direction) * scale
    for j, gain in enumerate(gains):
        size = plan["target"]/gain
        v = torch.linalg.solve_triangular(r, (size*direction)[:, None], upper=True).flatten()
        arms = []
        for sign in (1, -1):
            value = (u+sign*v).to(h)
            edit = {(18,21): value}
            realized = q @ (r @ (value.cpu().double()-u))
            arms.append(dict(predicted=(scale*probes@realized).tolist(), norm=realized.norm().item(),
                             fixed=observe(edit, home), free=observe(edit),
                             b31=observe(edit | {(31,-1):home[31,"mlp"]})))
        result.append(dict(fraction=fractions[j], gain=float(gain), size=float(size), arms=arms))
    return result


def score_axes(model, plan, rows, output):
    width = model.config.hidden_size//model.config.num_attention_heads
    w = model.gpt_neox.layers[17].attention.dense.weight[:,21*width:22*width].cpu().double()
    q, r = torch.linalg.qr(w-w.mean(dim=0), mode="reduced")
    n = plan["parity_groups"]
    shams = 0
    with (output/"scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            inputs = {k:rows[j] for k,j in g["rows"].items()}
            if i<n:
                native = {k:observe_logits(forward(model,x),x["candidates"]) for k,x in inputs.items()}
                record = dict(index=i, native=native)
            else:
                row = next(iter(inputs.values()))
                assert all(x["ids"]==row["ids"] for x in inputs.values())
                z, home = sender_capture(model,row,record=True)
                sham = {(18,21):receiver_value(model,home,18,21)}
                for fixed in (None, home):
                    replay,_ = sender_capture(model,row,sham,fixed=fixed)
                    assert torch.equal(replay,z), "zero edit"
                    shams += 1
                record = dict(index=i, native={k:z[x["candidates"]].tolist() for k,x in inputs.items()},
                              axes={k:axis_case(model,x,home,q,r,plan) for k,x in inputs.items()})
                if (i-n+1)%4==0:
                    print(f"Verified {i-n+1}/64 semantic contexts",flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",",":")), file=stream, flush=True)
    (output/"batch-audit.json").write_text(json.dumps(dict(shams=shams, contexts=len(plan["groups"])-n)))

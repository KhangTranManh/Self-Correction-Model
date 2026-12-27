"""Discovery masks and causal B31 tests for different uses of the same answer pair."""
import numpy as np
import torch


def lock_senses(scores, seed):
    # [pair, sense, cue polarity, neuron]. Keep the answer axis in canonical order.
    means = scores.astype(np.float64).mean(axis=2)
    width = means.shape[-1]
    rng = np.random.default_rng(seed)
    result = []
    for a,b in means:
        diff = a-b
        order = np.argsort(-diff, kind="stable")
        shared = np.argsort(-np.minimum(a,b), kind="stable")
        null = rng.permutation(width)
        masks = dict(A=order[:32].tolist(), B=order[-32:][::-1].tolist(),
                     A1=[int(order[0])], B1=[int(order[-1])],
                     shared=shared[:32].tolist(), randomA=null[:32].tolist(), randomB=null[32:64].tolist())
        for j in [2976,7073,3700,8731]:
            masks["u"+str(j)] = [j]
        result.append(masks)
    return result


def sense_case(model, row, q, r, dose, masks, check_full):
    home = neuron_capture(model,row)
    # Positive always favors the first candidate. The cue only changes the prompt.
    edits, scale = neuron_inputs(model,row,0,home,q,r,.25)
    if dose == "unit":
        axis = unit(readout_axis(model,q,row["candidates"]))
        v = torch.linalg.solve_triangular(r,axis[:,None],upper=True).flatten()
        h = home["head"]
        edits = [{(18,21):(h.cpu().double()+s*v).to(h)} for s in (1,-1)]
    ids = row["candidates"]
    weight = model.embed_out.weight
    direction = (weight[ids[0]].double()-weight[ids[1]].double())*model.gpt_neox.final_layer_norm.weight.double()
    read = (direction-direction.mean())*scale
    coeff = read.float() @ model.gpt_neox.layers[30].mlp.dense_4h_to_h.weight.float()
    def output(z):
        return z[ids].tolist()
    def activation(o):
        return o["activation"][0,-1].cpu().half().numpy()
    data = [activation(home)]
    record = dict(native=output(home["output"]))
    for label,edit in zip(("pos","neg"),edits):
        live = neuron_capture(model,row,edit)
        data.append(activation(live))
        free = live["output"]
        assert torch.equal(neuron_replay(model,live,live,None),free), "exact self-replay"
        full = neuron_replay(model,live,home,None)
        if check_full:
            expected = sender_capture(model,row,edit|{(31,-1):home["mlp"]})[0]
            assert torch.equal(full,expected), "whole B31 clamp"
        actual = r @ (live["head"].cpu().double()-home["head"].cpu().double())
        obs = dict(free=output(free),whole=output(full),size=actual.norm().item(),
                   target=float(read.cpu() @ (q @ actual)))
        if masks:
            for name,indices in masks.items():
                mask = torch.as_tensor(indices,device=free.device)
                obs[name] = output(neuron_replay(model,live,home,mask))
        record[label] = obs
    return record,np.stack(data),coeff.cpu().numpy()


def score_senses(model,plan,rows,output):
    width = model.config.hidden_size//model.config.num_attention_heads
    w = model.gpt_neox.layers[17].attention.dense.weight[:,21*width:22*width]
    q,r = torch.linalg.qr(w.cpu().double(),mode="reduced")
    n = plan["parity_groups"]
    training,activations,coeffs = [],[],[]
    masks = None
    with (output/"scores.jsonl").open("w") as stream:
        for i,g in enumerate(plan["groups"]):
            if i<n:
                native = {k:observe_logits(forward(model,rows[j]),rows[j]["candidates"]) for k,j in g["rows"].items()}
                record = dict(index=i,native=native)
            else:
                j = i-n
                if j==64:
                    masks = lock_senses(np.stack(training).reshape(16,2,2,-1),plan["seed"])
                    (output/"masks.json").write_text(json.dumps(masks,sort_keys=True))
                    print("Verified mask lock before any held-out prompts",flush=True)
                row = rows[g["rows"]["query"]]
                mask = masks[g["pair"]] if masks else None
                record,a,c = sense_case(model,row,q,r,g["dose"],mask,j in (0,64,128))
                record["index"] = i
                activations.append(a)
                coeffs.append(c)
                if j<64:
                    training.append((a[2].astype(np.float32)-a[1].astype(np.float32))*c*.5)
                if (j+1)%8==0:
                    print(f"Verified {j+1}/192 sense cases",flush=True)
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)
    np.savez_compressed(output/"units.npz",activations=np.stack(activations),coefficients=np.stack(coeffs))
    audit = dict(shams=2*len(activations),whole=6,masks=digest(output/"masks.json"),units=digest(output/"units.npz"))
    (output/"batch-audit.json").write_text(json.dumps(audit))

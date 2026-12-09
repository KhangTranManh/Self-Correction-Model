"""Calibrate and compare matched-checkpoint residual translators."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..conflict_map.design import digest, read, write
from ..conflict_map.run import LOGIT_TOLERANCE
from .internal_common import PROTOCOL, load_checkpoint, same_checkpoint_runtime, save_arrays, verified_result
from .token_lens import ARMS, read_layer_states
from .token_lens_report import cluster_interval


STATES = (8, 14, 15, 16, 17, 18, 20, 24, 27, 30, 31, 32)
RANK, EPOCHS, BATCH, SEED = 16, 2, 96, 20


class Translator(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = nn.Linear(width, RANK, bias=False)
        self.up = nn.Linear(RANK, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, hidden):
        value = hidden.float()
        return (value + self.up(self.down(value))).to(hidden.dtype)


def bank(model, rows, positions, states=STATES):
    width = model.config.hidden_size
    values = {state: torch.empty((len(rows)*len(positions), width), dtype=torch.float16) for state in states}
    last = []
    hook = model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda _module, args: last.append(args[0][:, positions]))
    try:
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for start in range(0, len(rows), 8):
                examples = rows[start:start+8]
                tokens = torch.tensor([row["tokens"] for row in examples], device=model.device)
                response = model(input_ids=tokens, use_cache=False, output_hidden_states=True, logits_to_keep=1)
                if len(last) != 1:
                    raise ValueError("Missing calibrated model residual")
                first, stop = start*len(positions), (start+len(examples))*len(positions)
                for state in states[:-1]:
                    values[state][first:stop] = response.hidden_states[state][:, positions].reshape(-1,width).cpu()
                values[32][first:stop] = last.pop().reshape(-1,width).cpu()
                if stop % 2048 == 0 or stop == len(rows)*len(positions):
                    print(f"Cached {stop}/{len(rows)*len(positions)} calibration positions", flush=True)
    finally:
        hook.remove()
    return values


def decode(model, residual):
    return model.embed_out(model.gpt_neox.final_layer_norm(residual)).float().log_softmax(dim=-1)


def fit(model, adapters, corpus, directory, states=STATES):
    generator = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(adapters.parameters(), lr=.001, weight_decay=.0001)
    examples = len(corpus[32])
    with (directory / "training.csv").open("w", encoding="utf-8", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(("epoch","batch","state","full_vocabulary_kl"))
        for epoch in range(1,EPOCHS+1):
            order = torch.randperm(examples, generator=generator)
            for batch_index, selection in enumerate(order.split(BATCH),1):
                with torch.no_grad():
                    teacher = decode(model, corpus[32][selection].to(model.device))
                    probability = teacher.exp()
                optimizer.zero_grad(set_to_none=True)
                batch_losses = []
                for state in states[:-1]:
                    hidden = corpus[state][selection].to(model.device)
                    student = decode(model, adapters[str(state)](hidden))
                    loss = (probability * (teacher-student)).sum(dim=-1).mean()
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite loss at state {state}")
                    loss.backward()
                    batch_losses.append(loss.detach())
                torch.nn.utils.clip_grad_norm_(adapters.parameters(), 5.)
                optimizer.step()
                numbers = torch.stack(batch_losses).tolist()
                log.writerows((epoch,batch_index,state,loss) for state,loss in zip(states[:-1],numbers,strict=True))
                stream.flush()
                if batch_index % 20 == 0 or batch_index*BATCH >= examples:
                    print(f"Tuned lens epoch {epoch}/{EPOCHS} batch {batch_index}, mean KL {np.mean(numbers):.4f}", flush=True)


@torch.inference_mode()
def fidelity(model, adapters, corpus, articles, positions, directory, states=STATES):
    scores = []
    for start in range(0,len(corpus[32]),BATCH):
        sl = slice(start,start+BATCH)
        target = decode(model, corpus[32][sl].to(model.device))
        p = target.exp()
        state_scores = []
        for state in states[:-1]:
            hidden = corpus[state][sl].to(model.device)
            raw = (p*(target-decode(model,hidden))).sum(-1)
            updated = (p*(target-decode(model,adapters[str(state)](hidden)))).sum(-1)
            state_scores.append(torch.stack((raw,updated),dim=-1))
        scores.append(torch.stack(state_scores,dim=1).cpu().numpy())
    matrix = np.concatenate(scores).reshape(len(articles),len(positions),len(states)-1,2)
    article_ids = np.repeat(np.asarray(articles),len(positions))
    flattened = matrix.reshape(-1,len(states)-1,2)
    summary = []
    for index,state in enumerate(states[:-1]):
        values = flattened[:,index]
        means = np.stack([values[article_ids==item].mean(axis=0) for item in sorted(set(article_ids))])
        improvement = cluster_interval(values[:,0]-values[:,1],article_ids,np.zeros(len(values))).tolist()
        summary.append({"state":state,"raw_kl":float(means[:,0].mean()),"tuned_kl":float(means[:,1].mean()),
                        "improvement":improvement,"eligible":improvement[0]>=.02 and improvement[1]>0})
    with (directory / "heldout_kl.npz").open("wb") as stream:
        np.savez_compressed(stream, kl=matrix, articles=articles, states=states[:-1])
    write(directory / "fidelity.json", {"windows":len(articles),"articles":len(set(articles)),"states":summary})
    print(f"Held-out fidelity checked on {len(articles)} windows", flush=True)


def calibration(args, model, identity, states=STATES):
    torch.manual_seed(SEED)
    adapters = nn.ModuleDict({str(state):Translator(model.config.hidden_size) for state in states[:-1]}).to(model.device)
    corpus = read(args.calibration)
    target, index = (args.output / name for name in ("translators.pt","translators.json"))
    if index.exists():
        saved = read(index)
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("The fitted translators differ from this run")
        adapters.load_state_dict(torch.load(target, weights_only=True, map_location="cpu"))
    else:
        memory = bank(model, corpus["partitions"]["calibration"], corpus["positions"], states)
        fit(model, adapters, memory, args.output, states)
        pending = target.with_suffix(".pending")
        torch.save({name: value.detach().cpu() for name,value in adapters.state_dict().items()}, pending)
        pending.replace(target)
        write(index, {"identity":identity,"sha256":digest(target)})
    adapters.eval()
    if not (args.output / "fidelity.json").exists():
        held = corpus["partitions"]["held_out"]
        memory = bank(model, held, corpus["positions"], states)
        fidelity(model,adapters,memory,[row["article"] for row in held],corpus["positions"],args.output,states)
    return adapters


@torch.inference_mode()
def score_triplet(model, adapters, group, expected, states=STATES, *, cross_gpu=False):
    candidates = group["candidate_ids"]
    outputs, delta = [], 0.
    with sdpa_kernel(SDPBackend.MATH):
        for index,arm in enumerate(ARMS):
            residuals, native = read_layer_states(model, group["rows"][arm]["tokens"])
            direct = model.embed_out(model.gpt_neox.final_layer_norm(residuals[list(states),-1])).float()
            observed = direct[:,candidates].cpu().numpy()
            difference = float(np.abs(observed-expected[index,list(states)]).max())
            if ((not cross_gpu and difference > LOGIT_TOLERANCE)
                    or (direct[-1]-native).abs().max().item() > LOGIT_TOLERANCE):
                raise ValueError(f"Baseline drift in {group['name']}")
            aligned = torch.stack([adapters[str(state)](residuals[state,-1]) for state in states[:-1]]+[residuals[32,-1]])
            tuned = model.embed_out(model.gpt_neox.final_layer_norm(aligned)).float()
            reference = native.log_softmax(dim=-1)
            lens = torch.stack((direct,tuned))
            logp = lens.log_softmax(dim=-1)
            outputs.append({"logits":lens[:,:,candidates].cpu().numpy(),
                            "probability":logp[:,:,candidates].exp().cpu().numpy(),
                            "kl":(reference.exp()*(reference-logp)).sum(-1).clamp_min(0).cpu().numpy(),
                            "historical_logits":expected[index]})
            delta = max(delta,difference)
    return {key:np.stack([entry[key] for entry in outputs]) for key in outputs[0]}, delta


def run(args, states=STATES, *, allow_new_gpu=False):
    manifest, corpus = read(args.manifest), read(args.calibration)
    if (manifest["model"] != corpus["model"] or manifest["tokenizer_sha256"] != corpus["tokenizer_sha256"]
            or corpus["protocol_sha256"] != digest(PROTOCOL)):
        raise ValueError("The calibration lock is incompatible with the I2 lens")
    args.output.mkdir(parents=True,exist_ok=True)
    model,runtime = load_checkpoint(args.snapshot,args.runtime_lock,manifest["tokenizer_sha256"],
                                    allow_new_gpu=allow_new_gpu)
    identity = {"manifest_sha256":digest(args.manifest),"calibration_sha256":digest(args.calibration),
                "runtime":runtime,"collector_sha256":digest(Path(__file__)),"states":list(states),"rank":RANK,
                "epochs":EPOCHS,"batch":BATCH,"seed":SEED,"learning_rate":.001}
    adapters = calibration(args,model,identity,states)
    for group in manifest["groups"]:
        name = group["name"]
        result = args.output / f"{name}.npz"
        if verified_result(result,identity,name):
            continue
        target = args.reference / f"{name}.npz"
        meta = read(target.with_suffix(".json"))
        if meta["sha256"] != digest(target) or meta["identity"]["manifest_sha256"] != identity["manifest_sha256"]:
            raise ValueError(f"Unverified original trajectory {name}")
        previous_runtime = meta["identity"]["runtime"]
        if not same_checkpoint_runtime(previous_runtime, runtime):
            raise ValueError(f"The archived trajectory uses different weights or software at {name}")
        cross_gpu = allow_new_gpu and previous_runtime["gpu"] != runtime["gpu"]
        with np.load(target) as archive:
            expected = archive["logits"][:,:,-1,:]
        arrays, delta = score_triplet(model,adapters,group,expected,states,cross_gpu=cross_gpu)
        save_arrays(result,arrays,identity,name,query_parity=delta)
        print(f"Scored both lenses for {name}", flush=True)


def summarize(args):
    manifest = read(args.manifest)
    fidelity_report = read(args.output / "fidelity.json")
    raw = {"logits":[],"probability":[],"kl":[]}
    items, pairs, old, error, parity = [], [], [], [], []
    with (args.output / "per_prompt.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("triplet","item","arm","lens","state","gold_logit","other_logit","gold_probability","other_probability","kl_to_final"))
        for group in manifest["groups"]:
            name = group["name"]
            path = args.output / f"{name}.npz"
            info = read(path.with_suffix(".json"))
            if not verified_result(path,info["identity"],name) or info["identity"]["manifest_sha256"] != digest(args.manifest):
                raise ValueError(f"Unverified tuned-readout result {name}")
            parity.append(info["query_parity"])
            gold = group["gold_index"]
            with np.load(path) as source:
                for key in raw:
                    raw[key].append(source[key] if key=="kl" else source[key][...,[gold,1-gold]])
                base = source["historical_logits"][2]
            for a,arm in enumerate(ARMS):
                for p,lens in enumerate(("raw","tuned")):
                    for s,state in enumerate(STATES):
                        writer.writerow((name,group["item_id"],arm,lens,state,*raw["logits"][-1][a,p,s],
                                         *raw["probability"][-1][a,p,s],raw["kl"][-1][a,p,s]))
            error.append(base[-1].argmax() != gold)
            old.append((base[24:32,gold]-base[24:32,1-gold]>.1).all())
            items.append(group["item_id"])
            pairs.append(group["pair"])
    logits, prob, divergences = (np.stack(raw[name]) for name in ("logits","probability","kl"))
    margins = logits[...,0]-logits[...,1]
    selected = np.asarray(error) & np.asarray(old)
    subset = margins[selected,2]
    eligible = {row["state"] for row in fidelity_report["states"] if row["eligible"]}
    contrasts = cluster_interval(margins[:,2]-margins[:,0],np.asarray(items),np.asarray(pairs))
    control_agreement = cluster_interval(margins[:,1]-margins[:,0],np.asarray(items),np.asarray(pairs))
    write(args.output / "report.json", {"manifest_sha256":digest(args.manifest),"states":STATES,"fidelity":fidelity_report,
          "raw_baseline_max_delta":max(parity),"late_flip_count":int(selected.sum()),"late_flip_margin":subset.mean(axis=0).tolist(),
          "late_flip_gold_leads":(subset>.1).sum(axis=0).tolist(),"mean_margin":margins.mean(axis=0).tolist(),
          "mean_probability":prob.mean(axis=0).tolist(),"mean_kl":divergences.mean(axis=0).tolist(),
          "conflict_minus_neutral":contrasts.tolist(),"agreement_minus_neutral":control_agreement.tolist()})
    lines = ["# Step 3 — Same-checkpoint tuned lens", "",
             "The rank-16 affine readouts were fitted on independent WikiText validation windows. "
             "Eligibility uses paired held-out WikiText fidelity. The I2 results include all states.", "",
             "| State | Held-out raw KL | Held-out tuned KL | Eligible | I2 raw conflict − neutral | I2 tuned conflict − neutral |",
             "| ---: | ---: | ---: | --- | ---: | ---: |"]
    for index,state in enumerate(STATES):
        if state==32:
            status, raw_kl, tuned_kl = "native", "0.000", "0.000"
        else:
            row = fidelity_report["states"][index]
            status, raw_kl, tuned_kl = ("yes" if state in eligible else "fell short"), f"{row['raw_kl']:.3f}", f"{row['tuned_kl']:.3f}"
        lines.append(f"| {state} | {raw_kl} | {tuned_kl} | {status} | {contrasts[0,0,index]:+.3f} | {contrasts[0,1,index]:+.3f} |")
    lines.extend(["", f"The diagnostic late-flip subset contains {int(selected.sum())} prompts.",
                  f"At state 31, gold leads above 0.1 logit on {int((subset[:,0,-2]>.1).sum())} prompts under the raw lens "
                  f"and on {int((subset[:,1,-2]>.1).sum())} under the tuned lens.", "",
                  "[All paired estimates](report.json) · [Per-prompt trajectories](per_prompt.csv)"])
    (args.output / "report.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print(f"Reported {len(items)} paired I2 trajectories", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    score, report = (sub.add_parser(action) for action in ("score","report"))
    for command in (score,report):
        for name in ("manifest","output"):
            command.add_argument(f"--{name}",type=Path,required=True)
    for name in ("calibration","snapshot","runtime-lock","reference"):
        score.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    (run if args.action=="score" else summarize)(args)


if __name__ == "__main__":
    main()

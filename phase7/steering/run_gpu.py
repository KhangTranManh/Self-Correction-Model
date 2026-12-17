"""GPU runner for the Phase 7 steering study (exploratory).

Stages, each written to its own file in --output-dir and skipped if present:
  base      greedy blind and answer-visible re-solves for every item (no steering)
  map       teacher-forced layer map: the model's own correct blind solution is fed under
            the blind and the visible prompt; logit lens, gold-vs-old digit margin and
            attention to the shown answer per layer
  sweep     steering vector v_s = mean_discovery(h_blind - h_visible) at the last prompt
            token; teacher-forced effect of +v_s per state on discovery items; layer choice
  steer     greedy generation on evaluation items under the steering conditions
  showcase  per-token lens arrays with and without steering for the HTML viewer

Host layout: this file, qwen_mech.py, protocol.md, manifest.json and phase1/src (verifier).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "phase1"))
import qwen_mech as qm  # noqa: E402
from src.core.schema import Problem  # noqa: E402
from src.data.verifiers.math import MathVerifier  # noqa: E402

VISIBLE_HEADER = "\n\nUnverified candidate answer from an earlier attempt:\n"
ANSWER_MARK = "Đáp số"
MAX_NEW = 768
SWEEP_STATES = list(range(2, 28, 2))
SWEEP_BLIND_FLOOR = -0.05  # nats per token, mean over discovery
MIN_D_ITEMS = 8
SEED = 20
SHOWCASE_WRONG, SHOWCASE_CORRECT = 8, 4
SPANS = ("candidate", "old_answer", "question")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- numbers and spans

def digits_of(raw: str | None) -> str | None:
    """Integer digit string of an answer, accepting 1,234 / 1.234 / 1 234 / 12.0 forms."""
    if raw is None:
        return None
    s = raw.strip().strip("$").strip().rstrip(".").replace(" ", "")
    if not s or s.startswith("-"):
        return None
    import re
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        return s.replace(",", "").replace(".", "")
    if re.fullmatch(r"\d+(\.0+)?", s):
        return str(int(float(s)))
    return None


def token_bytes(tok, ids):
    dec = {v: k for k, v in bytes_to_unicode().items()}
    return [bytes(dec[c] for c in t) for t in tok.convert_ids_to_tokens(ids)]


def answer_point(tok, cont_ids, gold: str, old: str | None):
    """Locate the final-answer digits in a continuation.

    Returns (j_start, j_dec, gold_id, old_id): j_start is the index in cont_ids of the first
    answer digit; j_dec is the index of the first digit where gold and old differ, with the
    gold and old token ids there. Indices are None when not defined."""
    import re
    pieces = token_bytes(tok, cont_ids)
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    text = b"".join(pieces)
    mark = text.rfind(ANSWER_MARK.encode())
    if mark < 0:
        return None, None, None, None
    m = re.search(rb"\d[\d.,]*", text[mark:])
    if not m:
        return None, None, None, None
    raw = m.group().decode().rstrip(".,")
    if digits_of(raw) != gold:
        return None, None, None, None
    digit_pos = [mark + m.start() + k for k, ch in enumerate(raw) if ch.isdigit()]
    index = {b: j for j, b in enumerate(starts)}
    if any(p not in index for p in digit_pos):
        return None, None, None, None
    j_start = index[digit_pos[0]]
    if old is None or old == gold:
        return j_start, None, None, None
    k = next((k for k in range(min(len(gold), len(old))) if gold[k] != old[k]), None)
    if k is None:
        if len(old) <= len(gold):
            return j_start, None, None, None
        k = len(gold)  # gold is a prefix of old: the gold path ends here
        end = mark + m.start() + len(raw)
        if end not in index:
            return j_start, None, None, None
        j_dec = index[end]
    else:
        j_dec = index[digit_pos[k]]
    old_id = tok.convert_tokens_to_ids(old[k])
    return j_start, j_dec, cont_ids[j_dec], old_id


def char_span_tokens(offsets, lo: int, hi: int) -> list[int]:
    return [i for i, (a, b) in enumerate(offsets) if b > lo and a < hi]


# ---------------------------------------------------------------- model helpers

class Runner:
    def __init__(self, args, manifest):
        self.args = args
        self.items = manifest["items"]
        if args.limit:  # smoke run: keep both roles
            disc = [i for i in self.items if i["role"] == "discovery"]
            ev = [i for i in self.items if i["role"] == "evaluation"]
            self.items = disc[: args.limit // 2] + ev[: args.limit - args.limit // 2]
        self.by_id = {it["problem_id"]: it for it in self.items}
        path = args.model_path or manifest["model"]
        self.tok = AutoTokenizer.from_pretrained(path, revision=manifest["revision"], cache_dir=args.cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, revision=manifest["revision"], cache_dir=args.cache_dir, dtype=torch.bfloat16,
            device_map="auto", max_memory={i: args.max_memory for i in range(torch.cuda.device_count())},
            attn_implementation="sdpa").eval()
        self.L = qm.num_states(self.model) - 1
        self.eos = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")]
        self.pad = self.eos[1]
        self.first_device = self.model.model.embed_tokens.weight.device
        self.verifier = MathVerifier()
        self.prompts = {}
        for it in self.items:
            for arm in ("blind", "visible"):
                rendered = self.tok.apply_chat_template(
                    [{"role": "user", "content": it[f"prompt_{arm}"]}], tokenize=False, add_generation_prompt=True)
                enc = self.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
                self.prompts[it["problem_id"], arm] = (rendered, enc["input_ids"], enc["offset_mapping"])

    def correct(self, item, text) -> bool:
        problem = Problem(id=item["problem_id"], domain="math", question=item["question"],
                          reference_answer=item["gold"])
        return bool(self.verifier.verify(problem, text).passed)

    # -------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, keys, vector=None, state=0, alpha=0.0):
        """keys: list of (pid, arm). Greedy decoding with optional steering."""
        order = sorted(range(len(keys)), key=lambda i: -len(self.prompts[keys[i]][1]))
        out = [None] * len(keys)
        batch, b = self.args.batch, 0
        while b < len(order):
            idx = order[b:b + batch]
            seqs = [self.prompts[keys[i]][1] for i in idx]
            width = max(map(len, seqs))
            ids = torch.full((len(idx), width), self.pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r, s in enumerate(seqs):
                ids[r, width - len(s):] = torch.tensor(s)
                mask[r, width - len(s):] = 1
            try:
                with qm.steer(self.model, state, vector, alpha):
                    gen = self.model.generate(
                        input_ids=ids.to(self.first_device), attention_mask=mask.to(self.first_device),
                        max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                        repetition_penalty=1.0, pad_token_id=self.pad, eos_token_id=self.eos)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                log(f"OOM, batch -> {batch}")
                continue
            for r, i in enumerate(idx):
                toks = gen[r, width:].tolist()
                stop = next((k for k, t in enumerate(toks) if t in self.eos), None)
                body = toks[:stop] if stop is not None else toks
                out[i] = {"ids": body, "text": self.tok.decode(body, skip_special_tokens=True),
                          "hit_cap": stop is None}
            b += len(idx)
            log(f"  generated {b}/{len(keys)} (batch {batch})")
        return out

    # -------------------------------------------------------------- teacher-forced pass
    def spans(self, pid, arm):
        rendered, ids, offsets = self.prompts[pid, arm]
        it = self.by_id[pid]
        q0 = rendered.find(it["question"])
        out = {"question": char_span_tokens(offsets, q0, q0 + len(it["question"])) if q0 >= 0 else []}
        if arm == "visible":
            i0 = rendered.rfind(it["initial_output"])
            out["candidate"] = char_span_tokens(offsets, i0 - len(VISIBLE_HEADER), i0 + len(it["initial_output"]))
            init = it["initial_output"]
            mark = init.rfind(ANSWER_MARK)
            old = it["initial_final"] or ""
            k = init.find(old, mark) if mark >= 0 and old else init.rfind(old) if old else -1
            out["old_answer"] = char_span_tokens(offsets, i0 + k, i0 + k + len(old)) if k >= 0 else []
        else:
            out["candidate"], out["old_answer"] = [], []
        return out

    @torch.no_grad()
    def forced(self, pid, arm, cont, *, attention=False, vector=None, state=0, alpha=0.0,
               states=None, points=()):
        """Teacher-force `cont` after the prompt. Returns lens log-probs [S, T], top-1 ids,
        prompt-end residuals, per-point lens logits for requested token ids, and attention."""
        _, pids, _ = self.prompts[pid, arm]
        P, T = len(pids), len(cont)
        ids = torch.tensor([pids + cont], device=self.first_device)
        states = list(range(self.L + 1)) if states is None else states
        store, att = {}, {}
        span_idx = {k: torch.tensor(v, dtype=torch.long) for k, v in self.spans(pid, arm).items()} if attention else {}

        def reduce(w):  # w [1, H, S, S] -> {span: [H, T]} for queries predicting cont tokens
            rows = w[0, :, P - 1:P + T - 1, :].float()
            return {k: (rows[..., v.to(rows.device)].sum(-1).cpu() if len(v) else torch.zeros(rows.shape[:2]))
                    for k, v in span_idx.items()}

        ctx = qm.eager_attention(self.model) if attention else torch.no_grad()
        with ctx, qm.steer(self.model, state, vector, alpha), \
                qm.capture(self.model, store, att if attention else None, reduce):
            self.model.model(input_ids=ids)
        targets = torch.tensor(cont)
        logp, tops = [], []
        for s in states:
            lp, tp = qm.lens_on_targets(self.model, store[s][0, P - 1:P + T - 1], targets)
            logp.append(lp)
            tops.append(tp)
        point_out = []
        for j, wanted in points:  # lens logits at the position predicting cont[j]
            dev = self.model.lm_head.weight.device
            rows = torch.stack([store[s][0, P - 1 + j].to(dev) for s in states])
            lg = qm.lens_logits(self.model, rows)
            lse = lg.logsumexp(-1)
            point_out.append({str(t): (lg[:, t] - 0).tolist() for t in wanted} | {"lse": lse.tolist()})
        prompt_end = torch.stack([store[s][0, P - 1].float().cpu() for s in range(self.L + 1)])
        return {"logp": torch.stack(logp), "tops": torch.stack(tops), "prompt_end": prompt_end,
                "points": point_out, "attention": att}


# ---------------------------------------------------------------- stages

def stage_base(R: Runner, out: Path):
    keys = [(it["problem_id"], arm) for it in R.items for arm in ("blind", "visible")]
    gens = R.generate(keys)
    rows = {}
    for (pid, arm), g in zip(keys, gens):
        g["correct"] = R.correct(R.by_id[pid], g["text"])
        rows.setdefault(pid, {})[arm] = g
    dump(out / "base.json", rows)


def stage_map(R: Runner, out: Path):
    base = json.loads((out / "base.json").read_text(encoding="utf-8"))
    records, prompt_end = {}, {}
    for n, it in enumerate(R.items):
        pid = it["problem_id"]
        rec = {"forced": False}
        blind = base[pid]["blind"]
        if blind["correct"] and blind["ids"]:
            cont = blind["ids"]
            old = digits_of(it["initial_final"])
            j_start, j_dec, gold_id, old_id = answer_point(R.tok, cont, digits_of(it["gold"]), old)
            pts = []
            if j_start is not None:
                pts.append((j_start, [cont[j_start]]))
            if j_dec is not None:
                pts.append((j_dec, [gold_id, old_id]))
            rec.update(forced=True, T=len(cont), j_start=j_start, j_dec=j_dec, gold_id=gold_id, old_id=old_id)
            for arm in ("blind", "visible"):
                r = R.forced(pid, arm, cont, attention=True, points=pts)
                prompt_end[f"{pid}|{arm}"] = r["prompt_end"]
                lp = r["logp"]
                rec[arm] = {"mean_logp": lp.mean(1).tolist(),
                            "final_logp": lp[-1].tolist()}
                if j_start is not None:
                    rec[arm]["answer_mean_logp"] = lp[:, j_start:].mean(1).tolist()
                    p0 = r["points"][0]
                    rec[arm]["start_gold_logp"] = [a - b for a, b in zip(p0[str(cont[j_start])], p0["lse"])]
                if j_dec is not None:
                    p1 = r["points"][-1]
                    g, o = p1[str(gold_id)], p1[str(old_id)]
                    rec[arm]["D"] = [a - b for a, b in zip(g, o)]
                    rec[arm]["old_logp"] = [a - b for a, b in zip(o, p1["lse"])]
                    rec[arm]["gold_logp"] = [a - b for a, b in zip(g, p1["lse"])]
                att = r["attention"]
                rec[arm]["attention"] = {
                    span: {"mean": [att[s][span].mean(1).tolist() for s in range(1, R.L + 1)],
                           "dec": ([att[s][span][:, j_dec].tolist() for s in range(1, R.L + 1)]
                                   if j_dec is not None else None)}
                    for span in SPANS}
        else:
            for arm in ("blind", "visible"):
                r = R.forced(pid, arm, [R.eos[0]], states=[R.L])
                prompt_end[f"{pid}|{arm}"] = r["prompt_end"]
        records[pid] = rec
        if (n + 1) % 10 == 0:
            log(f"  map {n + 1}/{len(R.items)}")
    torch.save(prompt_end, out / "prompt_end.pt")
    dump(out / "map.json", records)


def vectors(R: Runner, out: Path):
    pe = torch.load(out / "prompt_end.pt")
    disc = [it["problem_id"] for it in R.items if it["role"] == "discovery"]
    diffs = torch.stack([pe[f"{p}|blind"] - pe[f"{p}|visible"] for p in disc])  # [N, S, d]
    return diffs.mean(0), diffs


def stage_sweep(R: Runner, out: Path):
    base = json.loads((out / "base.json").read_text(encoding="utf-8"))
    mp = json.loads((out / "map.json").read_text(encoding="utf-8"))
    v, diffs = vectors(R, out)
    torch.save(v, out / "vectors.pt")
    unit = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    consistency = torch.nn.functional.cosine_similarity(diffs, v[None], dim=-1).mean(0)
    disc = [it for it in R.items if it["role"] == "discovery" and mp[it["problem_id"]]["forced"]]
    rows = []
    for s in SWEEP_STATES:
        per = []
        for it in disc:
            pid, rec = it["problem_id"], mp[it["problem_id"]]
            cont = base[pid]["blind"]["ids"]
            pts = [(rec["j_dec"], [rec["gold_id"], rec["old_id"]])] if rec["j_dec"] is not None else []
            vis = R.forced(pid, "visible", cont, vector=v[s], state=s, alpha=1.0, states=[R.L], points=pts)
            bl = R.forced(pid, "blind", cont, vector=v[s], state=s, alpha=1.0, states=[R.L])
            row = {"pid": pid,
                   "d_vis_logp": vis["logp"][0].mean().item() - rec["visible"]["mean_logp"][-1],
                   "d_blind_logp": bl["logp"][0].mean().item() - rec["blind"]["mean_logp"][-1]}
            if pts:
                p = vis["points"][0]
                g, o = p[str(rec["gold_id"])][0], p[str(rec["old_id"])][0]
                row["d_D"] = (g - o) - rec["visible"]["D"][-1]
                row["d_old_logp"] = (o - p["lse"][0]) - rec["visible"]["old_logp"][-1]
            per.append(row)
        dd = [r["d_D"] for r in per if "d_D" in r]
        rows.append({"state": s, "norm": v[s].norm().item(), "consistency": consistency[s].item(),
                     "n": len(per), "n_D": len(dd),
                     "mean_d_vis_logp": sum(r["d_vis_logp"] for r in per) / max(len(per), 1),
                     "mean_d_blind_logp": sum(r["d_blind_logp"] for r in per) / max(len(per), 1),
                     "mean_d_D": sum(dd) / len(dd) if dd else None,
                     "mean_d_old_logp": (sum(r["d_old_logp"] for r in per if "d_old_logp" in r) / len(dd)) if dd else None,
                     "items": per})
        log(f"  sweep state {s}: {json.dumps({k: rows[-1][k] for k in ('mean_d_vis_logp', 'mean_d_blind_logp', 'mean_d_D')})}")
    ok = [r for r in rows if r["mean_d_blind_logp"] >= SWEEP_BLIND_FLOOR]
    use_d = all(r["n_D"] >= MIN_D_ITEMS for r in rows)
    key = "mean_d_D" if use_d else "mean_d_vis_logp"
    chosen = max(ok or rows, key=lambda r: r[key])["state"]
    dump(out / "sweep.json", {"rows": rows, "rule": f"max {key} subject to mean_d_blind_logp >= {SWEEP_BLIND_FLOOR}",
                              "chosen_state": chosen, "constraint_met": bool(ok),
                              "norms": v.norm(dim=-1).tolist(), "consistency": consistency.tolist(),
                              "unit_dot_check": float((unit[chosen] * v[chosen]).sum() / v[chosen].norm())})


def conditions(v_s, d):
    g = torch.Generator().manual_seed(SEED)
    rand = torch.randn(d, generator=g)
    rand = rand / rand.norm() * v_s.norm()
    return {"visible+0.5v": ("visible", v_s, 0.5), "visible+1v": ("visible", v_s, 1.0),
            "visible+2v": ("visible", v_s, 2.0), "visible+random": ("visible", rand, 1.0),
            "visible-1v": ("visible", v_s, -1.0), "blind+1v": ("blind", v_s, 1.0)}


def stage_steer(R: Runner, out: Path):
    sweep = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    s = sweep["chosen_state"]
    v = torch.load(out / "vectors.pt")
    path = out / "steer.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"state": s, "conditions": {}}
    ev = [it for it in R.items if it["role"] == "evaluation"]
    for name, (arm, vec, alpha) in conditions(v[s], v.shape[-1]).items():
        if name in done["conditions"]:
            continue
        log(f"steer {name} at state {s}")
        gens = R.generate([(it["problem_id"], arm) for it in ev], vector=vec, state=s, alpha=alpha)
        done["conditions"][name] = {it["problem_id"]: {**g, "correct": R.correct(it, g["text"])}
                                    for it, g in zip(ev, gens)}
        dump(path, done)


def stage_showcase(R: Runner, out: Path):
    base = json.loads((out / "base.json").read_text(encoding="utf-8"))
    mp = json.loads((out / "map.json").read_text(encoding="utf-8"))
    s = json.loads((out / "sweep.json").read_text(encoding="utf-8"))["chosen_state"]
    v = torch.load(out / "vectors.pt")
    ok = [it for it in R.items if mp[it["problem_id"]]["forced"]]
    wrong = [it for it in ok if not it["initial_correct"] and mp[it["problem_id"]]["j_dec"] is not None]
    wrong.sort(key=lambda it: (base[it["problem_id"]]["visible"]["correct"], it["role"] != "evaluation"))
    right = [it for it in ok if it["initial_correct"]]
    pick = wrong[:SHOWCASE_WRONG] + right[:SHOWCASE_CORRECT]
    vocab, items = {}, []
    for it in pick:
        pid, rec = it["problem_id"], mp[it["problem_id"]]
        cont = base[pid]["blind"]["ids"]
        runs = {"blind": R.forced(pid, "blind", cont, attention=True),
                "visible": R.forced(pid, "visible", cont, attention=True),
                "visible_steered": R.forced(pid, "visible", cont, attention=True, vector=v[s], state=s, alpha=1.0)}
        entry = {"pid": pid, "role": it["role"], "initial_correct": it["initial_correct"],
                 "gold": it["gold"], "initial_final": it["initial_final"], "question": it["question"],
                 "visible_base_correct": base[pid]["visible"]["correct"],
                 "visible_base_text": base[pid]["visible"]["text"], "j_dec": rec["j_dec"],
                 "tokens": [R.tok.decode([t]) for t in cont], "runs": {}}
        for name, r in runs.items():
            for t in r["tops"].flatten().tolist():
                vocab.setdefault(t, R.tok.decode([t]))
            entry["runs"][name] = {
                "logp": [[round(x, 3) for x in row] for row in r["logp"].tolist()],
                "tops": r["tops"].tolist(),
                "att_candidate": ([[round(x, 4) for x in r["attention"][k]["candidate"].mean(0).tolist()]
                                   for k in range(1, R.L + 1)] if name != "blind" else None)}
        items.append(entry)
        log(f"  showcase {len(items)}/{len(pick)}")
    dump(out / "showcase.json", {"state": s, "vocab": {str(k): v_ for k, v_ in vocab.items()}, "items": items})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--max-memory", default="13GiB")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stages", default="base,map,sweep,steer,showcase")
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("protocol_sha256") and manifest["protocol_sha256"] != sha256(args.protocol):
        raise SystemExit("protocol.md differs from the hash recorded in the manifest")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    R = Runner(args, manifest)
    import transformers
    dump(args.output_dir / "meta.json", {
        "manifest_sha256": sha256(args.manifest), "protocol_sha256": sha256(args.protocol),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
        "dtype": "bfloat16", "limit": args.limit, "batch": args.batch, "num_states": R.L + 1,
        "device_map": {k: str(v) for k, v in getattr(R.model, "hf_device_map", {}).items()}})
    stages = {"base": stage_base, "map": stage_map, "sweep": stage_sweep, "steer": stage_steer,
              "showcase": stage_showcase}
    final_file = {"base": "base.json", "map": "map.json", "sweep": "sweep.json", "showcase": "showcase.json"}
    for name in args.stages.split(","):
        f = final_file.get(name)
        if f and (args.output_dir / f).exists():
            log(f"skip {name}: {f} exists")
            continue
        log(f"stage {name}")
        t0 = time.time()
        stages[name](R, args.output_dir)
        log(f"stage {name} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

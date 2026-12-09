"""Collect and verify attention routing and value projections by source token."""

import argparse
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from ..conflict_map.run import LOGIT_TOLERANCE
from ..interference_tracing.i2_design import cases
from .internal_common import load_checkpoint, save_arrays, verified_result
from .token_lens import ANCHORS, ARMS, read_layer_states


PROTOCOL = Path(__file__).with_name("attention_sources_protocol.md")
BLOCKS = (15, 18)
QUERIES = ("observation", "answer")
CLAUSE_FIELDS = ("answer", "signal", "rest")
ROLES = (
    *(f"{slot}_{role}" for slot in ("old", "current") for role in
      ("tag", *(f"{clause}_{part}" for clause in ("matched","other") for part in CLAUSE_FIELDS))),
    "observation", "query", "answer", "separator",
)


def rule_roles(text, offsets, span, slot, subject, signals, candidates, mapping, observed):
    lo, hi = span
    start = offsets[lo][0]
    end = offsets[hi-1][1]
    rule = text[start:end]
    prefix = "Previous procedure: " if slot == "old" else "Applicable procedure: "
    if not rule.startswith(prefix):
        raise ValueError(f"Missing expected {slot} label")
    pieces = [(0, len(prefix), f"{slot}_tag")]
    cursor = len(prefix)
    for key, signal in enumerate(signals):
        tag = f"{slot}_{'matched' if key == observed else 'other'}"
        head = f"The {subject} is "
        answer = candidates[key ^ mapping]
        clause = f"{head}{answer} whenever {signal}."
        if rule[cursor:cursor+len(clause)] != clause:
            raise ValueError(f"Rule text does not match the I2 clause in {rule}")
        answer_start = cursor+len(head)
        signal_start = answer_start+len(answer)+len(" whenever ")
        parts = (
            (cursor, answer_start, f"{tag}_rest"),
            (answer_start, answer_start+len(answer), f"{tag}_answer"),
            (answer_start+len(answer), signal_start, f"{tag}_rest"),
            (signal_start, signal_start+len(signal), f"{tag}_signal"),
            (signal_start+len(signal), cursor+len(clause), f"{tag}_rest"),
        )
        pieces.extend(parts)
        cursor += len(clause)+1
    roles = []
    for a,b in offsets[lo:hi]:
        a,b=a-start,b-start
        overlap, label=max((min(b,end)-max(a,start),name) for start,end,name in pieces)
        if overlap <= 0:
            raise ValueError("Unassigned token inside a rule")
        roles.append(label)
    if sum(role.endswith("_answer") for role in roles)!=2 or cursor-1!=len(rule):
        raise ValueError("A rule needs two single-token answers")
    return roles


def annotate(group, rows, definitions, tokenizer):
    labels = {}
    subject, signals = definitions[group["item_id"]]
    for arm in ("agreement","conflict","neutral"):
        row = group["rows"][arm]
        ref = rows[row["row_id"]]
        encoded = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if (encoded.ids != row["tokens"] or ref["prompt"] != row["prompt"]
                or ref["spans"] != row["spans"]):
            raise ValueError(f"Source alignment changed at {row['row_id']}")
        text, offsets = row["prompt"], encoded.offsets
        mask = ["separator"] * len(offsets)
        old = ref["spans"]["old_slot"]
        current = ref["spans"]["current_rule"]
        if arm=="neutral":
            mask[old[0]:old[1]] = labels["conflict"][old[0]:old[1]]
        else:
            mask[old[0]:old[1]] = rule_roles(text, offsets, old, "old", subject, signals,
                                              group["candidates"], ref["old_mapping"], ref["observation"])
        mask[current[0]:current[1]] = rule_roles(text, offsets, current, "current", subject, signals,
                                                 group["candidates"], ref["current_mapping"], ref["observation"])
        first = ref["spans"]["observation_and_query"][0]
        observation = row["anchors"]["observation"]
        mask[first:observation+1] = ["observation"]*(observation-first+1)
        mask[observation+1:-1] = ["query"]*(len(mask)-observation-2)
        mask[-1] = "answer"
        labels[arm] = mask
    if labels["agreement"] != labels["conflict"] or labels["neutral"] != labels["conflict"]:
        raise ValueError("The matched triplet role positions differ")
    return labels


def prepare(args):
    from tokenizers import Tokenizer

    manifest = read(args.manifest)
    source = read(args.source)
    if manifest["source_sha256"] != digest(args.source) or manifest["tokenizer_sha256"] != digest(args.tokenizer):
        raise ValueError("The original I2 or tokenizer lock differs")
    if args.layout.exists():
        raise ValueError("Choose a fresh attention layout")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    definitions = {item: (subject, signals) for item,_,_,subject,signals in cases()}
    rows = {row["row_id"]: row for row in source["trials"]}
    groups = {}
    for group in manifest["groups"]:
        labels = annotate(group, rows, definitions, tokenizer)
        groups[group["name"]] = [ROLES.index(value) for value in labels["conflict"]]
    if len(groups) != 256:
        raise ValueError("The run must keep all 256 triplets")
    write(args.layout, {"manifest_sha256": digest(args.manifest), "protocol_sha256": digest(PROTOCOL),
                        "roles": ROLES, "blocks": BLOCKS, "queries": QUERIES, "groups": groups})
    print(f"Locked {len(groups)} matched layouts, SHA-256 {digest(args.layout)}", flush=True)


def collect_prompt(model, row, candidates, reference, expected):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

    device = model.device
    ids = torch.tensor(candidates,device=device)
    positions = [row["anchors"][name] for name in QUERIES]
    captured, handles = {}, []

    def pre(block):
        def store(_module, _inputs, kwargs):
            captured[block]["rope"] = kwargs["position_embeddings"]
            captured[block]["mask"] = kwargs.get("attention_mask")
        return store

    def capture(block, name):
        def store(_module, inputs, output):
            captured[block][name] = output
            if name == "native":
                captured[block]["context"] = inputs[0][0,positions]
        return store

    for block in BLOCKS:
        attn = model.gpt_neox.layers[block-1].attention
        captured[block] = {}
        handles.extend((attn.register_forward_pre_hook(pre(block), with_kwargs=True),
                        attn.query_key_value.register_forward_hook(capture(block,"qkv")),
                        attn.dense.register_forward_hook(capture(block,"native"))))
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        try:
            residual, final = read_layer_states(model,row["tokens"])
        finally:
            for handle in handles:
                handle.remove()
        query_delta = float(np.abs(final[ids].cpu().numpy()-reference).max())
        if query_delta > LOGIT_TOLERANCE or int(final[ids].argmax()) != int(reference.argmax()):
            raise ValueError("The instrumented final logits differ from the previous branch run")
        norm = model.gpt_neox.final_layer_norm
        projected = model.embed_out.weight[ids].float()*norm.weight.float()
        centered = projected-projected.mean(dim=-1,keepdim=True)
        weights, writes, biases = [], [], []
        worst_context, worst_write, worst_native = 0.,0.,0.
        for index,block in enumerate(BLOCKS):
            attn = model.gpt_neox.layers[block-1].attention
            values = captured[block]
            width = attn.head_size
            q,k,v = values["qkv"].view(1,len(row["tokens"]),-1,3*width).transpose(1,2).chunk(3,dim=-1)
            q,k = apply_rotary_pos_emb(q,k,*values["rope"])
            query = q[0,:,positions].float()
            key, value = k[0].float(),v[0].float()
            scores = (query @ key.transpose(-1,-2))*attn.scaling
            allowed = torch.arange(value.shape[1],device=device)[None,:] <= torch.tensor(positions,device=device)[:,None]
            mask = values["mask"]
            if mask is not None:
                current = mask[0,:,positions,:value.shape[1]] if mask.shape[-2]>1 else mask[0,:,:,:value.shape[1]]
                if current.dtype==torch.bool:
                    allowed = allowed & current
                else:
                    scores = scores + current.float()
            scores = scores.masked_fill(~allowed,-torch.inf)
            alpha = scores.softmax(-1)
            if not torch.isfinite(alpha).all():
                raise ValueError("The reconstructed attention is nonfinite")
            context = (alpha @ value).transpose(0,1).reshape(len(positions),-1)
            native = values["context"].float()
            context_delta = (context-native).abs().max().item()
            # The forward pass rounds the FP32 weighted value sum to FP16 before the dense projection.
            context_rounding = (context.half().float()-native).abs().max().item()
            scale = (residual[block,positions].float().var(dim=-1,correction=0)+norm.eps).sqrt()
            per_head = (centered @ attn.dense.weight.float()).reshape(len(candidates),-1,width).permute(1,2,0)
            per_source = (value @ per_head)[:,None,:,:]*alpha[...,None]/scale[None,:,None,None]
            bias = (centered @ attn.dense.bias.float())[None,:]/scale[:,None] if attn.dense.bias is not None else torch.zeros(
                (len(positions),len(candidates)),device=device)
            actual = (values["native"][0,positions].float() @ centered.T)/scale[:,None]
            write_delta = (per_source.sum(dim=(0,2))+bias-actual).abs().max().item()
            native_delta = float(np.abs(actual.cpu().numpy()-expected[index]).max())
            if context_rounding > .02 or write_delta > .02 or native_delta > .005:
                raise ValueError(f"Attention reconstruction exceeded tolerance at {block}: "
                                 f"context {context_rounding:.6f}, write {write_delta:.6f}, archived {native_delta:.6f}")
            weights.append(alpha.transpose(0,1).cpu().numpy())
            writes.append(per_source.transpose(0,1).cpu().numpy())
            biases.append(bias.cpu().numpy())
            worst_context=max(worst_context,context_delta)
            worst_write=max(worst_write,write_delta)
            worst_native=max(worst_native,native_delta)
    return {"weights":np.stack(weights),"writes":np.stack(writes),"bias":np.stack(biases)}, {
        "context_max":worst_context,"write_max":worst_write,"archive_max":worst_native,"query_max":query_delta}


def collect(args):
    manifest, layout = read(args.manifest), read(args.layout)
    lock = digest(args.manifest)
    if layout["manifest_sha256"] != lock or layout["protocol_sha256"] != digest(PROTOCOL):
        raise ValueError("The token layout differs from the protocol")
    model,runtime=load_checkpoint(args.snapshot,args.runtime_lock,manifest["tokenizer_sha256"])
    identity = {"manifest_sha256":lock,"layout_sha256":digest(args.layout),"protocol_sha256":digest(PROTOCOL),
                "runtime":runtime,"collector_sha256":digest(Path(__file__))}
    args.output.mkdir(parents=True,exist_ok=True)
    for group in manifest["groups"]:
        name=group["name"]
        result=args.output/f"{name}.npz"
        if verified_result(result,identity,name):
            continue
        reference=args.reference/f"{name}.npz"
        meta=read(reference.with_suffix(".json"))
        if (meta["sha256"]!=digest(reference) or meta["identity"]["manifest_sha256"]!=lock
                or meta["identity"]["runtime"]!=runtime):
            raise ValueError(f"Unverified native branch result {name}")
        with np.load(reference) as previous:
            final=previous["query_logits"][:,-1]
            anchors=[ANCHORS.index(key) for key in QUERIES]
            native=previous["components"][:,[meta["identity"]["blocks"].index(i) for i in BLOCKS],0][:,:,anchors]
        results=[collect_prompt(model,group["rows"][arm],group["candidate_ids"],final[i],native[i]) for i,arm in enumerate(ARMS)]
        arrays={name:np.stack([item[0][name] for item in results]) for name in results[0][0]}
        checks={name:max(item[1][name] for item in results) for name in results[0][1]}
        save_arrays(result,arrays,identity,name,**checks)
        print(f"Saved attention sources for {name}, max projection delta {checks['write_max']:.5f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    lock,score=(sub.add_parser(action) for action in ("prepare","collect"))
    for command in (lock,score):
        for name in ("manifest","layout"):
            command.add_argument(f"--{name}",type=Path,required=True)
    for name in ("source","tokenizer"):
        lock.add_argument(f"--{name}",type=Path,required=True)
    for name in ("output","reference","runtime-lock","snapshot"):
        score.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    (prepare if args.action=="prepare" else collect)(args)


if __name__=="__main__":
    main()

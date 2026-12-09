"""Collect frozen-model routing, LayerNorm, and checkpoint diagnostics."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ...conflict_map.design import MODEL, digest, read, write
from ...conflict_map.run import LOGIT_TOLERANCE, check_weights
from ..design import check_runtime, locked
from ..development import clear_cached_weights
from ..internal_common import load_checkpoint, save_arrays, verified_result
from ..role_readout import groups as role_groups
from ..token_lens import ARMS, read_layer_states
from .design import CHECKPOINTS, PROTOCOL, STATES


ROUTING_BLOCKS = (15, 18)
ROUTING_HEADS = ((15, 18), (15, 14), (18, 21))
HEAD_BLOCKS = (15, 18, 31, 32)
LN_TERMS = ("pre_logit", "post_logit", "pre_probability", "post_probability", "bias",
            "pre_numerator", "post_numerator", "pre_scale", "post_scale", "attention", "mlp",
            "native_reconstruction_error")


def source_writes(model, tokens, candidate_ids, positions):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

    captured, handles = {}, []

    def pre(block):
        def save(_module, _inputs, kwargs):
            captured[block]["rope"] = kwargs["position_embeddings"]
            captured[block]["mask"] = kwargs.get("attention_mask")
        return save

    def record(block, name):
        def save(_module, inputs, output):
            captured[block][name] = output
            if name == "dense":
                captured[block]["context"] = inputs[0][0,-1]
        return save

    for block in ROUTING_BLOCKS:
        attn = model.gpt_neox.layers[block-1].attention
        captured[block] = {}
        handles.extend((attn.register_forward_pre_hook(pre(block),with_kwargs=True),
                        attn.query_key_value.register_forward_hook(record(block,"qkv")),
                        attn.dense.register_forward_hook(record(block,"dense"))))
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        try:
            states, final = read_layer_states(model,tokens)
        finally:
            for hook in handles:
                hook.remove()
        ln = model.gpt_neox.final_layer_norm
        direction = model.embed_out.weight[candidate_ids].float()*ln.weight.float()
        direction -= direction.mean(-1,keepdim=True)
        weights, writes, errors = [], [], []
        for block in ROUTING_BLOCKS:
            attn = model.gpt_neox.layers[block-1].attention
            value = captured[block]
            d = attn.head_size
            q,k,v = value["qkv"].view(1,len(tokens),-1,3*d).transpose(1,2).chunk(3,dim=-1)
            q,k = apply_rotary_pos_emb(q,k,*value["rope"])
            sim = (q[0,:,-1:].float() @ k[0].float().transpose(-1,-2))*attn.scaling
            mask = value["mask"]
            if mask is not None:
                current = mask[0,:,-1:,:len(tokens)]
                sim = sim.masked_fill(~current,-torch.inf) if current.dtype==torch.bool else sim+current.float()
            alpha = sim.softmax(-1)
            native_context = value["context"].float()
            rebuilt = (alpha @ v[0].float()).flatten().half().float()
            error = (rebuilt-native_context).abs().max().item()
            if error>.02 or not torch.isfinite(alpha).all():
                raise ValueError(f"Attention context differs at block {block} by {error}")
            sigma = (states[block,-1].float().var(correction=0)+ln.eps).sqrt()
            projection = (direction @ attn.dense.weight.float()).reshape(2,-1,d).permute(1,2,0)
            values = (v[0,:,positions].float() @ projection)*alpha[:,:,positions].squeeze(1)[...,None]/sigma
            weights.append(alpha[:,0,positions].cpu().numpy())
            writes.append(values.cpu().numpy())
            errors.append(error)
    return np.stack(weights),np.stack(writes),final[candidate_ids].cpu().numpy(),max(errors)


def layer_norm(model,tokens,ids):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    captures, contexts, dense_outputs = [], {}, {}
    last = model.gpt_neox.layers[31]

    def output(_module,_input,values):
        captures.append(values[0,-1])

    def capture_head_context(number):
        def save(_module, inputs, output):
            contexts[number]=inputs[0][0,-1]
            dense_outputs[number]=output[0,-1]
        return save

    hooks = (last.post_attention_dropout.register_forward_hook(output),last.post_mlp_dropout.register_forward_hook(output),
             *(model.gpt_neox.layers[number-1].attention.dense.register_forward_hook(capture_head_context(number))
               for number in HEAD_BLOCKS))
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        try:
            states, final = read_layer_states(model,tokens)
        finally:
            for hook in hooks:
                hook.remove()
        if len(captures)!=2:
            raise ValueError("Expected both native block-32 writes")
        ln=model.gpt_neox.final_layer_norm
        attention,mlp=captures
        pre,post=states[31,-1],states[32,-1]
        if not torch.equal((mlp+attention)+pre,post):
            raise ValueError("Block-32 native update differs from its residual sum")
        head=model.embed_out
        direction=head.weight[ids].float()*ln.weight.float()
        bias=head.weight[ids].float() @ ln.bias.float()
        if head.bias is not None:
            bias += head.bias[ids].float()
        def project(value):
            value=value.float()
            return direction @ (value-value.mean())
        scale=torch.stack([(h.float().var(correction=0)+ln.eps).sqrt() for h in (pre,post)])
        n_pre,n_post=project(pre),project(post)
        decoded=head(ln(torch.stack((pre,post)))).float()
        if (decoded[-1]-final).abs().max().item()>LOGIT_TOLERANCE:
            raise ValueError("The final lens differs from native logits")
        probs=decoded.softmax(dim=-1)[:,ids]
        error=decoded[:,ids]-torch.stack((n_pre/scale[0]+bias,n_post/scale[1]+bias))
        if error.abs().max().item()>LOGIT_TOLERANCE:
            raise ValueError("LayerNorm arithmetic failed candidate parity")
        terms=torch.stack((decoded[0,ids],decoded[1,ids],probs[0],probs[1],bias,n_pre,n_post,
                           scale[0].expand(2),scale[1].expand(2),project(attention)/scale[1],
                           project(mlp)/scale[1],error.abs().amax(0)))
        summary=head(ln(states[24:32,-1])).float()[:,ids]
        centered=direction-direction.mean(dim=-1,keepdim=True)
        heads, errors=[], []
        for number in HEAD_BLOCKS:
            module=model.gpt_neox.layers[number-1].attention
            root_variance=(states[number,-1].float().var(correction=0)+ln.eps).sqrt()
            by_head=(centered @ module.dense.weight.float()).reshape(2,-1,module.head_size).permute(1,2,0)
            context=contexts[number].float().reshape(-1,module.head_size)
            writes=(context[:,:,None]*by_head).sum(dim=1)/root_variance
            bias=centered @ module.dense.bias.float()/root_variance if module.dense.bias is not None else 0
            discrepancy=(writes.sum(0)+bias-project(dense_outputs[number])/root_variance).abs().max().item()
            if discrepancy>.02:
                raise ValueError(f"Block-{number} head projection did not reconstruct: {discrepancy}")
            heads.append(writes)
            errors.append(discrepancy)
    return terms.cpu().numpy(),summary.cpu().numpy(),torch.stack(heads).cpu().numpy(),max(errors)


def load_lens(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path/"tokenizer.json"))


def route_study(model,rows,output,identity):
    if verified_result(output,identity,"routing"):
        return
    weights,writes,logits,errors=[],[],[],[]
    for row in rows:
        mass, value, score, error=source_writes(model,row["tokens"],row["ids"],row["positions"])
        for block,head in ROUTING_HEADS:
            if head>=mass.shape[1]:
                raise ValueError(f"Missing head {head} at block {block}")
        weights.append(np.stack([mass[ROUTING_BLOCKS.index(b),h] for b,h in ROUTING_HEADS]))
        writes.append(np.stack([value[ROUTING_BLOCKS.index(b),h] for b,h in ROUTING_HEADS]))
        logits.append(score)
        errors.append(error)
        if len(logits)%128==0:
            print(f"Status routing {len(logits)}/{len(rows)} prompts",flush=True)
    arrays=dict(zip(("weights","writes","logits","head_error"),map(np.asarray,(weights,writes,logits,errors)),strict=True))
    save_arrays(output,arrays,identity,"routing",rows=[row["id"] for row in rows],heads=ROUTING_HEADS)


def norm_study(model,groups,output,identity,layout=None):
    if verified_result(output,identity,"normalization"):
        return
    terms,early,competition,heads,errors=[],[],[],[],[]
    for group in groups:
        values, trajectories, source, head_writes=[],[],[],[]
        for arm in ARMS:
            row=group["rows"][arm]
            data, history, head, error=layer_norm(model,row["tokens"],group["candidate_ids"])
            values.append(data)
            trajectories.append(history)
            head_writes.append(head)
            errors.append(error)
            if layout is not None:
                labels=[layout["roles"][i] for i in layout["groups"][group["name"]]]
                indexes=[labels.index(key) for key in ("current_matched_answer","current_other_answer")]
                mass,writes,_,_=source_writes(model,row["tokens"],group["candidate_ids"],indexes)
                g=group["gold_index"]
                score=writes[...,g]-writes[...,1-g]
                source.append(np.stack((mass.mean(axis=1),score.sum(axis=1)),axis=1))
        terms.append(values)
        early.append(trajectories)
        heads.append(head_writes)
        if layout is not None:
            competition.append(source)
        if len(terms)%64==0:
            print(f"Block-32 audit {len(terms)}/{len(groups)} triplets",flush=True)
    arrays={"terms":np.asarray(terms),"late_logits":np.asarray(early),"head_writes":np.asarray(heads)}
    if layout is not None:
        arrays["competition"]=np.asarray(competition)
    save_arrays(output,arrays,identity,"normalization",rows=[row["name"] for row in groups],terms=LN_TERMS,
                head_blocks=HEAD_BLOCKS,head_error=max(errors))


def collect_features(model, tokenizer, manifest, output, identity):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if verified_result(output,identity,"features"):
        return
    features, logits, row_ids=[],[],[]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for item,cases in role_groups(manifest).items():
            for row in cases:
                ids=row["candidate_ids"]
                tokens=tokenizer.encode(row["prompt"],add_special_tokens=False).ids
                states,final=read_layer_states(model,tokens)
                direction=model.embed_out.weight[ids[0]].float()-model.embed_out.weight[ids[1]].float()
                features_state=states[list(STATES),-1].float()
                normalized=(features_state-features_state.mean(-1,keepdim=True))/(features_state.var(-1,correction=0,keepdim=True)+1e-5).sqrt()
                features.append((normalized * (direction/direction.norm())).half().cpu().numpy())
                row_ids.append(row["row_id"])
                logits.append(final[ids].cpu().numpy())
            if len(row_ids)%192==0:
                print(f"Role readout features {len(row_ids)}/1536 prompts",flush=True)
    save_arrays(output,{"features":np.stack(features),"logits":np.stack(logits)},identity,
                "features",rows=row_ids,states=STATES)


def checked_inputs(args):
    plan,lens,i2=(read(x) for x in (args.manifest,args.lens,args.i2))
    if (plan["protocol_sha256"]!=digest(PROTOCOL) or plan["lens_sha256"]!=digest(args.lens)
            or plan["i2_sha256"]!=digest(args.i2)):
        raise ValueError("The follow-up lock or source inputs changed")
    args.output.mkdir(parents=True,exist_ok=True)
    return plan,lens,i2


def final(args):
    plan,lens,_=checked_inputs(args)
    model, runtime=load_checkpoint(args.snapshot,args.runtime_lock,plan["tokenizer_sha256"])
    identity={"manifest_sha256":digest(args.manifest),"runtime":runtime,"collector_sha256":digest(Path(__file__))}
    route_study(model,plan["routing"],args.output/"routing.npz",identity)
    norm_study(model,lens["groups"],args.output/"i2-normalization.npz",identity)
    norm_study(model,plan["diverse"],args.output/"diverse-normalization.npz",identity)


def early_model(entry, snapshot, args, tokenizer_sha256):
    import torch
    import transformers

    hashes={}
    for filename,expected in entry["weights"].items():
        with (snapshot/filename).open("rb") as stream:
            hashes[filename]=hashlib.file_digest(stream,"sha256").hexdigest()
        if hashes[filename]!=expected["sha256"]:
            raise ValueError(f"Unexpected public weight hash for {filename}")
    if digest(snapshot/"tokenizer.json")!=tokenizer_sha256:
        raise ValueError("Early checkpoint has a different tokenizer")
    hardware=locked(args.runtime_lock/"manifest.json",args.runtime_lock/"audit.json")
    runtime={"model":MODEL,"gpu":torch.cuda.get_device_name(0),"dtype":"float16","attention":"sdpa-math",
             "torch":str(torch.__version__),"transformers":transformers.__version__}
    check_runtime(runtime,hardware)
    model=transformers.AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,use_safetensors=False,
            weights_only=True,dtype=torch.float16,attn_implementation="sdpa",device_map={"":0}).eval()
    model.requires_grad_(False)
    return model,{**runtime,"checkpoint":entry,"weights":hashes}


def development(args):
    import torch
    from huggingface_hub import snapshot_download

    plan,lens,i2=checked_inputs(args)
    subset=set(plan["development_originals"])
    routing=[row for row in plan["routing"] if row["item_id"] in subset]
    groups=[row for row in lens["groups"] if row["item_id"] in subset]
    layout=read(args.layout)
    if layout["manifest_sha256"]!=digest(args.lens):
        raise ValueError("Development uses a different I2 role layout")
    for name in CHECKPOINTS:
        root=args.output/name
        marker=root/"complete.json"
        entry=plan["checkpoints"][name]
        if marker.exists():
            saved=read(marker)
            if saved["manifest_sha256"]!=digest(args.manifest) or any(digest(root/file)!=checksum for file,checksum in saved["files"].items()):
                raise ValueError(f"Completed {name} data changed")
            continue
        clear_cached_weights(args.cache,args.workspace)
        snapshot=Path(snapshot_download(entry["repo"],revision=entry["commit"],cache_dir=args.cache,
                                        allow_patterns=["*.json",*entry["weights"]]))
        model,runtime=early_model(entry,snapshot,args,plan["tokenizer_sha256"])
        identity={"manifest_sha256":digest(args.manifest),"runtime":runtime,"layout_sha256":digest(args.layout),
                  "collector_sha256":digest(Path(__file__))}
        root.mkdir(parents=True,exist_ok=True)
        print(f"Loaded verified checkpoint {name}",flush=True)
        route_study(model,routing,root/"routing.npz",identity)
        norm_study(model,groups,root/"i2-normalization.npz",identity,layout)
        collect_features(model,load_lens(snapshot),i2,root/"features.npz",identity)
        write(marker,{"manifest_sha256":digest(args.manifest),"files":{path.name:digest(path) for path in root.iterdir()}})
        del model
        torch.cuda.empty_cache()
        print(f"Finished {name}",flush=True)
    if not args.snapshot.is_dir():
        clear_cached_weights(args.cache,args.workspace)
        restored=Path(snapshot_download(MODEL["repo"],revision=MODEL["commit"],cache_dir=args.cache,
                            allow_patterns=["*.json","pytorch_model*.bin"]))
        check_weights(restored,plan["tokenizer_sha256"])
        temporary=args.workspace/"snapshot_ready.pending"
        temporary.write_text(str(restored)+"\n",encoding="utf-8")
        temporary.replace(args.workspace/"snapshot_ready")
        print("Restored the verified final-checkpoint cache",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    final_args,early_args=(sub.add_parser(name) for name in ("final","development"))
    for command in (final_args,early_args):
        for name in ("manifest","lens","i2","runtime-lock","snapshot","output"):
            command.add_argument(f"--{name}",type=Path,required=True)
    for name in ("layout","cache","workspace"):
        early_args.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    (final if args.action=="final" else development)(args)


if __name__=="__main__":
    main()

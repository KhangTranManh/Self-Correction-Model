"""Adjacent-branch factorials and restricted recipient routes."""
import torch

EDGE_PAIRS=((28,29),(29,30),(30,31),(31,32),(28,31),(29,31))
BRANCHES=("attention","mlp")


def edge_pass(model, reference, x, start, last=32, query_override=None):
    """Run a suffix with fixed earlier-token history and capture late branches."""
    states={}
    def write(branch,result):
        tensor=result[0] if isinstance(result,tuple) else result
        record[branch]=tensor[0,-1].clone()
    def attention(module,args,result):
        write("attention",result)
    def mlp(module,args,result):
        write("mlp",result)
    def activation(module,args):
        record["activation"]=args[0][0,-1].clone()
    def ln_at(key):
        def capture(module,args,output):
            record[key]=output[0,-1].clone()
        return capture
    def save(layer, patch_query):
        hooks=[layer.attention.register_forward_hook(attention),layer.mlp.register_forward_hook(mlp),
               layer.mlp.dense_4h_to_h.register_forward_pre_hook(activation),
               layer.input_layernorm.register_forward_hook(ln_at("attention_ln")),
               layer.post_attention_layernorm.register_forward_hook(ln_at("mlp_ln"))]
        def hook(module,args,out):
            result=out[0,-1].clone()
            record["qkv"]=result
            if patch_query is not None:
                new=out.clone()
                new[0,-1].view(32,384)[:,:128]=patch_query.view(32,384)[:,:128]
                return new
        hooks.append(layer.attention.query_key_value.register_forward_hook(hook))
        return hooks
    for block in range(start,last+1):
        layer=model.gpt_neox.layers[block-1]
        record={"input":x}
        hooks=save(layer,query_override if block==start else None)
        try:
            x=layer(x,**reference[block,"kwargs"])[0]
        finally:
            for h in hooks:
                h.remove()
        record["output"]=x
        states[block]=record
    return states


def query_state(record, writes):
    state=record["output"].clone()
    attention=writes.get("attention",record["attention"])
    mlp=writes.get("mlp",record["mlp"])
    state[0,-1]=(mlp+attention)+record["input"][0,-1]
    return state


def line_readout(model, reference, state, block, candidates):
    local=readout(model,state)[candidates]
    x=state
    for index in range(block+1,33):
        x=model.gpt_neox.layers[index-1](x,**reference[index,"kwargs"])[0]
    z=readout(model,x)
    return dict(local=local.tolist(),final=z[candidates].tolist(),mass=float(z.softmax(0)[candidates].sum()),
                top=int(z.argmax()))


def feature_deltas(clean, changed):
    features={}
    for k in ("input","attention_ln","mlp_ln","activation","attention","mlp"):
        a,b=clean[k],changed[k]
        if k=="input":
            a,b=a[0,-1],b[0,-1]
        features[k]=(b.float()-a.float()).norm().item()
    qkv=(changed["qkv"].float()-clean["qkv"].float()).view(32,384)
    for i,key in enumerate(("Q","K","V")):
        features[key]=qkv[:,128*i:128*(i+1)].norm().item()
    return features


def edge_panel(model, reference, base, donor, candidates, seed):
    prepared={}
    rng=torch.Generator(device=base[28]["output"].device).manual_seed(seed)
    for b in range(28,33):
        current=base[b]
        own={tag:current[tag] for tag in BRANCHES}
        sham=query_state(current,own)
        assert torch.equal(sham,current["output"]),"receiver self-sham"
        prepared[b]=line_readout(model,reference,sham,b,candidates)
        assert prepared[b]["final"]==readout(model,base[32]["output"])[candidates].tolist(),"suffix sham"
    output=[]
    for s,r in EDGE_PAIRS:
        clean=base[r]
        clean_end=prepared[r]
        for branch in BRANCHES:
            own=base[s][branch]
            imported=donor[s][branch]
            start=query_state(base[s],{branch:imported})
            patched=edge_pass(model,reference,start,s+1,last=r)[r]
            stimulated=line_readout(model,reference,patched["output"],r,candidates)
            norm=float((imported.float()-own.float()).norm())
            noise=[]
            for _ in range(2):
                random=torch.randn(own.shape,device=own.device,generator=rng)
                noisy=(own.float()+random*(norm/random.norm())).to(own.dtype)
                nstate=query_state(base[s],{branch:noisy})
                rec=edge_pass(model,reference,nstate,s+1,last=r)[r]
                noise.append((rec,line_readout(model,reference,rec["output"],r,candidates),
                              float((noisy.float()-own.float()).norm())))
            detail={}
            for target in BRANCHES:
                clamp=query_state(patched,{target:clean[target]})
                transfer=query_state(clean,{target:patched[target]})
                restore=query_state(patched,{target:patched[target]})
                assert torch.equal(restore,patched["output"]),"restore"
                restored=line_readout(model,reference,restore,r,candidates)
                assert restored["final"]==stimulated["final"],"output restoration"
                noise_rows=[]
                for nrow,native,nnorm in noise:
                    nclamp=query_state(nrow,{target:clean[target]})
                    noise_rows.append(dict(native=native,clamped=line_readout(model,reference,nclamp,r,candidates),norm=nnorm))
                detail[target]=dict(clamp=line_readout(model,reference,clamp,r,candidates),
                                   transfer=line_readout(model,reference,transfer,r,candidates),noise=noise_rows,
                                   induced_write_norm=float((patched[target].float()-clean[target].float()).norm()))
            restricted={}
            if r==s+1 and branch=="attention":
                # Replace only the receiver query at the final position. K/V and both
                # receiver branch inputs remain at their recipient-native values.
                only_q=edge_pass(model,reference,clean["input"],r,last=r,query_override=patched["qkv"])[r]
                assert torch.equal(only_q["mlp"],clean["mlp"]),"query intervention changed parallel MLP"
                restricted["Q"]=line_readout(model,reference,only_q["output"],r,candidates)
            if r==s+1 and branch=="mlp":
                changed_input=clean["input"].clone()
                changed_input[0,-1]=patched["input"][0,-1]
                # Compute only the affected receiver MLP from its changed query input.
                layer=model.gpt_neox.layers[r-1]
                changed_mlp=layer.mlp(layer.post_attention_layernorm(changed_input))[0,-1]
                assert torch.equal(changed_mlp,patched["mlp"]),"restricted MLP input parity"
                restricted["MLP"]=line_readout(model,reference,query_state(clean,{"mlp":changed_mlp}),r,candidates)
            output.append(dict(sender=s,receiver=r,branch=branch,norm=norm,feature_deltas=feature_deltas(clean,patched),
                               clean=clean_end,stimulated=stimulated,receivers=detail,restricted=restricted))
    return output

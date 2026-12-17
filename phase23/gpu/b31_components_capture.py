"""Measure B31 branches, heads, neuron groups and directional projections."""
def collect_components(model, ids, options):
    block=model.gpt_neox.layers[30]
    stores={}
    def save(key):
        def hook(module,args):
            stores[key]=args[0][0,-1].clone()
        return hook
    handles=[block.attention.dense.register_forward_pre_hook(save("heads31")),
             model.gpt_neox.layers[31].attention.dense.register_forward_pre_hook(save("heads32")),
             block.mlp.dense_4h_to_h.register_forward_pre_hook(save("neurons"))]
    try:
        native=capture_live(model,ids,options)
    finally:
        for h in handles:
            h.remove()
    return native,stores


def component_effects(model, recipient, donor, options, gold, alt):
    base,b=recipient
    other,d=donor
    net=model.gpt_neox
    ln=net.final_layer_norm
    initial=base["states"][30][0,-1].float()
    axis=(model.embed_out.weight[options[gold]].float()-model.embed_out.weight[options[alt]].float())*ln.weight.float()
    axis-=axis.mean()
    unit=axis/axis.norm()
    axis=axis*(initial.var(unbiased=False)+ln.eps).rsqrt()
    heads={}
    for block in (31,32):
        change=d[f"heads{block}"].float()-b[f"heads{block}"].float()
        coeff=(axis @ net.layers[block-1].attention.dense.weight.float())
        heads[str(block)]=(change*coeff).view(32,-1).sum(1).tolist()
    matrix=net.layers[30].mlp.dense_4h_to_h.weight.float()
    neuron_delta=d["neurons"].float()-b["neurons"].float()
    contribution=(axis@matrix)*neuron_delta
    positive=torch.topk(contribution,64).indices
    negative=torch.topk(-contribution,64).indices
    def group(indices,sign):
        choose=indices[contribution[indices]*sign>0]
        return matrix[:,choose]@neuron_delta[choose],choose
    pos,pos_ids=group(positive,1)
    neg,neg_ids=group(negative,-1)
    m=base["branches"][31,"m"]
    attn=base["branches"][31,"a"]
    target_m=other["branches"][31,"m"]
    target_a=other["branches"][31,"a"]
    delta=target_m.float()-m.float()
    direct=unit*(unit@delta)
    orth=delta-direct

    def replay(m_value,a_value):
        x=base["states"][31].clone()
        x[0,-1]=(m_value+a_value)+base["states"][30][0,-1]
        local=decode(model,x[0,-1],options)
        y=net.layers[31](x,**base["params"][32])[0]
        return dict(local=local,final=decode(model,y[0,-1],options))

    arms={name:replay(write,attention) for name,write,attention in (
        ("self",m,attn),("attention",m,target_a),("mlp",target_m,attn),("joint",target_m,target_a),
        ("positive64",(m.float()+pos).to(m.dtype),attn),("negative64",(m.float()+neg).to(m.dtype),attn),
        ("both64",(m.float()+pos+neg).to(m.dtype),attn),
        ("parallel",(m.float()+direct).to(m.dtype),attn),("orthogonal",(m.float()+orth).to(m.dtype),attn))}
    assert arms["self"]["final"]["logits"]==base["logits"][options].tolist()
    return dict(arms=arms,heads=heads,neurons=contribution.cpu().numpy(),
                groups=dict(positive=pos_ids.tolist(),negative=neg_ids.tolist()),
                norms=dict(full=delta.norm().item(),parallel=direct.norm().item(),orthogonal=orth.norm().item()))

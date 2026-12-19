"""Capture parallel GPT-NeoX branches and replay a final-query replacement."""
import torch


def collect(model, tokens, first):
    net=model.gpt_neox
    result,handles={},[]
    def save(key):
        def hook(module,args,output):
            result[key]=output[0] if isinstance(output,tuple) else output
        return hook
    def enter(block):
        def hook(module,args,kwargs):
            result[block,"input"]=args[0]
            result[block,"kwargs"]=dict(kwargs)
        return hook
    try:
        for b in range(first,len(net.layers)+1):
            layer=net.layers[b-1]
            handles.extend([layer.register_forward_pre_hook(enter(b),with_kwargs=True),
                            layer.register_forward_hook(save((b,"output"))),
                            layer.attention.register_forward_hook(save((b,"attention"))),
                            layer.mlp.register_forward_hook(save((b,"mlp"))),
                            layer.input_layernorm.register_forward_hook(save((b,"attention_ln"))),
                            layer.post_attention_layernorm.register_forward_hook(save((b,"mlp_ln")))])
        result["native"]=model(tokens,use_cache=False,logits_to_keep=1).logits[0,-1].float()
    finally:
        for handle in handles:
            handle.remove()
    return result


def readout(model, state):
    net=model.gpt_neox
    return model.embed_out(net.final_layer_norm(state[:,-1:]))[0,-1].float()


def replay(model, recipient, block, *, attention=None, mlp=None, residual=None):
    state=recipient[block,"output"].clone()
    if residual is None:
        a=recipient[block,"attention"][0,-1] if attention is None else attention
        m=recipient[block,"mlp"][0,-1] if mlp is None else mlp
        residual=(m+a)+recipient[block,"input"][0,-1]
    state[0,-1]=residual
    for b,layer in enumerate(model.gpt_neox.layers[block:],block+1):
        state=layer(state,**recipient[b,"kwargs"])[0]
    return readout(model,state)


def integrity(model, recipient, donor, first):
    native=recipient["native"]
    error=0.
    attention_shams,mlp_shams,residual_shams={}, {}, {}
    changed=[]
    for block in range(first,len(model.gpt_neox.layers)+1):
        expected=recipient[block,"output"]
        recomputed=(recipient[block,"mlp"]+recipient[block,"attention"])+recipient[block,"input"]
        error=max(error,float((expected-recomputed).abs().max()))
        for label,field,per_block in (("attention","attention",attention_shams),
                                      ("mlp","mlp",mlp_shams),("residual","output",residual_shams)):
            self_value=recipient[block,field][0,-1]
            altered=replay(model,recipient,block,**{label:donor[block,field][0,-1]})
            restored=replay(model,recipient,block,**{label:self_value})
            per_block[str(block)]=float((restored-native).abs().max())
            changed.append(not torch.equal(altered,native))
    return dict(reconstruction=error,attention_sham=attention_shams,mlp_sham=mlp_shams,
                residual_sham=residual_shams,donor_active=sum(changed))


@torch.inference_mode()
def cpu_fixture():
    from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(24)
        cfg=GPTNeoXConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=7,
                          num_attention_heads=4,use_parallel_residual=True,use_cache=False,
                          max_position_embeddings=32,rotary_pct=.5)
        model=GPTNeoXForCausalLM(cfg).float().eval()
        a,b=(collect(model,torch.tensor([[1,6,k,8,9]]),3) for k in (4,7))
        result=integrity(model,a,b,3)
        assert result["reconstruction"]<=1e-6 and result["donor_active"]>0
        assert all(v==0. for name in ("attention_sham","mlp_sham","residual_sham") for v in result[name].values())
    return result

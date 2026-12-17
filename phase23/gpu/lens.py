"""Query residual, attention and MLP writes, with a frozen final-LN readout."""
import torch


def trace_query(model, forward, candidates):
    writes, attn, states, handles = [], [], [], []
    def collect(dest):
        def hook(module, args, output):
            x = output[0] if isinstance(output,tuple) else output
            dest.append(x[0,-1].clone())
        return hook
    net = model.gpt_neox
    try:
        handles.append(net.embed_in.register_forward_hook(collect(states)))
        for block in net.layers:
            handles.append(block.attention.register_forward_hook(collect(attn)))
            handles.append(block.mlp.register_forward_hook(collect(writes)))
            handles.append(block.register_forward_hook(collect(states)))
        z = forward()
    finally:
        for h in handles:
            h.remove()
    x,a,m = map(torch.stack,(states,attn,writes))
    assert torch.equal(m+a+x[:-1],x[1:]), "parallel residual"
    ln = net.final_layer_norm
    w = model.embed_out.weight[candidates].float()
    x,a,m = x.float(),a.float(),m.float()
    scale = (x.var(-1,unbiased=False,keepdim=True)+ln.eps).rsqrt()
    def project(t):
        return ((t-t.mean(-1,keepdim=True))*ln.weight.float()) @ w.T
    logits = project(x)*scale + w @ ln.bias.float()
    attention = project(a)*scale[:-1]
    mlp = project(m)*scale[:-1]
    rescale = project(x[1:])*(scale[1:]-scale[:-1])
    rounding = project(x[1:]-x[:-1]-a-m)*scale[:-1]
    error = (logits.diff(dim=0)-attention-mlp-rescale-rounding).abs().max().item()
    return z,dict(lens=logits.tolist(),attention=attention.tolist(),mlp=mlp.tolist(),
                  rescale=rescale.tolist(),rounding=rounding.tolist(),scale=scale.flatten().tolist(),
                  reconstruction=error), torch.cat([x,a,m]).half()

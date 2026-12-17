"""Frozen attention replays on the existing Phase 23 pilot pairs."""
import itertools
import torch
import torch.nn.functional as F
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb


def capture(model, forward):
    net = model.gpt_neox
    result, handles = {}, []
    def save(key):
        def hook(module, args, output):
            result[key] = (args[0], output)
        return hook
    try:
        handles.append(net.rotary_emb.register_forward_hook(save("rope")))
        for b in range(18, 22):
            layer = net.layers[b-1]
            for name, module in (("ln",layer.input_layernorm),("qkv",layer.attention.query_key_value),
                                 ("dense",layer.attention.dense)):
                handles.append(module.register_forward_hook(save((b,name))))
        z = forward()
    finally:
        for handle in handles:
            handle.remove()
    result["logits"] = z
    return result


class Replay:
    def __init__(self, model, cache, b, heads, weights, source):
        self.layer = model.gpt_neox.layers[b-1]
        self.att = self.layer.attention
        self.d = self.att.head_size
        self.device = weights.device
        self.x = cache[b,"ln"][0][0,-1].float()
        self.cos, self.sin = cache["rope"][1]
        self.heads = heads
        raw = cache[b,"qkv"][1]
        self.qkv = self.rotate(raw.view(1,raw.size(1),-1,3*self.d).transpose(1,2)[:,heads],
                               self.cos,self.sin)
        self.wo = self.att.dense.weight.float().reshape(self.x.numel(),-1,self.d)[:,heads].permute(1,2,0)
        self.native = cache[b,"dense"][0][0,-1].view(-1,self.d)[heads].float()
        final = model.gpt_neox.final_layer_norm
        self.proj = weights @ model.embed_out.weight[source["candidates"]].float()
        self.proj *= final.weight.float()
        self.proj -= self.proj.mean()
        # Use the same recipient scale throughout an intervention.
        self.proj *= (self.x.var(unbiased=False)+final.eps).rsqrt()
        self.proposal = source["proposal_pos"]
        self.verdict = source["verdict_pos"]

    @staticmethod
    def rotate(raw,cos,sin):
        q,k,v = raw.chunk(3,-1)
        q,k = apply_rotary_pos_emb(q,k,cos,sin)
        return q[0].float(),k[0].float(),v[0].float()

    def observe(self, parts):
        q,k,v = parts
        p = ((q[:,-1:] @ k.transpose(-1,-2))*self.att.scaling).softmax(-1)
        ctx = (p @ v).squeeze(1)
        write = (ctx.unsqueeze(1) @ self.wo).squeeze(1).sum(0)
        return torch.stack([write @ self.proj,p[:,0,self.proposal].mean(),p[:,0,self.verdict].mean()]),write,ctx

    def add_query(self, delta):
        mod = self.layer.input_layernorm
        norm = F.layer_norm(torch.stack((self.x,self.x+delta)),mod.normalized_shape,
                            mod.weight.float(),mod.bias.float(),mod.eps)
        linear = self.att.query_key_value
        weight = linear.weight.reshape(-1,3*self.d,self.x.numel())[self.heads].float()
        change = norm[1]-norm[0]
        raw = (weight @ change)[None,:,None,:]
        shifts = self.rotate(raw,self.cos[:,-1:],self.sin[:,-1:])
        # Anchor the FP32 change to the original rotated FP16 Q/K/V.
        return self.observe(tuple(torch.cat((x[:,:-1],x[:,-1:]+y),dim=1) for x,y in zip(self.qkv,shifts)))

    def vector(self):
        return (self.native.unsqueeze(1) @ self.wo).squeeze(1).sum(0)


def analyze_pair(model, p, q, source):
    options = source["candidates"]
    weights = torch.full((4,),-1/3,device=p["logits"].device)
    weights[source["proposal_index"]] = 1.
    configs = {"18H21":(18,[21]),"19H10":(19,[10]),"20H11":(20,[11]),"20H7":(20,[7]),
               "21":(21,list(range(32)))}
    a = {k:Replay(model,p,*cfg,weights,source) for k,cfg in configs.items()}
    b = {k:Replay(model,q,*cfg,weights,source) for k,cfg in configs.items()}
    result = {}
    error = max((x.observe(x.qkv)[2]-x.native).abs().max().item() for x in (*a.values(),*b.values()))
    for label in ("20H11","20H7"):
        aa,bb = a[label],b[label]
        # Full factorial across Q, K and V donors. Report both recipient scales.
        for side,ref in (("P",aa),("Q",bb)):
            result[label+"_"+side] = { "".join(map(str,bits)): ref.observe(
                tuple((bb if bit else aa).qkv[i] for i,bit in enumerate(bits)))[0].tolist()
                for bits in itertools.product((0,1),repeat=3)}
    for direction,recipient,donor in (("Q_into_P",a,b),("P_into_Q",b,a)):
        def delta(key):
            return donor[key].vector()-recipient[key].vector()
        def local(key,write):
            ref=recipient[key]
            return ref.add_query(write)[:2]
        base19,write19=local("19H10",delta("18H21")*0)
        next19,patched19=local("19H10",delta("18H21"))
        base20,_=local("20H11",delta("19H10")*0)
        chain20,_=local("20H11",patched19-write19)
        direct20,_=local("20H11",delta("19H10"))
        skip20,_=local("20H11",delta("18H21"))
        base21,_=local("21",delta("20H7")*0)
        from7,_=local("21",delta("20H7"))
        from11,_=local("21",delta("20H11"))
        both,_=local("21",delta("20H7")+delta("20H11"))
        result[direction] = {key:value.tolist() for key,value in (
            ("18H21_to_19H10",next19-base19),("19H10_to_20H11",direct20-base20),
            ("18H21_to_20H11",skip20-base20),("chain",chain20-base20),
            ("20H7_to_21",from7-base21),("20H11_to_21",from11-base21),
            ("both_to_21",both-base21),("interaction_21",both-from7-from11+base21))}
        for key in ("19H10","20H11","21"):
            ref=recipient[key]
            baseline=ref.observe(ref.qkv)[0]
            zero=ref.add_query(torch.zeros_like(ref.x))[0]
            result[direction]["sham_"+key]=(zero-baseline).tolist()
    return result,error

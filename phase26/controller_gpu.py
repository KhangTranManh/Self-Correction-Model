"""Evaluate the Phase 26 inference-only policy without exposing answer labels."""
import torch


def controller_trial(model, rows, eligible, policy):
    base = rows["base"]
    options = base["candidates"]
    with torch.no_grad():
        native = observe_logits(forward(model,base),options)
        retry = observe_logits(forward(model,rows["retry"]),options)
        router = observe_logits(forward(model,rows["router"]),options)
    result = dict(native=native,retry=retry,router=router,patch=native,fired=False,
                  predicted_gain=None,trigger_reason="ineligible")
    if not eligible:
        return result
    selected, incumbent = router["top_candidate"], native["top_candidate"]
    if router["tie"] or native["tie"] or selected==incumbent:
        result["trigger_reason"]="agree_or_tie"
        return result
    deficit = native["logits"][incumbent]-native["logits"][selected]
    if deficit>policy["max_deficit"]:
        result["trigger_reason"]="deficit"
        return result
    with torch.no_grad():
        native_ref,native_z=capture_boundaries(model,base,[17])
        donor_ref,_=capture_boundaries(model,rows["donor"],[17])
        _,own=receiver_run(model,native_ref,17,native_ref[17][0],18,with_local=True)
        _,other=receiver_run(model,donor_ref,17,donor_ref[17][0],18)
        width=model.config.hidden_size//model.config.num_attention_heads
        v=component(own,"head",[-1],21,width)
        u=component(other,"head",[-1],21,width)
        extrapolate=(v.float()+policy["dose"]*(v.float()-u.float())).to(v.dtype)
        # Obtain the post-block state without computing the outcome before the trigger.
        layer=model.gpt_neox.layers[17]
        def patch_head(module,args):
            x=args[0].clone()
            x[0,-1,21*width:22*width]=extrapolate
            return (x,*args[1:])
        hook=layer.attention.dense.register_forward_pre_hook(patch_head)
        try:
            changed=layer(native_ref[17][0],**native_ref[17][1])[0]
        finally:
            hook.remove()
        original=layer(native_ref[17][0],**native_ref[17][1])[0]
        assert torch.equal(changed[0,:-1],original[0,:-1]),"head locality"
    states=trajectory(model,native_ref,18,original)
    assert torch.equal(readout(model,states[32]),native_z),"native restoration"
    pair=[options[selected],options[incumbent]]
    g=pullbacks(model,native_ref,states,pair,18)[18]
    prediction=policy["gradient_scale"]*(g.float()*(changed.float()-original.float())).sum().item()
    result["predicted_gain"]=prediction
    if prediction <= deficit+policy["reserve"]:
        result["trigger_reason"]="prediction"
        return result
    with torch.no_grad():
        z=replay_suffix(model,native_ref,18,changed)
    result.update(patch=observe_logits(z,options),fired=True,trigger_reason="crossing")
    return result

"""GPU-only functions embedded in the Phase 27 Yang collector."""
from contextlib import ExitStack


def with_residual_hooks(model,row,layers,make_hook):
    with ExitStack() as stack:
        for i in layers:
            handle=model.gpt_neox.layers[i-1].register_forward_hook(make_hook(i))
            stack.callback(handle.remove)
        return forward(model,row)


def activation_panel(model,row,layers):
    captured={}

    def hook_at(layer):
        def hook(_module,_args,out):
            hidden=out[0] if isinstance(out,tuple) else out
            captured[layer]=hidden[0,-1].float()
        return hook

    with_residual_hooks(model,row,layers,hook_at)
    return torch.stack([captured[i] for i in layers])


def inject_direction(model,row,layers,direction,dose):
    edits={i:dose*vector for i,vector in zip(layers,direction)}

    def hook_at(layer):
        def hook(_module,_args,out):
            hidden=out[0] if isinstance(out,tuple) else out
            edited=hidden.clone()
            edited[0,-1]=(hidden[0,-1].float()+edits[layer]).to(hidden.dtype)
            return (edited,*out[1:]) if isinstance(out,tuple) else edited
        return hook

    return with_residual_hooks(model,row,layers,hook_at)


def score_yang(model,plan,rows,output):
    layers=plan["layers"]
    offset=plan["parity_groups"]
    fit_end=offset+plan["fit"]
    with (output/"scores.jsonl").open("w") as stream:
        def emit(record):
            print(json.dumps(record,allow_nan=False),file=stream,flush=True)

        for i,g in enumerate(plan["groups"][:offset]):
            data={key:observe_logits(forward(model,rows[j]),rows[j]["candidates"]) for key,j in g["rows"].items()}
            emit(dict(index=i,native=data))

        gaps=[]
        for i,g in enumerate(plan["groups"][offset:fit_end],start=offset):
            captures={k:activation_panel(model,rows[j],layers) for k,j in g["rows"].items()}
            single=.5*(captures["single_0"]+captures["single_1"])
            combined=.5*(captures["direct_first"]+captures["direct_last"])
            gap=single-combined
            gaps.append(gap)
            emit(dict(index=i,gap_norm=gap.norm(dim=-1).tolist()))

        mean_gap=torch.stack(gaps).mean(dim=0)
        norm=mean_gap.norm(dim=-1,keepdim=True)
        assert torch.all(norm>1e-8)
        direction=mean_gap/norm
        noises=[]
        for seed in plan["noise_seeds"]:
            rng=torch.Generator(device=direction.device).manual_seed(seed)
            noise=torch.randn(direction.shape,device=direction.device,generator=rng)
            noise-=direction*(noise*direction).sum(dim=-1,keepdim=True)
            noises.append(noise/noise.norm(dim=-1,keepdim=True))
        vectors=dict(yang=direction,noise_1=noises[0],noise_2=noises[1])
        vector_path=output/"directions.pt"
        torch.save({k:t.cpu() for k,t in vectors.items()},vector_path)
        doses=dict(yang=plan["alpha"],reverse=-plan["alpha"],noise_1=plan["alpha"],noise_2=plan["alpha"])
        vector_for=dict(vectors,reverse=direction)
        shams=0
        max_sham=0.
        for i,g in enumerate(plan["groups"][fit_end:],start=fit_end):
            cases={}
            for condition,j in g["rows"].items():
                row=rows[j]
                native=forward(model,row)
                scored=dict(native=observe_logits(native,row["candidates"]))
                if condition=="direct_last":
                    sham=inject_direction(model,row,layers,direction,0.)
                    max_sham=max(max_sham,(native-sham).abs().max().item())
                    assert torch.equal(native,sham)
                    shams+=1
                for arm,alpha in doses.items():
                    steered=inject_direction(model,row,layers,vector_for[arm],alpha)
                    scored[arm]=observe_logits(steered,row["candidates"])
                cases[condition]=scored
            emit(dict(index=i,scores=cases))
            done=i-fit_end+1
            if done%8==0:
                print(f"Verified {done}/{plan['test']} Yang test originals",flush=True)
    (output/"batch-audit.json").write_text(json.dumps(dict(
        shams=shams,max_sham_delta=max_sham,directions_sha256=digest(vector_path),
        calibration_gap_norm=norm.flatten().tolist(),
        max_noise_cosine=max((t*direction).sum(dim=-1).abs().max().item() for t in noises))))

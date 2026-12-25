"""Score predictors on new subjects with a fixed two-candidate endpoint."""
import torch


def prediction_trial(model, ref, donor, native, arm, options):
    pair = [options[i] for i in arm["margin"]]
    baseline = ref[9][0]
    cue = baseline.clone()
    cue[0,arm["cue"]] = donor[9][0][0,arm["cue"]]
    clean = trajectory(model,ref,9,baseline)
    treated = trajectory(model,ref,9,cue)
    assert torch.equal(readout(model,clean[32]),native), "native replay"
    g19 = pullbacks(model,ref,clean,pair,19)[19]
    g18 = pullbacks(model,ref,treated,pair,18)[18]
    remainder = locked_s19(model,clean,treated,pair)["remainder"]
    head, expected = receiver_vectors(model,ref,clean,treated)["head"]
    results = {}
    for name, b, state, delta, gradient in (
        ("B18H21_head",18,treated[18],head,g18),
        ("S19_remainder",19,clean[19],remainder,g19),
    ):
        with torch.no_grad():
            patch = (state.float()+delta).to(state.dtype)
            output = replay_suffix(model,ref,b,patch)
            if name=="B18H21_head":
                assert torch.equal(output,expected), "head residual equivalence"
            home = margin_at(model,state,pair)
            local = margin_at(model,patch,pair)-home
            before = margin_at(model,(treated if b==18 else clean)[32],pair)
            after = output[pair[0]]-output[pair[1]]
            realized = patch.float()-state.float()
            results[name] = dict(before=before.item(),after=after.item(),exact=(after-before).item(),
                                 gradient=(realized*gradient.float()).sum().item(),
                                 norm=realized.norm().item(),local=local.item())
    return results

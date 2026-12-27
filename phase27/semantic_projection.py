"""Read the frozen readout vectors on CPU without loading a second GPU model."""
from pathlib import Path
import json
import torch


def extract(snapshot, candidates):
    mapping = json.loads((snapshot/"pytorch_model.bin.index.json").read_text())["weight_map"]
    tensors = {}
    for key in ("gpt_neox.layers.17.attention.dense.weight", "gpt_neox.final_layer_norm.weight", "embed_out.weight"):
        shard = torch.load(snapshot/mapping[key], map_location="cpu", mmap=True, weights_only=True)
        x = shard[key]
        if "dense" in key:
            x = x[:, 21*128:22*128]
        if key == "embed_out.weight":
            x = x[torch.tensor(candidates)]
        tensors[key] = x.half().double()
        del x, shard
    w, gamma, words = tensors.values()
    q, _ = torch.linalg.qr(w, mode="reduced")
    axis = (words[:,0]-words[:,1])*gamma
    axis -= axis.mean(1, keepdim=True)
    return ((axis @ q).norm(dim=1)/axis.norm(dim=1)).tolist()


if __name__ == "__main__":
    root = Path("/content/phase27-27-semantics-geometry")
    ids = json.loads((root/"ids.json").read_text())
    snapshot, = (root/"work").glob("*/snapshot")
    values = extract(snapshot, ids)
    (root/"fractions.json").write_text(json.dumps(values))
    print(len(values), "pair projections computed on CPU")

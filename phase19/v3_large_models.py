"""Pinned releases and GPU placement for the larger base models."""

from hashlib import sha256
import json
from pathlib import Path

from huggingface_hub import snapshot_download


LARGE_MODELS = {
    "pythia-6.9b": {
        "repo": "EleutherAI/pythia-6.9b", "weights": "bin", "gpus": 1,
        "checkpoints": {
            "step0": "fec06ebc54bc85e7fb035085e5cf7778cd2c2b3a",
            "step1000": "b60298d785b2af9d959b217964fda8ed6a0554a1",
            "step4000": "15137e104850d7ed56210b1030e5497059a40c0d",
            "step8000": "30b0f018d22eee417933d31922961b3ee35f2b2a",
            "step16000": "5c96b47f1e1f2ee0257ad0c5390a725069de95df",
            "step32000": "554e5adfd737b258837ccf4d0c4dfa4e382c1a31",
            "step64000": "93358b03c0421d030654bfc3af1b0312b659a58c",
            "step100000": "e8322eda2cea965228d7d8ab118ef7c38ec899ae",
            "step143000": "21bfa02e806e253fe453702c29c81d9f83617255",
        },
    },
    "pythia-12b": {
        "repo": "EleutherAI/pythia-12b", "weights": "bin", "gpus": 2,
        "checkpoints": {
            "step0": "c2d5a429df2823e7bdb74b6daf6944afc1c0866b",
            "step1000": "5707ac430a0b3b7a6e97f63a3729035f16553b4f",
            "step4000": "c5fa27898a76d2d5feb12fdb9b418ba2eeb10953",
            "step8000": "414835b3f8c14dc5143c3bb6cc5798ab0781623b",
            "step16000": "6ca40116519430c248cc33fe4ad604ca33188911",
            "step32000": "35144bc9d995b7e9a00dc1f868a0fd32dfce684d",
            "step64000": "f8b60fcd6526a3b6a1b541043caa7082024a5e45",
            "step100000": "5ef7e566438f742d2ba55bee49e34931083b8ba2",
            "step143000": "9c5f35826eb1a9558fb4414c033f58e30322a092",
        },
    },
    "olmo2-7b": {
        "repo": "allenai/OLMo-2-1124-7B", "weights": "safetensors", "gpus": 2,
        "checkpoints": {"stage1": "c0371f4281bf2376207646c6b62ddc6c442c7577",
                        "base": "7df9a82518afdecae4e8c026b27adccc8c1f0032"},
    },
}


def resolve_large_checkpoint(model_name, revision, cache_dir, *, offline=False):
    model = LARGE_MODELS[model_name]
    commit = model["checkpoints"][revision]
    pattern = ("model*.safetensors" if model["weights"] == "safetensors" else "pytorch_model*.bin")
    snapshot = Path(snapshot_download(model["repo"], revision=commit, cache_dir=cache_dir,
                                      allow_patterns=["*.json", pattern], local_files_only=offline))
    files = sorted(snapshot.glob(pattern))
    indices = list(snapshot.glob("*.index.json"))
    if not files or (indices and (len(indices) != 1 or {file.name for file in files}
                     != set(json.loads(indices[0].read_text(encoding="utf-8"))["weight_map"].values()))):
        raise FileNotFoundError(f"Incomplete weights for {model['repo']}@{commit}")
    hashes = {}
    for file in files:
        digest = sha256()
        with file.open("rb") as weight:
            for chunk in iter(lambda: weight.read(16 << 20), b""):
                digest.update(chunk)
        hashes[file.name] = digest.hexdigest()
    return snapshot, {
        "repo": model["repo"], "revision": revision, "commit": commit,
        "weight_files_sha256": hashes,
        "weights_sha256": sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest(),
    }

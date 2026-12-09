"""Runtime and artifact validation for observational I2 follow-ups."""

from pathlib import Path

from ..conflict_map.design import MODEL, digest, read
from ..conflict_map.run import check_weights
from .design import check_runtime, locked


PROTOCOL = Path(__file__).with_name("internal_followup_protocol.md")


def load_checkpoint(snapshot, runtime_lock, tokenizer_sha256, *, allow_new_gpu=False):
    import torch
    import transformers

    hardware = locked(runtime_lock / "manifest.json", runtime_lock / "audit.json")
    runtime = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "dtype": "float16",
               "attention": "sdpa-math", "torch": str(torch.__version__), "transformers": transformers.__version__}
    if allow_new_gpu:
        check_runtime({**runtime, "gpu": hardware["gpu"]}, hardware)
    else:
        check_runtime(runtime, hardware)
    runtime["weights"] = check_weights(snapshot, tokenizer_sha256)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, use_safetensors=False, weights_only=True, local_files_only=True,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
    if not model.config.use_parallel_residual or model.config.num_hidden_layers != 32:
        raise ValueError("This analysis requires the locked parallel-residual Pythia model")
    model.requires_grad_(False)
    return model, runtime


def same_checkpoint_runtime(actual, reference):
    return {key: value for key, value in actual.items() if key != "gpu"} == {
        key: value for key, value in reference.items() if key != "gpu"
    }


def verified_result(path, identity, name):
    from ..conflict_map.design import write

    index = path.with_suffix(".json")
    if index.exists():
        item = read(index)
        if item["identity"] != identity or item["name"] != name or item["sha256"] != digest(path):
            raise ValueError(f"Checkpoint mismatch for {name}")
        return True
    return False


def save_arrays(path, arrays, identity, name, **metadata):
    import numpy as np

    from ..conflict_map.design import write

    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)
    write(path.with_suffix(".json"), {"identity": identity, "name": name, "sha256": digest(path), **metadata})

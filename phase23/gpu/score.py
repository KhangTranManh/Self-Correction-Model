"""Private Kaggle pilot scorer. No task labels are needed for inference."""
import json
import sys
from pathlib import Path
from hashlib import sha256

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(__file__).parent
    plan = json.loads((root / "plan.json").read_text())
    snapshot = root / "snapshot"
    assert transformers.__version__ == "4.57.1" and torch.cuda.is_available()
    assert digest(root / "inputs.jsonl") == plan["inputs"]
    assert digest(Path(__file__)) == plan["collector"]
    print("Fetching frozen weights", flush=True)
    snapshot_download(plan["repo"], revision=plan["commit"], local_dir=snapshot,
                      allow_patterns=["config.json", "tokenizer.json", "pytorch_model.bin.index.json",
                                      "pytorch_model-*.bin"])
    hashes = {p.name: digest(p) for p in snapshot.glob("*.bin")}
    assert sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == plan["weights_sha256"]
    assert digest(snapshot / "tokenizer.json") == plan["tokenizer"]
    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, weights_only=True, use_safetensors=False, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    mlp = model.gpt_neox.layers[30].mlp
    output = Path(sys.argv[1])
    count = drift = changed = sham = 0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (output / "scores.jsonl").open("w") as f:
        for line in (root / "inputs.jsonl").read_text().splitlines():
            row = json.loads(line)
            ids = torch.tensor([row["ids"]], device="cuda")
            candidates = row["candidates"]

            def forward():
                return model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

            if row["check"]:
                cache = []

                def capture(module, args, y):
                    cache.append(y[:, -1].clone())

                def replace(module, args, y):
                    result = y.clone()
                    result[:, -1] = cache[0]
                    return result

                baseline = forward()
                for hook in (capture, replace):
                    handle = mlp.register_forward_hook(hook)
                    try:
                        z = forward()
                    finally:
                        handle.remove()
                    drift = max(drift, (baseline[candidates] - z[candidates]).abs().max().item())
                    changed += int(baseline[candidates].argmax() != z[candidates].argmax())
                    if hook == capture:
                        native = z
                    else:
                        sham += int(not torch.equal(native, z))
                z = baseline
                count += 1
            else:
                z = forward()
            c = z[candidates]
            top = int(z.argmax())
            record = dict(prompt_hash=row["hash"], logits=c.tolist(), mass=z.softmax(0)[candidates].sum().item(),
                          top_id=top, top_token=tok.decode([top]), tie=int((c == c.max()).sum()) > 1)
            print(json.dumps(record, allow_nan=False), file=f)
    audit = dict(plan=digest(root / "plan.json"), scores=digest(output / "scores.jsonl"),
                 weights=hashes, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                 transformers=transformers.__version__, checked=count, drift=drift, changed=changed, sham=sham)
    (output / "runtime.json").write_text(json.dumps(audit, indent=2))
    print(audit, flush=True)


if __name__ == "__main__":
    main()

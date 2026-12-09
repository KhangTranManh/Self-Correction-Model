"""Collect the I2 pre-answer logit lens and source-span means on discovery data."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.run import LOGIT_TOLERANCE, check_weights, model_dir
from .i1_design import GPU
from . import i2_design


ROLES = ("old_slot", "current_rule", "observation_and_query", "last_prompt_token")


def prefill(model, tokens, candidates, spans, role_states=None):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    network = model.gpt_neox
    final_residual = []

    def capture_final(_module, inputs):
        final_residual.append(inputs[0])

    hook = network.final_layer_norm.register_forward_pre_hook(capture_final)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        try:
            output = model(input_ids=tokens, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        finally:
            hook.remove()
        if len(final_residual) != 1:
            raise ValueError("Expected one residual input to the final norm")
        # Transformers returns the post-norm tensor as the last hidden state.
        residuals = (*output.hidden_states[:-1], final_residual[0])
        vocabulary = model.embed_out(network.final_layer_norm(torch.stack([state[:, -1] for state in residuals])))
        reference = output.logits[:, -1].float()
        last = vocabulary[-1].float()
        delta = (last - reference).abs().max().item()
        if delta > LOGIT_TOLERANCE or not torch.equal(last.gather(1, candidates).argmax(1), reference.gather(1, candidates).argmax(1)):
            raise ValueError(f"Final-state logit lens failed model parity with delta {delta:.5f}")

        vocabulary = vocabulary.float()
        logits = vocabulary.gather(2, candidates.expand(len(residuals), -1, -1))
        probabilities = (logits - vocabulary.logsumexp(dim=-1, keepdim=True)).exp()
        role_residuals = residuals if role_states is None else [residuals[index] for index in role_states]
        pooled = torch.stack([torch.stack([torch.stack([state[i, start:end].mean(dim=0, dtype=torch.float32)
                                                       for start, end in example])
                                          for i, example in enumerate(spans)]) for state in role_residuals])
        if not all(torch.isfinite(value).all() for value in (logits, probabilities, pooled)):
            raise ValueError("Non-finite I2 measurements")
        return logits.transpose(0, 1).cpu(), probabilities.transpose(0, 1).cpu(), pooled.transpose(0, 1).cpu(), delta


def collect_item(model, device, tokenizer, rows, batch_size, role_states=None):
    import numpy as np
    import torch

    # Keep the designed row identities, but avoid computing identical neutral prompts twice.
    unique = {}
    for row in rows:
        if sha256(row["prompt"].encode("utf-8")).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Prompt hash changed for {row['row_id']}")
        unique.setdefault(row["prompt_sha256"], row)
    by_length = defaultdict(list)
    for row in unique.values():
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        if len(ids) != row["token_count"]:
            raise ValueError(f"Tokenizer changed for {row['row_id']}")
        by_length[len(ids)].append((row, ids))
    features, max_delta = {}, 0.0
    for group in by_length.values():
        for start in range(0, len(group), batch_size):
            batch = group[start:start + batch_size]
            tokens = torch.tensor([ids for _, ids in batch], device=device)
            candidates = torch.tensor([row["candidate_ids"] for row, _ in batch], device=device)
            spans = [[row["spans"][role] for role in ROLES] for row, _ in batch]
            logits, probabilities, pooled, delta = prefill(model, tokens, candidates, spans, role_states)
            max_delta = max(max_delta, delta)
            for index, (row, _) in enumerate(batch):
                features[row["prompt_sha256"]] = logits[index].numpy(), probabilities[index].numpy(), pooled[index].half().numpy()
    ordered = [features[row["prompt_sha256"]] for row in rows]
    logits, probabilities, pooled = (np.stack(column) for column in zip(*ordered, strict=True))
    return {"logits": logits, "probabilities": probabilities, "role_means": pooled}, max_delta


def main():
    import numpy as np
    import torch
    import transformers
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "tune", "discovery", "held_out", "all"), default="train")
    parser.add_argument("--runtime-lock", type=Path)
    parser.add_argument("--role-states", type=int, nargs="+", default=list(range(33)))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    hardware = None
    gpu = GPU
    if args.runtime_lock is not None:
        from ..multi_signal_conflict.design import locked

        hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
        gpu = hardware["gpu"]
    if args.split in ("held_out", "all") and hardware is None:
        parser.error("Held-out collection requires an explicit runtime lock")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != gpu or transformers.__version__ != "4.57.1":
        parser.error(f"Use {gpu} and Transformers 4.57.1")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if not set(args.role_states) <= set(range(33)) or sorted(set(args.role_states)) != args.role_states:
        parser.error("Role states must be distinct indices in increasing order from 0 to 32")
    manifest = read(args.manifest)
    if (manifest["design"] != i2_design.NAME or manifest["model"] != MODEL or manifest["audit_sha256"] != digest(args.audit)
            or manifest["design_sha256"] != digest(Path(i2_design.__file__))):
        parser.error("The I2 manifest or audit changed")
    snapshot = model_dir(args)
    weights = check_weights(snapshot, manifest["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    device = torch.device("cuda:0")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, use_safetensors=False, local_files_only=True, weights_only=True,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0},
    ).eval()
    if model.config.num_hidden_layers != 32:
        raise ValueError("I2 requires all 32 residual blocks")
    identity = {"manifest_sha256": digest(args.manifest), "collector_sha256": digest(Path(__file__)),
                "model": MODEL, "weights": weights, "dtype": "float16", "gpu": gpu, "attention": "sdpa-math",
                "torch": str(torch.__version__), "transformers": transformers.__version__, "batch_size": args.batch_size,
                "roles": list(ROLES), "role_states": args.role_states}
    if hardware is not None:
        from ..multi_signal_conflict.design import check_runtime

        check_runtime(identity, hardware)
        identity["runtime_lock_sha256"] = digest(args.runtime_lock / "manifest.json")
    groups = defaultdict(list)
    splits = {"discovery": ("train", "tune"), "all": ("train", "tune", "held_out")}.get(args.split, (args.split,))
    for row in manifest["trials"]:
        if row["split"] in splits:
            groups[(row["split"], row["item_id"])].append(row)
    for (split, item), rows in groups.items():
        root = args.output_dir / split
        root.mkdir(parents=True, exist_ok=True)
        raw, index = root / f"{item}.npz", root / f"{item}.json"
        row_ids = [row["row_id"] for row in rows]
        if index.exists():
            saved = read(index)
            if (saved["identity"] != identity or saved["rows"] != row_ids
                    or saved["npz_sha256"] != digest(raw)):
                raise ValueError(f"The I2 result differs from this run at {item}")
            continue
        arrays, delta = collect_item(model, device, tokenizer, rows, args.batch_size, args.role_states)
        pending = raw.with_suffix(".npz.pending")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        pending.replace(raw)
        write(index, {"identity": identity, "rows": row_ids, "npz_sha256": digest(raw), "lens_parity_delta": delta})
        print(f"Saved {item} with {len(rows)} rows and parity delta {delta:.5f}", flush=True)


if __name__ == "__main__":
    main()

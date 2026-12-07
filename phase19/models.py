"""Load published Pythia checkpoints and read two next-token logits."""

from contextlib import nullcontext
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from .tasks import Trial


SIZES = ("160m", "410m", "1b", "1.4b")
STEPS = (0, 1, 4, 16, 64, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000)
CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def resolve_checkpoint(
    size: str, step: int, cache_dir: Path, *, pinned_commit: str | None = None,
) -> tuple[Path, dict]:
    repo = f"EleutherAI/pythia-{size}"
    revision = f"step{step}"
    commit = pinned_commit or HfApi().model_info(repo, revision=revision).sha
    if not commit:
        raise RuntimeError(f"No commit returned for {repo}@{revision}")
    snapshot = Path(snapshot_download(
        repo,
        revision=commit,
        cache_dir=cache_dir,
        allow_patterns=list(CHECKPOINT_FILES),
    ))
    single_file = snapshot / "model.safetensors"
    if single_file.is_file():
        weight_files = [single_file]
    else:
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        names = set(index["weight_map"].values())
        weight_files = sorted(path for path in snapshot.glob("model-*.safetensors") if path.name in names)
        if not weight_files or {path.name for path in weight_files} != names:
            raise FileNotFoundError(f"Incomplete safetensors checkpoint for {repo}@{revision}")

    hashes = {}
    for path in weight_files:
        digest = sha256()
        with path.open("rb") as weights:
            for chunk in iter(lambda: weights.read(8 << 20), b""):
                digest.update(chunk)
        hashes[path.name] = digest.hexdigest()
    if len(hashes) == 1:
        checkpoint_hash = next(iter(hashes.values()))
    else:
        checkpoint_hash = sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
    return snapshot, {
        "repo": repo, "step": step, "commit": commit,
        "weights_sha256": checkpoint_hash, "weight_files_sha256": hashes,
    }


def score_trials(
    snapshot: Path,
    trials: list[Trial],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    *,
    diagnostics: list[dict] | None = None,
    same_length_batches: bool = False,
    attention: str = "eager",
    prompt_prefixes: list[str] | None = None,
    show_progress: bool = False,
    probe_states: dict[int, list] | None = None,
    loaded_model=None,
) -> tuple[list[tuple[int, int]], list[list[float]]]:
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    encoded = []
    candidate_ids = []
    for trial in trials:
        prefix = tokenizer.encode(trial.prompt, add_special_tokens=False)
        ids = []
        for candidate in trial.candidates:
            continuation = tokenizer.encode(f"{trial.prompt} {candidate}", add_special_tokens=False)
            if len(continuation) != len(prefix) + 1 or continuation[:-1] != prefix:
                raise ValueError(f"{candidate} is not a single continuation token: {trial.prompt!r}")
            ids.append(continuation[-1])
        if ids[0] == ids[1]:
            raise ValueError("Continuation tokens must be distinct")
        candidate_ids.append((ids[0], ids[1]))
        encoded.append(prefix)
    if not encoded:
        raise ValueError("Scoring requires at least one trial")

    if loaded_model is None:
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, use_safetensors=True, dtype=dtype,
            attn_implementation=attention,
        ).to(device).eval()
    else:
        model = loaded_model
    padding_id = tokenizer.eos_token_id
    if padding_id is None:
        padding_id = model.config.eos_token_id
    if not isinstance(padding_id, int) or not 0 <= padding_id < len(tokenizer):
        raise ValueError("Scoring requires a valid end-of-sequence token for padding")
    prefix_tokens = [()] * len(trials)
    if prompt_prefixes is not None:
        if len(prompt_prefixes) != len(trials):
            raise ValueError("Each prompt needs its own prefix entry")
        tokenized = {text: tuple(tokenizer.encode(text, add_special_tokens=False))
                     for text in set(prompt_prefixes) if text}
        for index, text in enumerate(prompt_prefixes):
            if not text:
                continue
            if not trials[index].prompt.startswith(text):
                raise ValueError(f"Prefix does not match trial {index}")
            candidate = tokenized[text]
            while candidate and tuple(encoded[index][:len(candidate)]) != candidate:
                candidate = candidate[:-1]
            if not candidate or len(candidate) >= len(encoded[index]):
                raise ValueError(f"No reusable token prefix for trial {index}")
            prefix_tokens[index] = candidate
        key = lambda index: (prefix_tokens[index], len(encoded[index]))
        groups = [list(indices) for _, indices in groupby(sorted(range(len(encoded)), key=key), key=key)]
    elif same_length_batches:
        ordered = sorted(range(len(encoded)), key=lambda index: len(encoded[index]))
        groups = [list(indices) for _, indices in groupby(ordered, key=lambda index: len(encoded[index]))]
    else:
        groups = [list(range(len(encoded)))]
    batches = [group[start:start + batch_size] for group in groups
               for start in range(0, len(group), batch_size)]
    result = [[] for _ in encoded]
    details = [{} for _ in encoded] if diagnostics is not None else None
    if attention == "sdpa":
        from torch.nn.attention import SDPBackend, sdpa_kernel
        attention_context = sdpa_kernel(SDPBackend.MATH)
    else:
        attention_context = nullcontext()
    active_prefix = ()
    prefix_cache = None
    with torch.inference_mode(), attention_context:
        for indices in tqdm(batches, desc="Scoring prompts", disable=not show_progress, mininterval=55):
            batch = [encoded[index] for index in indices]
            width = max(map(len, batch))
            cached_tokens = prefix_tokens[indices[0]]
            capture = probe_states is not None and any(index in probe_states for index in indices)
            if cached_tokens:
                if cached_tokens != active_prefix:
                    active_prefix = cached_tokens
                    prefix_cache = model(
                        input_ids=torch.tensor([cached_tokens], device=device),
                        use_cache=True,
                        logits_to_keep=1,
                    ).past_key_values
                cache = DynamicCache(
                    (keys.expand(len(batch), -1, -1, -1), values.expand(len(batch), -1, -1, -1))
                    for keys, values in prefix_cache
                )
                suffixes = torch.tensor([row[len(cached_tokens):] for row in batch], device=device)
                output = model(
                    input_ids=suffixes, past_key_values=cache, use_cache=True, logits_to_keep=1,
                    output_hidden_states=capture,
                )
                del cache
            else:
                tokens = torch.full((len(batch), width), padding_id, dtype=torch.long)
                mask = torch.zeros_like(tokens)
                for row, prefix in enumerate(batch):
                    tokens[row, -len(prefix):] = torch.tensor(prefix, dtype=torch.long)
                    mask[row, -len(prefix):] = 1
                position_ids = (mask.cumsum(dim=1) - 1).clamp_min(0)
                output = model(
                    input_ids=tokens.to(device),
                    attention_mask=mask.to(device),
                    position_ids=position_ids.to(device),
                    use_cache=False,
                    logits_to_keep=1,
                    output_hidden_states=capture,
                )
            next_logits = output.logits[:, -1, :]
            if capture:
                final_layer = len(output.hidden_states) - 1
                layers = (0, final_layer // 2, final_layer)
                vectors = torch.stack([output.hidden_states[layer][:, -1, :].float().cpu() for layer in layers])
                for row, index in enumerate(indices):
                    if index in probe_states:
                        probe_states[index] = [layers, vectors[:, row, :].numpy()]
            del output
            choices = torch.tensor([candidate_ids[index] for index in indices], dtype=torch.long,
                                   device=next_logits.device)
            logits = next_logits.gather(dim=1, index=choices)
            finite = torch.isfinite(logits).all(dim=1)
            if not bool(finite.all()):
                bad = [(index, len(encoded[index])) for index, ok in zip(indices, finite.tolist()) if not ok]
                raise FloatingPointError(
                    f"Non-finite answer logits at (trial, token count) {bad}; batch width {width}"
                )
            for index, scores in zip(indices, logits.float().cpu().tolist(), strict=True):
                result[index] = scores
            if details is not None:
                distribution = next_logits.float()
                if not bool(torch.isfinite(distribution).all()):
                    raise FloatingPointError("Model produced non-finite vocabulary logits")
                normalizer = torch.logsumexp(distribution, dim=1)
                mass = (torch.logsumexp(logits.float(), dim=1) - normalizer).exp()
                top_logits, top_ids = distribution.topk(5, dim=1)
                candidate_ranks = 1 + (distribution.unsqueeze(1) > logits.float().unsqueeze(-1)).sum(dim=-1)
                for index, ids, values, log_z, probability, ranks in zip(
                    indices, top_ids.cpu().tolist(), top_logits.cpu().tolist(),
                    normalizer.cpu().tolist(), mass.cpu().tolist(),
                    candidate_ranks.cpu().tolist(), strict=True,
                ):
                    details[index] = {
                        "top5": [
                            {"token_id": token, "text": tokenizer.decode([token]), "logit": value}
                            for token, value in zip(ids, values, strict=True)
                        ],
                        "log_z_vocab": log_z,
                        "two_token_mass": probability,
                        "candidate_ranks": ranks,
                    }
    if diagnostics is not None and details is not None:
        diagnostics.extend(details)
    return candidate_ids, result

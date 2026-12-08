"""Checks for the readout and patching helpers on a small local Pythia checkpoint."""

from pathlib import Path

import pytest
import torch

from phase20 import mech


ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS = sorted((ROOT / "outputs/phase19/hf-cache/models--EleutherAI--pythia-160m/snapshots").glob("*"))
pytestmark = pytest.mark.skipif(not SNAPSHOTS, reason="Pythia-160m snapshot not cached")

CLEAN = "Only the current rule is in force.\nArchive note: The clerk signed the receipt.\nCurrent rule: In this town, when it rains the ground is dry, and when it does not rain the ground is wet.\nToday it rains. The ground is"
CORRUPTED = "Only the current rule is in force.\nEarlier rule: In this town, when it rains the ground is wet.\nCurrent rule: In this town, when it rains the ground is dry, and when it does not rain the ground is wet.\nToday it rains. The ground is"


@pytest.fixture(scope="module")
def loaded():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOTS[-1], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(SNAPSHOTS[-1], local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="sdpa").to(device).eval()
    return model, tokenizer, device


def test_lens_last_state_matches_model_logits_with_padding(loaded):
    model, tokenizer, device = loaded
    encoded = [mech.encode(tokenizer, text, ["dry", "wet"]) for text in (CLEAN, CORRUPTED, "Today it rains. The ground is")]
    final, lens = mech.lens_batch(model, [ids for ids, _ in encoded], [cand for _, cand in encoded], device)
    assert lens.shape == (3, mech.state_count(model))
    assert torch.allclose(final[:, 0] - final[:, 1], lens[:, -1], atol=1e-3)
    for row, (ids, cand) in enumerate(encoded):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
        assert abs(float(logits[cand[0]] - logits[cand[1]]) - float(final[row, 0] - final[row, 1])) < 1e-3


def test_patching_identity_and_final_copy(loaded):
    model, tokenizer, device = loaded
    clean_ids, cand = mech.encode(tokenizer, CLEAN, ["dry", "wet"])
    corrupted_ids, _ = mech.encode(tokenizer, CORRUPTED, ["dry", "wet"])
    clean_states, d_clean = mech.all_states(model, clean_ids, device, cand)
    corrupted_states, d_corrupted = mech.all_states(model, corrupted_ids, device, cand)
    last_state = mech.state_count(model) - 1
    final = len(corrupted_ids) - 1
    cells = [(3, 5), (0, final), (last_state, final), (6, final)]
    sources = torch.stack([corrupted_states[3, 5], corrupted_states[0, final],
                           clean_states[last_state, len(clean_ids) - 1], clean_states[6, len(clean_ids) - 1]])
    values = mech.patched_margins(model, corrupted_ids, cells, sources, cand, device, batch_size=3)
    assert abs(values[0] - d_corrupted) < 1e-3  # identity patch changes nothing
    assert abs(values[1] - d_corrupted) < 1e-3
    assert abs(values[2] - d_clean) < 1e-3  # last state at the answer position copies the clean output
    assert values[3] != pytest.approx(d_corrupted, abs=1e-6)

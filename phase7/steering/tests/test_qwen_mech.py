import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from phase7.steering import qwen_mech as qm


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).eval()


def test_lens_at_last_state_equals_logits():
    model = tiny()
    ids = torch.randint(0, 97, (1, 12))
    store = {}
    with torch.no_grad(), qm.capture(model, store):
        logits = model(ids).logits[0].float()
    assert sorted(store) == list(range(qm.num_states(model)))
    assert torch.allclose(qm.lens_logits(model, store[3][0]), logits, atol=1e-5)
    lp, _ = qm.lens_on_targets(model, store[3][0], ids[0])
    assert torch.allclose(lp, logits.log_softmax(-1).gather(-1, ids[0][:, None])[:, 0], atol=1e-5)


def test_steer_zero_is_identity_and_nonzero_changes_downstream_only():
    model = tiny()
    ids = torch.randint(0, 97, (1, 10))
    v = torch.randn(32)
    base_store, st_store = {}, {}
    with torch.no_grad():
        with qm.capture(model, base_store):
            base = model(ids).logits
        with qm.steer(model, 2, v, 0.0):
            assert torch.allclose(model(ids).logits, base)
        with qm.steer(model, 2, v, 1.0), qm.capture(model, st_store):
            steered = model(ids).logits
    assert not torch.allclose(steered, base)
    assert torch.allclose(st_store[1], base_store[1])
    assert torch.allclose(st_store[2], base_store[2] + v, atol=1e-5)


def test_attention_capture_returns_probabilities():
    model = tiny()
    ids = torch.randint(0, 97, (1, 9))
    store, att = {}, {}
    with torch.no_grad(), qm.eager_attention(model), qm.capture(model, store, att):
        model(ids)
    assert att[1].shape == (1, 4, 9, 9)
    assert torch.allclose(att[3].float().sum(-1), torch.ones(1, 4, 9), atol=1e-4)

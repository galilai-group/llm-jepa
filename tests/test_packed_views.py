"""Real-transformer checks of packed versus independent JEPA views."""

import importlib

import pytest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM


def trainer(module, last_token=-2):
    cls = importlib.import_module(module).RepresentationTrainer
    instance = cls.__new__(cls)
    instance.last_token = last_token
    instance.debug = 0
    instance.jepa_ratio = -1
    instance.random_span_mask = False
    return instance


def inputs(padding="right", width=12):
    result = {}
    rows = {
        "": [[1, 7, 9, 11, 13, 2], [1, 8, 10, 12, 2]],
        "_user": [[1, 7, 9, 2], [1, 8, 2]],
        "_assistant": [[1, 11, 13, 2], [1, 10, 12, 2]],
    }
    for suffix, sequences in rows.items():
        ids = torch.zeros(2, width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for row, sequence in enumerate(sequences):
            start = 0 if padding == "right" else width - len(sequence)
            ids[row, start:start + len(sequence)] = torch.tensor(sequence)
            mask[row, start:start + len(sequence)] = 1
            if not suffix:
                labels[row, start + 2:start + len(sequence)] = ids[row, start + 2:start + len(sequence)]
        result["input_ids" + suffix] = ids
        result["attention_mask" + suffix] = mask
        result["labels" + suffix] = labels
    return result


def model(seed=0):
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=32, hidden_size=24, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        attention_dropout=0, use_cache=False,
    )
    config._attn_implementation = "eager"
    return LlamaForCausalLM(config).eval()


def independent(network, batch, last_token):
    outputs = {}
    embeddings = {}
    for suffix in ("", "_user", "_assistant"):
        # Compact each independently; no cross-view attention or shared positions.
        lengths = batch["attention_mask" + suffix].sum(-1).tolist()
        width = max(lengths)
        ids = torch.zeros(len(lengths), width, dtype=torch.long)
        attention = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for row, length in enumerate(lengths):
            valid = batch["attention_mask" + suffix][row].bool()
            ids[row, :length] = batch["input_ids" + suffix][row, valid]
            attention[row, :length] = 1
            labels[row, :length] = batch["labels" + suffix][row, valid]
        output = network(
            input_ids=ids, attention_mask=attention,
            labels=labels if not suffix else None, output_hidden_states=True,
        )
        outputs[suffix] = output
        if suffix:
            embeddings[suffix] = output.hidden_states[-1][
                torch.arange(len(lengths)), torch.tensor(lengths) + last_token
            ]
    return outputs[""].loss, embeddings["_user"], embeddings["_assistant"]


def packed(network, instance, batch):
    packed_inputs, skipped = instance.build_with_additive_mask(batch)
    assert not skipped
    output = network(**packed_inputs, output_hidden_states=True)
    hidden = output.hidden_states[-1][2:]
    rows = torch.arange(2)
    return output.loss, hidden[rows, instance._last_token_user], hidden[rows, instance._last_token_assistant]


@pytest.mark.parametrize("module", ["finetune", "stp"])
@pytest.mark.parametrize("last_token", [-1, -2])
@pytest.mark.parametrize("padding", ["right", "left"])
def test_packed_objective_and_gradients_match_independent(module, last_token, padding):
    torch.set_num_threads(1)
    batch = inputs(padding)
    network = model()
    reference = independent(network, batch, last_token)
    reference_loss = reference[0] + 1 - F.cosine_similarity(reference[1], reference[2]).mean()
    reference_loss.backward()
    gradients = {name: value.grad.clone() for name, value in network.named_parameters() if value.grad is not None}
    network.zero_grad()
    actual = packed(network, trainer(module, last_token), batch)
    for expected, observed in zip(reference, actual):
        torch.testing.assert_close(observed, expected, atol=2e-6, rtol=2e-5)
    actual_loss = actual[0] + 1 - F.cosine_similarity(actual[1], actual[2]).mean()
    actual_loss.backward()
    for name, value in network.named_parameters():
        if name in gradients:
            assert torch.isfinite(value.grad).all(), name
            torch.testing.assert_close(value.grad, gradients[name], atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("module", ["finetune", "stp"])
def test_packing_does_not_modify_caller_tensors(module):
    batch = inputs()
    before = {key: value.clone() for key, value in batch.items()}
    trainer(module).build_with_additive_mask(batch)
    for key in batch:
        torch.testing.assert_close(batch[key], before[key])


@pytest.mark.parametrize("module", ["finetune", "stp"])
def test_packing_preserves_views_that_exceed_original_width(module):
    instance = trainer(module, -1)
    batch = inputs(width=6)
    result, _ = instance.build_with_additive_mask(batch)
    assert result["input_ids"].shape[1] >= 8
    assert result["input_ids"][2, instance._last_token_assistant[0]] == 2


@pytest.mark.parametrize("module", ["finetune", "stp"])
def test_packed_views_cannot_attend_to_each_other(module):
    torch.set_num_threads(1)
    network = model()
    batch = inputs()
    before = packed(network, trainer(module), batch)
    batch["input_ids_user"][0, 1] = 17
    after = packed(network, trainer(module), batch)
    torch.testing.assert_close(after[0], before[0], atol=0, rtol=0)
    torch.testing.assert_close(after[2], before[2], atol=0, rtol=0)
    assert not torch.equal(after[1][0], before[1][0])


@pytest.mark.parametrize("module", ["finetune", "stp"])
def test_jepa_dropout_preserves_original_main_inputs(module, monkeypatch):
    instance = trainer(module)
    instance.jepa_ratio = 0.5
    monkeypatch.setattr(torch, "rand", lambda *args: torch.tensor([0.9]))
    batch = inputs("left")
    result, skipped = instance.build_with_additive_mask(batch)
    assert skipped
    for key in ("input_ids", "labels", "attention_mask"):
        assert result[key] is batch[key]


def test_stp_random_span_uses_terminal_probe():
    instance = trainer("stp", -2)
    instance.random_span_mask = True
    result, _ = instance.build_with_additive_mask(inputs())
    assert result["input_ids"][2, instance._last_token_user[0]] == 2
    assert result["input_ids"][2, instance._last_token_assistant[0]] == 2


@pytest.mark.parametrize("module", ["finetune", "stp"])
def test_empty_view_is_rejected(module):
    batch = inputs()
    batch["attention_mask_user"][0].zero_()
    with pytest.raises(ValueError, match="selected last_token"):
        trainer(module).build_with_additive_mask(batch)

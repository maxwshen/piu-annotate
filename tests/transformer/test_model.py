from dataclasses import asdict
import warnings

import pytest
import torch

import piu_annotate.transformer as transformer
from piu_annotate.transformer.model import (
    LeakFreeLabelContext,
    LimbTransformer,
    LimbTransformerConfig,
    LimbTransformerOutput,
)


def _batch(mode="singles", lengths=(3, 2), device="cpu"):
    panel_count = 5 if mode == "singles" else 10
    batch_size = len(lengths)
    max_length = max(lengths)
    positions = torch.arange(max_length).expand(batch_size, -1)
    batch_indices = torch.arange(batch_size).unsqueeze(1)
    panel_indices = torch.arange(panel_count).view(1, 1, -1)
    padding_mask = positions >= torch.tensor(lengths).unsqueeze(1)

    batch = {
        "panel": (positions + batch_indices) % panel_count,
        "action": 1 + (positions + batch_indices) % 2,
        "line_state": (positions.unsqueeze(-1) + panel_indices) % 5,
        "binary": torch.stack(
            [((positions + feature) % 2).float() for feature in range(6)], dim=-1
        ),
        "continuous": torch.stack(
            [positions.float() + feature / 4 for feature in range(4)], dim=-1
        ),
        "continuous_missing": torch.stack(
            [(positions + feature) % 3 == 0 for feature in range(4)], dim=-1
        ),
        "within_row": positions % panel_count,
        "row_size": torch.full((batch_size, max_length), panel_count),
        "level": torch.arange(10, 10 + batch_size),
        "padding_mask": padding_mask,
        "labels": (positions + batch_indices) % 2,
        "modes": [mode] * batch_size,
    }
    batch["labels"] = batch["labels"].masked_fill(padding_mask, -1)
    return {
        name: value.to(device) if torch.is_tensor(value) else value
        for name, value in batch.items()
    }


def _tiny_config(mode="singles", *, dropout=0.0):
    return LimbTransformerConfig(mode, 16, 4, 1, 32, dropout)


def _assert_output_close(actual, expected):
    torch.testing.assert_close(
        actual.teacher_logits, expected.teacher_logits, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.direct_logits, expected.direct_logits, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.transition_logits, expected.transition_logits, rtol=0, atol=0
    )


def test_model_api_is_available_from_transformer_package():
    assert transformer.LimbTransformerConfig is LimbTransformerConfig
    assert transformer.LimbTransformerOutput is LimbTransformerOutput
    assert transformer.LeakFreeLabelContext is LeakFreeLabelContext
    assert transformer.LimbTransformer is LimbTransformer


@pytest.mark.parametrize(
    "mode,lengths,line_width",
    [("singles", (3, 1), 5), ("doubles", (2, 4), 10)],
)
def test_model_output_shapes_for_both_modes_and_variable_lengths(
    mode, lengths, line_width
):
    batch = _batch(mode, lengths)
    model = LimbTransformer(_tiny_config(mode)).eval()

    output = model(batch, batch["labels"])

    max_length = max(lengths)
    assert output.teacher_logits.shape == (2, max_length, 2)
    assert output.direct_logits.shape == (2, max_length, 2)
    assert output.transition_logits.shape == (2, max_length - 1, 2)
    assert model.config.panel_count == line_width
    assert model.config.line_state_width == line_width
    real = ~batch["padding_mask"]
    assert torch.isfinite(output.teacher_logits[real]).all()
    assert torch.isfinite(output.direct_logits[real]).all()


def test_config_defaults_round_trip_and_seeded_parameter_count_are_deterministic():
    config = LimbTransformerConfig("singles")
    assert (
        config.d_model,
        config.n_heads,
        config.n_layers,
        config.ff_dim,
        config.dropout,
    ) == (
        128,
        4,
        4,
        512,
        0.1,
    )
    assert LimbTransformerConfig(**asdict(config)) == config

    torch.manual_seed(7)
    first = LimbTransformer(_tiny_config())
    torch.manual_seed(7)
    second = LimbTransformer(_tiny_config())
    assert sum(parameter.numel() for parameter in first.parameters()) == sum(
        parameter.numel() for parameter in second.parameters()
    )
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"mode": "halfdouble"}, "mode"),
        ({"d_model": True}, "d_model"),
        ({"d_model": 15, "n_heads": 4}, "divisible"),
        ({"n_heads": 0}, "n_heads"),
        ({"n_layers": 0}, "n_layers"),
        ({"ff_dim": 0}, "ff_dim"),
        ({"dropout": True}, "dropout"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_config_rejects_invalid_types_and_ranges(changes, message):
    values = asdict(LimbTransformerConfig("singles"))
    values.update(changes)
    with pytest.raises((TypeError, ValueError), match=message):
        LimbTransformerConfig(**values)


@pytest.mark.parametrize(
    "field,index,value",
    [
        ("panel", (0, 0), 5),
        ("action", (0, 0), 0),
        ("line_state", (0, 0, 2), 5),
        ("binary", (0, 0, 3), 2),
        ("within_row", (0, 0), -1),
        ("row_size", (0, 0), 0),
        ("level", (0,), 100),
    ],
)
def test_real_token_out_of_vocabulary_errors_name_field_and_index(
    field, index, value
):
    batch = _batch()
    batch[field][index] = value
    model = LimbTransformer(_tiny_config())

    with pytest.raises(ValueError) as error:
        model(batch, batch["labels"])

    text = str(error.value)
    assert field in text
    assert all(str(component) in text for component in index)


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda batch: batch.pop("panel"), "panel"),
        (lambda batch: batch.__setitem__("panel", batch["panel"].float()), "panel"),
        (
            lambda batch: batch.__setitem__(
                "line_state", batch["line_state"][..., :-1]
            ),
            "line_state",
        ),
        (
            lambda batch: batch.__setitem__(
                "continuous", batch["continuous"].to(torch.long)
            ),
            "continuous",
        ),
        (
            lambda batch: batch.__setitem__(
                "continuous_missing", batch["continuous_missing"].float()
            ),
            "continuous_missing",
        ),
        (
            lambda batch: batch.__setitem__(
                "padding_mask", batch["padding_mask"].float()
            ),
            "padding_mask",
        ),
        (
            lambda batch: batch.__setitem__(
                "modes", ["doubles"] * len(batch["modes"])
            ),
            "mode",
        ),
    ],
)
def test_model_rejects_invalid_input_shapes_and_types(mutate, message):
    batch = _batch()
    mutate(batch)
    model = LimbTransformer(_tiny_config())

    with pytest.raises((KeyError, TypeError, ValueError), match=message):
        model(batch, batch["labels"])


def test_nonfinite_real_continuous_value_is_rejected_with_its_index():
    batch = _batch()
    batch["continuous"][0, 1, 2] = torch.nan

    with pytest.raises(ValueError, match=r"continuous.*0.*1.*2"):
        LimbTransformer(_tiny_config())(batch, batch["labels"])


def test_int16_indices_and_int8_labels_match_int64_with_unknown_and_padding():
    torch.manual_seed(5)
    model = LimbTransformer(_tiny_config()).eval()
    batch = _batch(lengths=(3, 1))
    batch["labels"][0, 1] = -1
    narrow = {
        name: value.clone() if torch.is_tensor(value) else list(value)
        for name, value in batch.items()
    }
    for name in (
        "panel",
        "action",
        "line_state",
        "within_row",
        "row_size",
        "level",
    ):
        narrow[name] = narrow[name].to(torch.int16)
    narrow["labels"] = narrow["labels"].to(torch.int8)
    narrow["labels"][narrow["padding_mask"]] = 127

    with torch.no_grad():
        expected = model(batch, batch["labels"])
        actual = model(narrow, narrow["labels"])

    _assert_output_close(actual, expected)


def test_uint8_known_labels_and_wrapped_padding_match_int64_context():
    torch.manual_seed(7)
    model = LimbTransformer(_tiny_config()).eval()
    batch = _batch(lengths=(2, 1))
    unsigned_labels = batch["labels"].clamp_min(0).to(torch.uint8)
    unsigned_labels[batch["padding_mask"]] = 255

    with torch.no_grad():
        expected = model(batch, batch["labels"])
        actual = model(batch, unsigned_labels)

    _assert_output_close(actual, expected)


def test_uint8_wrapped_unknown_at_real_position_is_rejected_explicitly():
    batch = _batch(lengths=(2, 1))
    labels = batch["labels"].clamp_min(0).to(torch.uint8)
    labels[0, 1] = 255

    with pytest.raises(ValueError, match=r"labels.*0.*1.*255.*-1 \(unknown\)"):
        LimbTransformer(_tiny_config())(batch, labels)


def test_arbitrary_padded_values_do_not_change_any_real_output():
    torch.manual_seed(11)
    model = LimbTransformer(_tiny_config()).eval()
    clean = _batch(lengths=(3, 1))
    changed = {
        name: value.clone() if torch.is_tensor(value) else list(value)
        for name, value in clean.items()
    }
    padded = changed["padding_mask"]
    changed["panel"][padded] = 999
    changed["action"][padded] = -999
    changed["line_state"][padded] = 12345
    changed["binary"][padded] = torch.nan
    changed["continuous"][padded] = torch.tensor(
        [torch.nan, torch.inf, -torch.inf, 1.0]
    )
    changed["continuous_missing"][padded] = False
    changed["within_row"][padded] = -77
    changed["row_size"][padded] = 500
    changed["labels"][padded] = 4242

    with torch.no_grad():
        expected = model(clean, clean["labels"])
        actual = model(changed, changed["labels"])

    real = ~clean["padding_mask"]
    torch.testing.assert_close(
        actual.teacher_logits[real], expected.teacher_logits[real], rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.direct_logits[real], expected.direct_logits[real], rtol=0, atol=0
    )
    transition_real = real[:, :-1] & real[:, 1:]
    torch.testing.assert_close(
        actual.transition_logits[transition_real],
        expected.transition_logits[transition_real],
        rtol=0,
        atol=0,
    )


def test_future_chart_token_changes_earlier_direct_and_teacher_logits():
    torch.manual_seed(13)
    model = LimbTransformer(_tiny_config()).eval()
    original = _batch(lengths=(3, 2))
    changed = {
        name: value.clone() if torch.is_tensor(value) else list(value)
        for name, value in original.items()
    }
    changed["continuous"][0, 2] += torch.tensor([3.0, -2.0, 5.0, 7.0])

    with torch.no_grad():
        before = model(original, original["labels"])
        after = model(changed, changed["labels"])

    assert not torch.allclose(before.direct_logits[0, 0], after.direct_logits[0, 0])
    assert not torch.allclose(before.teacher_logits[0, 0], after.teacher_logits[0, 0])


def test_other_real_labels_are_active_teacher_context():
    torch.manual_seed(17)
    model = LimbTransformer(_tiny_config()).eval()
    batch = _batch(lengths=(3, 2))
    changed = batch["labels"].clone()
    changed[0, 1] = 1 - changed[0, 1]

    with torch.no_grad():
        before = model(batch, batch["labels"]).teacher_logits[0, 0]
        after = model(batch, changed).teacher_logits[0, 0]

    assert not torch.allclose(before, after)


def test_target_label_has_no_direct_indirect_or_cross_batch_path_to_own_logits():
    torch.manual_seed(19)
    model = LimbTransformer(_tiny_config()).eval()
    batch = _batch(lengths=(3, 2))
    base_labels = batch["labels"].clone()

    with torch.no_grad():
        for batch_index, length in enumerate((3, 2)):
            for token_index in range(length):
                reference = None
                for own_label in (-1, 0, 1):
                    for other_batch_label in (-1, 0, 1):
                        labels = base_labels.clone()
                        labels[batch_index, token_index] = own_label
                        labels[1 - batch_index, 0] = other_batch_label
                        logits = model(batch, labels).teacher_logits[
                            batch_index, token_index
                        ]
                        if reference is None:
                            reference = logits
                        else:
                            torch.testing.assert_close(
                                logits, reference, rtol=0, atol=0
                            )


def test_direct_and_transition_logits_are_completely_label_invariant():
    torch.manual_seed(23)
    model = LimbTransformer(_tiny_config()).eval()
    batch = _batch(lengths=(3, 1))
    labels = torch.tensor([[1, -1, 0], [0, 777, -999]])

    with torch.no_grad():
        before = model(batch, batch["labels"])
        after = model(batch, labels)

    torch.testing.assert_close(
        before.direct_logits, after.direct_logits, rtol=0, atol=0
    )
    torch.testing.assert_close(
        before.transition_logits, after.transition_logits, rtol=0, atol=0
    )


def test_unknown_real_context_is_distinct_while_padded_labels_never_contribute():
    torch.manual_seed(29)
    model = LimbTransformer(_tiny_config()).eval()
    real_batch = _batch(lengths=(2, 1))
    left = real_batch["labels"].clone()
    unknown = left.clone()
    left[0, 1] = 0
    unknown[0, 1] = -1

    with torch.no_grad():
        left_logits = model(real_batch, left).teacher_logits[0, 0]
        unknown_logits = model(real_batch, unknown).teacher_logits[0, 0]
    assert not torch.allclose(left_logits, unknown_logits)

    padded_batch = _batch(lengths=(1, 2))
    labels_a = padded_batch["labels"].clone()
    labels_b = labels_a.clone()
    labels_a[0, 1] = -1
    labels_b[0, 1] = 9999
    with torch.no_grad():
        padded_a = model(padded_batch, labels_a).teacher_logits[0, 0]
        padded_b = model(padded_batch, labels_b).teacher_logits[0, 0]
    torch.testing.assert_close(padded_a, padded_b, rtol=0, atol=0)


def test_single_token_teacher_fallback_is_finite_and_backpropagates_on_cpu():
    torch.manual_seed(31)
    model = LimbTransformer(_tiny_config())
    batch = _batch(lengths=(1,))

    output = model(batch, batch["labels"])
    assert output.teacher_logits.shape == (1, 1, 2)
    assert output.transition_logits.shape == (1, 0, 2)
    assert torch.isfinite(output.teacher_logits).all()
    assert torch.count_nonzero(output.teacher_logits).item() > 0
    (output.teacher_logits.sum() + output.direct_logits.sum()).backward()
    assert model.label_context.sentinel_value.grad is not None
    assert torch.isfinite(model.label_context.sentinel_value.grad).all()
    assert model.label_context.sentinel_value.grad.abs().sum() > 0


def test_public_encoded_hidden_head_split_is_forward_identical_and_leak_free():
    torch.manual_seed(33)
    model = LimbTransformer(_tiny_config()).eval()
    batch = _batch(lengths=(3,))
    labels = batch["labels"].clone()
    changed = labels.clone()
    changed[0, 1] = 1 - changed[0, 1]

    with torch.no_grad():
        expected = model(batch, labels)
        hidden = model.encode_chart(batch)
        actual = model.heads_from_hidden(
            hidden, labels, batch["padding_mask"]
        )
        changed_teacher = model.teacher_logits_from_hidden(
            hidden, changed, batch["padding_mask"]
        )

    _assert_output_close(actual, expected)
    torch.testing.assert_close(
        changed_teacher[0, 1], actual.teacher_logits[0, 1], rtol=0, atol=0
    )
    assert not torch.allclose(
        changed_teacher[0, 0], actual.teacher_logits[0, 0]
    )


def test_eval_is_bitwise_deterministic_and_emits_no_transformer_warnings():
    torch.manual_seed(37)
    batch = _batch(lengths=(3, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = LimbTransformer(_tiny_config(dropout=0.2)).eval()
        with torch.no_grad():
            first = model(batch, batch["labels"])
            second = model(batch, batch["labels"])

    _assert_output_close(first, second)
    assert caught == []


@pytest.mark.cuda
def test_cuda_bfloat16_autocast_single_token_forward_and_backward_are_finite():
    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
    torch.manual_seed(41)
    model = LimbTransformer(_tiny_config()).cuda()
    batch = _batch(lengths=(1,), device="cuda")

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(batch, batch["labels"])
        loss = output.teacher_logits.sum() + output.direct_logits.sum()
    assert output.teacher_logits.dtype == torch.bfloat16
    assert torch.isfinite(output.teacher_logits).all()
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)

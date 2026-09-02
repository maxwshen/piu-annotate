from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd
import pytest
import torch

import piu_annotate.transformer as transformer
from piu_annotate.formats.chart import ChartStruct
from piu_annotate.transformer.dataset import (
    ACTION_VOCAB_SIZE,
    LINE_STATE_VOCAB_SIZE,
    ArrowSequence,
    DatasetBuildConfig,
    LengthBucketBatchSampler,
    ManifestSequenceDataset,
    build_canonical_dataset,
    chart_to_sequence,
    chartstruct_to_sequence,
    collate_sequences,
    fit_normalization,
    load_manifest,
)


def test_sequence_api_is_available_from_transformer_package():
    assert transformer.chart_to_sequence is chart_to_sequence
    assert transformer.chartstruct_to_sequence is chartstruct_to_sequence
    assert transformer.ManifestSequenceDataset is ManifestSequenceDataset
    assert transformer.LengthBucketBatchSampler is LengthBucketBatchSampler


def test_in_memory_and_file_sequence_extraction_are_identical(write_chart):
    path = write_chart("101824/parity_S10_ARCADE.csv", labels=("l", "?"))

    from_file = chart_to_sequence("same-chart", path)
    from_memory = chartstruct_to_sequence(
        "same-chart", ChartStruct.from_file(str(path))
    )

    for name in ArrowSequence.__dataclass_fields__:
        file_value = getattr(from_file, name)
        memory_value = getattr(from_memory, name)
        if isinstance(file_value, np.ndarray):
            np.testing.assert_array_equal(memory_value, file_value)
        else:
            assert memory_value == file_value


def _write_rows(path, *, time, beat, line, active, labels, level=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"TITLE": "Song", "ARTIST": "Artist", "METER": str(level)})
    pd.DataFrame(
        {
            "Time": time,
            "Beat": beat,
            "Line": line,
            "Line with active holds": active,
            "Limb annotation": labels,
            "Metadata": [metadata] + [""] * (len(time) - 1),
        }
    ).to_csv(path, index=False)
    return path


def test_chart_to_sequence_preserves_prediction_coordinate_order_and_unknowns(tmp_path):
    path = _write_rows(
        tmp_path / "chart.csv",
        time=[1.0, 2.0],
        beat=[4.0, 6.0],
        line=["`10001", "`02000"],
        active=["`10001", "`02000"],
        labels=["?r", "l"],
        level=17,
    )

    sequence = chart_to_sequence("chart-a", path)

    assert sequence.chart_id == "chart-a"
    assert sequence.mode == "singles"
    assert sequence.panel.tolist() == [0, 4, 1]
    assert sequence.action.tolist() == [1, 1, 2]
    assert sequence.line_state.tolist() == [[1, 0, 0, 0, 1]] * 2 + [[0, 2, 0, 0, 0]]
    assert sequence.within_row.tolist() == [0, 1, 0]
    assert sequence.row_size.tolist() == [2, 2, 1]
    assert sequence.row_indices.tolist() == [0, 0, 1]
    assert sequence.level == 17
    assert sequence.labels.tolist() == [-1, 1, 0]
    assert sequence.label_mask.tolist() == [False, True, True]
    assert sequence.binary[:, 5].tolist() == [True, True, False]
    assert sequence.continuous.shape == (3, 4)
    assert sequence.continuous_missing.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
        [True, False, False, False],
    ]
    np.testing.assert_allclose(
        sequence.continuous,
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, np.log1p(1.0), np.log1p(2.0), np.log1p(1.0)],
        ],
    )


def test_chart_to_sequence_binary_features_follow_documented_order(tmp_path):
    path = _write_rows(
        tmp_path / "binary.csv",
        time=[0.0, 0.5, 1.0],
        beat=[0.0, 1.0, 2.0],
        line=["`10000", "`00003", "`00001"],
        active=["`10000", "`00003", "`40001"],
        labels=["l", "?", "r"],
    )

    sequence = chart_to_sequence("binary", path)

    assert sequence.binary.tolist() == [
        [False, False, False, False, False, False],
        [True, True, False, False, False, False],
    ]


def test_chart_to_sequence_sets_bracket_and_neighbor_repeat_columns(tmp_path):
    path = _write_rows(
        tmp_path / "bracket-repeats.csv",
        time=[0.0, 1.0],
        beat=[0.0, 1.0],
        line=["`10100", "`10100"],
        active=["`10100", "`10100"],
        labels=["lr", "rl"],
    )

    sequence = chart_to_sequence("bracket-repeats", path)

    # Binary order: active hold/release, prior-only release, bracketable,
    # repeats previous, repeats next, multihit.
    assert sequence.binary.tolist() == [
        [False, False, True, False, True, True],
        [False, False, True, False, True, True],
        [False, False, True, True, False, True],
        [False, False, True, True, False, True],
    ]


def test_chart_to_sequence_retains_double_panel_identity_and_bounded_categories(tmp_path):
    path = _write_rows(
        tmp_path / "double.csv",
        time=[1.0],
        beat=[1.0],
        line=["`1000000002"],
        active=["`1000000002"],
        labels=["lr"],
    )

    sequence = chart_to_sequence("double", path)

    assert sequence.mode == "doubles"
    assert sequence.panel.tolist() == [0, 9]
    assert sequence.line_state.shape == (2, 10)
    assert np.all((0 <= sequence.action) & (sequence.action < ACTION_VOCAB_SIZE))
    assert np.all((0 <= sequence.line_state) & (sequence.line_state < LINE_STATE_VOCAB_SIZE))


def test_chart_to_sequence_marks_negative_and_nonfinite_timing_missing(tmp_path):
    path = _write_rows(
        tmp_path / "bad-timing.csv",
        time=[0.0, 1.0, np.inf],
        beat=[0.0, 1.0, np.inf],
        line=["`10000", "`10000", "`10000"],
        active=["`10000", "`10000", "`10000"],
        labels=["l", "r", "l"],
    )

    sequence = chart_to_sequence("timing", path)

    assert sequence.continuous_missing.tolist() == [
        [True, True, True, True],
        [False, False, False, False],
        [True, True, True, True],
    ]
    np.testing.assert_allclose(sequence.continuous[1], np.log1p([1.0] * 4))
    assert sequence.continuous[[0, 2]].tolist() == [[0.0] * 4, [0.0] * 4]
    assert np.isfinite(sequence.continuous).all()


def test_fit_normalization_excludes_missing_values_and_is_json_serializable(write_chart):
    base = chart_to_sequence("a", write_chart("101824/a_S10_ARCADE.csv"))
    sequence = replace(
        base,
        continuous=np.array([[1.0, 10.0, 5.0, 7.0], [3.0, 999.0, 5.0, 9.0]]),
        continuous_missing=np.array([[False, False, False, False], [False, True, False, False]]),
    )

    stats = fit_normalization([sequence])

    assert stats.mean == (2.0, 10.0, 5.0, 8.0)
    assert stats.std == (1.0, 1.0, 1.0, 1.0)
    json.dumps(asdict(stats))
    json.dumps(stats.to_dict())


def test_fit_normalization_rejects_empty_or_entirely_missing_input(write_chart):
    with pytest.raises(ValueError, match="at least one non-empty sequence"):
        fit_normalization([])

    base = chart_to_sequence("a", write_chart("101824/a_S10_ARCADE.csv"))
    missing = replace(base, continuous_missing=np.ones_like(base.continuous_missing))
    with pytest.raises(ValueError, match="no valid continuous values"):
        fit_normalization([missing])


def test_collate_pads_normalizes_and_does_not_mutate_inputs(write_chart):
    first = chart_to_sequence("a", write_chart("101824/a_S10_ARCADE.csv", ("l", "?")))
    second = replace(
        first,
        chart_id="b",
        panel=first.panel[:1].copy(),
        action=first.action[:1].copy(),
        line_state=first.line_state[:1].copy(),
        binary=first.binary[:1].copy(),
        continuous=first.continuous[:1].copy(),
        continuous_missing=first.continuous_missing[:1].copy(),
        within_row=first.within_row[:1].copy(),
        row_size=first.row_size[:1].copy(),
        labels=first.labels[:1].copy(),
        label_mask=first.label_mask[:1].copy(),
        row_indices=first.row_indices[:1].copy(),
    )
    before = {name: value.copy() for name, value in vars(first).items() if isinstance(value, np.ndarray)}

    batch = collate_sequences([first, second], fit_normalization([first, second]))

    assert batch["chart_ids"] == ["a", "b"]
    assert batch["lengths"].tolist() == [2, 1]
    assert batch["padding_mask"].tolist() == [[False, False], [False, True]]
    assert batch["labels"].tolist() == [[0, -1], [0, -1]]
    assert batch["label_mask"].tolist() == [[True, False], [True, False]]
    assert batch["row_indices"].tolist() == [[0, 1], [0, -1]]
    for name in (
        "panel",
        "action",
        "line_state",
        "binary",
        "continuous",
        "continuous_missing",
        "within_row",
        "row_size",
    ):
        assert torch.count_nonzero(batch[name][1, 1:]).item() == 0, name
    assert torch.isfinite(batch["continuous"]).all()
    assert all(value.device.type == "cpu" for value in batch.values() if torch.is_tensor(value))
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(first, name), value)


def test_collate_rejects_empty_and_mixed_mode_batches(write_chart):
    with pytest.raises(ValueError, match="at least one sequence"):
        collate_sequences([], None)

    single = chart_to_sequence("s", write_chart("101824/a_S10_ARCADE.csv"))
    double = replace(single, chart_id="d", mode="doubles", line_state=np.zeros((2, 10), dtype=np.int64))
    with pytest.raises(ValueError, match="same mode"):
        collate_sequences([single, double], fit_normalization([single]))


def test_manifest_dataset_filters_split_and_mode_and_rejects_escaped_chart(write_chart, tmp_path):
    source = tmp_path / "source"
    write_chart("source/101824/a_S10_ARCADE.csv")
    root = tmp_path / "dataset"
    build_canonical_dataset(DatasetBuildConfig(source, root))

    dataset = ManifestSequenceDataset(root, split="train", mode="singles")

    assert len(dataset) == 1
    assert dataset.lengths == (2,)
    assert dataset[0].chart_id == load_manifest(root).iloc[0].chart_id
    with pytest.raises(ValueError, match="split must be"):
        ManifestSequenceDataset(root, split="training")
    with pytest.raises(ValueError, match="no canonical charts"):
        ManifestSequenceDataset(root, split="val")

    canonical = root / load_manifest(root).iloc[0].canonical_path
    outside = tmp_path / "outside.csv"
    outside.write_bytes(canonical.read_bytes())
    canonical.unlink()
    canonical.symlink_to(outside)
    with pytest.raises(ValueError, match="resolves outside dataset root"):
        dataset[0]
    with pytest.raises(ValueError, match="resolves outside dataset root"):
        ManifestSequenceDataset(root, split="train")


def test_chart_to_sequence_rejects_charts_without_prediction_tokens(tmp_path):
    path = _write_rows(
        tmp_path / "empty.csv",
        time=[0.0],
        beat=[0.0],
        line=["`00000"],
        active=["`00000"],
        labels=[""],
    )
    with pytest.raises(ValueError, match="no downpress prediction coordinates"):
        chart_to_sequence("empty", path)


def test_length_bucket_sampler_respects_token_budget_and_seeded_epochs():
    lengths = [9, 8, 7, 4, 3, 2, 1, 20]
    sampler = LengthBucketBatchSampler(
        lengths, max_batch_tokens=16, bucket_size=4, seed=31
    )

    epoch_zero = list(sampler)
    assert sorted(index for batch in epoch_zero for index in batch) == list(range(len(lengths)))
    assert all(len(batch) == 1 or max(lengths[index] for index in batch) * len(batch) <= 16 for batch in epoch_zero)
    assert [7] in epoch_zero
    assert epoch_zero == list(sampler)

    sampler.set_epoch(1)
    epoch_one = list(sampler)
    twin = LengthBucketBatchSampler(lengths, 16, bucket_size=4, seed=31)
    twin.set_epoch(1)
    assert epoch_one == list(twin)
    assert epoch_one != epoch_zero


@pytest.mark.parametrize("lengths,budget,message", [([], 10, "at least one"), ([0], 10, "positive"), ([1], 0, "positive")])
def test_length_bucket_sampler_rejects_degenerate_inputs(lengths, budget, message):
    with pytest.raises(ValueError, match=message):
        LengthBucketBatchSampler(lengths, budget)

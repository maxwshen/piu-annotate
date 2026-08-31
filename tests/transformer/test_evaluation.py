import math
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import piu_annotate.transformer.evaluation as evaluation
from piu_annotate.transformer.evaluation import (
    LENGTH_BANDS,
    LEVEL_BANDS,
    PREDICTION_COLUMNS,
    PREDICTION_KEY_COLUMNS,
    PredictionRecord,
    SCHEMA_VERSION,
    compute_metrics,
    compute_slices,
    records_to_frame,
    write_evaluation,
)


def _record(**changes):
    record = PredictionRecord(
        chart_id="chart-a",
        split="val",
        mode="singles",
        level=14,
        chart_length=4,
        arrow_index=0,
        row_index=0,
        panel=1,
        label=0,
        prob_right=0.1,
        prediction=0,
        action="tap",
        multihit=False,
        active_hold=False,
        bracketable=False,
        evaluation_mode="teacher_forced",
        model_family="transformer",
        model_id="checkpoint-a",
        seed=7,
        runtime_seconds=0.25,
        post_tactics=False,
    )
    return replace(record, **changes)


@pytest.fixture
def evaluation_repository(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    repository.mkdir()
    monkeypatch.setattr(evaluation, "_repository_root", lambda: repository)
    return repository


def _writer_records():
    return [
        _record(chart_id="b", chart_length=2),
        _record(
            chart_id="a",
            chart_length=2,
            arrow_index=1,
            row_index=1,
            panel=2,
            label=1,
            prob_right=0.8,
            prediction=1,
            action="hold_start",
        ),
        _record(chart_id="a", chart_length=2),
    ]


def test_metrics_have_known_values():
    frame = pd.DataFrame(
        {
            "chart_id": ["a", "a", "b", "b"],
            "label": [0, 1, 0, 1],
            "prob_right": [0.1, 0.8, 0.7, 0.4],
        }
    )

    metrics = compute_metrics(frame, n_calibration_bins=2)

    assert metrics["arrow_count"] == 4
    assert metrics["chart_count"] == 2
    assert metrics["arrow_accuracy"] == 0.5
    assert metrics["chart_macro_accuracy"] == 0.5
    assert metrics["chart_macro_accuracy_median"] == 0.5
    assert metrics["chart_macro_accuracy_std"] == 0.5
    assert metrics["chart_macro_accuracy_q25"] == 0.25
    assert metrics["chart_macro_accuracy_q75"] == 0.75
    assert math.isclose(metrics["brier"], 0.225)


def test_calibration_bins_are_left_closed_and_last_bin_includes_one():
    frame = pd.DataFrame(
        {
            "chart_id": ["a"] * 4,
            "label": [0, 1, 1, 0],
            "prob_right": [0.0, 0.5, 1.0, 0.499999],
        }
    )

    metrics = compute_metrics(frame, n_calibration_bins=2)

    first, second = metrics["calibration_bins"]
    assert first == {
        "bin_index": 0,
        "lower": 0.0,
        "upper": 0.5,
        "lower_inclusive": True,
        "upper_inclusive": False,
        "support": 2,
        "mean_prob_right": 0.2499995,
        "right_rate": 0.0,
        "absolute_gap": 0.2499995,
    }
    assert second == {
        "bin_index": 1,
        "lower": 0.5,
        "upper": 1.0,
        "lower_inclusive": True,
        "upper_inclusive": True,
        "support": 2,
        "mean_prob_right": 0.75,
        "right_rate": 1.0,
        "absolute_gap": 0.25,
    }
    assert math.isclose(metrics["ece"], 0.24999975)


def test_probability_half_predicts_right_and_zero_one_nll_is_finite():
    tied = compute_metrics(
        pd.DataFrame(
            {
                "chart_id": ["a"],
                "label": [1],
                "prob_right": [0.5],
                "prediction": [1],
            }
        )
    )
    extremes = compute_metrics(
        pd.DataFrame(
            {
                "chart_id": ["a", "a"],
                "label": [1, 0],
                "prob_right": [0.0, 1.0],
            }
        )
    )

    assert tied["arrow_accuracy"] == 1.0
    assert math.isfinite(extremes["nll"])
    assert extremes["brier"] == 1.0


def test_transitions_sort_by_arrow_and_do_not_cross_chart_or_seed_boundaries():
    rows = []
    for seed, chart_id, labels, predictions in (
        (0, "a", [0, 0, 1, 1, 0], [0, 0, 0, 1, 0]),
        (0, "b", [1, 1], [1, 1]),
        (1, "a", [0, 1], [0, 1]),
    ):
        for arrow_index, (label, prediction) in enumerate(
            zip(labels, predictions, strict=True)
        ):
            rows.append(
                {
                    "chart_id": chart_id,
                    "seed": seed,
                    "model_family": "transformer",
                    "model_id": "checkpoint",
                    "evaluation_mode": "teacher_forced",
                    "post_tactics": False,
                    "arrow_index": arrow_index,
                    "panel": arrow_index % 5,
                    "label": label,
                    "prob_right": 0.9 if prediction else 0.1,
                    "prediction": prediction,
                }
            )
    frame = pd.DataFrame(rows).sample(frac=1.0, random_state=7).reset_index(drop=True)

    metrics = compute_metrics(frame)

    assert metrics["transition_count"] == 6
    assert metrics["same_transition_positive_class"] == "adjacent labels are equal"
    assert (
        metrics["alternate_transition_positive_class"]
        == "adjacent labels are different"
    )
    for view in ("same", "alternate"):
        assert metrics[f"{view}_transition_support"] == 3
        assert metrics[f"{view}_transition_predicted_positive_count"] == 3
        assert metrics[f"{view}_transition_accuracy"] == pytest.approx(2 / 3)
        assert metrics[f"{view}_transition_precision"] == pytest.approx(2 / 3)
        assert metrics[f"{view}_transition_recall"] == pytest.approx(2 / 3)
        assert metrics[f"{view}_transition_f1"] == pytest.approx(2 / 3)


def test_transitions_do_not_bridge_missing_unknown_targets():
    frame = pd.DataFrame(
        {
            "chart_id": ["a", "a"],
            "arrow_index": [0, 2],
            "label": [0, 0],
            "prob_right": [0.1, 0.1],
        }
    )

    metrics = compute_metrics(frame)

    assert metrics["transition_count"] == 0
    assert metrics["same_transition_accuracy"] is None
    assert metrics["alternate_transition_accuracy"] is None


def test_undefined_transition_ratios_are_json_safe_nulls_with_support_counts():
    frame = pd.DataFrame(
        {
            "chart_id": ["a", "a"],
            "arrow_index": [0, 1],
            "label": [0, 1],
            "prob_right": [0.1, 0.9],
        }
    )

    metrics = compute_metrics(frame)

    assert metrics["zero_division_policy"] == "null"
    assert metrics["same_transition_support"] == 0
    assert metrics["same_transition_predicted_positive_count"] == 0
    assert metrics["same_transition_precision"] is None
    assert metrics["same_transition_recall"] is None
    assert metrics["same_transition_f1"] is None
    assert metrics["alternate_transition_support"] == 1
    assert metrics["alternate_transition_f1"] == 1.0


@pytest.mark.parametrize(
    ("column", "value", "message"),
    (
        ("label", -1, "label"),
        ("label", 0.0, "integer"),
        ("prob_right", np.nan, "finite"),
        ("prob_right", np.inf, "finite"),
        ("prob_right", -0.01, r"\[0, 1\]"),
        ("prob_right", 1.01, r"\[0, 1\]"),
        ("prediction", 2, "prediction"),
        ("prediction", 0, "threshold"),
    ),
)
def test_metrics_reject_bad_types_domains_and_inconsistent_predictions(
    column, value, message
):
    row = {
        "chart_id": ["a"],
        "label": [1],
        "prob_right": [0.9],
        "prediction": [1],
    }
    row[column] = [value]

    with pytest.raises((TypeError, ValueError), match=message):
        compute_metrics(pd.DataFrame(row))


def test_metrics_reject_empty_frames_and_invalid_calibration_count():
    empty = pd.DataFrame(columns=["chart_id", "label", "prob_right"])
    valid = pd.DataFrame(
        {"chart_id": ["a"], "label": [0], "prob_right": [0.1]}
    )

    with pytest.raises(ValueError, match="at least one"):
        compute_metrics(empty)
    with pytest.raises(ValueError, match="positive integer"):
        compute_metrics(valid, n_calibration_bins=0)


def test_prediction_record_is_frozen_and_frame_has_one_shared_typed_schema():
    record = _record()

    with pytest.raises(FrozenInstanceError):
        record.label = 1

    frame = records_to_frame([record])

    assert list(frame.columns) == list(PREDICTION_COLUMNS)
    assert frame.iloc[0].to_dict() == {
        "chart_id": "chart-a",
        "split": "val",
        "mode": "singles",
        "level": 14,
        "chart_length": 4,
        "arrow_index": 0,
        "row_index": 0,
        "panel": 1,
        "label": 0,
        "prob_right": 0.1,
        "prediction": 0,
        "action": "tap",
        "multihit": False,
        "active_hold": False,
        "bracketable": False,
        "evaluation_mode": "teacher_forced",
        "model_family": "transformer",
        "model_id": "checkpoint-a",
        "seed": 7,
        "runtime_seconds": 0.25,
        "post_tactics": False,
    }


def test_prediction_key_distinguishes_seed_family_checkpoint_stage_and_panel():
    base = _record(evaluation_mode="realistic")
    variants = [
        base,
        replace(base, seed=8),
        replace(base, model_family="lightgbm", seed=None),
        replace(base, model_id="checkpoint-b"),
        replace(base, evaluation_mode="cold_start"),
        replace(base, post_tactics=True),
        replace(base, panel=2),
    ]

    frame = records_to_frame(variants)

    assert not frame.duplicated(list(PREDICTION_KEY_COLUMNS)).any()
    assert PREDICTION_KEY_COLUMNS == (
        "model_family",
        "model_id",
        "seed",
        "evaluation_mode",
        "post_tactics",
        "chart_id",
        "arrow_index",
        "panel",
    )
    with pytest.raises(ValueError, match="duplicate prediction key"):
        records_to_frame([base, base])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("chart_id", "", "chart_id"),
        ("split", "validation", "split"),
        ("mode", "single", "mode"),
        ("level", True, "level"),
        ("level", 0, "level"),
        ("chart_length", 0, "chart_length"),
        ("arrow_index", -1, "arrow_index"),
        ("row_index", 0.0, "row_index"),
        ("panel", 5, "panel"),
        ("label", -1, "label"),
        ("prob_right", np.nan, "finite"),
        ("prob_right", 1.1, r"\[0, 1\]"),
        ("prediction", 1, "threshold"),
        ("action", "hold", "action"),
        ("multihit", 1, "multihit"),
        ("active_hold", None, "active_hold"),
        ("bracketable", 0, "bracketable"),
        ("evaluation_mode", "iterative", "evaluation_mode"),
        ("model_family", "neural", "model_family"),
        ("model_id", " ", "model_id"),
        ("model_id", "/absolute/checkpoint", "model_id.*absolute"),
        ("seed", -1, "seed"),
        ("seed", 1.0, "seed"),
        ("runtime_seconds", -0.1, "runtime_seconds"),
        ("runtime_seconds", np.inf, "finite"),
        ("post_tactics", 0, "post_tactics"),
    ),
)
def test_records_reject_bad_types_and_domains(field, value, message):
    with pytest.raises((TypeError, ValueError), match=message):
        records_to_frame([_record(**{field: value})])


def test_records_require_post_tactics_to_be_realistic_and_index_below_length():
    with pytest.raises(ValueError, match="post_tactics.*realistic"):
        records_to_frame([_record(post_tactics=True)])
    with pytest.raises(ValueError, match="arrow_index.*chart_length"):
        records_to_frame([_record(arrow_index=4)])


def test_records_reject_inconsistent_chart_arrow_and_runtime_metadata():
    second_model = _record(model_id="checkpoint-b")
    with pytest.raises(ValueError, match="chart metadata"):
        records_to_frame([_record(), replace(second_model, level=15)])
    with pytest.raises(ValueError, match="arrow metadata"):
        records_to_frame([_record(), replace(second_model, label=1, prob_right=0.9, prediction=1)])

    second_arrow = _record(
        arrow_index=1,
        row_index=1,
        panel=2,
        runtime_seconds=0.5,
    )
    with pytest.raises(ValueError, match="runtime_seconds"):
        records_to_frame([_record(), second_arrow])


def test_records_reject_empty_or_non_record_inputs():
    with pytest.raises(ValueError, match="at least one"):
        records_to_frame([])
    with pytest.raises(TypeError, match="PredictionRecord"):
        records_to_frame([{"label": 0}])


def test_slices_use_fixed_band_boundaries_and_deterministic_nonempty_rows():
    specifications = (
        ("a", 9, 127, "singles", "tap", False, False, False, "teacher_forced", False),
        ("b", 10, 128, "doubles", "hold_start", True, True, True, "cold_start", False),
        ("c", 14, 255, "singles", "tap", False, True, False, "realistic", False),
        ("d", 15, 256, "doubles", "hold_start", True, False, True, "realistic", True),
        ("e", 24, 511, "singles", "tap", False, False, False, "teacher_forced", False),
        ("f", 25, 512, "doubles", "hold_start", True, True, True, "cold_start", False),
    )
    records = [
        _record(
            chart_id=chart_id,
            level=level,
            chart_length=length,
            mode=mode,
            panel=1,
            action=action,
            multihit=multihit,
            active_hold=active_hold,
            bracketable=bracketable,
            evaluation_mode=evaluation_mode,
            post_tactics=post_tactics,
        )
        for (
            chart_id,
            level,
            length,
            mode,
            action,
            multihit,
            active_hold,
            bracketable,
            evaluation_mode,
            post_tactics,
        ) in specifications
    ]

    slices = compute_slices(records_to_frame(records), n_calibration_bins=2)

    assert LEVEL_BANDS == (
        (1, 10, "01-09"),
        (10, 15, "10-14"),
        (15, 20, "15-19"),
        (20, 25, "20-24"),
        (25, None, "25+"),
    )
    assert LENGTH_BANDS == (
        (1, 128, "001-127"),
        (128, 256, "128-255"),
        (256, 512, "256-511"),
        (512, None, "512+"),
    )
    assert list(zip(slices["slice_dimension"], slices["slice_value"])) == [
        ("overall", "all"),
        ("mode", "singles"),
        ("mode", "doubles"),
        ("level_band", "01-09"),
        ("level_band", "10-14"),
        ("level_band", "15-19"),
        ("level_band", "20-24"),
        ("level_band", "25+"),
        ("length_band", "001-127"),
        ("length_band", "128-255"),
        ("length_band", "256-511"),
        ("length_band", "512+"),
        ("tap_or_hold_start", "tap"),
        ("tap_or_hold_start", "hold_start"),
        ("multihit", "single_hit"),
        ("multihit", "multihit"),
        ("active_hold", "no_active_hold"),
        ("active_hold", "active_hold"),
        ("bracketability", "not_bracketable"),
        ("bracketability", "bracketable"),
        ("evaluation_mode", "teacher_forced"),
        ("evaluation_mode", "cold_start"),
        ("evaluation_mode", "realistic"),
        ("post_tactics", "false"),
        ("post_tactics", "true"),
    ]
    assert set(slices["arrow_accuracy"]) == {1.0}
    for dimension in slices.loc[
        slices["slice_dimension"] != "overall", "slice_dimension"
    ].unique():
        assert (
            slices.loc[slices["slice_dimension"] == dimension, "arrow_count"].sum()
            == len(records)
        )


def test_slices_do_not_materialize_empty_categories():
    slices = compute_slices(records_to_frame([_record()]))

    assert not (
        (slices["slice_dimension"] == "mode")
        & (slices["slice_value"] == "doubles")
    ).any()
    assert (slices["arrow_count"] > 0).all()


def test_writer_sorts_and_emits_byte_reproducible_lf_json_safe_artifacts(
    evaluation_repository,
):
    first = evaluation_repository / "evaluations" / "first"
    second = evaluation_repository / "evaluations" / "second"
    supplied_metadata = {
        "experiment": "unit-test",
        "schema_version": "wrong",
        "record_count": 999,
        "chart_count": 999,
        "predictions_sha256": "wrong",
        "metrics_sha256": "wrong",
        "slices_sha256": "wrong",
        "checksums": {"predictions.csv": "wrong"},
    }

    result = write_evaluation(
        list(reversed(_writer_records())),
        first,
        metadata=supplied_metadata,
        n_calibration_bins=2,
    )
    write_evaluation(
        _writer_records(),
        second,
        metadata=supplied_metadata,
        n_calibration_bins=2,
    )

    filenames = ("predictions.csv", "metrics.json", "slices.csv", "metadata.json")
    assert {path.name for path in first.iterdir()} == set(filenames)
    for filename in filenames:
        first_bytes = (first / filename).read_bytes()
        assert first_bytes == (second / filename).read_bytes()
        assert b"\r\n" not in first_bytes
        assert b"NaN" not in first_bytes
        assert b"Infinity" not in first_bytes

    predictions = pd.read_csv(first / "predictions.csv", keep_default_na=False)
    assert list(zip(predictions["chart_id"], predictions["arrow_index"])) == [
        ("a", 0),
        ("a", 1),
        ("b", 0),
    ]
    metrics = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    slices = pd.read_csv(first / "slices.csv", keep_default_na=False)
    metadata = json.loads((first / "metadata.json").read_text(encoding="utf-8"))
    assert metrics["arrow_count"] == 3
    assert slices.iloc[0]["slice_dimension"] == "overall"
    assert metadata["schema_version"] == SCHEMA_VERSION
    assert metadata["record_count"] == 3
    assert metadata["chart_count"] == 2
    assert metadata["experiment"] == "unit-test"
    assert metadata["prediction_key_columns"] == list(PREDICTION_KEY_COLUMNS)
    for filename in ("predictions.csv", "metrics.json", "slices.csv"):
        assert metadata["checksums"][filename] == hashlib.sha256(
            (first / filename).read_bytes()
        ).hexdigest()
    assert metadata["predictions_sha256"] == metadata["checksums"]["predictions.csv"]
    assert metadata["metrics_sha256"] == metadata["checksums"]["metrics.json"]
    assert metadata["slices_sha256"] == metadata["checksums"]["slices.csv"]
    assert result == metadata
    assert str(evaluation_repository.resolve()) not in json.dumps(metadata)


def test_writer_is_immutable_without_rebuild_and_rebuilds_owned_output(
    evaluation_repository,
):
    output = evaluation_repository / "evaluation"
    write_evaluation(_writer_records(), output)
    before = {path.name: path.read_bytes() for path in output.iterdir()}

    with pytest.raises(FileExistsError, match="already exists"):
        write_evaluation(_writer_records(), output)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before

    rebuilt_records = [_record(chart_id="replacement", chart_length=1)]
    write_evaluation(rebuilt_records, output, rebuild=True)
    predictions = pd.read_csv(output / "predictions.csv")
    assert predictions["chart_id"].tolist() == ["replacement"]
    assert not (output / ".old").exists()
    assert not (output.parent / f".{output.name}.backup").exists()


def test_writer_refuses_to_rebuild_an_unowned_directory(evaluation_repository):
    output = evaluation_repository / "not-an-evaluation"
    output.mkdir()
    (output / "keep.txt").write_text("keep\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not a limb-use evaluation"):
        write_evaluation(_writer_records(), output, rebuild=True)

    assert (output / "keep.txt").read_text(encoding="utf-8") == "keep\n"


def test_writer_validates_before_creating_lock_or_staging(evaluation_repository):
    output = evaluation_repository / "invalid"

    with pytest.raises(ValueError, match="finite"):
        write_evaluation([_record(prob_right=np.nan)], output)

    assert not output.exists()
    assert not (output.parent / f".{output.name}.lock").exists()
    assert not list(output.parent.glob(f".{output.name}.staging-*"))


def test_writer_failure_cleans_its_stage_and_preserves_installed_output(
    evaluation_repository, monkeypatch
):
    output = evaluation_repository / "evaluation"
    write_evaluation(_writer_records(), output)
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    original_write_bytes = evaluation._write_bytes

    def fail_on_slices(path, payload):
        if Path(path).name == "slices.csv":
            raise OSError("injected slices failure")
        return original_write_bytes(path, payload)

    monkeypatch.setattr(evaluation, "_write_bytes", fail_on_slices)

    with pytest.raises(OSError, match="injected slices failure"):
        write_evaluation(_writer_records(), output, rebuild=True)

    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
    assert not list(output.parent.glob(f".{output.name}.staging-*"))
    assert not (output.parent / f".{output.name}.backup").exists()


def test_writer_fails_fast_when_the_per_output_lock_is_held(evaluation_repository):
    output = evaluation_repository / "evaluation"

    with evaluation._output_lock(output):
        with pytest.raises(RuntimeError, match="already in progress"):
            write_evaluation(_writer_records(), output)

    assert not output.exists()
    assert not list(output.parent.glob(f".{output.name}.staging-*"))


def test_writer_rejects_outputs_outside_repository_and_symlink_escapes(
    evaluation_repository,
):
    outside = evaluation_repository.parent / "outside"

    with pytest.raises(ValueError, match="strictly below repository root"):
        write_evaluation(_writer_records(), outside / "evaluation")
    assert not outside.exists()

    outside.mkdir()
    link = evaluation_repository / "escaped-parent"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="strictly below repository root"):
        write_evaluation(_writer_records(), link / "evaluation")
    with pytest.raises(ValueError, match="strictly below repository root"):
        write_evaluation(_writer_records(), evaluation_repository)


def test_writer_rejects_non_json_metadata_and_absolute_paths(evaluation_repository):
    with pytest.raises(ValueError, match="finite JSON"):
        write_evaluation(
            _writer_records(),
            evaluation_repository / "nan-metadata",
            metadata={"score": np.nan},
        )
    with pytest.raises(ValueError, match="absolute paths"):
        write_evaluation(
            _writer_records(),
            evaluation_repository / "path-metadata",
            metadata={"dataset": str(evaluation_repository / "dataset")},
        )

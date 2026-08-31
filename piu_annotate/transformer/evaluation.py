"""Shared deterministic limb-use prediction records and evaluation metrics."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import secrets
import stat
from typing import Literal

import numpy as np
import pandas as pd

from .artifacts import (
    ClaimIdentityError,
    atomic_replace_directory_at,
    cleanup_owned_directory_at,
)

SCHEMA_VERSION = "limbuse-evaluation-v1"
NLL_EPSILON = 1e-15
SEED_NULL_TOKEN = "__PIU_NULL_SEED__"
PREDICTION_COLUMNS = (
    "chart_id",
    "split",
    "mode",
    "level",
    "chart_length",
    "arrow_index",
    "row_index",
    "panel",
    "label",
    "prob_right",
    "prediction",
    "action",
    "multihit",
    "active_hold",
    "bracketable",
    "evaluation_mode",
    "model_family",
    "model_id",
    "seed",
    "runtime_seconds",
    "post_tactics",
)
PREDICTION_KEY_COLUMNS = (
    "model_family",
    "model_id",
    "seed",
    "evaluation_mode",
    "post_tactics",
    "chart_id",
    "arrow_index",
)
SPLITS = ("train", "val", "test")
MODES = ("singles", "doubles")
EVALUATION_MODES = ("teacher_forced", "cold_start", "realistic")
MODEL_FAMILIES = ("lightgbm", "transformer")
ACTIONS = ("tap", "hold_start")
LEVEL_BANDS = (
    (1, 10, "01-09"),
    (10, 15, "10-14"),
    (15, 20, "15-19"),
    (20, 25, "20-24"),
    (25, None, "25+"),
)
LENGTH_BANDS = (
    (1, 128, "001-127"),
    (128, 256, "128-255"),
    (256, 512, "256-511"),
    (512, None, "512+"),
)


def _schema_column(
    name: str,
    logical_type: str,
    pandas_dtype: str,
    domain: dict,
    *,
    nullable: bool = False,
    null_token: str | None = None,
) -> dict:
    if nullable and null_token is None:
        raise ValueError(f"nullable schema column {name} requires a CSV null token")
    if not nullable and null_token is not None:
        raise ValueError(f"nonnullable schema column {name} cannot have a null token")
    return {
        "name": name,
        "logical_type": logical_type,
        "nullable": nullable,
        "domain": domain,
        "csv": {
            "pandas_dtype": pandas_dtype,
            "null_token": null_token,
        },
    }


PREDICTION_SCHEMA = (
    _schema_column("chart_id", "string", "string", {"nonempty_trimmed": True}),
    _schema_column("split", "string", "string", {"enum": list(SPLITS)}),
    _schema_column("mode", "string", "string", {"enum": list(MODES)}),
    _schema_column("level", "integer", "Int64", {"minimum": 1, "maximum": 99}),
    _schema_column("chart_length", "integer", "Int64", {"minimum": 1}),
    _schema_column(
        "arrow_index",
        "integer",
        "Int64",
        {"minimum": 0, "exclusive_maximum_column": "chart_length"},
    ),
    _schema_column("row_index", "integer", "Int64", {"minimum": 0}),
    _schema_column(
        "panel",
        "integer",
        "Int64",
        {"minimum": 0, "exclusive_maximum_by_mode": {"singles": 5, "doubles": 10}},
    ),
    _schema_column("label", "integer", "Int64", {"enum": [0, 1]}),
    _schema_column(
        "prob_right",
        "number",
        "Float64",
        {"minimum": 0.0, "maximum": 1.0, "finite": True},
    ),
    _schema_column("prediction", "integer", "Int64", {"enum": [0, 1]}),
    _schema_column("action", "string", "string", {"enum": list(ACTIONS)}),
    _schema_column("multihit", "boolean", "boolean", {"enum": [False, True]}),
    _schema_column("active_hold", "boolean", "boolean", {"enum": [False, True]}),
    _schema_column("bracketable", "boolean", "boolean", {"enum": [False, True]}),
    _schema_column(
        "evaluation_mode",
        "string",
        "string",
        {"enum": list(EVALUATION_MODES)},
    ),
    _schema_column(
        "model_family", "string", "string", {"enum": list(MODEL_FAMILIES)}
    ),
    _schema_column(
        "model_id",
        "string",
        "string",
        {"nonempty_trimmed": True, "absolute_path": False},
    ),
    _schema_column(
        "seed",
        "integer",
        "Int64",
        {"minimum": 0},
        nullable=True,
        null_token=SEED_NULL_TOKEN,
    ),
    _schema_column(
        "runtime_seconds",
        "number",
        "Float64",
        {"minimum": 0.0, "finite": True},
    ),
    _schema_column("post_tactics", "boolean", "boolean", {"enum": [False, True]}),
)
if tuple(column["name"] for column in PREDICTION_SCHEMA) != PREDICTION_COLUMNS:
    raise RuntimeError("prediction schema columns are out of sync")
_METRIC_REQUIRED_COLUMNS = ("chart_id", "label", "prob_right")
_MINIMAL_METRIC_OPTIONAL_COLUMNS = ("prediction", "arrow_index")
_MODEL_IDENTITY_COLUMNS = (
    "model_family",
    "model_id",
    "seed",
    "evaluation_mode",
    "post_tactics",
)


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """One known-target prediction at a canonical chart arrow coordinate.

    ``runtime_seconds`` is the per-chart runtime and therefore repeats for
    every arrow in the same model/evaluation/chart identity. ``seed`` may be
    ``None`` for a deterministic model family, while ``model_id`` identifies
    the exact checkpoint or model suite independently of the seed.
    """

    chart_id: str
    split: Literal["train", "val", "test"]
    mode: Literal["singles", "doubles"]
    level: int
    chart_length: int
    arrow_index: int
    row_index: int
    panel: int
    label: Literal[0, 1]
    prob_right: float
    prediction: Literal[0, 1]
    action: Literal["tap", "hold_start"]
    multihit: bool
    active_hold: bool
    bracketable: bool
    evaluation_mode: Literal["teacher_forced", "cold_start", "realistic"]
    model_family: Literal["lightgbm", "transformer"]
    model_id: str
    seed: int | None
    runtime_seconds: float
    post_tactics: bool


def _require_columns(frame: pd.DataFrame, columns, context: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{context} missing required columns: {', '.join(missing)}")


def _is_integer(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _validate_text(value, name: str, row_index: int) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise TypeError(f"{name} at row {row_index} must be nonempty trimmed text")
    return value


def _validate_choice(value, name: str, choices, row_index: int) -> str:
    text = _validate_text(value, name, row_index)
    if text not in choices:
        raise ValueError(
            f"{name} at row {row_index} must be one of: {', '.join(choices)}"
        )
    return text


def _validate_integer(value, name: str, row_index: int, minimum: int) -> int:
    if not _is_integer(value):
        raise TypeError(f"{name} at row {row_index} must be an integer")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} at row {row_index} must be at least {minimum}")
    return integer


def _validate_boolean(value, name: str, row_index: int) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} at row {row_index} must be boolean")
    return bool(value)


def _validate_nonnegative_finite(value, name: str, row_index: int) -> float:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} at row {row_index} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} at row {row_index} must be finite")
    if number < 0.0:
        raise ValueError(f"{name} at row {row_index} must be nonnegative")
    return number


def _validate_binary(values, name: str) -> np.ndarray:
    result = []
    for row_index, value in enumerate(values):
        if not _is_integer(value):
            raise TypeError(f"{name} at row {row_index} must be an integer")
        integer = int(value)
        if integer not in (0, 1):
            raise ValueError(f"{name} at row {row_index} must be 0 or 1")
        result.append(integer)
    return np.asarray(result, dtype=np.int64)


def _validate_probabilities(values) -> np.ndarray:
    result = []
    for row_index, value in enumerate(values):
        if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
            raise TypeError(f"prob_right at row {row_index} must be numeric")
        probability = float(value)
        if not math.isfinite(probability):
            raise ValueError(f"prob_right at row {row_index} must be finite")
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"prob_right at row {row_index} must be in [0, 1]")
        result.append(probability)
    return np.asarray(result, dtype=np.float64)


def _ensure_consistent(
    frame: pd.DataFrame,
    group_columns,
    value_columns,
    description: str,
) -> None:
    grouped = frame.groupby(list(group_columns), sort=False, dropna=False)
    for column in value_columns:
        counts = grouped[column].nunique(dropna=False)
        if bool((counts > 1).any()):
            raise ValueError(f"inconsistent {description}: {column}")


def records_to_frame(records) -> pd.DataFrame:
    """Validate typed records and return the canonical shared DataFrame.

    Unknown targets are invalid rather than being silently filtered. The
    canonical key deliberately includes model/checkpoint/seed, evaluation
    mode, tactic stage, and the globally unique chart arrow coordinate.
    """
    items = list(records)
    if not items:
        raise ValueError("prediction records require at least one record")
    if any(not isinstance(record, PredictionRecord) for record in items):
        raise TypeError("all prediction records must be PredictionRecord instances")

    rows = []
    for row_index, record in enumerate(items):
        chart_id = _validate_text(record.chart_id, "chart_id", row_index)
        split = _validate_choice(record.split, "split", SPLITS, row_index)
        mode = _validate_choice(record.mode, "mode", MODES, row_index)
        level = _validate_integer(record.level, "level", row_index, 1)
        if level > 99:
            raise ValueError(f"level at row {row_index} must be at most 99")
        chart_length = _validate_integer(
            record.chart_length, "chart_length", row_index, 1
        )
        arrow_index = _validate_integer(
            record.arrow_index, "arrow_index", row_index, 0
        )
        if arrow_index >= chart_length:
            raise ValueError(
                f"arrow_index at row {row_index} must be below chart_length"
            )
        canonical_row_index = _validate_integer(
            record.row_index, "row_index", row_index, 0
        )
        panel = _validate_integer(record.panel, "panel", row_index, 0)
        panel_count = 5 if mode == "singles" else 10
        if panel >= panel_count:
            raise ValueError(
                f"panel at row {row_index} must be below {panel_count} for {mode}"
            )
        label = int(_validate_binary([record.label], "label")[0])
        probability = float(_validate_probabilities([record.prob_right])[0])
        prediction = int(_validate_binary([record.prediction], "prediction")[0])
        expected_prediction = int(probability >= 0.5)
        if prediction != expected_prediction:
            raise ValueError(
                "prediction must match prob_right threshold 0.5 (ties predict right)"
            )
        action = _validate_choice(record.action, "action", ACTIONS, row_index)
        multihit = _validate_boolean(record.multihit, "multihit", row_index)
        active_hold = _validate_boolean(
            record.active_hold, "active_hold", row_index
        )
        bracketable = _validate_boolean(
            record.bracketable, "bracketable", row_index
        )
        evaluation_mode = _validate_choice(
            record.evaluation_mode,
            "evaluation_mode",
            EVALUATION_MODES,
            row_index,
        )
        model_family = _validate_choice(
            record.model_family, "model_family", MODEL_FAMILIES, row_index
        )
        model_id = _validate_text(record.model_id, "model_id", row_index)
        if Path(model_id).is_absolute():
            raise ValueError(f"model_id at row {row_index} must not be an absolute path")
        seed = (
            None
            if record.seed is None
            else _validate_integer(record.seed, "seed", row_index, 0)
        )
        runtime_seconds = _validate_nonnegative_finite(
            record.runtime_seconds, "runtime_seconds", row_index
        )
        post_tactics = _validate_boolean(
            record.post_tactics, "post_tactics", row_index
        )
        if post_tactics and evaluation_mode != "realistic":
            raise ValueError("post_tactics records require evaluation_mode realistic")
        rows.append(
            {
                "chart_id": chart_id,
                "split": split,
                "mode": mode,
                "level": level,
                "chart_length": chart_length,
                "arrow_index": arrow_index,
                "row_index": canonical_row_index,
                "panel": panel,
                "label": label,
                "prob_right": probability,
                "prediction": prediction,
                "action": action,
                "multihit": multihit,
                "active_hold": active_hold,
                "bracketable": bracketable,
                "evaluation_mode": evaluation_mode,
                "model_family": model_family,
                "model_id": model_id,
                "seed": seed,
                "runtime_seconds": runtime_seconds,
                "post_tactics": post_tactics,
            }
        )

    frame = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    frame["seed"] = pd.array(frame["seed"], dtype="Int64")
    duplicate = frame.duplicated(list(PREDICTION_KEY_COLUMNS), keep=False)
    if bool(duplicate.any()):
        raise ValueError("duplicate prediction key")
    _ensure_consistent(
        frame,
        ("chart_id",),
        ("split", "mode", "level", "chart_length"),
        "chart metadata",
    )
    _ensure_consistent(
        frame,
        ("chart_id", "arrow_index"),
        (
            "row_index",
            "panel",
            "label",
            "action",
            "multihit",
            "active_hold",
            "bracketable",
        ),
        "arrow metadata",
    )
    _ensure_consistent(
        frame,
        (*_MODEL_IDENTITY_COLUMNS, "chart_id"),
        ("runtime_seconds",),
        "per-chart runtime_seconds",
    )
    return frame


def _canonical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not frame.columns.is_unique:
        raise ValueError("canonical prediction frame has duplicate column names")
    if set(frame.columns) != set(PREDICTION_COLUMNS):
        raise ValueError(
            "frame must use either the minimal metric schema or complete canonical "
            "prediction schema"
        )
    records = []
    for values in frame.loc[:, PREDICTION_COLUMNS].to_dict(orient="records"):
        if pd.isna(values["seed"]):
            values["seed"] = None
        records.append(PredictionRecord(**values))
    return records_to_frame(records)


def _metric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("metric frame has duplicate column names")
    columns = set(frame.columns)
    if columns == set(PREDICTION_COLUMNS):
        return _canonical_frame(frame)
    minimal_columns = set(_METRIC_REQUIRED_COLUMNS) | set(
        _MINIMAL_METRIC_OPTIONAL_COLUMNS
    )
    if not set(_METRIC_REQUIRED_COLUMNS).issubset(columns) or not columns.issubset(
        minimal_columns
    ):
        raise ValueError(
            "frame must use either the minimal metric schema or complete canonical "
            "prediction schema"
        )
    if frame.empty:
        raise ValueError("metrics require at least one prediction")
    for row_index, chart_id in enumerate(frame["chart_id"].tolist()):
        if not isinstance(chart_id, str) or not chart_id or chart_id.strip() != chart_id:
            raise TypeError(f"chart_id at row {row_index} must be nonempty text")

    validated = frame.copy(deep=True)
    labels = _validate_binary(validated["label"].tolist(), "label")
    probabilities = _validate_probabilities(validated["prob_right"].tolist())
    threshold_predictions = (probabilities >= 0.5).astype(np.int64)
    if "prediction" in validated.columns:
        predictions = _validate_binary(validated["prediction"].tolist(), "prediction")
        if not np.array_equal(predictions, threshold_predictions):
            raise ValueError(
                "prediction must match prob_right threshold 0.5 (ties predict right)"
            )
    else:
        predictions = threshold_predictions

    validated["label"] = labels
    validated["prob_right"] = probabilities
    validated["prediction"] = predictions
    if "arrow_index" in validated.columns:
        arrow_indices = []
        for row_index, value in enumerate(validated["arrow_index"].tolist()):
            if not _is_integer(value):
                raise TypeError(f"arrow_index at row {row_index} must be an integer")
            if int(value) < 0:
                raise ValueError(f"arrow_index at row {row_index} must be nonnegative")
            arrow_indices.append(int(value))
        validated["arrow_index"] = np.asarray(arrow_indices, dtype=np.int64)
        if bool(validated.duplicated(["chart_id", "arrow_index"]).any()):
            raise ValueError("duplicate chart arrow coordinate in minimal metric frame")
    return validated


def _chart_group_columns(frame: pd.DataFrame) -> list[str]:
    if set(PREDICTION_COLUMNS).issubset(frame.columns):
        return [*_MODEL_IDENTITY_COLUMNS, "chart_id"]
    return ["chart_id"]


def _calibration(probabilities, labels, n_bins: int) -> tuple[float, list[dict]]:
    edges = np.asarray(
        [bin_index / n_bins for bin_index in range(n_bins + 1)],
        dtype=np.float64,
    )
    # side="right" assigns exact interior lower edges to the bin on their
    # right; clipping keeps the inclusive probability 1.0 in the final bin.
    assignments = np.clip(
        np.searchsorted(edges, probabilities, side="right") - 1,
        0,
        n_bins - 1,
    )
    bins = []
    weighted_gap = 0.0
    for bin_index in range(n_bins):
        selected = assignments == bin_index
        support = int(np.count_nonzero(selected))
        if support:
            mean_probability = float(np.mean(probabilities[selected]))
            right_rate = float(np.mean(labels[selected]))
            absolute_gap = abs(mean_probability - right_rate)
            weighted_gap += support * absolute_gap
        else:
            mean_probability = None
            right_rate = None
            absolute_gap = None
        bins.append(
            {
                "bin_index": bin_index,
                "lower": float(edges[bin_index]),
                "upper": float(edges[bin_index + 1]),
                "lower_inclusive": True,
                "upper_inclusive": bin_index == n_bins - 1,
                "support": support,
                "mean_prob_right": mean_probability,
                "right_rate": right_rate,
                "absolute_gap": absolute_gap,
            }
        )
    return weighted_gap / len(labels), bins


def _binary_view_metrics(actual, predicted, prefix: str) -> dict:
    count = int(len(actual))
    support = int(np.count_nonzero(actual))
    predicted_positive = int(np.count_nonzero(predicted))
    true_positive = int(np.count_nonzero(actual & predicted))
    false_positive = predicted_positive - true_positive
    false_negative = support - true_positive
    true_negative = count - true_positive - false_positive - false_negative
    accuracy = (true_positive + true_negative) / count if count else None
    precision = true_positive / predicted_positive if predicted_positive else None
    recall = true_positive / support if support else None
    f1_denominator = 2 * true_positive + false_positive + false_negative
    f1 = 2.0 * true_positive / f1_denominator if f1_denominator else None
    return {
        f"{prefix}_transition_support": support,
        f"{prefix}_transition_predicted_positive_count": predicted_positive,
        f"{prefix}_transition_true_positive_count": true_positive,
        f"{prefix}_transition_accuracy": accuracy,
        f"{prefix}_transition_precision": precision,
        f"{prefix}_transition_recall": recall,
        f"{prefix}_transition_f1": f1,
    }


def _transition_metrics(frame: pd.DataFrame) -> dict:
    actual_same = []
    predicted_same = []
    if "arrow_index" in frame.columns:
        group_columns = _chart_group_columns(frame)
        for _, chart in frame.groupby(group_columns, sort=True, dropna=False):
            ordered = chart.sort_values("arrow_index", kind="stable")
            arrows = ordered["arrow_index"].to_numpy(dtype=np.int64)
            labels = ordered["label"].to_numpy(dtype=np.int64)
            predictions = ordered["prediction"].to_numpy(dtype=np.int64)
            for index in range(1, len(ordered)):
                if arrows[index] != arrows[index - 1] + 1:
                    continue
                actual_same.append(labels[index] == labels[index - 1])
                predicted_same.append(predictions[index] == predictions[index - 1])

    same = np.asarray(actual_same, dtype=np.bool_)
    predicted = np.asarray(predicted_same, dtype=np.bool_)
    return {
        "transition_count": int(len(same)),
        "transition_adjacency_policy": "consecutive_arrow_index",
        "same_transition_positive_class": "adjacent labels are equal",
        "alternate_transition_positive_class": "adjacent labels are different",
        "zero_division_policy": "null",
        **_binary_view_metrics(same, predicted, "same"),
        **_binary_view_metrics(~same, ~predicted, "alternate"),
    }


def _band_value(value: int, bands) -> str:
    for lower, upper, label in bands:
        if value >= lower and (upper is None or value < upper):
            return label
    raise ValueError(f"value {value} is outside configured bands")


def _slice_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if set(frame.columns) != set(PREDICTION_COLUMNS):
        raise ValueError("slice frame must use the complete canonical prediction schema")
    validated = _canonical_frame(frame)
    validated["_level_band"] = [
        _band_value(int(value), LEVEL_BANDS) for value in validated["level"]
    ]
    validated["_length_band"] = [
        _band_value(int(value), LENGTH_BANDS)
        for value in validated["chart_length"]
    ]
    return validated


def _scalar_metrics(metrics: dict) -> dict:
    return {
        key: value
        for key, value in metrics.items()
        if not isinstance(value, (list, dict))
    }


def compute_slices(frame: pd.DataFrame, n_calibration_bins: int = 10) -> pd.DataFrame:
    """Return deterministic long-form metrics for every observed slice.

    Empty categories are omitted. Every non-overall dimension therefore
    partitions the input records without creating zero-support metrics.
    """
    validated = _slice_frame(frame)
    overall = _scalar_metrics(
        compute_metrics(
            validated.loc[:, PREDICTION_COLUMNS],
            n_calibration_bins=n_calibration_bins,
        )
    )
    rows = [
        {"slice_dimension": "overall", "slice_value": "all", **overall}
    ]
    specifications = (
        ("mode", "mode", (("singles", "singles"), ("doubles", "doubles"))),
        (
            "level_band",
            "_level_band",
            tuple((label, label) for _, _, label in LEVEL_BANDS),
        ),
        (
            "length_band",
            "_length_band",
            tuple((label, label) for _, _, label in LENGTH_BANDS),
        ),
        (
            "tap_or_hold_start",
            "action",
            (("tap", "tap"), ("hold_start", "hold_start")),
        ),
        (
            "multihit",
            "multihit",
            ((False, "single_hit"), (True, "multihit")),
        ),
        (
            "active_hold",
            "active_hold",
            ((False, "no_active_hold"), (True, "active_hold")),
        ),
        (
            "bracketability",
            "bracketable",
            ((False, "not_bracketable"), (True, "bracketable")),
        ),
        (
            "evaluation_mode",
            "evaluation_mode",
            tuple((value, value) for value in EVALUATION_MODES),
        ),
        (
            "post_tactics",
            "post_tactics",
            ((False, "false"), (True, "true")),
        ),
    )
    for dimension, column, values in specifications:
        for raw_value, display_value in values:
            selected = validated.loc[validated[column] == raw_value]
            if selected.empty:
                continue
            rows.append(
                {
                    "slice_dimension": dimension,
                    "slice_value": display_value,
                    **_scalar_metrics(
                        compute_metrics(
                            selected.loc[:, PREDICTION_COLUMNS],
                            n_calibration_bins=n_calibration_bins,
                        )
                    ),
                }
            )
    return pd.DataFrame(rows, columns=tuple(rows[0]))


def compute_metrics(frame: pd.DataFrame, n_calibration_bins: int = 10) -> dict:
    """Compute shared binary limb-use metrics.

    A probability of exactly ``0.5`` predicts right (label ``1``). Only the
    negative log likelihood clips probabilities, using ``NLL_EPSILON``.
    """
    if not _is_integer(n_calibration_bins) or int(n_calibration_bins) <= 0:
        raise ValueError("n_calibration_bins must be a positive integer")
    n_calibration_bins = int(n_calibration_bins)
    validated = _metric_frame(frame)
    labels = validated["label"].to_numpy(dtype=np.int64)
    probabilities = validated["prob_right"].to_numpy(dtype=np.float64)
    predictions = validated["prediction"].to_numpy(dtype=np.int64)
    correct = predictions == labels
    chart_accuracies = (
        validated.assign(_correct=correct)
        .groupby(_chart_group_columns(validated), sort=True, dropna=False)["_correct"]
        .mean()
        .to_numpy(dtype=np.float64)
    )
    clipped = np.clip(probabilities, NLL_EPSILON, 1.0 - NLL_EPSILON)
    nll = -np.mean(
        labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)
    )
    ece, calibration_bins = _calibration(
        probabilities, labels, n_calibration_bins
    )
    return {
        "arrow_count": int(len(labels)),
        "chart_count": int(validated["chart_id"].nunique()),
        "chart_evaluation_count": int(len(chart_accuracies)),
        "left_label_count": int(np.count_nonzero(labels == 0)),
        "right_label_count": int(np.count_nonzero(labels == 1)),
        "predicted_left_count": int(np.count_nonzero(predictions == 0)),
        "predicted_right_count": int(np.count_nonzero(predictions == 1)),
        "arrow_accuracy": float(np.mean(correct)),
        "nll": float(nll),
        "nll_epsilon": NLL_EPSILON,
        "brier": float(np.mean(np.square(probabilities - labels))),
        "ece": float(ece),
        "n_calibration_bins": n_calibration_bins,
        "calibration_bin_edge_policy": "[lower, upper), final bin includes 1.0",
        "calibration_bins": calibration_bins,
        "chart_macro_accuracy": float(np.mean(chart_accuracies)),
        "chart_macro_accuracy_median": float(np.median(chart_accuracies)),
        "chart_macro_accuracy_std": float(np.std(chart_accuracies, ddof=0)),
        "chart_macro_accuracy_q25": float(np.quantile(chart_accuracies, 0.25)),
        "chart_macro_accuracy_q75": float(np.quantile(chart_accuracies, 0.75)),
        **_transition_metrics(validated),
    }


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _output_parent_components(output_root) -> tuple[Path, tuple[str, ...], str]:
    repository = _repository_root().resolve(strict=True)
    output = Path(output_root).absolute()
    if output.name in {"", ".", ".."}:
        raise ValueError("output must name a directory below the repository root")
    resolved_parent = output.parent.resolve(strict=False)
    try:
        relative_parent = resolved_parent.relative_to(repository)
    except ValueError as error:
        raise ValueError(
            "output must resolve strictly below repository root "
            f"{repository}: {output}"
        ) from error
    if output.resolve(strict=False) == repository:
        raise ValueError(
            "output must resolve strictly below repository root "
            f"{repository}: {output}"
        )
    return repository, relative_parent.parts, output.name


def _directory_open_flags() -> int:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    return flags


@contextmanager
def _pinned_output_parent(output_root):
    repository, parent_parts, output_name = _output_parent_components(output_root)
    parent_fd = os.open(repository, _directory_open_flags())
    try:
        for part in parent_parts:
            try:
                child_fd = os.open(
                    part, _directory_open_flags(), dir_fd=parent_fd
                )
            except FileNotFoundError:
                try:
                    os.mkdir(part, 0o755, dir_fd=parent_fd)
                except FileExistsError:
                    pass
                child_fd = os.open(
                    part, _directory_open_flags(), dir_fd=parent_fd
                )
            except OSError as error:
                raise ValueError(
                    "output parent must contain only real directories below "
                    f"repository root {repository}"
                ) from error
            os.close(parent_fd)
            parent_fd = child_fd
        yield parent_fd, output_name
    finally:
        os.close(parent_fd)


def _pinned_child_path(parent_fd: int, name: str) -> Path:
    return Path("/proc/self/fd") / str(parent_fd) / name


class _AmbiguousStagingError(RuntimeError):
    """Raised when a staging entry can no longer be proven invocation-owned."""


def _stage_identity(parent_fd: int, stage_name: str, stage_fd: int) -> tuple[int, int]:
    pinned = os.fstat(stage_fd)
    if not stat.S_ISDIR(pinned.st_mode):
        raise _AmbiguousStagingError("pinned staging descriptor is not a directory")
    try:
        named = os.stat(stage_name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError as error:
        raise _AmbiguousStagingError(
            "staging directory identity changed before installation"
        ) from error
    if (
        not stat.S_ISDIR(named.st_mode)
        or named.st_dev != pinned.st_dev
        or named.st_ino != pinned.st_ino
    ):
        raise _AmbiguousStagingError(
            "staging directory identity changed before installation"
        )
    return pinned.st_dev, pinned.st_ino


def _create_staging_directory_at(
    parent_fd: int, output_name: str
) -> tuple[str, int, str]:
    for _ in range(100):
        owner_nonce = secrets.token_hex(32)
        stage_name = f".{output_name}.staging-{owner_nonce[:16]}"
        try:
            os.mkdir(stage_name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            continue
        os.fsync(parent_fd)
        try:
            stage_fd = os.open(
                stage_name,
                _directory_open_flags(),
                dir_fd=parent_fd,
            )
        except BaseException as error:
            raise _AmbiguousStagingError(
                "new staging directory could not be pinned; preserving its entry"
            ) from error
        try:
            _stage_identity(parent_fd, stage_name, stage_fd)
        except BaseException:
            os.close(stage_fd)
            raise
        return stage_name, stage_fd, owner_nonce
    raise FileExistsError("could not allocate a unique evaluation staging directory")


def _write_all_at(descriptor: int, payload: bytes) -> None:
    remaining = memoryview(payload)
    while remaining:
        try:
            written = os.write(descriptor, remaining)
        except InterruptedError:
            continue
        if written == 0:
            raise OSError("could not write evaluation staging payload")
        remaining = remaining[written:]


def _write_bytes_at(stage_fd: int, filename: str, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        descriptor = os.open(filename, flags, 0o600, dir_fd=stage_fd)
    except OSError as error:
        if error.errno in {errno.EEXIST, errno.ELOOP}:
            raise _AmbiguousStagingError(
                f"staging file entry already exists: {filename}"
            ) from error
        raise
    try:
        _write_all_at(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _cleanup_staging_at(
    parent_fd: int,
    stage_name: str,
    stage_fd: int,
    owner_nonce: str,
) -> None:
    pinned = os.fstat(stage_fd)
    if not stat.S_ISDIR(pinned.st_mode):
        raise _AmbiguousStagingError("pinned staging descriptor is not a directory")
    try:
        cleanup_owned_directory_at(
            parent_fd,
            stage_name,
            pinned,
            owner_nonce=owner_nonce,
            description="staging directory",
        )
    except ClaimIdentityError as error:
        raise _AmbiguousStagingError(str(error)) from error


@contextmanager
def _output_lock_at(parent_fd: int, output_name: str):
    lock_name = f".{output_name}.lock"
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        descriptor = os.open(lock_name, flags, 0o644, dir_fd=parent_fd)
    except OSError as error:
        raise RuntimeError(f"could not open evaluation lock: {lock_name}") from error
    with os.fdopen(descriptor, "r+b") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RuntimeError(
                    f"evaluation already in progress for output: {output_name}"
                ) from error
            raise
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def _output_lock(output_root: Path):
    with _pinned_output_parent(output_root) as (parent_fd, output_name):
        with _output_lock_at(parent_fd, output_name):
            yield


def _metadata_value(value, location: str):
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("metadata must contain only finite JSON values")
        return value
    if isinstance(value, str):
        if Path(value).is_absolute():
            raise ValueError("metadata must not contain absolute paths")
        return value
    if isinstance(value, (list, tuple)):
        return [
            _metadata_value(item, f"{location}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"metadata key at {location} must be text")
            normalized[key] = _metadata_value(item, f"{location}.{key}")
        return normalized
    raise TypeError(f"metadata value at {location} is not JSON serializable")


def _validated_metadata(metadata) -> dict:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary")
    normalized = _metadata_value(metadata, "metadata")
    try:
        json.dumps(normalized, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise ValueError("metadata must contain only finite JSON values") from error
    return normalized


def _json_bytes(value) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _csv_bytes(frame: pd.DataFrame, *, na_rep: str = "") -> bytes:
    return frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
        na_rep=na_rep,
    ).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_owned_metadata(output: Path) -> dict:
    metadata_path = output / "metadata.json"
    if not metadata_path.is_file():
        raise FileExistsError(
            f"output already exists and is not a limb-use evaluation: {output}"
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid evaluation metadata: {metadata_path}") from error
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"incompatible evaluation metadata schema in {metadata_path}: "
            f"{metadata.get('schema_version')!r}"
        )
    return metadata


def write_evaluation(
    records,
    output_root,
    *,
    metadata=None,
    rebuild: bool = False,
    n_calibration_bins: int = 10,
) -> dict:
    """Validate, aggregate, and atomically install an evaluation artifact.

    Artifact bytes contain no output paths or timestamps. Existing artifacts
    are immutable unless ``rebuild=True``; even then, only an artifact owned by
    this schema may be replaced.
    """
    if not isinstance(rebuild, (bool, np.bool_)):
        raise TypeError("rebuild must be boolean")

    # All content validation and serialization happens before creating a lock,
    # staging directory, or output parent.
    frame = records_to_frame(records)
    frame = frame.sort_values(
        list(PREDICTION_KEY_COLUMNS),
        kind="stable",
        na_position="first",
    ).reset_index(drop=True)
    aggregate_metrics = compute_metrics(
        frame, n_calibration_bins=n_calibration_bins
    )
    slices = compute_slices(frame, n_calibration_bins=n_calibration_bins)
    supplied_metadata = _validated_metadata(metadata)
    predictions_payload = _csv_bytes(frame, na_rep=SEED_NULL_TOKEN)
    metrics_payload = _json_bytes(aggregate_metrics)
    slices_payload = _csv_bytes(slices)
    checksums = {
        "metrics.json": _sha256(metrics_payload),
        "predictions.csv": _sha256(predictions_payload),
        "slices.csv": _sha256(slices_payload),
    }
    schema_payload = json.dumps(
        list(PREDICTION_SCHEMA),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    derived_metadata = {
        "schema_version": SCHEMA_VERSION,
        "prediction_columns": list(PREDICTION_COLUMNS),
        "prediction_schema": list(PREDICTION_SCHEMA),
        "prediction_key_columns": list(PREDICTION_KEY_COLUMNS),
        "prediction_schema_sha256": _sha256(schema_payload),
        "record_count": int(len(frame)),
        "chart_count": int(frame["chart_id"].nunique()),
        "chart_evaluation_count": aggregate_metrics["chart_evaluation_count"],
        "n_calibration_bins": int(n_calibration_bins),
        "checksums": checksums,
        "predictions_sha256": checksums["predictions.csv"],
        "metrics_sha256": checksums["metrics.json"],
        "slices_sha256": checksums["slices.csv"],
    }
    artifact_metadata = dict(supplied_metadata)
    artifact_metadata.update(derived_metadata)
    metadata_payload = _json_bytes(artifact_metadata)

    with _pinned_output_parent(output_root) as (parent_fd, output_name):
        output = _pinned_child_path(parent_fd, output_name)
        with _output_lock_at(parent_fd, output_name):
            if output.is_symlink():
                raise ValueError(f"output must not be a symbolic link: {output_name}")
            if output.exists():
                if not output.is_dir():
                    raise ValueError(f"output must be a directory: {output_name}")
                if any(path.is_symlink() for path in output.rglob("*")):
                    raise ValueError(
                        "evaluation artifact must not contain symbolic links: "
                        f"{output_name}"
                    )
                if not rebuild:
                    raise FileExistsError(f"output already exists: {output_name}")
                _read_owned_metadata(output)

            stage_name, stage_fd, stage_owner_nonce = _create_staging_directory_at(
                parent_fd, output_name
            )
            try:
                _write_bytes_at(stage_fd, "predictions.csv", predictions_payload)
                _write_bytes_at(stage_fd, "metrics.json", metrics_payload)
                _write_bytes_at(stage_fd, "slices.csv", slices_payload)
                _write_bytes_at(stage_fd, "metadata.json", metadata_payload)
                os.fsync(stage_fd)
                stage_identity = _stage_identity(
                    parent_fd, stage_name, stage_fd
                )
                atomic_replace_directory_at(
                    parent_fd,
                    stage_name,
                    output_name,
                    rebuild=bool(rebuild),
                    expected_staged_identity=stage_identity,
                    staged_owner_nonce=stage_owner_nonce,
                )
            except BaseException as error:
                if not isinstance(error, (_AmbiguousStagingError, ClaimIdentityError)):
                    try:
                        _cleanup_staging_at(
                            parent_fd,
                            stage_name,
                            stage_fd,
                            stage_owner_nonce,
                        )
                    except _AmbiguousStagingError:
                        pass
                raise
            finally:
                os.close(stage_fd)
    return artifact_metadata

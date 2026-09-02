"""Shared deterministic limb-use prediction records and evaluation metrics."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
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
import subprocess
import time
from typing import Literal

import numpy as np
import pandas as pd
import torch
import yaml

from piu_annotate.formats import notelines
from piu_annotate.formats.chart import ChartStruct
from piu_annotate.ml.featurizers import ChartStructFeaturizer
from piu_annotate.ml.models import LGBModel, ModelSuite
from piu_annotate.ml.predictor import run_prediction_pipeline
from piu_annotate.ml.tactics import Tactician
from piu_annotate.reasoning.reasoners import PatternReasoner

from .artifacts import (
    ClaimIdentityError,
    atomic_replace_directory_at,
    cleanup_owned_directory_at,
)
from .adapter import TransformerTactician
from .baseline import LGBM_TASKS, SCHEMA_VERSION as LGBM_SCHEMA_VERSION
from .dataset import (
    ACTION_VOCAB,
    ArrowSequence,
    NormalizationStats,
    chartstruct_to_sequence,
    collate_sequences,
    load_manifest_split,
    precomputed_dataset_checksum,
    SCHEMA_VERSION as DATASET_SCHEMA_VERSION,
)
from .model import LimbTransformerConfig
from .training import (
    CHECKPOINT_SCHEMA_VERSION,
    TrainingConfig,
    load_checkpoint,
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

FREEZE_SCHEMA_VERSION = "limbuse-evaluation-freeze-v1"
VALIDATION_SUMMARY_SCHEMA_VERSION = "limbuse-validation-selection-v1"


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


@dataclass(frozen=True, slots=True)
class EvaluationChart:
    """One selected chart with canonical identity and aligned token metadata."""

    chart_id: str
    chart: ChartStruct
    sequence: ArrowSequence

    def __post_init__(self):
        if not isinstance(self.chart_id, str) or not self.chart_id.strip():
            raise ValueError("chart_id must be nonempty text")
        if not isinstance(self.chart, ChartStruct):
            raise TypeError("chart must be a ChartStruct")
        if not isinstance(self.sequence, ArrowSequence):
            raise TypeError("sequence must be an ArrowSequence")
        if self.sequence.chart_id != self.chart_id:
            raise ValueError("sequence chart_id does not match evaluation chart")
        if len(self.sequence) != len(self.chart.get_prediction_coordinates()):
            raise ValueError("sequence length does not match prediction coordinates")


@dataclass(frozen=True, slots=True)
class EvaluationResult(Sequence[PredictionRecord]):
    """Canonical records plus metadata that is intentionally not a CSV column.

    The object is a read-only sequence, so it can be passed directly to the
    Task 6 ``records_to_frame`` and ``write_evaluation`` APIs.
    """

    records: tuple[PredictionRecord, ...]
    metadata: dict

    def __iter__(self) -> Iterator[PredictionRecord]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


@dataclass(frozen=True, slots=True)
class _ChartTiming:
    chart_id: str
    stage: str
    prep_seconds: float
    inference_seconds: float
    arrow_count: int


def _safe_elapsed(start: float, end: float, description: str) -> float:
    elapsed = float(end) - float(start)
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"{description} timer must be finite and monotonic")
    return elapsed


def _model_device_and_dtype(model) -> tuple[torch.device, torch.dtype]:
    state = list(model.parameters()) + list(model.buffers())
    if not state:
        return torch.device("cpu"), torch.float32
    devices = {tensor.device for tensor in state}
    if len(devices) != 1:
        raise ValueError("model parameters and buffers must share one device")
    dtypes = {tensor.dtype for tensor in state if tensor.dtype.is_floating_point}
    if len(dtypes) > 1:
        raise ValueError("model floating parameters and buffers must share one dtype")
    return next(iter(devices)), next(iter(dtypes), torch.float32)


def _synchronize_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_inference(call, device: torch.device, timer) -> tuple[object, float]:
    # Synchronization is deliberately adjacent to the timed inference region.
    _synchronize_cuda(device)
    start = timer()
    try:
        value = call()
    finally:
        _synchronize_cuda(device)
    elapsed = _safe_elapsed(start, timer(), "inference")
    return value, elapsed


def _tensor_batch(
    sequence: ArrowSequence,
    normalization: NormalizationStats,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    cpu = collate_sequences([sequence], normalization)
    return {
        name: (
            value.to(
                device=device,
                dtype=dtype if value.dtype.is_floating_point else None,
            )
            if torch.is_tensor(value)
            else value
        )
        for name, value in cpu.items()
    }


def _probability_vector(values, expected_length: int, description: str) -> np.ndarray:
    probabilities = np.asarray(values, dtype=np.float64)
    if probabilities.ndim == 2:
        if probabilities.shape != (expected_length, 2):
            raise ValueError(
                f"{description} probabilities must have shape {(expected_length, 2)}"
            )
        probabilities = probabilities[:, 1]
    if probabilities.shape != (expected_length,):
        raise ValueError(
            f"{description} probabilities must have shape {(expected_length,)}"
        )
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError(f"{description} probabilities must be finite and in [0, 1]")
    return probabilities


def _logits_prob_right(logits, length: int, description: str) -> np.ndarray:
    if not torch.is_tensor(logits) or tuple(logits.shape) != (1, length, 2):
        raise ValueError(f"{description} logits must have shape {(1, length, 2)}")
    if not logits.dtype.is_floating_point or not torch.isfinite(logits).all():
        raise ValueError(f"{description} logits must be finite floating values")
    with torch.inference_mode():
        return (
            torch.softmax(logits.to(torch.float64), dim=-1)[0, :, 1]
            .detach()
            .cpu()
            .numpy()
            .copy()
        )


def _records_for_chart(
    item: EvaluationChart,
    probabilities,
    *,
    labels=None,
    split: str,
    evaluation_mode: str,
    model_family: str,
    model_id: str,
    seed: int | None,
    runtime_seconds: float,
    post_tactics: bool,
) -> list[PredictionRecord]:
    sequence = item.sequence
    length = len(sequence)
    probabilities = _probability_vector(probabilities, length, model_family)
    targets = np.asarray(sequence.labels, dtype=np.int64)
    predictions = (
        (probabilities >= 0.5).astype(np.int64)
        if labels is None
        else np.asarray(labels, dtype=np.int64).copy()
    )
    if predictions.shape != (length,) or not np.isin(predictions, (0, 1)).all():
        raise ValueError("predicted labels must be a binary vector aligned to the chart")
    # A hard final stage intentionally uses its labels as 0/1 probabilities.
    if labels is not None and not np.array_equal(
        predictions, (probabilities >= 0.5).astype(np.int64)
    ):
        raise ValueError("predicted labels do not match the supplied probabilities")
    action_names = {ACTION_VOCAB["tap"]: "tap", ACTION_VOCAB["hold_start"]: "hold_start"}
    records = []
    for arrow_index in np.flatnonzero(sequence.label_mask):
        index = int(arrow_index)
        records.append(
            PredictionRecord(
                chart_id=item.chart_id,
                split=split,
                mode=sequence.mode,
                level=int(sequence.level),
                chart_length=length,
                arrow_index=index,
                row_index=int(sequence.row_indices[index]),
                panel=int(sequence.panel[index]),
                label=int(targets[index]),
                prob_right=float(probabilities[index]),
                prediction=int(predictions[index]),
                action=action_names[int(sequence.action[index])],
                multihit=bool(sequence.binary[index, 5]),
                active_hold=bool(sequence.binary[index, 0]),
                bracketable=bool(sequence.binary[index, 2]),
                evaluation_mode=evaluation_mode,
                model_family=model_family,
                model_id=model_id,
                seed=seed,
                runtime_seconds=float(runtime_seconds),
                post_tactics=post_tactics,
            )
        )
    return records


def _runtime_summary(
    timings: Sequence[_ChartTiming],
    *,
    device: torch.device,
    parameter_count: int,
    peak_cuda_memory_bytes: int | None,
) -> dict:
    unique = {}
    for timing in timings:
        key = (timing.chart_id, timing.stage)
        if key in unique:
            raise ValueError("duplicate chart timing stage")
        unique[key] = timing
    prep = float(sum(value.prep_seconds for value in unique.values()))
    inference = float(sum(value.inference_seconds for value in unique.values()))
    chart_count = len({value.chart_id for value in unique.values()})
    arrow_count = sum(
        value.arrow_count
        for value in unique.values()
        if value.stage != "realistic_final"
    )
    return {
        "timing_semantics": (
            "runtime_seconds is chart-stage wall time repeated on each known arrow; "
            "totals use unique chart-stage keys"
        ),
        "prep_seconds": prep,
        "inference_seconds": inference,
        "total_seconds": prep + inference,
        "chart_count": chart_count,
        "arrow_count": int(arrow_count),
        "charts_per_inference_second": chart_count / inference if inference else None,
        "arrows_per_inference_second": arrow_count / inference if inference else None,
        "device": str(device),
        "model_parameter_count": int(parameter_count),
        "peak_cuda_memory_bytes": peak_cuda_memory_bytes,
    }


def _evaluation_result(
    records,
    timings,
    *,
    family: str,
    mode: str,
    split: str,
    device: torch.device,
    parameter_count: int,
    peak_cuda_memory_bytes: int | None = None,
    extra_metadata: Mapping | None = None,
) -> EvaluationResult:
    if not records:
        raise ValueError("evaluation produced no known-target prediction records")
    metadata = {
        "model_family": family,
        "evaluation_mode": mode,
        "split": split,
        "runtime": _runtime_summary(
            timings,
            device=device,
            parameter_count=parameter_count,
            peak_cuda_memory_bytes=peak_cuda_memory_bytes,
        ),
    }
    if extra_metadata:
        metadata.update(copy.deepcopy(dict(extra_metadata)))
    return EvaluationResult(tuple(records), metadata)


def _validated_charts(charts) -> tuple[EvaluationChart, ...]:
    items = tuple(charts)
    if not items or any(not isinstance(item, EvaluationChart) for item in items):
        raise ValueError("charts must contain at least one EvaluationChart")
    if len({item.chart_id for item in items}) != len(items):
        raise ValueError("evaluation chart IDs must be unique")
    return items


def _lgbm_parameter_count(model_suite) -> int:
    count = 0
    for name in (
        "model_arrows_to_limb",
        "model_arrowlimbs_to_limb",
        "model_arrows_to_matchnext",
        "model_arrows_to_matchprev",
    ):
        wrapper = getattr(model_suite, name, None)
        booster = getattr(wrapper, "bst", None)
        if booster is not None:
            count += int(booster.num_trees())
    return count


def _evaluate_lightgbm_head(
    charts,
    model_suite,
    *,
    split: str,
    model_id: str,
    seed: int | None,
    evaluation_mode: str,
    teacher_forced: bool,
    timer,
) -> EvaluationResult:
    items = _validated_charts(charts)
    suite_mode = getattr(model_suite, "singles_or_doubles", None)
    if suite_mode is not None and any(
        item.sequence.mode != suite_mode for item in items
    ):
        raise ValueError("LightGBM model suite mode does not match evaluation charts")
    records = []
    timings = []
    for item in items:
        prep_start = timer()
        featurizer = ChartStructFeaturizer(item.chart)
        labels = np.asarray(item.sequence.labels, dtype=np.int64).copy()
        if teacher_forced:
            points = featurizer.featurize_arrowlimbs_with_context(labels)
            predictor = model_suite.model_arrowlimbs_to_limb
        else:
            points = featurizer.featurize_arrows_with_context()
            predictor = model_suite.model_arrows_to_limb
        prep_seconds = _safe_elapsed(prep_start, timer(), "feature preparation")
        probabilities, inference_seconds = _timed_inference(
            lambda: predictor.predict_prob(points), torch.device("cpu"), timer
        )
        probabilities = _probability_vector(
            probabilities, len(item.sequence), f"LightGBM {evaluation_mode}"
        )
        records.extend(
            _records_for_chart(
                item,
                probabilities,
                split=split,
                evaluation_mode=evaluation_mode,
                model_family="lightgbm",
                model_id=model_id,
                seed=seed,
                runtime_seconds=inference_seconds,
                post_tactics=False,
            )
        )
        timings.append(
            _ChartTiming(
                item.chart_id,
                "head",
                prep_seconds,
                inference_seconds,
                len(item.sequence),
            )
        )
    return _evaluation_result(
        records,
        timings,
        family="lightgbm",
        mode=evaluation_mode,
        split=split,
        device=torch.device("cpu"),
        parameter_count=_lgbm_parameter_count(model_suite),
    )


def evaluate_lightgbm_teacher_forced(
    charts,
    model_suite,
    *,
    split: str,
    model_id: str,
    seed: int | None = None,
    timer=time.perf_counter,
) -> EvaluationResult:
    """Evaluate the clean center-excluding LightGBM gold-context head."""
    return _evaluate_lightgbm_head(
        charts,
        model_suite,
        split=split,
        model_id=model_id,
        seed=seed,
        evaluation_mode="teacher_forced",
        teacher_forced=True,
        timer=timer,
    )


def evaluate_lightgbm_cold_start(
    charts,
    model_suite,
    *,
    split: str,
    model_id: str,
    seed: int | None = None,
    timer=time.perf_counter,
) -> EvaluationResult:
    """Evaluate the clean chart-only LightGBM head without label context."""
    return _evaluate_lightgbm_head(
        charts,
        model_suite,
        split=split,
        model_id=model_id,
        seed=seed,
        evaluation_mode="cold_start",
        teacher_forced=False,
        timer=timer,
    )


def _evaluate_transformer_head(
    charts,
    model,
    normalization: NormalizationStats,
    *,
    split: str,
    model_id: str,
    seed: int | None,
    evaluation_mode: str,
    teacher_forced: bool,
    timer,
) -> EvaluationResult:
    if not isinstance(normalization, NormalizationStats):
        raise TypeError("normalization must be a NormalizationStats")
    items = _validated_charts(charts)
    model_mode = getattr(getattr(model, "config", None), "mode", None)
    if model_mode not in MODES or any(
        item.sequence.mode != model_mode for item in items
    ):
        raise ValueError("transformer model mode does not match evaluation charts")
    device, dtype = _model_device_and_dtype(model)
    module_states = [(module, module.training) for module in model.modules()]
    records = []
    timings = []
    peak = None
    model.eval()
    if device.type == "cuda":
        _synchronize_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for item in items:
            prep_start = timer()
            batch = _tensor_batch(item.sequence, normalization, device, dtype)
            padding_mask = batch["padding_mask"]
            labels = batch["labels"].to(torch.long)
            context = (
                labels.clone()
                if teacher_forced
                else torch.full_like(labels, -1)
            )
            prep_seconds = _safe_elapsed(prep_start, timer(), "batch preparation")

            def infer():
                with torch.inference_mode():
                    hidden = model.encode_chart(batch)
                    if teacher_forced:
                        return model.teacher_logits_from_hidden(
                            hidden, context, padding_mask
                        )
                    return model.heads_from_hidden(
                        hidden, context, padding_mask
                    ).direct_logits

            logits, inference_seconds = _timed_inference(infer, device, timer)
            probabilities = _logits_prob_right(
                logits, len(item.sequence), f"transformer {evaluation_mode}"
            )
            records.extend(
                _records_for_chart(
                    item,
                    probabilities,
                    split=split,
                    evaluation_mode=evaluation_mode,
                    model_family="transformer",
                    model_id=model_id,
                    seed=seed,
                    runtime_seconds=inference_seconds,
                    post_tactics=False,
                )
            )
            timings.append(
                _ChartTiming(
                    item.chart_id,
                    "head",
                    prep_seconds,
                    inference_seconds,
                    len(item.sequence),
                )
            )
        if device.type == "cuda":
            _synchronize_cuda(device)
            peak = int(torch.cuda.max_memory_allocated(device))
    finally:
        for module, training in module_states:
            module.training = training
    return _evaluation_result(
        records,
        timings,
        family="transformer",
        mode=evaluation_mode,
        split=split,
        device=device,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        peak_cuda_memory_bytes=peak,
    )


def evaluate_transformer_teacher_forced(
    charts,
    model,
    normalization: NormalizationStats,
    *,
    split: str,
    model_id: str,
    seed: int | None,
    timer=time.perf_counter,
) -> EvaluationResult:
    """Evaluate one leak-free diagonal-masked gold-context chart forward."""
    return _evaluate_transformer_head(
        charts,
        model,
        normalization,
        split=split,
        model_id=model_id,
        seed=seed,
        evaluation_mode="teacher_forced",
        teacher_forced=True,
        timer=timer,
    )


def evaluate_transformer_cold_start(
    charts,
    model,
    normalization: NormalizationStats,
    *,
    split: str,
    model_id: str,
    seed: int | None,
    timer=time.perf_counter,
) -> EvaluationResult:
    """Evaluate the transformer's chart-only direct head."""
    return _evaluate_transformer_head(
        charts,
        model,
        normalization,
        split=split,
        model_id=model_id,
        seed=seed,
        evaluation_mode="cold_start",
        teacher_forced=False,
        timer=timer,
    )


def measure_prediction_violations(chart: ChartStruct, labels) -> dict:
    """Measure physical and run-pattern violations without changing inputs.

    The chart is deep-copied because the current featurizer and reasoner add
    derived columns.  ``labels`` is copied before every current-semantic check;
    no correction tactic is called by this measurement routine.
    """
    if not isinstance(chart, ChartStruct):
        raise TypeError("chart must be a ChartStruct")
    candidate = np.asarray(labels)
    if candidate.ndim != 1 or candidate.dtype.kind not in "iu":
        raise TypeError("labels must be a one-dimensional integer array")
    candidate = candidate.astype(np.int64, copy=True)
    if not np.isin(candidate, (0, 1)).all():
        raise ValueError("labels must contain only 0 and 1")

    measured_chart = copy.deepcopy(chart)
    featurizer = ChartStructFeaturizer(measured_chart)
    coordinates = featurizer.pred_coords
    if len(candidate) != len(coordinates):
        raise ValueError("labels must align to chart prediction coordinates")
    row_to_indices = {}
    for index, coordinate in enumerate(coordinates):
        row_to_indices.setdefault(int(coordinate.row_idx), []).append(index)

    counts = {
        "multihit_same_limb": 0,
        "active_hold_conflict": 0,
        "bracketability_hold_start": 0,
        "run_pattern": 0,
    }
    reasons = []
    for row_index in sorted(row_to_indices):
        indices = row_to_indices[row_index]
        panels = [int(coordinates[index].arrow_pos) for index in indices]
        row_labels = candidate[indices]
        if len(indices) > 1:
            left = [panel for panel, limb in zip(panels, row_labels) if limb == 0]
            right = [panel for panel, limb in zip(panels, row_labels) if limb == 1]
            if not (
                notelines.one_foot_multihit_possible(left)
                and notelines.one_foot_multihit_possible(right)
            ):
                counts["multihit_same_limb"] += 1
                reasons.append(
                    {"type": "multihit_same_limb", "row_index": row_index}
                )

        row = measured_chart.df.iloc[row_index]
        line = str(row["Line with active holds"]).replace("`", "")
        hold_starts = [panel for panel in panels if line[panel] == "2"]
        same_limb_multihit = len(indices) > 1 and len(set(row_labels.tolist())) == 1
        bracketability_issue = same_limb_multihit and not notelines.line_is_bracketable(
            line
        )
        hold_start_issue = False
        if hold_starts and len(indices) > 1:
            for panel in hold_starts:
                limb = int(row_labels[panels.index(panel)])
                same_limb_panels = [
                    current
                    for current, current_limb in zip(panels, row_labels)
                    if int(current_limb) == limb
                ]
                if not notelines.one_foot_multihit_possible(same_limb_panels):
                    hold_start_issue = True
                    break
        if bracketability_issue or hold_start_issue:
            counts["bracketability_hold_start"] += 1
            reasons.append(
                {
                    "type": "bracketability_hold_start",
                    "row_index": row_index,
                    "unbracketable": bool(bracketability_issue),
                    "hold_start": bool(hold_start_issue),
                }
            )

        points = featurizer.arrowdatapoints_without_3
        if indices and points[indices[0]].active_hold_idxs:
            active_panels = list(points[indices[0]].active_hold_idxs)
            previous = points[indices[0]].prev_pc_idxs
            try:
                hold_indices = [previous[panel] for panel in active_panels]
                all_indices = hold_indices + indices
                left = [
                    int(coordinates[index].arrow_pos)
                    for index in all_indices
                    if candidate[index] == 0
                ]
                right = [
                    int(coordinates[index].arrow_pos)
                    for index in all_indices
                    if candidate[index] == 1
                ]
            except (IndexError, KeyError, TypeError):
                # Preserve a countable structural failure instead of guessing a
                # prior hold label or editing the prediction.
                counts["active_hold_conflict"] += 1
                reasons.append(
                    {"type": "active_hold_conflict", "row_index": row_index}
                )
            else:
                if not (
                    notelines.one_foot_multihit_possible(left)
                    and notelines.one_foot_multihit_possible(right)
                ):
                    counts["active_hold_conflict"] += 1
                    reasons.append(
                        {"type": "active_hold_conflict", "row_index": row_index}
                    )

    reasoner = PatternReasoner(measured_chart)
    for pattern in reasoner.nominate():
        ok, bad_pair = pattern.check(candidate.copy().tolist())
        if not ok:
            counts["run_pattern"] += 1
            reasons.append(
                {
                    "type": "run_pattern",
                    "arrow_indices": [int(value) for value in bad_pair],
                }
            )
    counts["total"] = sum(counts.values())
    counts["reasons"] = reasons
    return counts


def _aggregate_violations(per_chart: Mapping[str, dict]) -> dict:
    names = (
        "multihit_same_limb",
        "active_hold_conflict",
        "bracketability_hold_start",
        "run_pattern",
        "total",
    )
    return {
        "chart_count": len(per_chart),
        "counts": {
            name: int(sum(values[name] for values in per_chart.values()))
            for name in names
        },
        "by_chart": {
            chart_id: copy.deepcopy(per_chart[chart_id])
            for chart_id in sorted(per_chart)
        },
    }


def evaluate_lightgbm_realistic(
    charts,
    model_suite,
    *,
    split: str,
    model_id: str,
    seed: int | None = None,
    timer=time.perf_counter,
) -> EvaluationResult:
    """Run the current LightGBM reasoner/tactic pipeline and retain both stages."""
    items = _validated_charts(charts)
    suite_mode = getattr(model_suite, "singles_or_doubles", None)
    if suite_mode is not None and any(
        item.sequence.mode != suite_mode for item in items
    ):
        raise ValueError("LightGBM model suite mode does not match evaluation charts")
    records = []
    timings = []
    skipped = []
    raw_violations = {}
    final_violations = {}
    for item in items:
        if len(item.sequence) < 5:
            skipped.append(
                {
                    "chart_id": item.chart_id,
                    "arrow_count": len(item.sequence),
                    "reason": "legacy_fixed_beam_width_requires_at_least_5_arrows",
                }
            )
            continue
        prep_start = timer()
        featurizer = ChartStructFeaturizer(item.chart)
        reasoner = PatternReasoner(item.chart)
        tactics = Tactician(item.chart, featurizer, model_suite)
        direct_points = featurizer.featurize_arrows_with_context()
        prep_seconds = _safe_elapsed(prep_start, timer(), "realistic preparation")

        def infer():
            raw_probabilities = _probability_vector(
                model_suite.model_arrows_to_limb.predict_prob(direct_points),
                len(item.sequence),
                "LightGBM direct",
            ).copy()
            raw_labels = (raw_probabilities >= 0.5).astype(np.int64)
            _, _, final_labels = run_prediction_pipeline(
                item.chart, featurizer, reasoner, tactics
            )
            return raw_probabilities, raw_labels.copy(), np.asarray(final_labels).copy()

        (raw_probabilities, raw_labels, final_labels), inference_seconds = (
            _timed_inference(infer, torch.device("cpu"), timer)
        )
        final_probabilities = final_labels.astype(np.float64, copy=True)
        records.extend(
            _records_for_chart(
                item,
                raw_probabilities,
                labels=raw_labels,
                split=split,
                evaluation_mode="realistic",
                model_family="lightgbm",
                model_id=model_id,
                seed=seed,
                runtime_seconds=inference_seconds,
                post_tactics=False,
            )
        )
        records.extend(
            _records_for_chart(
                item,
                final_probabilities,
                labels=final_labels,
                split=split,
                evaluation_mode="realistic",
                model_family="lightgbm",
                model_id=model_id,
                seed=seed,
                runtime_seconds=inference_seconds,
                post_tactics=True,
            )
        )
        raw_violations[item.chart_id] = measure_prediction_violations(
            item.chart, raw_labels.copy()
        )
        final_violations[item.chart_id] = measure_prediction_violations(
            item.chart, final_labels.copy()
        )
        timings.append(
            _ChartTiming(
                item.chart_id,
                "realistic_pipeline",
                prep_seconds,
                inference_seconds,
                len(item.sequence),
            )
        )
    if not records:
        raise ValueError(
            "realistic evaluation produced no records; all selected charts hit the "
            "legacy fixed-beam >=5-arrow limitation"
        )
    return _evaluation_result(
        records,
        timings,
        family="lightgbm",
        mode="realistic",
        split=split,
        device=torch.device("cpu"),
        parameter_count=_lgbm_parameter_count(model_suite),
        extra_metadata={
            "probability_source": {
                "post_tactics_false": "calibrated_direct_head",
                "post_tactics_true": "hard_final_label_0_or_1",
            },
            "legacy_pipeline_skipped_count": len(skipped),
            "legacy_pipeline_skipped": skipped,
            "violations": {
                "raw": _aggregate_violations(raw_violations),
                "final": _aggregate_violations(final_violations),
            },
        },
    )


def evaluate_transformer_realistic(
    charts,
    model,
    normalization: NormalizationStats,
    *,
    split: str,
    model_id: str,
    seed: int | None,
    timer=time.perf_counter,
) -> EvaluationResult:
    """Run the exact cached transformer adapter through the current pipeline."""
    if not isinstance(normalization, NormalizationStats):
        raise TypeError("normalization must be a NormalizationStats")
    items = _validated_charts(charts)
    model_mode = getattr(getattr(model, "config", None), "mode", None)
    if model_mode not in MODES or any(
        item.sequence.mode != model_mode for item in items
    ):
        raise ValueError("transformer model mode does not match evaluation charts")
    device, dtype = _model_device_and_dtype(model)
    module_states = [(module, module.training) for module in model.modules()]
    records = []
    timings = []
    skipped = []
    raw_violations = {}
    final_violations = {}
    peak = None
    model.eval()
    if device.type == "cuda":
        _synchronize_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for item in items:
            if len(item.sequence) < 5:
                skipped.append(
                    {
                        "chart_id": item.chart_id,
                        "arrow_count": len(item.sequence),
                        "reason": "legacy_fixed_beam_width_requires_at_least_5_arrows",
                    }
                )
                continue
            prep_start = timer()
            batch = _tensor_batch(item.sequence, normalization, device, dtype)
            featurizer = ChartStructFeaturizer(item.chart)
            reasoner = PatternReasoner(item.chart)
            prep_seconds = _safe_elapsed(prep_start, timer(), "realistic preparation")

            def infer():
                with torch.inference_mode():
                    tactics = TransformerTactician(
                        item.chart, featurizer, model, batch
                    )
                    raw_probabilities = tactics.initial_probabilities[:, 1].copy()
                    raw_labels = (raw_probabilities >= 0.5).astype(np.int64)
                    _, _, final_labels = run_prediction_pipeline(
                        item.chart, featurizer, reasoner, tactics
                    )
                return raw_probabilities, raw_labels, np.asarray(final_labels).copy()

            (raw_probabilities, raw_labels, final_labels), inference_seconds = (
                _timed_inference(infer, device, timer)
            )
            final_probabilities = final_labels.astype(np.float64, copy=True)
            records.extend(
                _records_for_chart(
                    item,
                    raw_probabilities,
                    labels=raw_labels,
                    split=split,
                    evaluation_mode="realistic",
                    model_family="transformer",
                    model_id=model_id,
                    seed=seed,
                    runtime_seconds=inference_seconds,
                    post_tactics=False,
                )
            )
            records.extend(
                _records_for_chart(
                    item,
                    final_probabilities,
                    labels=final_labels,
                    split=split,
                    evaluation_mode="realistic",
                    model_family="transformer",
                    model_id=model_id,
                    seed=seed,
                    runtime_seconds=inference_seconds,
                    post_tactics=True,
                )
            )
            raw_violations[item.chart_id] = measure_prediction_violations(
                item.chart, raw_labels.copy()
            )
            final_violations[item.chart_id] = measure_prediction_violations(
                item.chart, final_labels.copy()
            )
            timings.append(
                _ChartTiming(
                    item.chart_id,
                    "realistic_pipeline",
                    prep_seconds,
                    inference_seconds,
                    len(item.sequence),
                )
            )
        if device.type == "cuda":
            _synchronize_cuda(device)
            peak = int(torch.cuda.max_memory_allocated(device))
    finally:
        for module, training in module_states:
            module.training = training
    if not records:
        raise ValueError(
            "realistic evaluation produced no records; all selected charts hit the "
            "legacy fixed-beam >=5-arrow limitation"
        )
    return _evaluation_result(
        records,
        timings,
        family="transformer",
        mode="realistic",
        split=split,
        device=device,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        peak_cuda_memory_bytes=peak,
        extra_metadata={
            "probability_source": {
                "post_tactics_false": "calibrated_direct_head",
                "post_tactics_true": "hard_final_label_0_or_1",
            },
            "legacy_pipeline_skipped_count": len(skipped),
            "legacy_pipeline_skipped": skipped,
            "violations": {
                "raw": _aggregate_violations(raw_violations),
                "final": _aggregate_violations(final_violations),
            },
        },
    )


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


def load_selected_evaluation_charts(
    dataset_root, split: str, mode: str
) -> tuple[EvaluationChart, ...]:
    """Open only the exact split/mode rows selected by the safe manifest loader."""
    selected = load_manifest_split(dataset_root, split, mode).sort_values(
        "chart_id", kind="stable"
    )
    if selected.empty:
        raise ValueError(f"no canonical charts for split {split}, mode {mode}")
    root = Path(dataset_root)
    items = []
    for row in selected.itertuples(index=False):
        chart_id = str(row.chart_id)
        path = root / str(row.canonical_path)
        try:
            chart = ChartStruct.from_file(str(path))
            sequence = chartstruct_to_sequence(chart_id, chart)
        except Exception as error:
            raise ValueError(f"could not load selected chart {chart_id}: {path}") from error
        if sequence.mode != mode:
            raise ValueError(
                f"selected chart {chart_id} has mode {sequence.mode}, expected {mode}"
            )
        if len(sequence) != int(row.arrow_count):
            raise ValueError(
                f"selected chart {chart_id} has {len(sequence)} arrows, manifest "
                f"declares {row.arrow_count}"
            )
        items.append(EvaluationChart(chart_id, chart, sequence))
    return tuple(items)


def _path_below_repository(path, description: str, *, kind: str) -> Path:
    repository = _repository_root().resolve(strict=True)
    requested = Path(path)
    absolute = requested if requested.is_absolute() else repository / requested
    lexical = absolute.absolute()
    try:
        relative = lexical.relative_to(repository)
    except ValueError as error:
        raise ValueError(f"{description} must be repository-contained: {path}") from error
    if not relative.parts or ".." in relative.parts:
        raise ValueError(f"{description} must be strictly below the repository root")
    current = repository
    for component in relative.parts:
        current = current / component
        try:
            metadata = current.lstat()
        except FileNotFoundError as error:
            raise FileNotFoundError(f"{description} does not exist: {current}") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"{description} must not traverse a symbolic link: {current}")
    final = current.resolve(strict=True)
    if kind == "file" and not final.is_file():
        raise ValueError(f"{description} must be a regular file: {final}")
    if kind == "directory" and not final.is_dir():
        raise ValueError(f"{description} must be a directory: {final}")
    return final


def _relative_repository_path(path, description: str, *, kind: str) -> str:
    resolved = _path_below_repository(path, description, kind=kind)
    return resolved.relative_to(_repository_root().resolve(strict=True)).as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_strict(path: Path, description: str) -> dict:
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"{description} contains duplicate key: {key}")
            result[key] = value
        return result

    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(
                handle,
                object_pairs_hook=pairs,
                parse_constant=lambda token: (_ for _ in ()).throw(
                    ValueError(f"{description} contains nonfinite value: {token}")
                ),
            )
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid {description}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{description} must be a JSON object")
    _metadata_value(value, description)
    return value


def _read_yaml_mapping(path: Path, description: str) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"invalid {description}: {path}") from error
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{description} must be a string-keyed mapping")
    return value


def _prediction_schema_sha256() -> str:
    payload = json.dumps(
        list(PREDICTION_SCHEMA),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _evaluation_source_paths() -> tuple[Path, ...]:
    repository = _repository_root().resolve(strict=True)
    return (
        repository / "piu_annotate/transformer/evaluation.py",
        repository / "cli/limbuse/eval_transformer.py",
    )


def _evaluation_source_hashes() -> dict[str, str]:
    repository = _repository_root().resolve(strict=True)
    hashes = {}
    for path in _evaluation_source_paths():
        checked = _path_below_repository(path, "evaluation source", kind="file")
        hashes[checked.relative_to(repository).as_posix()] = _sha256_file(checked)
    return hashes


def evaluation_revision() -> str:
    """Hash the exact evaluation implementation used by the freeze guard."""
    hashes = _evaluation_source_hashes()
    payload = json.dumps(
        hashes, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_repository_root(),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("could not determine evaluation git revision") from error
    revision = result.stdout.strip()
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise RuntimeError("evaluation git revision is not a full SHA-1")
    return revision


def _dataset_freeze(dataset_root) -> dict:
    root = _path_below_repository(dataset_root, "dataset root", kind="directory")
    relative_root = root.relative_to(_repository_root().resolve(strict=True)).as_posix()
    identity = precomputed_dataset_checksum(root)
    dataset_json = _path_below_repository(
        root / "dataset.json", "dataset metadata", kind="file"
    )
    metadata = _read_json_strict(dataset_json, "dataset metadata")
    required = {"schema_version", "seed", "split_ratios", "hashes"}
    missing = sorted(required - metadata.keys())
    if missing:
        raise ValueError(f"dataset metadata missing required field: {missing[0]}")
    if metadata["schema_version"] != DATASET_SCHEMA_VERSION:
        raise ValueError("dataset metadata schema version mismatch")
    ratios = metadata["split_ratios"]
    if not isinstance(ratios, dict) or set(ratios) != set(SPLITS):
        raise ValueError("dataset split_ratios must contain exact train/val/test keys")
    hashes = metadata["hashes"]
    if not isinstance(hashes, dict) or not isinstance(
        hashes.get("manifest_sha256"), str
    ):
        raise ValueError("dataset metadata manifest hash is missing")
    return {
        "root": relative_root,
        "checksum": identity,
        "schema_version": str(metadata["schema_version"]),
        "metadata_path": f"{relative_root}/dataset.json",
        "metadata_sha256": _sha256_file(dataset_json),
        "manifest_sha256": hashes["manifest_sha256"],
        "split_group_schema": {
            "group_key": "song_group_id",
            "assignment": "immutable_group_split",
            "seed": int(metadata["seed"]),
            "ratios": {name: float(ratios[name]) for name in SPLITS},
        },
    }


def _lightgbm_freeze(model_root, model_config, dataset_checksum: str, model_id: str) -> dict:
    root = _path_below_repository(model_root, "LightGBM model root", kind="directory")
    config_path = _path_below_repository(
        model_config, "LightGBM model config", kind="file"
    )
    repository = _repository_root().resolve(strict=True)
    config = _read_yaml_mapping(config_path, "LightGBM model config")
    required = {"model", "model.name", "model.dir"} | {
        f"model.{task}-{mode}" for mode in MODES for task in LGBM_TASKS
    }
    if set(config) != required:
        missing = sorted(required - config.keys())
        if missing:
            raise ValueError(f"LightGBM model config missing field: {missing[0]}")
        raise ValueError("LightGBM model config contains unexpected fields")
    if config["model"] != "lightgbm":
        raise ValueError("LightGBM model config must select lightgbm")
    configured_root = Path(str(config["model.dir"]))
    if configured_root.is_absolute() or ".." in configured_root.parts:
        raise ValueError("LightGBM model.dir must be repository-relative")
    if (repository / configured_root).resolve(strict=True) != root:
        raise ValueError("LightGBM model.dir does not match requested model root")
    metadata_path = root / "training-metadata.json"
    metadata_path = _path_below_repository(
        metadata_path, "LightGBM training metadata", kind="file"
    )
    metadata = _read_json_strict(metadata_path, "LightGBM training metadata")
    if metadata.get("schema_version") != LGBM_SCHEMA_VERSION:
        raise ValueError("LightGBM training metadata schema version mismatch")
    if metadata.get("dataset_checksum") != dataset_checksum:
        raise ValueError("LightGBM suite dataset checksum does not match dataset")
    expected_files = {
        str(config[f"model.{task}-{mode}"])
        for mode in MODES
        for task in LGBM_TASKS
    }
    if len(expected_files) != 8:
        raise ValueError("LightGBM config must name eight unique model files")
    if set(metadata.get("models", {})) != expected_files:
        raise ValueError("LightGBM training metadata must contain exactly eight models")
    modes = {}
    for mode in MODES:
        tasks = {}
        task_metadata = metadata.get("modes", {}).get(mode, {}).get("tasks", {})
        if set(task_metadata) != set(LGBM_TASKS):
            raise ValueError(f"LightGBM training metadata is incomplete for {mode}")
        for task in LGBM_TASKS:
            filename = str(config[f"model.{task}-{mode}"])
            if Path(filename).is_absolute() or ".." in Path(filename).parts:
                raise ValueError("LightGBM model filename must be a safe relative path")
            path = _path_below_repository(
                root / filename, f"LightGBM {mode} {task} model", kind="file"
            )
            digest = _sha256_file(path)
            if metadata["models"][filename].get("sha256") != digest:
                raise ValueError(f"LightGBM model hash mismatch: {filename}")
            feature_hash = task_metadata[task].get("feature_names_sha256")
            if not isinstance(feature_hash, str) or len(feature_hash) != 64:
                raise ValueError(f"LightGBM feature hash missing for {mode}/{task}")
            tasks[task] = {
                "path": path.relative_to(repository).as_posix(),
                "sha256": digest,
                "feature_names_sha256": feature_hash,
            }
        modes[mode] = tasks
    return {
        "model_id": model_id,
        "root": root.relative_to(repository).as_posix(),
        "config_path": config_path.relative_to(repository).as_posix(),
        "config_sha256": _sha256_file(config_path),
        "training_metadata_path": metadata_path.relative_to(repository).as_posix(),
        "training_metadata_sha256": _sha256_file(metadata_path),
        "training_schema_version": metadata["schema_version"],
        "models": modes,
    }


def _validation_freeze(summary_path, family: str, dataset_checksum: str) -> dict:
    path = _path_below_repository(
        summary_path, f"{family} validation summary", kind="file"
    )
    summary = _read_json_strict(path, f"{family} validation summary")
    required = {
        "schema_version",
        "dataset_checksum",
        "split",
        "model_family",
        "selection_criteria",
        "artifacts",
    }
    if set(summary) != required:
        missing = sorted(required - summary.keys())
        if missing:
            raise ValueError(f"validation summary missing required field: {missing[0]}")
        raise ValueError("validation summary contains unexpected fields")
    if summary["schema_version"] != VALIDATION_SUMMARY_SCHEMA_VERSION:
        raise ValueError("validation summary schema mismatch")
    if summary["dataset_checksum"] != dataset_checksum or summary["split"] != "val":
        raise ValueError("validation summary must bind the exact validation dataset")
    if summary["model_family"] != family:
        raise ValueError("validation summary model family mismatch")
    criteria = summary["selection_criteria"]
    if not isinstance(criteria, dict) or not criteria:
        raise ValueError("validation summary selection_criteria must be nonempty")
    artifacts = summary["artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("validation summary artifacts must be a nonempty list")
    frozen_artifacts = []
    seen = set()
    repository = _repository_root().resolve(strict=True)
    for entry in artifacts:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError("validation artifact entries require exact path/sha256 fields")
        relative = entry["path"]
        if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("validation artifact path must be safe and repository-relative")
        if relative in seen:
            raise ValueError("validation artifact paths must be unique")
        seen.add(relative)
        artifact = _path_below_repository(
            repository / relative, "validation artifact", kind="file"
        )
        digest = _sha256_file(artifact)
        if entry["sha256"] != digest:
            raise ValueError(f"validation artifact hash mismatch: {relative}")
        frozen_artifacts.append({"path": relative, "sha256": digest})
    return {
        "summary_path": path.relative_to(repository).as_posix(),
        "summary_sha256": _sha256_file(path),
        "selection_criteria": copy.deepcopy(criteria),
        "artifacts": frozen_artifacts,
    }


def _freeze_lock(path: Path):
    @contextmanager
    def locked():
        lock_path = path.with_name(f".{path.name}.lock")
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(lock_path, flags, 0o644)
        with os.fdopen(descriptor, "r+b") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno in {errno.EACCES, errno.EAGAIN}:
                    raise RuntimeError(f"freeze update already in progress: {path}") from error
                raise
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return locked()


def _atomic_write_freeze(path: Path, value: dict) -> None:
    payload = _json_bytes(value)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(12)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        parent_fd = os.open(path.parent, _directory_open_flags())
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)


def create_baseline_freeze(
    frozen_config,
    *,
    dataset_root,
    model_root,
    model_config,
    validation_summary,
    model_id: str | None = None,
) -> dict:
    """Create the immutable baseline half of the test-split freeze atomically."""
    path = Path(frozen_config)
    if not path.is_absolute():
        path = _repository_root().resolve(strict=True) / path
    if not path.parent.exists():
        raise FileNotFoundError(f"frozen config parent does not exist: {path.parent}")
    path_relative = path.absolute().relative_to(_repository_root().resolve(strict=True))
    if ".." in path_relative.parts or path.is_symlink():
        raise ValueError("frozen config must be a repository-contained non-symlink file")
    selected_id = model_id or _relative_repository_path(
        model_root, "LightGBM model root", kind="directory"
    )
    if not selected_id or Path(selected_id).is_absolute():
        raise ValueError("model_id must be nonempty and not absolute")
    with _freeze_lock(path):
        dataset = _dataset_freeze(dataset_root)
        baseline = _lightgbm_freeze(
            model_root, model_config, dataset["checksum"], selected_id
        )
        validation = _validation_freeze(
            validation_summary, "lightgbm", dataset["checksum"]
        )
        source_hashes = _evaluation_source_hashes()
        value = {
            "schema_version": FREEZE_SCHEMA_VERSION,
            "dataset": dataset,
            "evaluation": {
                "git_revision": _git_revision(),
                "evaluation_revision": evaluation_revision(),
                "evaluation_schema_version": SCHEMA_VERSION,
                "prediction_schema_sha256": _prediction_schema_sha256(),
                "source_hashes": source_hashes,
            },
            "validation": {"lightgbm": validation, "transformer": None},
            "models": {"lightgbm": baseline, "transformer": None},
        }
        if path.exists():
            existing = _read_json_strict(path, "frozen config")
            _validate_freeze_shape(existing, require_transformer=False)
            comparable = copy.deepcopy(existing)
            comparable["models"]["transformer"] = None
            comparable["validation"]["transformer"] = None
            # git_revision is immutable provenance from the initial baseline
            # freeze. Later idempotent retries may run after unrelated commits.
            value["evaluation"]["git_revision"] = existing["evaluation"][
                "git_revision"
            ]
            if comparable == value:
                return existing
            raise FileExistsError("frozen baseline fields conflict with existing config")
        _atomic_write_freeze(path, value)
        return value


def _checkpoint_selection(checkpoints_by_mode) -> dict:
    if not isinstance(checkpoints_by_mode, Mapping) or set(checkpoints_by_mode) != set(MODES):
        raise ValueError("transformer checkpoints must contain exact singles/doubles keys")
    selected = {}
    for mode in MODES:
        value = checkpoints_by_mode[mode]
        if isinstance(value, (str, os.PathLike, Path)):
            selected[mode] = {evaluation_mode: value for evaluation_mode in EVALUATION_MODES}
        elif isinstance(value, Mapping) and set(value) == set(EVALUATION_MODES):
            selected[mode] = dict(value)
        else:
            raise ValueError(
                f"{mode} checkpoints must be one path or exact evaluation-mode mapping"
            )
    return selected


def _transformer_freeze(checkpoints_by_mode, dataset_checksum: str) -> dict:
    repository = _repository_root().resolve(strict=True)
    selections = _checkpoint_selection(checkpoints_by_mode)
    modes = {}
    for mode in MODES:
        checkpoint_records = {}
        selected_paths = {}
        for evaluation_mode in EVALUATION_MODES:
            path = _path_below_repository(
                selections[mode][evaluation_mode],
                f"transformer {mode} {evaluation_mode} checkpoint",
                kind="file",
            )
            relative = path.relative_to(repository).as_posix()
            if relative not in checkpoint_records:
                _, _, metadata = load_checkpoint(path, mode, dataset_checksum)
                checkpoint_records[relative] = {
                    "path": relative,
                    "sha256": _sha256_file(path),
                    "seed": int(metadata["seed"]),
                    "model_config": copy.deepcopy(metadata["model_config"]),
                    "training_config": copy.deepcopy(metadata["training_config"]),
                    "checkpoint_schema_version": metadata["schema_version"],
                }
            selected_paths[evaluation_mode] = relative
        modes[mode] = {
            "model_ids": dict(selected_paths),
            "selected": selected_paths,
            "checkpoints": {
                key: checkpoint_records[key] for key in sorted(checkpoint_records)
            },
        }
    return {"modes": modes}


def append_transformer_freeze(
    frozen_config,
    *,
    checkpoints_by_mode,
    validation_summary,
) -> dict:
    """Append Transformer selections without permitting baseline field changes."""
    path = _path_below_repository(frozen_config, "frozen config", kind="file")
    with _freeze_lock(path):
        existing = _read_json_strict(path, "frozen config")
        _validate_freeze_shape(existing, require_transformer=False)
        baseline = existing["models"]["lightgbm"]
        validate_test_freeze(
            path,
            dataset_root=existing["dataset"]["root"],
            model_family="lightgbm",
            evaluation_mode="teacher_forced",
            mode="singles",
            model_id=baseline["model_id"],
            model_root=baseline["root"],
            model_config=baseline["config_path"],
        )
        dataset_checksum = existing["dataset"]["checksum"]
        transformer = _transformer_freeze(checkpoints_by_mode, dataset_checksum)
        validation = _validation_freeze(
            validation_summary, "transformer", dataset_checksum
        )
        if existing["models"]["transformer"] is not None:
            if (
                existing["models"]["transformer"] == transformer
                and existing["validation"]["transformer"] == validation
            ):
                return existing
            raise ValueError("transformer freeze conflicts with already-frozen fields")
        updated = copy.deepcopy(existing)
        updated["models"]["transformer"] = transformer
        updated["validation"]["transformer"] = validation
        _atomic_write_freeze(path, updated)
        return updated


def _require_exact_keys(value, keys, description: str) -> None:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{description} has missing, unknown, or ambiguous fields")


def _safe_frozen_relative(value, description: str) -> None:
    if (
        not isinstance(value, str)
        or not value
        or Path(value).is_absolute()
        or ".." in Path(value).parts
    ):
        raise ValueError(f"{description} must be a safe repository-relative path")


def _sha256_text(value, description: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{description} must be a lowercase SHA-256")


def _validate_validation_shape(entry, family: str) -> None:
    _require_exact_keys(
        entry,
        {"summary_path", "summary_sha256", "selection_criteria", "artifacts"},
        f"{family} validation freeze",
    )
    _safe_frozen_relative(entry["summary_path"], "validation summary path")
    _sha256_text(entry["summary_sha256"], "validation summary hash")
    if not isinstance(entry["selection_criteria"], dict) or not entry["selection_criteria"]:
        raise ValueError("validation selection criteria must be a nonempty object")
    if not isinstance(entry["artifacts"], list) or not entry["artifacts"]:
        raise ValueError("validation artifacts must be a nonempty list")
    paths = []
    for artifact in entry["artifacts"]:
        _require_exact_keys(artifact, {"path", "sha256"}, "validation artifact")
        _safe_frozen_relative(artifact["path"], "validation artifact path")
        _sha256_text(artifact["sha256"], "validation artifact hash")
        paths.append(artifact["path"])
    if len(paths) != len(set(paths)):
        raise ValueError("validation artifact paths must be unique")


def _validate_freeze_shape(value: dict, *, require_transformer: bool = True) -> None:
    _require_exact_keys(
        value, {"schema_version", "dataset", "evaluation", "validation", "models"}, "freeze"
    )
    if value["schema_version"] != FREEZE_SCHEMA_VERSION:
        raise ValueError("frozen config schema version mismatch")
    _require_exact_keys(
        value["dataset"],
        {
            "root", "checksum", "schema_version", "metadata_path",
            "metadata_sha256", "manifest_sha256", "split_group_schema",
        },
        "frozen dataset",
    )
    _require_exact_keys(
        value["evaluation"],
        {
            "git_revision", "evaluation_revision", "evaluation_schema_version",
            "prediction_schema_sha256", "source_hashes",
        },
        "frozen evaluation",
    )
    _require_exact_keys(value["validation"], set(MODEL_FAMILIES), "frozen validation")
    _require_exact_keys(value["models"], set(MODEL_FAMILIES), "frozen models")
    if value["models"]["lightgbm"] is None or value["validation"]["lightgbm"] is None:
        raise ValueError("frozen baseline is incomplete")
    if require_transformer and (
        value["models"]["transformer"] is None
        or value["validation"]["transformer"] is None
    ):
        raise ValueError("frozen transformer selection is incomplete")
    dataset = value["dataset"]
    for name in ("root", "metadata_path"):
        _safe_frozen_relative(dataset[name], f"dataset {name}")
    for name in ("checksum", "metadata_sha256", "manifest_sha256"):
        _sha256_text(dataset[name], f"dataset {name}")
    if not isinstance(dataset["schema_version"], str) or not dataset["schema_version"]:
        raise ValueError("dataset schema version must be nonempty text")
    _require_exact_keys(
        dataset["split_group_schema"],
        {"group_key", "assignment", "seed", "ratios"},
        "dataset split/group schema",
    )
    split_schema = dataset["split_group_schema"]
    if (
        split_schema["group_key"] != "song_group_id"
        or split_schema["assignment"] != "immutable_group_split"
        or isinstance(split_schema["seed"], bool)
        or not isinstance(split_schema["seed"], int)
        or split_schema["seed"] < 0
    ):
        raise ValueError("dataset split/group schema is invalid")
    _require_exact_keys(split_schema["ratios"], set(SPLITS), "dataset split ratios")
    ratios = list(split_schema["ratios"].values())
    if any(
        isinstance(item, bool)
        or not isinstance(item, Real)
        or not math.isfinite(float(item))
        or float(item) < 0
        for item in ratios
    ) or not math.isclose(sum(float(item) for item in ratios), 1.0, abs_tol=1e-12):
        raise ValueError("dataset split ratios are invalid")

    evaluation = value["evaluation"]
    if (
        not isinstance(evaluation["git_revision"], str)
        or len(evaluation["git_revision"]) != 40
        or any(
            character not in "0123456789abcdef"
            for character in evaluation["git_revision"]
        )
    ):
        raise ValueError("frozen git revision is invalid")
    for name in ("evaluation_revision", "prediction_schema_sha256"):
        _sha256_text(evaluation[name], f"evaluation {name}")
    if evaluation["evaluation_schema_version"] != SCHEMA_VERSION:
        raise ValueError("frozen evaluation schema version is invalid")
    source_hashes = evaluation["source_hashes"]
    expected_sources = {
        "piu_annotate/transformer/evaluation.py",
        "cli/limbuse/eval_transformer.py",
    }
    _require_exact_keys(source_hashes, expected_sources, "evaluation source hashes")
    for source, digest in source_hashes.items():
        _safe_frozen_relative(source, "evaluation source path")
        _sha256_text(digest, "evaluation source hash")

    baseline = value["models"]["lightgbm"]
    _require_exact_keys(
        baseline,
        {
            "model_id", "root", "config_path", "config_sha256",
            "training_metadata_path", "training_metadata_sha256",
            "training_schema_version", "models",
        },
        "LightGBM freeze",
    )
    if not isinstance(baseline["model_id"], str) or not baseline["model_id"] or Path(baseline["model_id"]).is_absolute():
        raise ValueError("frozen LightGBM model_id is invalid")
    for name in ("root", "config_path", "training_metadata_path"):
        _safe_frozen_relative(baseline[name], f"LightGBM {name}")
    for name in ("config_sha256", "training_metadata_sha256"):
        _sha256_text(baseline[name], f"LightGBM {name}")
    if baseline["training_schema_version"] != LGBM_SCHEMA_VERSION:
        raise ValueError("frozen LightGBM training schema version is invalid")
    _require_exact_keys(baseline["models"], set(MODES), "LightGBM modes")
    model_paths = []
    for mode in MODES:
        _require_exact_keys(
            baseline["models"][mode], set(LGBM_TASKS), f"LightGBM {mode} tasks"
        )
        for task in LGBM_TASKS:
            model_entry = baseline["models"][mode][task]
            _require_exact_keys(
                model_entry,
                {"path", "sha256", "feature_names_sha256"},
                f"LightGBM {mode}/{task}",
            )
            _safe_frozen_relative(model_entry["path"], "LightGBM model path")
            _sha256_text(model_entry["sha256"], "LightGBM model hash")
            _sha256_text(
                model_entry["feature_names_sha256"], "LightGBM feature hash"
            )
            model_paths.append(model_entry["path"])
    if len(model_paths) != 8 or len(set(model_paths)) != 8:
        raise ValueError("LightGBM freeze must contain eight unique model paths")
    _validate_validation_shape(value["validation"]["lightgbm"], "lightgbm")

    transformer = value["models"]["transformer"]
    if transformer is None:
        if value["validation"]["transformer"] is not None:
            raise ValueError("transformer validation exists without model freeze")
        return
    _require_exact_keys(transformer, {"modes"}, "transformer freeze")
    _require_exact_keys(transformer["modes"], set(MODES), "transformer modes")
    for mode in MODES:
        mode_entry = transformer["modes"][mode]
        _require_exact_keys(
            mode_entry,
            {"model_ids", "selected", "checkpoints"},
            f"transformer {mode} freeze",
        )
        _require_exact_keys(mode_entry["model_ids"], set(EVALUATION_MODES), "transformer model IDs")
        _require_exact_keys(mode_entry["selected"], set(EVALUATION_MODES), "transformer selections")
        if not isinstance(mode_entry["checkpoints"], dict) or not mode_entry["checkpoints"]:
            raise ValueError("transformer checkpoints must be nonempty")
        for evaluation_mode in EVALUATION_MODES:
            selected = mode_entry["selected"][evaluation_mode]
            model_id = mode_entry["model_ids"][evaluation_mode]
            _safe_frozen_relative(selected, "selected transformer checkpoint")
            if model_id != selected:
                raise ValueError("transformer model_id must identify selected checkpoint")
            if selected not in mode_entry["checkpoints"]:
                raise ValueError("transformer selection is absent from checkpoints")
        for key, checkpoint_entry in mode_entry["checkpoints"].items():
            _safe_frozen_relative(key, "transformer checkpoint key")
            _require_exact_keys(
                checkpoint_entry,
                {
                    "path", "sha256", "seed", "model_config",
                    "training_config", "checkpoint_schema_version",
                },
                "transformer checkpoint",
            )
            if checkpoint_entry["path"] != key:
                raise ValueError("transformer checkpoint key/path mismatch")
            _sha256_text(checkpoint_entry["sha256"], "transformer checkpoint hash")
            if (
                isinstance(checkpoint_entry["seed"], bool)
                or not isinstance(checkpoint_entry["seed"], int)
                or checkpoint_entry["seed"] < 0
            ):
                raise ValueError("transformer checkpoint seed is invalid")
            if not isinstance(checkpoint_entry["model_config"], dict) or not isinstance(
                checkpoint_entry["training_config"], dict
            ):
                raise ValueError("transformer checkpoint configs are invalid")
            try:
                model_config = LimbTransformerConfig(**checkpoint_entry["model_config"])
                training_config = TrainingConfig.from_dict(
                    checkpoint_entry["training_config"]
                )
            except (TypeError, ValueError) as error:
                raise ValueError("transformer checkpoint configs are invalid") from error
            if (
                asdict(model_config) != checkpoint_entry["model_config"]
                or training_config.to_dict() != checkpoint_entry["training_config"]
                or model_config.mode != mode
            ):
                raise ValueError("transformer checkpoint configs are not canonical")
            if checkpoint_entry["checkpoint_schema_version"] != CHECKPOINT_SCHEMA_VERSION:
                raise ValueError("transformer checkpoint schema version is invalid")
    if value["validation"]["transformer"] is None:
        raise ValueError("transformer validation freeze is incomplete")
    _validate_validation_shape(value["validation"]["transformer"], "transformer")


def _verify_frozen_path(entry: dict, *, path_key="path", hash_key="sha256") -> Path:
    _require_exact_keys(entry, {path_key, hash_key}, "frozen path")
    relative = entry[path_key]
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("frozen path must be safe and repository-relative")
    path = _path_below_repository(
        _repository_root().resolve(strict=True) / relative, "frozen path", kind="file"
    )
    if _sha256_file(path) != entry[hash_key]:
        raise ValueError(f"frozen path hash mismatch: {relative}")
    return path


def _verify_validation_freeze(
    entry: dict, family: str, expected_dataset_checksum: str
) -> None:
    _require_exact_keys(
        entry,
        {"summary_path", "summary_sha256", "selection_criteria", "artifacts"},
        f"{family} frozen validation",
    )
    if not isinstance(entry["selection_criteria"], dict) or not entry["selection_criteria"]:
        raise ValueError("frozen validation selection criteria are incomplete")
    summary_path = _verify_frozen_path(
        {"path": entry["summary_path"], "sha256": entry["summary_sha256"]}
    )
    if not isinstance(entry["artifacts"], list) or not entry["artifacts"]:
        raise ValueError("frozen validation artifacts are incomplete")
    paths = []
    for artifact in entry["artifacts"]:
        path = _verify_frozen_path(artifact)
        paths.append(path)
    if len(paths) != len(set(paths)):
        raise ValueError("frozen validation artifact paths are duplicated")
    summary = _read_json_strict(summary_path, f"{family} validation summary")
    _require_exact_keys(
        summary,
        {
            "schema_version", "dataset_checksum", "split", "model_family",
            "selection_criteria", "artifacts",
        },
        f"{family} validation summary",
    )
    if (
        summary["schema_version"] != VALIDATION_SUMMARY_SCHEMA_VERSION
        or summary["dataset_checksum"] != expected_dataset_checksum
        or summary["split"] != "val"
        or summary["model_family"] != family
        or summary["selection_criteria"] != entry["selection_criteria"]
        or summary["artifacts"] != entry["artifacts"]
    ):
        raise ValueError(f"{family} validation summary disagrees with freeze")


def validate_test_freeze(
    frozen_config,
    *,
    dataset_root,
    model_family: str,
    evaluation_mode: str,
    mode: str,
    model_id: str,
    model_root=None,
    model_config=None,
    checkpoint=None,
    seed: int | None = None,
) -> dict:
    """Validate the complete frozen test identity before selected data is parsed.

    This function is read-only.  It first validates the config and requested
    identity in memory, then source/file hashes, and only then verifies the
    precomputed dataset identity.  It never parses the dataset manifest or
    touches any chart path.
    """
    if model_family not in MODEL_FAMILIES:
        raise ValueError("model_family must be lightgbm or transformer")
    if evaluation_mode not in EVALUATION_MODES:
        raise ValueError("invalid evaluation_mode")
    if mode not in MODES:
        raise ValueError("mode must be singles or doubles")
    path = _path_below_repository(frozen_config, "frozen config", kind="file")
    value = _read_json_strict(path, "frozen config")
    _validate_freeze_shape(value, require_transformer=model_family == "transformer")

    requested_dataset = Path(dataset_root)
    dataset_relative = (
        requested_dataset.relative_to(_repository_root().resolve(strict=True)).as_posix()
        if requested_dataset.is_absolute()
        else requested_dataset.as_posix()
    )
    if dataset_relative != value["dataset"]["root"]:
        raise ValueError("requested dataset does not match frozen dataset")
    if value["evaluation"]["evaluation_schema_version"] != SCHEMA_VERSION:
        raise ValueError("current evaluation schema does not match frozen schema")
    if value["evaluation"]["prediction_schema_sha256"] != _prediction_schema_sha256():
        raise ValueError("current prediction schema does not match frozen schema")

    frozen_model = value["models"][model_family]
    if model_family == "lightgbm":
        if frozen_model["model_id"] != model_id:
            raise ValueError("requested LightGBM model_id does not match freeze")
        requested_root = Path(model_root)
        requested_config = Path(model_config)
        root_relative = (
            requested_root.relative_to(_repository_root().resolve(strict=True)).as_posix()
            if requested_root.is_absolute()
            else requested_root.as_posix()
        )
        config_relative = (
            requested_config.relative_to(_repository_root().resolve(strict=True)).as_posix()
            if requested_config.is_absolute()
            else requested_config.as_posix()
        )
        if root_relative != frozen_model["root"] or config_relative != frozen_model["config_path"]:
            raise ValueError("requested LightGBM paths do not match freeze")
    else:
        mode_entry = frozen_model["modes"][mode]
        selected_path = mode_entry["selected"][evaluation_mode]
        requested_checkpoint = Path(checkpoint)
        checkpoint_relative = (
            requested_checkpoint.relative_to(_repository_root().resolve(strict=True)).as_posix()
            if requested_checkpoint.is_absolute()
            else requested_checkpoint.as_posix()
        )
        if (
            checkpoint_relative != selected_path
            or model_id != mode_entry["model_ids"][evaluation_mode]
        ):
            raise ValueError("requested transformer checkpoint/model_id does not match freeze")
        if mode_entry["checkpoints"][selected_path]["seed"] != seed:
            raise ValueError("requested transformer seed does not match freeze")

    if value["evaluation"]["source_hashes"] != _evaluation_source_hashes():
        raise ValueError("evaluation source is dirty or differs from the frozen revision")
    if value["evaluation"]["evaluation_revision"] != evaluation_revision():
        raise ValueError("current evaluation revision does not match frozen revision")

    # Pure/request validation above intentionally precedes every referenced
    # artifact stat/hash below.
    repository = _repository_root().resolve(strict=True)
    for relative, digest in value["evaluation"]["source_hashes"].items():
        _verify_frozen_path({"path": relative, "sha256": digest})
    dataset_metadata_path = _verify_frozen_path(
        {
            "path": value["dataset"]["metadata_path"],
            "sha256": value["dataset"]["metadata_sha256"],
        }
    )
    dataset_metadata = _read_json_strict(dataset_metadata_path, "dataset metadata")
    split_schema = value["dataset"]["split_group_schema"]
    if (
        dataset_metadata.get("schema_version") != value["dataset"]["schema_version"]
        or dataset_metadata.get("seed") != split_schema["seed"]
        or dataset_metadata.get("split_ratios") != split_schema["ratios"]
        or dataset_metadata.get("hashes", {}).get("manifest_sha256")
        != value["dataset"]["manifest_sha256"]
    ):
        raise ValueError("frozen dataset split/group metadata disagrees with dataset")
    _verify_validation_freeze(
        value["validation"][model_family],
        model_family,
        value["dataset"]["checksum"],
    )
    baseline = value["models"]["lightgbm"]
    _verify_frozen_path(
        {"path": baseline["config_path"], "sha256": baseline["config_sha256"]}
    )
    _verify_frozen_path(
        {
            "path": baseline["training_metadata_path"],
            "sha256": baseline["training_metadata_sha256"],
        }
    )
    for frozen_mode in MODES:
        for task in LGBM_TASKS:
            model_entry = baseline["models"][frozen_mode][task]
            _verify_frozen_path(
                {"path": model_entry["path"], "sha256": model_entry["sha256"]}
            )
    current_baseline = _lightgbm_freeze(
        repository / baseline["root"],
        repository / baseline["config_path"],
        value["dataset"]["checksum"],
        baseline["model_id"],
    )
    if current_baseline != baseline:
        raise ValueError("current LightGBM suite disagrees with frozen configuration")
    transformer = value["models"]["transformer"]
    if transformer is not None:
        for frozen_mode in MODES:
            for checkpoint_entry in transformer["modes"][frozen_mode]["checkpoints"].values():
                path_keys = {
                    "path": checkpoint_entry["path"],
                    "sha256": checkpoint_entry["sha256"],
                }
                _verify_frozen_path(path_keys)
    root = _path_below_repository(repository / value["dataset"]["root"], "dataset root", kind="directory")
    if precomputed_dataset_checksum(root) != value["dataset"]["checksum"]:
        raise ValueError("current dataset checksum does not match freeze")
    return copy.deepcopy(value)


def load_clean_model_suite(
    model_root,
    model_config,
    mode: str,
    expected_dataset_checksum: str,
) -> tuple[ModelSuite, dict]:
    """Load one exact clean LightGBM suite with feature/hash compatibility."""
    if mode not in MODES:
        raise ValueError("mode must be singles or doubles")
    root = _path_below_repository(model_root, "LightGBM model root", kind="directory")
    config_path = _path_below_repository(
        model_config, "LightGBM model config", kind="file"
    )
    _lightgbm_freeze(root, config_path, expected_dataset_checksum, "load-validation")
    config = _read_yaml_mapping(config_path, "LightGBM model config")
    metadata_path = _path_below_repository(
        root / "training-metadata.json", "LightGBM training metadata", kind="file"
    )
    metadata = _read_json_strict(metadata_path, "LightGBM training metadata")
    if metadata.get("schema_version") != LGBM_SCHEMA_VERSION:
        raise ValueError("LightGBM training metadata schema version mismatch")
    if metadata.get("dataset_checksum") != expected_dataset_checksum:
        raise ValueError("LightGBM suite dataset checksum does not match dataset")
    task_metadata = metadata.get("modes", {}).get(mode, {}).get("tasks", {})
    if set(task_metadata) != set(LGBM_TASKS):
        raise ValueError(f"LightGBM metadata is incomplete for {mode}")
    suite = ModelSuite.__new__(ModelSuite)
    suite.singles_or_doubles = mode
    suite.model_type = "lightgbm"
    hashes = {
        str(filename): details.get("sha256")
        for filename, details in metadata.get("models", {}).items()
    }
    if len(hashes) != 8 or any(
        not isinstance(digest, str) or len(digest) != 64
        for digest in hashes.values()
    ):
        raise ValueError("LightGBM metadata must contain complete eight-model hashes")
    for task in LGBM_TASKS:
        key = f"model.{task}-{mode}"
        if key not in config:
            raise ValueError(f"LightGBM config missing field: {key}")
        relative = Path(str(config[key]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"LightGBM config has unsafe model path: {key}")
        path = _path_below_repository(root / relative, key, kind="file")
        digest = _sha256_file(path)
        stored = metadata.get("models", {}).get(relative.as_posix(), {}).get("sha256")
        if stored != digest:
            raise ValueError(f"LightGBM model hash mismatch: {relative}")
        wrapper = LGBModel.load(str(path))
        feature_names = list(wrapper.bst.feature_name())
        payload = json.dumps(
            feature_names, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        feature_hash = hashlib.sha256(payload).hexdigest()
        if feature_hash != task_metadata[task].get("feature_names_sha256"):
            raise ValueError(f"LightGBM feature-name hash mismatch: {mode}/{task}")
        setattr(suite, f"model_{task}", wrapper)
    return suite, {
        "model_hashes": hashes,
        "model_config_sha256": _sha256_file(config_path),
        "model_training_metadata_sha256": _sha256_file(metadata_path),
    }


def load_transformer_for_evaluation(
    checkpoint,
    mode: str,
    expected_dataset_checksum: str,
    *,
    device,
    expected_seed: int | None = None,
):
    """Use the Task 8 safe CPU loader, bind identity, then move for inference."""
    path = _path_below_repository(checkpoint, "transformer checkpoint", kind="file")
    model, normalization, metadata = load_checkpoint(
        path, mode, expected_dataset_checksum
    )
    if expected_seed is not None and metadata["seed"] != expected_seed:
        raise ValueError("transformer checkpoint seed does not match requested seed")
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA device requested but CUDA is unavailable: {selected_device}")
    model.to(selected_device)
    model.eval()
    return model, normalization, metadata, _sha256_file(path)

"""Run transformer heads through the existing limb-use tactics."""

from __future__ import annotations

from collections.abc import Mapping
import numbers

import numpy as np
from numpy.typing import NDArray
import torch

from piu_annotate.formats.chart import ChartStruct
from piu_annotate.ml.featurizers import ChartStructFeaturizer
from piu_annotate.ml.predictor import run_prediction_pipeline
from piu_annotate.ml.tactics import Tactician
from piu_annotate.reasoning.reasoners import PatternReasoner

from .dataset import (
    NormalizationStats,
    chartstruct_to_sequence,
    collate_sequences,
)
from .model import LimbTransformer


_MIN_LEGACY_PIPELINE_ARROWS = 5


def _log_probabilities(
    logits: torch.Tensor, expected_shape: tuple[int, int, int], name: str
) -> NDArray:
    if not torch.is_tensor(logits):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(logits.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"{name} must have a floating dtype")
    if not torch.isfinite(logits).all():
        raise ValueError(f"{name} must contain only finite values")
    with torch.inference_mode():
        values = torch.log_softmax(logits.to(torch.float64), dim=-1)[0]
    return values.cpu().numpy().astype(np.float64, copy=True)


def _candidate_labels(limb_array, expected_length: int) -> NDArray:
    if isinstance(limb_array, str):
        values = np.asarray(list(limb_array))
    else:
        values = np.asarray(limb_array)
    if values.ndim != 1:
        raise ValueError("candidate limb array must be one-dimensional")
    if len(values) != expected_length:
        raise ValueError(
            f"candidate limb array length must be {expected_length}, got {len(values)}"
        )

    if values.dtype.kind in "US":
        parsed = []
        for value in values.tolist():
            if isinstance(value, bytes):
                try:
                    value = value.decode("ascii")
                except UnicodeDecodeError as error:
                    raise ValueError(
                        "candidate limb symbols must be l, r, or ?"
                    ) from error
            if value not in {"l", "r", "?"}:
                raise ValueError("candidate limb symbols must be l, r, or ?")
            parsed.append({"l": 0, "r": 1, "?": -1}[value])
        return np.asarray(parsed, dtype=np.int64)

    if values.dtype.kind == "O":
        parsed = []
        for value in values.tolist():
            if isinstance(value, bytes):
                try:
                    value = value.decode("ascii")
                except UnicodeDecodeError as error:
                    raise ValueError(
                        "candidate limb symbols must be l, r, or ?"
                    ) from error
            if isinstance(value, str):
                if value not in {"l", "r", "?"}:
                    raise ValueError("candidate limb symbols must be l, r, or ?")
                parsed.append({"l": 0, "r": 1, "?": -1}[value])
            elif isinstance(value, numbers.Integral) and not isinstance(value, bool):
                parsed.append(int(value))
            else:
                raise TypeError(
                    "candidate limb values must be integer labels or l/r/? symbols"
                )
        values = np.asarray(parsed, dtype=np.int64)
    elif values.dtype.kind in "iu":
        values = values.astype(np.int64, copy=False)
    else:
        raise TypeError("candidate limb values must have an integer dtype")

    if not np.isin(values, (-1, 0, 1)).all():
        raise ValueError("candidate limb values must be -1, 0, or 1")
    return np.asarray(values, dtype=np.int64)


class TransformerTactician(Tactician):
    """Supply cached transformer predictions to the legacy tactic methods."""

    def __init__(
        self,
        cs: ChartStruct,
        fcs: ChartStructFeaturizer,
        model,
        batch: Mapping[str, object],
        verbose: bool = False,
    ):
        super().__init__(cs, fcs, None, verbose=verbose)
        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping")
        padding_mask = batch.get("padding_mask")
        if not torch.is_tensor(padding_mask) or padding_mask.dtype != torch.bool:
            raise TypeError("batch padding_mask must be a bool torch.Tensor")
        expected_length = len(self.pred_coords)
        if tuple(padding_mask.shape) != (1, expected_length):
            raise ValueError(
                "batch padding_mask must have shape "
                f"{(1, expected_length)}"
            )
        if padding_mask.any():
            raise ValueError("single-chart adapter batch must not contain padding")

        self.model = model
        self.batch = batch
        self._padding_mask = padding_mask
        self._teacher_logp_by_candidate: dict[bytes, NDArray] = {}

        with torch.inference_mode():
            self._hidden = model.encode_chart(batch)
            unknown = torch.full(
                (1, expected_length),
                -1,
                dtype=torch.long,
                device=self._hidden.device,
            )
            output = model.heads_from_hidden(
                self._hidden, unknown, self._padding_mask
            )

        self._direct_logp = _log_probabilities(
            output.direct_logits,
            (1, expected_length, 2),
            "direct_logits",
        )
        transition_length = max(0, expected_length - 1)
        self._transition_logp = _log_probabilities(
            output.transition_logits,
            (1, transition_length, 2),
            "transition_logits",
        )
        self._teacher_logp_by_candidate[
            np.full(expected_length, -1, dtype=np.int64).tobytes()
        ] = _log_probabilities(
            output.teacher_logits,
            (1, expected_length, 2),
            "teacher_logits",
        )
        self.initial_predictions = np.argmax(self._direct_logp, axis=1).astype(
            np.int64, copy=False
        )
        self.initial_log_probabilities = self._direct_logp.copy()
        self.initial_probabilities = np.exp(self._direct_logp)

    def predict_arrow(self, logp: bool = False) -> NDArray:
        if logp:
            return self._direct_logp.copy()
        return self.initial_predictions.copy()

    def predict_arrowlimbs(self, limb_array: NDArray, logp: bool = False) -> NDArray:
        candidate = _candidate_labels(limb_array, len(self.pred_coords))
        key = candidate.tobytes()
        if key not in self._teacher_logp_by_candidate:
            labels = torch.from_numpy(candidate.copy()).unsqueeze(0).to(
                device=self._hidden.device
            )
            with torch.inference_mode():
                logits = self.model.teacher_logits_from_hidden(
                    self._hidden, labels, self._padding_mask
                )
            self._teacher_logp_by_candidate[key] = _log_probabilities(
                logits,
                (1, len(self.pred_coords), 2),
                "teacher_logits",
            )
        probabilities = self._teacher_logp_by_candidate[key]
        if logp:
            return probabilities.copy()
        return np.argmax(probabilities, axis=1).astype(np.int64, copy=False)

    def _transition_with_boundary(self, *, previous: bool, logp: bool) -> NDArray:
        length = len(self.pred_coords)
        if logp:
            output = np.empty((length, 2), dtype=np.float64)
            boundary = 0 if previous else length - 1
            output[boundary] = (0.0, -np.inf)
            if previous:
                output[1:] = self._transition_logp
            else:
                output[:-1] = self._transition_logp
            return output

        transitions = np.argmax(self._transition_logp, axis=1).astype(
            np.int64, copy=False
        )
        if previous:
            return np.concatenate((np.zeros(1, dtype=np.int64), transitions))
        return np.concatenate((transitions, np.zeros(1, dtype=np.int64)))

    def predict_matchnext(self, logp: bool = False) -> NDArray:
        return self._transition_with_boundary(previous=False, logp=logp)

    def predict_matchprev(self, logp: bool = False) -> NDArray:
        return self._transition_with_boundary(previous=True, logp=logp)


def _model_device_and_dtype(model: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    state = list(model.parameters()) + list(model.buffers())
    if not state:
        raise ValueError("model must contain parameters or buffers")
    devices = {tensor.device for tensor in state}
    if len(devices) != 1:
        raise ValueError("all model parameters and buffers must share one device")
    floating_dtypes = {tensor.dtype for tensor in state if tensor.dtype.is_floating_point}
    if len(floating_dtypes) != 1:
        raise ValueError("all floating model parameters and buffers must share one dtype")
    if not floating_dtypes:
        raise ValueError("model must contain floating parameters or buffers")
    return next(iter(devices)), next(iter(floating_dtypes))


def predict_with_transformer(
    cs: ChartStruct,
    model: LimbTransformer,
    normalization: NormalizationStats,
    verbose: bool = False,
):
    """Predict through the unchanged reasoner/tactic pipeline using a transformer."""
    if not isinstance(cs, ChartStruct):
        raise TypeError("cs must be a ChartStruct")
    if not isinstance(model, LimbTransformer):
        raise TypeError("model must be a LimbTransformer")
    if not isinstance(normalization, NormalizationStats):
        raise TypeError("normalization must be a NormalizationStats")
    chart_mode = cs.singles_or_doubles()
    model_mode = getattr(getattr(model, "config", None), "mode", None)
    if model_mode not in {"singles", "doubles"}:
        raise ValueError("model config mode must be singles or doubles")
    if model_mode != chart_mode:
        raise ValueError(
            f"model mode {model_mode!r} does not match chart mode {chart_mode!r}"
        )
    prediction_count = len(cs.get_prediction_coordinates())
    if prediction_count < _MIN_LEGACY_PIPELINE_ARROWS:
        raise ValueError(
            "legacy prediction pipeline requires at least "
            f"{_MIN_LEGACY_PIPELINE_ARROWS} prediction coordinates for its "
            f"fixed beam width; got {prediction_count}. Use TransformerTactician "
            "head methods directly for shorter charts."
        )

    device, floating_dtype = _model_device_and_dtype(model)
    chart_id = cs.source_file or "in-memory-chart"
    sequence = chartstruct_to_sequence(chart_id, cs)
    cpu_batch = collate_sequences([sequence], normalization)
    batch = {
        name: (
            value.to(
                device=device,
                dtype=floating_dtype if value.dtype.is_floating_point else None,
            )
            if torch.is_tensor(value)
            else value
        )
        for name, value in cpu_batch.items()
    }

    fcs = ChartStructFeaturizer(cs)
    reasoner = PatternReasoner(cs, verbose=verbose)
    module_training_states = [
        (module, module.training) for module in model.modules()
    ]
    model.eval()
    try:
        with torch.inference_mode():
            tactics = TransformerTactician(
                cs, fcs, model, batch, verbose=verbose
            )
            return run_prediction_pipeline(
                cs, fcs, reasoner, tactics, verbose=verbose
            )
    finally:
        for module, training in module_training_states:
            module.training = training


__all__ = ["TransformerTactician", "predict_with_transformer"]

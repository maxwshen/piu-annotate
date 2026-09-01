"""Deterministic optimization and portable checkpoints for limb transformers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager, nullcontext
import csv
import ctypes
import errno
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import math
import numbers
import os
from pathlib import Path
import random
import secrets
import shutil
import stat
import time

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import CONTINUOUS_FEATURES, NormalizationStats
from .model import (
    LimbTransformer,
    LimbTransformerConfig,
    LimbTransformerOutput,
)


# PyTorch requires this setting to make CUDA >= 10.2 cuBLAS operations
# compatible with deterministic algorithms.  Set it while importing the
# training subsystem, before a CLI or test initializes a CUDA context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

CHECKPOINT_SCHEMA_VERSION = "limbuse-transformer-checkpoint-v1"
SCHEDULE_PLAN_SCHEMA_VERSION = "limbuse-transformer-schedule-plan-v1"
EPOCH_TRANSACTION_SCHEMA_VERSION = "limbuse-transformer-epoch-transaction-v1"
_EPOCH_TRANSACTION_NAME = ".epoch-transaction"
_EPOCH_GARBAGE_PREFIX = ".epoch-transaction.garbage-"
_EPOCH_ARTIFACTS = ("history.csv", "best.pt", "last.pt")
_RMTREE_AVOIDS_SYMLINK_ATTACKS = bool(shutil.rmtree.avoids_symlink_attacks)


@dataclass(frozen=True)
class TrainingConfig:
    """Serializable optimization configuration frozen before test evaluation."""

    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    max_batch_tokens: int = 8192
    warmup_fraction: float = 0.05
    max_epochs: int = 50
    patience: int = 7
    grad_clip: float = 1.0
    teacher_loss_weight: float = 1.0
    direct_loss_weight: float = 0.5
    transition_loss_weight: float = 0.25

    def __post_init__(self) -> None:
        for name in ("max_batch_tokens", "max_epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")

        real_fields = (
            "learning_rate",
            "weight_decay",
            "warmup_fraction",
            "grad_clip",
            "teacher_loss_weight",
            "direct_loss_weight",
            "transition_loss_weight",
        )
        for name in real_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(f"{name} must be a real number")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in [0, 1)")
        if self.grad_clip <= 0:
            raise ValueError("grad_clip must be positive")
        for name in (
            "teacher_loss_weight",
            "direct_loss_weight",
            "transition_loss_weight",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values) -> "TrainingConfig":
        if not isinstance(values, dict):
            raise TypeError("training config must be a dictionary")
        return cls(**values)


@dataclass(frozen=True)
class LossBreakdown:
    """Mean differentiable objectives plus their aggregation support."""

    teacher: torch.Tensor
    direct: torch.Tensor
    transition: torch.Tensor
    total: torch.Tensor
    teacher_count: int
    direct_count: int
    transition_count: int
    teacher_correct: int
    direct_correct: int
    transition_correct: int


@dataclass(frozen=True)
class EpochMetrics:
    """Count-weighted epoch metrics and work/timing counters."""

    teacher_nll: float
    direct_nll: float
    transition_nll: float
    total_nll: float
    teacher_accuracy: float
    direct_accuracy: float
    transition_accuracy: float
    teacher_count: int
    direct_count: int
    transition_count: int
    examples: int
    tokens: int
    batches: int
    updates: int
    skipped_batches: int
    seconds: float

    @property
    def arrow_accuracy(self) -> float:
        """Teacher-head arrow accuracy used for human-readable diagnostics."""

        return self.teacher_accuracy

    def to_dict(self) -> dict[str, int | float]:
        values = asdict(self)
        values["arrow_accuracy"] = self.arrow_accuracy
        return values

    def __getitem__(self, key: str):
        return self.to_dict()[key]


def _validate_logits(name: str, logits: torch.Tensor, shape: tuple[int, ...]) -> None:
    if not torch.is_tensor(logits):
        raise TypeError(f"{name} must be a torch.Tensor")
    if logits.shape != (*shape, 2):
        raise ValueError(f"{name} must have shape {(*shape, 2)}")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"{name} must have a floating dtype")


def compute_losses(
    output: LimbTransformerOutput,
    labels: torch.Tensor,
    label_mask: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
    config: TrainingConfig | None = None,
) -> LossBreakdown:
    """Compute masked mean losses; unknown and padded positions never contribute.

    Transition class 1 means equal adjacent labels and class 0 means alternating
    labels.  An all-unknown batch returns a differentiable zero so callers may
    inspect gradients, while the training loop skips its optimizer update.
    """

    if not isinstance(output, LimbTransformerOutput):
        raise TypeError("output must be a LimbTransformerOutput")
    if not torch.is_tensor(labels) or labels.ndim != 2:
        raise ValueError("labels must have shape (batch, length)")
    if labels.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        raise TypeError("labels must have an integer dtype")
    if not torch.is_tensor(label_mask) or label_mask.shape != labels.shape:
        raise ValueError("label_mask must match labels shape")
    if label_mask.dtype != torch.bool:
        raise TypeError("label_mask must have bool dtype")
    if padding_mask is None:
        padding_mask = torch.zeros_like(label_mask)
    if not torch.is_tensor(padding_mask) or padding_mask.shape != labels.shape:
        raise ValueError("padding_mask must match labels shape")
    if padding_mask.dtype != torch.bool:
        raise TypeError("padding_mask must have bool dtype")
    if labels.device != label_mask.device or labels.device != padding_mask.device:
        raise ValueError("labels and masks must share a device")

    batch_size, length = labels.shape
    _validate_logits("teacher_logits", output.teacher_logits, (batch_size, length))
    _validate_logits("direct_logits", output.direct_logits, (batch_size, length))
    _validate_logits(
        "transition_logits",
        output.transition_logits,
        (batch_size, max(length - 1, 0)),
    )
    logits = (
        output.teacher_logits,
        output.direct_logits,
        output.transition_logits,
    )
    if any(item.device != labels.device for item in logits):
        raise ValueError("outputs, labels, and masks must share a device")

    known_real = label_mask & ~padding_mask
    bad = known_real & ~((labels == 0) | (labels == 1))
    if bad.any():
        index = tuple(int(value) for value in bad.nonzero()[0].tolist())
        raise ValueError(
            f"known label at index {index} must be 0 (left) or 1 (right)"
        )
    safe_labels = labels.to(torch.long)
    def absent_objective() -> torch.Tensor:
        # Deliberately independent of every logit.  It remains differentiable
        # for direct callers, while train_epoch skips zero-target batches before
        # backward so this leaf is never used for an optimizer update.
        return torch.zeros(
            (),
            dtype=output.teacher_logits.dtype,
            device=output.teacher_logits.device,
            requires_grad=True,
        )

    target_count = int(known_real.sum().item())
    if target_count:
        targets = safe_labels[known_real]
        teacher = F.cross_entropy(output.teacher_logits[known_real], targets)
        direct = F.cross_entropy(output.direct_logits[known_real], targets)
        teacher_correct = int(
            (output.teacher_logits[known_real].argmax(dim=-1) == targets).sum().item()
        )
        direct_correct = int(
            (output.direct_logits[known_real].argmax(dim=-1) == targets).sum().item()
        )
    else:
        teacher = absent_objective()
        direct = absent_objective()
        teacher_correct = 0
        direct_correct = 0

    transition_mask = known_real[:, :-1] & known_real[:, 1:]
    transition_count = int(transition_mask.sum().item())
    if transition_count:
        transition_targets = (
            safe_labels[:, :-1] == safe_labels[:, 1:]
        ).to(torch.long)[transition_mask]
        selected = output.transition_logits[transition_mask]
        transition = F.cross_entropy(selected, transition_targets)
        transition_correct = int(
            (selected.argmax(dim=-1) == transition_targets).sum().item()
        )
    else:
        transition = absent_objective()
        transition_correct = 0

    selected_config = config if config is not None else TrainingConfig()
    if not isinstance(selected_config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    total = (
        selected_config.teacher_loss_weight * teacher
        + selected_config.direct_loss_weight * direct
        + selected_config.transition_loss_weight * transition
    )
    return LossBreakdown(
        teacher=teacher,
        direct=direct,
        transition=transition,
        total=total,
        teacher_count=target_count,
        direct_count=target_count,
        transition_count=transition_count,
        teacher_correct=teacher_correct,
        direct_correct=direct_correct,
        transition_correct=transition_correct,
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_updates: int,
    warmup_fraction: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Return the step-after-update linear-warmup/cosine scheduler.

    ``lambda(0)`` is the multiplier used by optimizer update one.  After every
    successful optimizer update, callers invoke ``scheduler.step()`` exactly
    once.  Thus ``last_epoch == total_updates`` and the post-training learning
    rate is zero.  A positive fractional warmup always occupies at least one
    update and otherwise uses ``floor(total_updates * warmup_fraction)``.
    """

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    if isinstance(total_updates, bool) or not isinstance(total_updates, int):
        raise TypeError("total_updates must be an integer")
    if total_updates < 0:
        raise ValueError("total_updates must be nonnegative")
    if isinstance(warmup_fraction, bool) or not isinstance(
        warmup_fraction, numbers.Real
    ):
        raise TypeError("warmup_fraction must be a real number")
    warmup_fraction = float(warmup_fraction)
    if not math.isfinite(warmup_fraction) or not 0 <= warmup_fraction < 1:
        raise ValueError("warmup_fraction must be finite and in [0, 1)")
    warmup_updates = (
        max(1, int(total_updates * warmup_fraction)) if warmup_fraction else 0
    )
    decay_updates = total_updates - warmup_updates

    def multiplier(update_index: int) -> float:
        if total_updates == 0:
            return 0.0
        if update_index >= total_updates:
            return 0.0
        if update_index < warmup_updates:
            return (update_index + 1) / warmup_updates
        if decay_updates <= 1:
            return 1.0
        progress = (update_index - warmup_updates) / decay_updates
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _schedule_hash(plan_without_hash: dict) -> str:
    encoded = json.dumps(
        plan_without_hash,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated_schedule_plan(plan) -> dict:
    if not isinstance(plan, dict):
        raise ValueError("schedule plan must be a dictionary")
    required = {
        "schema_version",
        "loader_kind",
        "max_epochs",
        "planned_epochs",
        "smoke_batches",
        "smoke_semantics",
        "epochs",
        "total_updates",
        "plan_hash",
    }
    if set(plan) != required:
        raise ValueError("schedule plan has an invalid top-level schema")
    if plan["schema_version"] != SCHEDULE_PLAN_SCHEMA_VERSION:
        raise ValueError("schedule plan schema is incompatible")
    without_hash = {key: value for key, value in plan.items() if key != "plan_hash"}
    if plan["plan_hash"] != _schedule_hash(without_hash):
        raise ValueError("schedule plan hash mismatch")
    for name in ("max_epochs", "planned_epochs", "total_updates"):
        value = plan[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"schedule plan {name} must be a nonnegative integer")
    if plan["max_epochs"] <= 0:
        raise ValueError("schedule plan max_epochs must be positive")
    if plan["loader_kind"] not in {"indexed", "prebatched", "standalone"}:
        raise ValueError("schedule plan loader_kind is invalid")
    if plan["smoke_semantics"] != "one_capped_epoch_per_run":
        raise ValueError("schedule plan smoke semantics are invalid")
    _validated_smoke_batches(plan["smoke_batches"])
    if plan["smoke_batches"] is None:
        pass
    if not isinstance(plan["epochs"], list):
        raise ValueError("schedule plan epochs must be a list")
    updates = 0
    for expected_epoch, epoch in enumerate(plan["epochs"]):
        if not isinstance(epoch, dict) or set(epoch) != {
            "epoch",
            "batch_count",
            "update_count",
            "batches",
        }:
            raise ValueError("schedule plan epoch row has an invalid schema")
        if epoch["epoch"] != expected_epoch:
            raise ValueError("schedule plan epochs must be contiguous from zero")
        if not isinstance(epoch["batches"], list):
            raise ValueError("schedule plan epoch batches must be a list")
        for name in ("batch_count", "update_count"):
            if (
                isinstance(epoch[name], bool)
                or not isinstance(epoch[name], int)
                or epoch[name] < 0
            ):
                raise ValueError(f"schedule plan epoch {name} is invalid")
        if epoch["batch_count"] != len(epoch["batches"]):
            raise ValueError("schedule plan batch_count does not match batches")
        update_count = sum(
            int(batch.get("has_known_target") is True) for batch in epoch["batches"]
        )
        if epoch["update_count"] != update_count:
            raise ValueError("schedule plan update_count does not match batches")
        for batch in epoch["batches"]:
            if (
                not isinstance(batch, dict)
                or set(batch) != {"indices", "has_known_target"}
                or not isinstance(batch["indices"], list)
                or not batch["indices"]
                or any(
                    isinstance(index, bool) or not isinstance(index, int) or index < 0
                    for index in batch["indices"]
                )
                or not isinstance(batch["has_known_target"], bool)
            ):
                raise ValueError("schedule plan batch has an invalid schema")
        updates += update_count
    if plan["loader_kind"] == "standalone":
        if plan["epochs"] or plan["planned_epochs"] != 0:
            raise ValueError("standalone schedule plans must not contain epochs")
    elif plan["planned_epochs"] != len(plan["epochs"]):
        raise ValueError("schedule plan planned_epochs does not match epochs")
    elif plan["smoke_batches"] is None and plan["planned_epochs"] != plan["max_epochs"]:
        raise ValueError("full schedule plan must cover max_epochs")
    elif plan["smoke_batches"] is not None and plan["planned_epochs"] != 1:
        raise ValueError("smoke schedule plan must contain exactly one epoch")
    if plan["loader_kind"] != "standalone" and plan["total_updates"] != updates:
        raise ValueError("schedule plan total_updates does not match epochs")
    return plan


def _item_has_known_target(item) -> bool:
    if isinstance(item, dict):
        if "label_mask" not in item:
            raise KeyError("schedule planning batch is missing label_mask")
        label_mask = item["label_mask"]
        padding_mask = item.get("padding_mask")
        known = torch.as_tensor(label_mask, dtype=torch.bool)
        if padding_mask is not None:
            known = known & ~torch.as_tensor(padding_mask, dtype=torch.bool)
        return bool(known.any().item())
    if not hasattr(item, "label_mask"):
        raise TypeError("schedule planning items must expose label_mask")
    return bool(np.asarray(item.label_mask, dtype=np.bool_).any())


def build_schedule_plan(
    data_loader,
    *,
    max_epochs: int,
    smoke_batches: int | None,
) -> dict:
    """Materialize deterministic batch/update counts for the entire run.

    For a DataLoader this records the exact batch-sampler index lists after
    ``set_epoch`` and determines whether each planned batch has at least one
    known target without collating it.  Smoke mode plans one capped epoch.
    The sampler's incoming epoch is restored before returning.
    """

    if isinstance(max_epochs, bool) or not isinstance(max_epochs, int):
        raise TypeError("max_epochs must be an integer")
    if max_epochs <= 0:
        raise ValueError("max_epochs must be positive")
    cap = _validated_smoke_batches(smoke_batches)
    planned_epoch_count = 1 if cap is not None else max_epochs
    batch_sampler = getattr(data_loader, "batch_sampler", None)
    dataset = getattr(data_loader, "dataset", None)
    sampler_epoch = getattr(batch_sampler, "epoch", None)
    epochs = []
    known_cache: dict[int, bool] = {}
    try:
        for epoch in range(planned_epoch_count):
            if batch_sampler is not None and dataset is not None:
                setter = getattr(batch_sampler, "set_epoch", None)
                if callable(setter):
                    setter(epoch)
                iterator = iter(batch_sampler)
                if cap is not None:
                    iterator = itertools.islice(iterator, cap)
                planned_batches = []
                for raw_indices in iterator:
                    indices = [int(index) for index in raw_indices]
                    if not indices:
                        raise ValueError("schedule plan contains an empty batch")
                    known = False
                    for index in indices:
                        if index < 0 or index >= len(dataset):
                            raise ValueError("schedule plan batch index is out of range")
                        if index not in known_cache:
                            known_cache[index] = _item_has_known_target(dataset[index])
                        known = known or known_cache[index]
                    planned_batches.append(
                        {"indices": indices, "has_known_target": bool(known)}
                    )
                loader_kind = "indexed"
            else:
                try:
                    count = len(data_loader)
                except TypeError as error:
                    raise TypeError(
                        "schedule planning requires an indexed DataLoader or sized prebatched loader"
                    ) from error
                limit = min(count, cap) if cap is not None else count
                planned_batches = []
                for index in range(limit):
                    batch = data_loader[index]
                    planned_batches.append(
                        {
                            "indices": [index],
                            "has_known_target": _item_has_known_target(batch),
                        }
                    )
                loader_kind = "prebatched"
            epochs.append(
                {
                    "epoch": epoch,
                    "batch_count": len(planned_batches),
                    "update_count": sum(
                        int(batch["has_known_target"]) for batch in planned_batches
                    ),
                    "batches": planned_batches,
                }
            )
    finally:
        if sampler_epoch is not None and batch_sampler is not None:
            setter = getattr(batch_sampler, "set_epoch", None)
            if callable(setter):
                setter(sampler_epoch)
    plan = {
        "schema_version": SCHEDULE_PLAN_SCHEMA_VERSION,
        "loader_kind": loader_kind,
        "max_epochs": max_epochs,
        "planned_epochs": planned_epoch_count,
        "smoke_batches": cap,
        "smoke_semantics": "one_capped_epoch_per_run",
        "epochs": epochs,
        "total_updates": sum(epoch["update_count"] for epoch in epochs),
    }
    plan["plan_hash"] = _schedule_hash(plan)
    return _validated_schedule_plan(plan)


def _validated_smoke_batches(smoke_batches: int | None) -> int | None:
    if smoke_batches is None:
        return None
    if isinstance(smoke_batches, bool) or not isinstance(smoke_batches, int):
        raise TypeError("smoke_batches must be an integer or None")
    if smoke_batches <= 0:
        raise ValueError("smoke_batches must be positive")
    return smoke_batches


def _device(value) -> torch.device:
    try:
        selected = torch.device(value)
    except (TypeError, RuntimeError) as error:
        raise ValueError(f"invalid device: {value!r}") from error
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is not available")
    return selected


def _move_batch(batch, device: torch.device) -> dict:
    if not isinstance(batch, dict):
        try:
            batch = dict(batch)
        except (TypeError, ValueError) as error:
            raise TypeError("each batch must be a mapping") from error
    return {
        name: value.to(device, non_blocking=device.type == "cuda")
        if torch.is_tensor(value)
        else value
        for name, value in batch.items()
    }


class _MetricAccumulator:
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.nll_sums = {"teacher": 0.0, "direct": 0.0, "transition": 0.0}
        self.counts = {"teacher": 0, "direct": 0, "transition": 0}
        self.correct = {"teacher": 0, "direct": 0, "transition": 0}
        self.examples = 0
        self.tokens = 0
        self.batches = 0
        self.updates = 0
        self.skipped_batches = 0

    def add_batch(self, losses: LossBreakdown, batch: dict) -> None:
        for name in ("teacher", "direct", "transition"):
            count = getattr(losses, f"{name}_count")
            self.nll_sums[name] += float(getattr(losses, name).detach().item()) * count
            self.counts[name] += count
            self.correct[name] += getattr(losses, f"{name}_correct")
        labels = batch["labels"]
        padding_mask = batch["padding_mask"]
        self.examples += int(labels.shape[0])
        self.tokens += int((~padding_mask).sum().item())
        self.batches += 1

    @staticmethod
    def _ratio(numerator: float | int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0

    def finish(self, seconds: float) -> EpochMetrics:
        teacher = self._ratio(self.nll_sums["teacher"], self.counts["teacher"])
        direct = self._ratio(self.nll_sums["direct"], self.counts["direct"])
        transition = self._ratio(
            self.nll_sums["transition"], self.counts["transition"]
        )
        total = (
            self.config.teacher_loss_weight * teacher
            + self.config.direct_loss_weight * direct
            + self.config.transition_loss_weight * transition
        )
        return EpochMetrics(
            teacher_nll=teacher,
            direct_nll=direct,
            transition_nll=transition,
            total_nll=total,
            teacher_accuracy=self._ratio(
                self.correct["teacher"], self.counts["teacher"]
            ),
            direct_accuracy=self._ratio(
                self.correct["direct"], self.counts["direct"]
            ),
            transition_accuracy=self._ratio(
                self.correct["transition"], self.counts["transition"]
            ),
            teacher_count=self.counts["teacher"],
            direct_count=self.counts["direct"],
            transition_count=self.counts["transition"],
            examples=self.examples,
            tokens=self.tokens,
            batches=self.batches,
            updates=self.updates,
            skipped_batches=self.skipped_batches,
            seconds=float(seconds),
        )


def _autocast(device: torch.device):
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


def _losses_for_batch(
    model: torch.nn.Module,
    batch: dict,
    config: TrainingConfig,
) -> LossBreakdown:
    required = ("labels", "label_mask", "padding_mask")
    missing = [name for name in required if name not in batch]
    if missing:
        raise KeyError(f"batch is missing required field: {missing[0]}")
    labels = batch["labels"]
    label_mask = batch["label_mask"]
    padding_mask = batch["padding_mask"]
    if (
        not torch.is_tensor(labels)
        or not torch.is_tensor(label_mask)
        or not torch.is_tensor(padding_mask)
        or labels.shape != label_mask.shape
        or labels.shape != padding_mask.shape
    ):
        raise ValueError("labels, label_mask, and padding_mask must share a shape")
    if label_mask.dtype != torch.bool or padding_mask.dtype != torch.bool:
        raise TypeError("label_mask and padding_mask must have bool dtype")
    known_real = label_mask & ~padding_mask
    context_labels = torch.where(
        known_real,
        labels.to(torch.long),
        torch.full_like(labels, -1, dtype=torch.long),
    )
    output = model(batch, context_labels)
    losses = compute_losses(
        output,
        batch["labels"],
        batch["label_mask"],
        batch["padding_mask"],
        config,
    )
    if not torch.isfinite(losses.total):
        raise FloatingPointError("nonfinite total loss")
    return losses


def train_epoch(
    model: torch.nn.Module,
    data_loader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device,
    config: TrainingConfig | None = None,
    *,
    smoke_batches: int | None = None,
) -> EpochMetrics:
    """Train one epoch, skipping all-unknown batches without scheduler drift."""

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch module")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer")
    selected_config = config if config is not None else TrainingConfig()
    if not isinstance(selected_config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    cap = _validated_smoke_batches(smoke_batches)
    selected_device = _device(device)
    model.to(selected_device)
    model.train()
    metrics = _MetricAccumulator(selected_config)
    started = time.perf_counter()
    batches = itertools.islice(data_loader, cap) if cap is not None else data_loader
    for cpu_batch in batches:
        batch = _move_batch(cpu_batch, selected_device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(selected_device):
            losses = _losses_for_batch(model, batch, selected_config)
        metrics.add_batch(losses, batch)
        if losses.teacher_count == 0:
            metrics.skipped_batches += 1
            continue
        losses.total.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"nonfinite gradient for parameter {name}")
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), selected_config.grad_clip
        )
        if not torch.isfinite(norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("nonfinite global gradient norm")
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        metrics.updates += 1
    return metrics.finish(time.perf_counter() - started)


def evaluate_epoch(
    model: torch.nn.Module,
    data_loader,
    device,
    config: TrainingConfig | None = None,
    *,
    smoke_batches: int | None = None,
) -> EpochMetrics:
    """Evaluate with inference mode and count-weighted objective aggregation."""

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch module")
    selected_config = config if config is not None else TrainingConfig()
    if not isinstance(selected_config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    cap = _validated_smoke_batches(smoke_batches)
    selected_device = _device(device)
    model.to(selected_device)
    model.eval()
    metrics = _MetricAccumulator(selected_config)
    started = time.perf_counter()
    with torch.inference_mode():
        batches = itertools.islice(data_loader, cap) if cap is not None else data_loader
        for cpu_batch in batches:
            batch = _move_batch(cpu_batch, selected_device)
            with _autocast(selected_device):
                losses = _losses_for_batch(model, batch, selected_config)
            metrics.add_batch(losses, batch)
    return metrics.finish(time.perf_counter() - started)


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _versions() -> dict[str, str]:
    return {
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda) if torch.version.cuda is not None else "none",
        "numpy": str(np.__version__),
        "piu_annotate": _package_version("piu_annotate"),
    }


def capture_rng_states() -> dict:
    """Capture portable Python, NumPy, Torch, and CUDA random states."""

    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(numpy_state[0]),
            "keys": [int(value) for value in numpy_state[1].tolist()],
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state().cpu(),
        "cuda": [state.cpu() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def restore_rng_states(states) -> None:
    """Restore random states captured by :func:`capture_rng_states`."""

    if not isinstance(states, dict):
        raise ValueError("checkpoint RNG states must be a dictionary")
    try:
        random.setstate(tuple(states["python"]))
        numpy_state = states["numpy"]
        np.random.set_state(
            (
                numpy_state["bit_generator"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        )
        torch.set_rng_state(states["torch"].to(dtype=torch.uint8, device="cpu"))
        cuda_states = states["cuda"]
        if cuda_states:
            if not torch.cuda.is_available():
                raise ValueError("checkpoint contains CUDA RNG states but CUDA is unavailable")
            if len(cuda_states) != torch.cuda.device_count():
                raise ValueError("checkpoint CUDA RNG state count does not match this host")
            torch.cuda.set_rng_state_all(
                [state.to(dtype=torch.uint8, device="cpu") for state in cuda_states]
            )
    except (KeyError, TypeError, RuntimeError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith("checkpoint"):
            raise
        raise ValueError("checkpoint RNG states are malformed") from error


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"checkpoint state contains unsupported value: {type(value).__name__}")


def _normalization_dict(stats: NormalizationStats) -> dict[str, list[float]]:
    if not isinstance(stats, NormalizationStats):
        raise TypeError("normalization_stats must be NormalizationStats")
    values = stats.to_dict()
    if len(stats.mean) != len(CONTINUOUS_FEATURES) or len(stats.std) != len(
        CONTINUOUS_FEATURES
    ):
        raise ValueError("normalization statistics have the wrong feature count")
    if any(not math.isfinite(value) for value in (*stats.mean, *stats.std)) or any(
        value <= 0 for value in stats.std
    ):
        raise ValueError("normalization statistics must be finite with positive std")
    return values


@contextmanager
def _checkpoint_lock(path: Path):
    lock_path = path.with_name(f".{path.name}.lock")
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o644)
    except OSError as error:
        raise RuntimeError(f"could not open checkpoint lock: {lock_path}") from error
    with os.fdopen(descriptor, "r+b") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RuntimeError(
                    f"checkpoint write already in progress: {path}"
                ) from error
            raise
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _owned_unlink(path: Path, identity: tuple[int, int]) -> None:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if (current.st_dev, current.st_ino) != identity or not stat.S_ISREG(
        current.st_mode
    ):
        raise RuntimeError(f"owned checkpoint temporary path changed: {path}")
    path.unlink()


def _atomic_torch_save(payload: dict, requested_path) -> Path:
    requested = Path(requested_path)
    try:
        parent = requested.parent.resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"checkpoint parent directory does not exist: {requested.parent}"
        ) from error
    if not parent.is_dir():
        raise ValueError(f"checkpoint parent is not a directory: {parent}")
    path = parent / requested.name
    with _checkpoint_lock(path):
        if path.is_symlink():
            raise ValueError(f"checkpoint target must not be a symbolic link: {path}")
        if path.exists() and not path.is_file():
            raise ValueError(f"checkpoint target must be a regular file: {path}")

        temporary = path.with_name(
            f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}"
        )
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(temporary, flags, 0o600)
        file_stat = os.fstat(descriptor)
        identity = (file_stat.st_dev, file_stat.st_ino)
        installed = False
        try:
            with os.fdopen(descriptor, "w+b") as checkpoint_file:
                torch.save(payload, checkpoint_file)
                checkpoint_file.flush()
                os.fsync(checkpoint_file.fileno())
            if path.is_symlink():
                raise ValueError(
                    f"checkpoint target became a symbolic link: {path}"
                )
            os.replace(temporary, path)
            installed = True
            directory_flags = os.O_RDONLY
            if hasattr(os, "O_DIRECTORY"):
                directory_flags |= os.O_DIRECTORY
            if hasattr(os, "O_NOFOLLOW"):
                directory_flags |= os.O_NOFOLLOW
            directory_fd = os.open(parent, directory_flags)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except BaseException:
            if not installed:
                _owned_unlink(temporary, identity)
            raise
    return path


def _standalone_schedule_plan(
    training_config: TrainingConfig,
    global_step: int,
    smoke_batches: int | None,
) -> dict:
    plan = {
        "schema_version": SCHEDULE_PLAN_SCHEMA_VERSION,
        "loader_kind": "standalone",
        "max_epochs": training_config.max_epochs,
        "planned_epochs": 0,
        "smoke_batches": smoke_batches,
        "smoke_semantics": "one_capped_epoch_per_run",
        "epochs": [],
        "total_updates": global_step,
    }
    plan["plan_hash"] = _schedule_hash(plan)
    return _validated_schedule_plan(plan)


def save_checkpoint(
    path,
    model: LimbTransformer,
    normalization_stats: NormalizationStats,
    dataset_checksum: str,
    seed: int,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    training_config: TrainingConfig | None = None,
    epoch: int = 0,
    global_step: int = 0,
    best_teacher_nll: float = math.inf,
    stale_epochs: int = 0,
    history: list[dict] | None = None,
    rng_states: dict | None = None,
    schedule_plan: dict | None = None,
    smoke_batches: int | None = None,
) -> dict:
    """Atomically save a portable inference and exact-resume checkpoint."""

    if not isinstance(model, LimbTransformer):
        raise TypeError("model must be a LimbTransformer")
    if not isinstance(dataset_checksum, str) or not dataset_checksum:
        raise ValueError("dataset_checksum must be a non-empty string")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    for name, value in (
        ("epoch", epoch),
        ("global_step", global_step),
        ("stale_epochs", stale_epochs),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
    if isinstance(best_teacher_nll, bool) or not isinstance(
        best_teacher_nll, numbers.Real
    ):
        raise TypeError("best_teacher_nll must be a real number")
    if math.isnan(float(best_teacher_nll)):
        raise ValueError("best_teacher_nll must not be NaN")
    selected_config = training_config if training_config is not None else TrainingConfig()
    if not isinstance(selected_config, TrainingConfig):
        raise TypeError("training_config must be a TrainingConfig")
    cap = _validated_smoke_batches(smoke_batches)
    selected_plan = (
        _standalone_schedule_plan(selected_config, global_step, cap)
        if schedule_plan is None
        else _validated_schedule_plan(schedule_plan)
    )
    if selected_plan["smoke_batches"] != cap:
        raise ValueError("schedule plan smoke_batches does not match checkpoint")
    selected_history = [] if history is None else history
    if not isinstance(selected_history, list) or any(
        not isinstance(row, dict) for row in selected_history
    ):
        raise TypeError("history must be a list of dictionaries")

    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_config": asdict(model.config),
        "model_state": _cpu_tree(model.state_dict()),
        "optimizer_state": _cpu_tree(optimizer.state_dict())
        if optimizer is not None
        else None,
        "scheduler_state": _cpu_tree(scheduler.state_dict())
        if scheduler is not None
        else None,
        "normalization_stats": _normalization_dict(normalization_stats),
        "mode": model.config.mode,
        "seed": seed,
        "dataset_checksum": dataset_checksum,
        "epoch": epoch,
        "global_step": global_step,
        "best_teacher_nll": float(best_teacher_nll),
        "stale_epochs": stale_epochs,
        "history": _cpu_tree(selected_history),
        "rng_states": _cpu_tree(
            capture_rng_states() if rng_states is None else rng_states
        ),
        "training_config": selected_config.to_dict(),
        "schedule_plan": _cpu_tree(selected_plan),
        "schedule_plan_hash": selected_plan["plan_hash"],
        "total_updates": selected_plan["total_updates"],
        "smoke_batches": cap,
        "model_parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "versions": _versions(),
    }
    _validate_checkpoint_payload(payload, model.config.mode, dataset_checksum)
    _validate_model_state_structure(model, payload)
    if payload["optimizer_state"] is not None:
        _validate_optimizer_scheduler_compatibility(
            model, payload, selected_config
        )
    _atomic_torch_save(payload, path)
    return {key: value for key, value in payload.items() if key != "model_state"}


def _safe_torch_load(path) -> dict:
    requested = Path(path)
    try:
        parent = requested.parent.resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"checkpoint does not exist: {requested}") from error
    canonical = parent / requested.name
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(canonical, flags)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"checkpoint does not exist: {canonical}") from error
    except OSError as error:
        raise ValueError(f"checkpoint must be a regular non-symlink file: {canonical}") from error
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"checkpoint must be a regular file: {canonical}")
        with os.fdopen(descriptor, "rb") as checkpoint_file:
            descriptor = -1
            try:
                payload = torch.load(
                    checkpoint_file, map_location="cpu", weights_only=True
                )
            except Exception as error:
                raise ValueError(
                    f"could not safely load checkpoint {canonical}: {error}"
                ) from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    return payload


def _validate_checkpoint_payload(
    payload: dict, expected_mode: str, expected_dataset_checksum: str
) -> tuple[LimbTransformerConfig, TrainingConfig, NormalizationStats]:
    required = {
        "schema_version",
        "model_config",
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "normalization_stats",
        "mode",
        "seed",
        "dataset_checksum",
        "epoch",
        "global_step",
        "best_teacher_nll",
        "stale_epochs",
        "history",
        "rng_states",
        "training_config",
        "schedule_plan",
        "schedule_plan_hash",
        "total_updates",
        "smoke_batches",
        "model_parameter_count",
        "versions",
    }
    if set(payload) != required:
        missing = sorted(required - payload.keys())
        if missing:
            raise ValueError(f"checkpoint is missing required field: {missing[0]}")
        raise ValueError("checkpoint has unexpected top-level fields")
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "checkpoint schema mismatch: "
            f"expected {CHECKPOINT_SCHEMA_VERSION!r}, got {payload['schema_version']!r}"
        )
    if expected_mode not in {"singles", "doubles"}:
        raise ValueError("expected_mode must be singles or doubles")
    if payload["mode"] != expected_mode:
        raise ValueError(
            f"checkpoint mode mismatch: expected {expected_mode!r}, got {payload['mode']!r}"
        )
    if (
        not isinstance(expected_dataset_checksum, str)
        or not expected_dataset_checksum
        or not isinstance(payload["dataset_checksum"], str)
        or not payload["dataset_checksum"]
        or payload["dataset_checksum"] != expected_dataset_checksum
    ):
        raise ValueError("checkpoint dataset checksum does not match expected dataset")
    try:
        model_config = LimbTransformerConfig(**payload["model_config"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"checkpoint model config is invalid: {error}") from error
    if model_config.mode != payload["mode"]:
        raise ValueError("checkpoint model config mode disagrees with checkpoint mode")
    try:
        training_config = TrainingConfig.from_dict(payload["training_config"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"checkpoint training config is invalid: {error}") from error
    try:
        schedule_plan = _validated_schedule_plan(payload["schedule_plan"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"checkpoint schedule plan is invalid: {error}") from error
    if payload["schedule_plan_hash"] != schedule_plan["plan_hash"]:
        raise ValueError("checkpoint schedule plan hash field is inconsistent")
    if payload["total_updates"] != schedule_plan["total_updates"]:
        raise ValueError("checkpoint total_updates is inconsistent with schedule plan")
    if payload["smoke_batches"] != schedule_plan["smoke_batches"]:
        raise ValueError("checkpoint smoke_batches is inconsistent with schedule plan")
    try:
        stats = NormalizationStats.from_dict(payload["normalization_stats"])
        _normalization_dict(stats)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"checkpoint normalization statistics are invalid: {error}") from error
    state = payload["model_state"]
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint model state must be a non-empty dictionary")
    if any(
        not isinstance(name, str) or not torch.is_tensor(value)
        for name, value in state.items()
    ):
        raise ValueError("checkpoint model state must contain only named tensors")
    for name, value in state.items():
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(
            value
        ).all():
            raise ValueError(f"checkpoint model state {name} is nonfinite")
    for name in ("seed", "epoch", "global_step", "stale_epochs", "model_parameter_count"):
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"checkpoint {name} must be a nonnegative integer")
    best_value = payload["best_teacher_nll"]
    if isinstance(best_value, bool) or not isinstance(best_value, numbers.Real):
        raise ValueError("checkpoint best_teacher_nll must be a real number")
    version_names = {"torch", "cuda", "numpy", "piu_annotate"}
    if (
        not isinstance(payload["versions"], dict)
        or set(payload["versions"]) != version_names
        or not all(isinstance(payload["versions"][name], str) for name in version_names)
    ):
        raise ValueError("checkpoint versions are missing or invalid")
    _validate_rng_state_structure(payload["rng_states"])
    _validate_history_and_progress(payload, schedule_plan, training_config)
    scheduler_state = payload["scheduler_state"]
    optimizer_state = payload["optimizer_state"]
    if payload["epoch"] > 0 and (scheduler_state is None or optimizer_state is None):
        raise ValueError("trained checkpoint requires optimizer and scheduler states")
    if scheduler_state is not None:
        if not isinstance(scheduler_state, dict):
            raise ValueError("checkpoint scheduler state must be a dictionary")
        if scheduler_state.get("last_epoch") != payload["global_step"]:
            raise ValueError("checkpoint scheduler last_epoch does not match global_step")
        last_lrs = scheduler_state.get("_last_lr")
        if not isinstance(last_lrs, list) or any(
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(float(value))
            or value < 0
            for value in last_lrs
        ):
            raise ValueError("checkpoint scheduler learning rates are invalid")
    return model_config, training_config, stats


def _validate_model_state_structure(model: LimbTransformer, payload: dict) -> None:
    expected = model.state_dict()
    actual = payload["model_state"]
    if set(actual) != set(expected):
        raise ValueError("checkpoint model state keys do not match model config")
    for name, expected_value in expected.items():
        actual_value = actual[name]
        if actual_value.shape != expected_value.shape:
            raise ValueError(f"checkpoint model state {name} has incompatible shape")
        if actual_value.dtype != expected_value.dtype:
            raise ValueError(f"checkpoint model state {name} has incompatible dtype")
        if actual_value.layout != expected_value.layout:
            raise ValueError(f"checkpoint model state {name} has incompatible layout")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if payload["model_parameter_count"] != parameter_count:
        raise ValueError(
            "checkpoint model parameter count does not match its model config"
        )


def _finite_close(actual, expected, description: str) -> None:
    if (
        isinstance(actual, bool)
        or not isinstance(actual, numbers.Real)
        or not math.isfinite(float(actual))
        or not math.isclose(
            float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-15
        )
    ):
        raise ValueError(f"checkpoint {description} is incompatible")


def _validate_optimizer_param_groups(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    payload: dict,
    training_config: TrainingConfig,
) -> None:
    optimizer_state = payload["optimizer_state"]
    scheduler_state = payload["scheduler_state"]
    if not isinstance(optimizer_state, dict) or set(optimizer_state) != {
        "state",
        "param_groups",
    }:
        raise ValueError("checkpoint optimizer state schema is invalid")
    if not isinstance(optimizer_state["state"], dict) or not isinstance(
        optimizer_state["param_groups"], list
    ):
        raise ValueError("checkpoint optimizer state schema is invalid")
    expected_groups = optimizer.state_dict()["param_groups"]
    actual_groups = optimizer_state["param_groups"]
    if len(actual_groups) != len(expected_groups):
        raise ValueError("checkpoint optimizer parameter group count is incompatible")

    all_parameter_ids = []
    parameter_by_id = {}
    amsgrad_by_id = {}
    for group_index, (actual, expected) in enumerate(
        zip(actual_groups, expected_groups, strict=True)
    ):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(
                f"checkpoint optimizer group {group_index} schema is incompatible"
            )
        if actual["params"] != expected["params"]:
            raise ValueError(
                "checkpoint optimizer parameter membership/order is incompatible"
            )
        all_parameter_ids.extend(expected["params"])
        runtime_parameters = optimizer.param_groups[group_index]["params"]
        if len(runtime_parameters) != len(expected["params"]):
            raise ValueError("runtime optimizer parameter cardinality is incompatible")
        for parameter_id, parameter in zip(
            expected["params"], runtime_parameters, strict=True
        ):
            parameter_by_id[parameter_id] = parameter
            amsgrad_by_id[parameter_id] = bool(expected["amsgrad"])
        for name, expected_value in expected.items():
            if name in {"params", "lr"}:
                continue
            actual_value = actual[name]
            if isinstance(expected_value, tuple):
                if (
                    not isinstance(actual_value, tuple)
                    or len(actual_value) != len(expected_value)
                ):
                    raise ValueError(
                        f"checkpoint optimizer group {name} is incompatible"
                    )
                for actual_item, expected_item in zip(
                    actual_value, expected_value, strict=True
                ):
                    _finite_close(
                        actual_item,
                        expected_item,
                        f"optimizer group {name}",
                    )
            elif isinstance(expected_value, numbers.Real) and not isinstance(
                expected_value, bool
            ):
                _finite_close(
                    actual_value, expected_value, f"optimizer group {name}"
                )
            elif actual_value != expected_value:
                raise ValueError(
                    f"checkpoint optimizer group {name} is incompatible"
                )

    if len(all_parameter_ids) != len(set(all_parameter_ids)):
        raise ValueError("runtime optimizer parameter membership is duplicated")
    if any(
        isinstance(parameter_id, bool)
        or not isinstance(parameter_id, int)
        or parameter_id not in set(all_parameter_ids)
        for parameter_id in optimizer_state["state"]
    ):
        raise ValueError("checkpoint optimizer state has unknown parameter membership")
    for parameter_id, state_entry in optimizer_state["state"].items():
        if not isinstance(state_entry, dict):
            raise ValueError("checkpoint optimizer per-parameter state must be a dictionary")
        if not state_entry:
            # AdamW creates state lazily. Empty/absent entries represent a
            # parameter that has not yet received a gradient/update (notably a
            # transition head when every observed sequence has length one).
            continue
        expected_fields = {"step", "exp_avg", "exp_avg_sq"}
        if amsgrad_by_id[parameter_id]:
            expected_fields.add("max_exp_avg_sq")
        if set(state_entry) != expected_fields:
            raise ValueError(
                "checkpoint optimizer per-parameter state schema is invalid"
            )
        step = state_entry["step"]
        if (
            not torch.is_tensor(step)
            or step.device.type != "cpu"
            or step.dtype != torch.float32
            or step.numel() != 1
            or not torch.isfinite(step).all()
        ):
            raise ValueError("checkpoint optimizer step state is invalid")
        step_value = float(step.item())
        if (
            step_value <= 0
            or step_value > payload["global_step"]
            or not step_value.is_integer()
        ):
            raise ValueError("checkpoint optimizer step is incompatible with global_step")
        parameter = parameter_by_id[parameter_id]
        for name in expected_fields - {"step"}:
            moment = state_entry[name]
            if (
                not torch.is_tensor(moment)
                or moment.device.type != "cpu"
                or moment.shape != parameter.shape
                or moment.dtype != parameter.dtype
                or not (moment.is_floating_point() or moment.is_complex())
                or not torch.isfinite(moment).all()
            ):
                raise ValueError(
                    f"checkpoint optimizer state {name} is incompatible"
                )

    expected_scheduler_state = scheduler.state_dict()
    if not isinstance(scheduler_state, dict) or set(scheduler_state) != set(
        expected_scheduler_state
    ):
        raise ValueError("checkpoint scheduler state schema is invalid")
    if scheduler_state["lr_lambdas"] != expected_scheduler_state["lr_lambdas"]:
        raise ValueError("checkpoint scheduler lambda schema is incompatible")
    for name in ("verbose", "_get_lr_called_within_step"):
        if scheduler_state[name] != expected_scheduler_state[name]:
            raise ValueError(f"checkpoint scheduler {name} is incompatible")
    if scheduler_state["_step_count"] != payload["global_step"] + 1:
        raise ValueError("checkpoint scheduler update count is incompatible")
    base_lrs = scheduler_state["base_lrs"]
    last_lrs = scheduler_state["_last_lr"]
    if len(base_lrs) != len(expected_groups) or len(last_lrs) != len(expected_groups):
        raise ValueError("checkpoint scheduler learning rate group count is incompatible")
    for group_index, (actual_group, base_lr, last_lr) in enumerate(
        zip(actual_groups, base_lrs, last_lrs, strict=True)
    ):
        _finite_close(
            base_lr,
            training_config.learning_rate,
            "scheduler base learning rate",
        )
        expected_current = training_config.learning_rate * float(
            scheduler.lr_lambdas[group_index](payload["global_step"])
        )
        _finite_close(
            last_lr, expected_current, "scheduler current learning rate"
        )
        _finite_close(
            actual_group["lr"], expected_current, "optimizer current lr"
        )
        _finite_close(
            actual_group["lr"], last_lr, "optimizer/scheduler learning rate"
        )


def _validate_optimizer_scheduler_compatibility(
    model: LimbTransformer,
    payload: dict,
    training_config: TrainingConfig,
) -> None:
    _validate_model_state_structure(model, payload)
    if payload["optimizer_state"] is None:
        return
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer, payload["total_updates"], training_config.warmup_fraction
    )
    _validate_optimizer_param_groups(
        optimizer, scheduler, payload, training_config
    )
    try:
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
    except (KeyError, RuntimeError, ValueError) as error:
        raise ValueError(f"checkpoint optimizer or scheduler state is incompatible: {error}") from error
    if scheduler.last_epoch != payload["global_step"]:
        raise ValueError("checkpoint scheduler state is incompatible with global_step")
    for parameter, state in optimizer.state.items():
        for name, value in state.items():
            if not torch.is_tensor(value):
                continue
            if name != "step" and value.shape != parameter.shape:
                raise ValueError(
                    f"checkpoint optimizer state {name} has incompatible shape"
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"checkpoint optimizer state {name} is nonfinite")


def load_checkpoint(path, expected_mode: str, expected_dataset_checksum: str):
    """Safely load a validated checkpoint onto CPU for inference."""

    payload = _safe_torch_load(path)
    model_config, training_config, stats = _validate_checkpoint_payload(
        payload, expected_mode, expected_dataset_checksum
    )
    model = LimbTransformer(model_config)
    _validate_model_state_structure(model, payload)
    try:
        model.load_state_dict(payload["model_state"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"checkpoint model state is incompatible: {error}") from error
    actual_count = sum(parameter.numel() for parameter in model.parameters())
    if payload["model_parameter_count"] != actual_count:
        raise ValueError(
            "checkpoint model parameter count does not match its model config"
        )
    _validate_optimizer_scheduler_compatibility(model, payload, training_config)
    model.eval()
    metadata = {key: value for key, value in payload.items() if key != "model_state"}
    return model, stats, metadata


def seed_everything(seed: int) -> None:
    """Seed every training RNG and request deterministic Torch algorithms."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _validated_output_root(output_root) -> Path:
    requested = Path(output_root).absolute()
    repository = _repository_root().resolve(strict=True)
    resolved = requested.resolve(strict=False)
    try:
        relative = resolved.relative_to(repository)
    except ValueError as error:
        raise ValueError(
            f"output root must resolve strictly below repository root {repository}: {resolved}"
        ) from error
    if not relative.parts:
        raise ValueError(
            f"output root must resolve strictly below repository root {repository}: {resolved}"
        )
    current = repository
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise ValueError(f"output path must not traverse a symbolic link: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"output path component is not a directory: {current}")
    return resolved


@contextmanager
def _output_lock(output_root: Path):
    lock_path = output_root.with_name(f".{output_root.name}.lock")
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o644)
    except OSError as error:
        raise RuntimeError(f"could not open transformer training lock: {lock_path}") from error
    with os.fdopen(descriptor, "r+b") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RuntimeError(
                    f"transformer training already in progress for output: {output_root}"
                ) from error
            raise
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    if path.is_symlink():
        raise ValueError(f"output file must not be a symbolic link: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"output file must be a regular file: {path}")
    temporary = path.with_name(
        f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(8)}"
    )
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600)
    file_stat = os.fstat(descriptor)
    identity = (file_stat.st_dev, file_stat.st_ino)
    installed = False
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        if path.is_symlink():
            raise ValueError(f"output file must not be a symbolic link: {path}")
        os.replace(temporary, path)
        installed = True
        directory_flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            directory_flags |= os.O_DIRECTORY
        if hasattr(os, "O_NOFOLLOW"):
            directory_flags |= os.O_NOFOLLOW
        directory_fd = os.open(path.parent, directory_flags)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        if not installed:
            _owned_unlink(temporary, identity)
        raise


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_regular_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError(f"epoch artifact must be a regular non-symlink file: {path}") from error
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"epoch artifact must be a regular file: {path}")
        chunks = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _remove_garbage_tree(parent_descriptor: int, name: str) -> None:
    """Descriptor-relatively remove one garbage entry without following links."""

    if Path(name).name != name or not name.startswith(_EPOCH_GARBAGE_PREFIX):
        raise RuntimeError("epoch garbage cleanup name is unsafe")
    try:
        entry_stat = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(entry_stat.st_mode) or stat.S_ISLNK(entry_stat.st_mode):
        os.unlink(name, dir_fd=parent_descriptor)
        return
    if not _RMTREE_AVOIDS_SYMLINK_ATTACKS:
        raise RuntimeError("this Python cannot safely remove epoch garbage")
    try:
        shutil.rmtree(name, dir_fd=parent_descriptor)
    except FileNotFoundError:
        return
    except OSError:
        # If the root was swapped after lstat, never retry by path traversal.
        # Unlink a replacement symlink/non-directory itself; a replacement
        # directory remains recognized garbage for a later safe retry.
        try:
            replacement = os.stat(
                name, dir_fd=parent_descriptor, follow_symlinks=False
            )
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(replacement.st_mode) or stat.S_ISLNK(
            replacement.st_mode
        ):
            os.unlink(name, dir_fd=parent_descriptor)
            return
        raise


def _rename_transaction_noreplace(
    parent_descriptor: int, source_name: str, garbage_name: str
) -> None:
    """Linux renameat2(RENAME_NOREPLACE) relative to a pinned output fd."""

    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as error:
        raise RuntimeError("renameat2 is required for safe epoch cleanup") from error
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        parent_descriptor,
        os.fsencode(source_name),
        parent_descriptor,
        os.fsencode(garbage_name),
        1,  # RENAME_NOREPLACE
    )
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(
            error_number,
            os.strerror(error_number),
            f"{source_name} -> {garbage_name}",
        )


def _fsync_retired_transaction_parent(parent_descriptor: int) -> None:
    os.fsync(parent_descriptor)


def _fsync_garbage_cleanup(parent_descriptor: int) -> None:
    os.fsync(parent_descriptor)


def _retire_transaction_tree(output: Path, transaction: Path) -> Path:
    """Establish cleanup state by durable no-replace rename, then best-effort delete."""

    if transaction.parent != output or transaction.name != _EPOCH_TRANSACTION_NAME:
        raise RuntimeError("epoch transaction cleanup target is not invocation-owned")
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    parent_descriptor = os.open(output, flags)
    garbage_name = (
        f"{_EPOCH_GARBAGE_PREFIX}{os.getpid()}-{secrets.token_hex(8)}"
    )
    try:
        _rename_transaction_noreplace(
            parent_descriptor, transaction.name, garbage_name
        )
        _fsync_retired_transaction_parent(parent_descriptor)
        try:
            _remove_garbage_tree(parent_descriptor, garbage_name)
            _fsync_garbage_cleanup(parent_descriptor)
        except (OSError, RuntimeError):
            # The durable garbage name is explicitly ignorable. A later entry
            # retries removal while training/resume uses the coherent set.
            pass
    finally:
        os.close(parent_descriptor)
    garbage = output / garbage_name
    return garbage


def _cleanup_epoch_transaction_garbage(output: Path) -> None:
    """Best-effort cleanup of retired trees; garbage never blocks resume."""

    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        parent_descriptor = os.open(output, flags)
    except OSError:
        return
    try:
        names = [
            name
            for name in os.listdir(parent_descriptor)
            if name.startswith(_EPOCH_GARBAGE_PREFIX)
        ]
        changed = False
        for name in names:
            try:
                _remove_garbage_tree(parent_descriptor, name)
                changed = True
            except (OSError, RuntimeError):
                continue
        if changed:
            try:
                _fsync_garbage_cleanup(parent_descriptor)
            except OSError:
                pass
    finally:
        os.close(parent_descriptor)


def _validated_transaction_journal(transaction: Path) -> dict:
    try:
        journal = json.loads(_read_regular_bytes(transaction / "journal.json"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("epoch transaction journal is malformed") from error
    if not isinstance(journal, dict) or set(journal) != {
        "schema_version",
        "epoch",
        "artifacts",
    }:
        raise RuntimeError("epoch transaction journal has an invalid schema")
    if journal["schema_version"] != EPOCH_TRANSACTION_SCHEMA_VERSION:
        raise RuntimeError("epoch transaction journal schema is unsupported")
    if (
        isinstance(journal["epoch"], bool)
        or not isinstance(journal["epoch"], int)
        or journal["epoch"] <= 0
    ):
        raise RuntimeError("epoch transaction journal epoch is invalid")
    artifacts = journal["artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) != set(_EPOCH_ARTIFACTS):
        raise RuntimeError("epoch transaction journal artifact set is invalid")
    for name in _EPOCH_ARTIFACTS:
        record = artifacts[name]
        if not isinstance(record, dict) or set(record) != {
            "previous_sha256",
            "next_sha256",
        }:
            raise RuntimeError("epoch transaction journal artifact record is invalid")
        previous_hash = record["previous_sha256"]
        next_hash = record["next_sha256"]
        if previous_hash is not None and (
            not isinstance(previous_hash, str) or len(previous_hash) != 64
        ):
            raise RuntimeError("epoch transaction previous artifact hash is invalid")
        if not isinstance(next_hash, str) or len(next_hash) != 64:
            raise RuntimeError("epoch transaction next artifact hash is invalid")
        next_content = _read_regular_bytes(transaction / "next" / name)
        if _sha256_bytes(next_content) != next_hash:
            raise RuntimeError(f"epoch transaction next {name} hash does not match")
        previous_path = transaction / "previous" / name
        if previous_hash is None:
            if previous_path.exists():
                raise RuntimeError(f"epoch transaction unexpected previous {name}")
        elif _sha256_bytes(_read_regular_bytes(previous_path)) != previous_hash:
            raise RuntimeError(f"epoch transaction previous {name} hash does not match")
    return journal


def _install_transaction_artifact(
    output: Path, transaction: Path, name: str
) -> None:
    _atomic_write_bytes(output / name, _read_regular_bytes(transaction / "next" / name))


def _rollback_epoch_transaction(
    output: Path, transaction: Path, journal: dict
) -> None:
    for name in _EPOCH_ARTIFACTS:
        previous_hash = journal["artifacts"][name]["previous_sha256"]
        target = output / name
        if previous_hash is None:
            try:
                target_stat = target.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(target_stat.st_mode):
                raise RuntimeError(f"cannot roll back unsafe epoch artifact: {target}")
            target.unlink()
            _fsync_directory(output)
        else:
            previous = _read_regular_bytes(transaction / "previous" / name)
            _atomic_write_bytes(target, previous)


def _verify_visible_artifacts(output: Path, journal: dict, version: str) -> None:
    hash_key = f"{version}_sha256"
    for name in _EPOCH_ARTIFACTS:
        expected = journal["artifacts"][name][hash_key]
        target = output / name
        if expected is None:
            if target.exists():
                raise RuntimeError(f"unexpected visible epoch artifact after recovery: {name}")
        elif _sha256_bytes(_read_regular_bytes(target)) != expected:
            raise RuntimeError(f"visible epoch artifact failed recovery verification: {name}")


def _recover_epoch_transaction(output: Path) -> None:
    """Recover the explicit epoch commit protocol before exposing checkpoints."""

    _cleanup_epoch_transaction_garbage(output)
    transaction = output / _EPOCH_TRANSACTION_NAME
    if not transaction.exists():
        return
    if transaction.is_symlink() or not transaction.is_dir():
        raise RuntimeError("epoch transaction path is unsafe; refusing resume")
    journal = _validated_transaction_journal(transaction)
    marker = transaction / "commit.marker"
    if marker.exists():
        if _read_regular_bytes(marker) != b"committed\n":
            raise RuntimeError("epoch transaction commit marker is invalid")
        for name in _EPOCH_ARTIFACTS:
            _install_transaction_artifact(output, transaction, name)
        _verify_visible_artifacts(output, journal, "next")
    else:
        _rollback_epoch_transaction(output, transaction, journal)
        _verify_visible_artifacts(output, journal, "previous")
    _retire_transaction_tree(output, transaction)


def _commit_prepared_epoch_transaction(
    output: Path, transaction: Path, epoch: int
) -> None:
    artifacts = {}
    for name in _EPOCH_ARTIFACTS:
        visible = output / name
        try:
            previous_content = _read_regular_bytes(visible)
        except ValueError:
            if visible.exists() or visible.is_symlink():
                raise
            previous_content = None
        if previous_content is not None:
            _atomic_write_bytes(transaction / "previous" / name, previous_content)
        next_content = _read_regular_bytes(transaction / "next" / name)
        artifacts[name] = {
            "previous_sha256": (
                None if previous_content is None else _sha256_bytes(previous_content)
            ),
            "next_sha256": _sha256_bytes(next_content),
        }
    journal = {
        "schema_version": EPOCH_TRANSACTION_SCHEMA_VERSION,
        "epoch": epoch,
        "artifacts": artifacts,
    }
    _atomic_write_bytes(
        transaction / "journal.json",
        (json.dumps(journal, sort_keys=True, separators=(",", ":")) + "\n").encode(),
    )
    try:
        for name in _EPOCH_ARTIFACTS:
            _install_transaction_artifact(output, transaction, name)
        _atomic_write_bytes(transaction / "commit.marker", b"committed\n")
        _verify_visible_artifacts(output, journal, "next")
    except BaseException:
        # Before the commit marker, the defined state is the previous epoch.  If
        # rollback itself cannot finish, the retained journal makes resume refuse
        # or recover rather than exposing an ambiguous last checkpoint.
        if not (transaction / "commit.marker").exists():
            _rollback_epoch_transaction(output, transaction, journal)
            _verify_visible_artifacts(output, journal, "previous")
            _retire_transaction_tree(output, transaction)
        raise
    _retire_transaction_tree(output, transaction)


_HISTORY_COLUMNS = (
    "epoch",
    "global_step",
    "learning_rate",
    "train_teacher_nll",
    "train_direct_nll",
    "train_transition_nll",
    "train_total_nll",
    "train_teacher_accuracy",
    "train_direct_accuracy",
    "train_transition_accuracy",
    "train_teacher_count",
    "train_direct_count",
    "train_transition_count",
    "train_examples",
    "train_tokens",
    "train_batches",
    "train_updates",
    "train_skipped_batches",
    "validation_teacher_nll",
    "validation_direct_nll",
    "validation_transition_nll",
    "validation_total_nll",
    "validation_teacher_accuracy",
    "validation_direct_accuracy",
    "validation_transition_accuracy",
    "validation_teacher_count",
    "validation_direct_count",
    "validation_transition_count",
    "validation_examples",
    "validation_tokens",
    "validation_batches",
)

_HISTORY_INTEGER_COLUMNS = {
    "epoch",
    "global_step",
    "train_teacher_count",
    "train_direct_count",
    "train_transition_count",
    "train_examples",
    "train_tokens",
    "train_batches",
    "train_updates",
    "train_skipped_batches",
    "validation_teacher_count",
    "validation_direct_count",
    "validation_transition_count",
    "validation_examples",
    "validation_tokens",
    "validation_batches",
}
_HISTORY_ACCURACY_COLUMNS = {
    name for name in _HISTORY_COLUMNS if name.endswith("_accuracy")
}


def _validate_history_and_progress(
    payload: dict, schedule_plan: dict, training_config: TrainingConfig
) -> None:
    history = payload["history"]
    if not isinstance(history, list):
        raise ValueError("checkpoint history must be a list")
    best = math.inf
    stale = 0
    previous_step = 0
    for expected_epoch, row in enumerate(history, start=1):
        if not isinstance(row, dict) or set(row) != set(_HISTORY_COLUMNS):
            raise ValueError("checkpoint history row schema is invalid")
        for name in _HISTORY_COLUMNS:
            value = row[name]
            if name in _HISTORY_INTEGER_COLUMNS:
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"checkpoint history {name} must be nonnegative integer")
            elif (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"checkpoint history {name} must be finite real")
        if row["epoch"] != expected_epoch:
            raise ValueError("checkpoint history epochs must be contiguous from one")
        if row["global_step"] != previous_step + row["train_updates"]:
            raise ValueError(
                "checkpoint history global_step must equal cumulative train updates"
            )
        previous_step = row["global_step"]
        if row["learning_rate"] < 0:
            raise ValueError("checkpoint history learning_rate must be nonnegative")
        for name in _HISTORY_ACCURACY_COLUMNS:
            if not 0 <= row[name] <= 1:
                raise ValueError(f"checkpoint history {name} must be in [0, 1]")
        for name in _HISTORY_COLUMNS:
            if name.endswith("_nll") and row[name] < 0:
                raise ValueError(f"checkpoint history {name} must be nonnegative")
        if row["train_updates"] + row["train_skipped_batches"] != row["train_batches"]:
            raise ValueError("checkpoint history train work counts are inconsistent")
        for prefix in ("train", "validation"):
            if row[f"{prefix}_teacher_count"] != row[f"{prefix}_direct_count"]:
                raise ValueError(
                    f"checkpoint history {prefix} teacher/direct counts disagree"
                )
            if row[f"{prefix}_teacher_count"] == 0:
                for suffix in (
                    "teacher_nll",
                    "direct_nll",
                    "teacher_accuracy",
                    "direct_accuracy",
                ):
                    if row[f"{prefix}_{suffix}"] != 0:
                        raise ValueError(
                            f"checkpoint history zero-count {prefix} metric is nonzero"
                        )
            if row[f"{prefix}_transition_count"] == 0:
                for suffix in ("transition_nll", "transition_accuracy"):
                    if row[f"{prefix}_{suffix}"] != 0:
                        raise ValueError(
                            f"checkpoint history zero-count {prefix} transition metric is nonzero"
                        )
            expected_total = (
                training_config.teacher_loss_weight * row[f"{prefix}_teacher_nll"]
                + training_config.direct_loss_weight * row[f"{prefix}_direct_nll"]
                + training_config.transition_loss_weight
                * row[f"{prefix}_transition_nll"]
            )
            if not math.isclose(
                row[f"{prefix}_total_nll"],
                expected_total,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"checkpoint history {prefix} total NLL is inconsistent"
                )
        validation_nll = float(row["validation_teacher_nll"])
        if validation_nll < best:
            best = validation_nll
            stale = 0
        else:
            stale += 1
        if schedule_plan["loader_kind"] != "standalone":
            if expected_epoch > len(schedule_plan["epochs"]):
                raise ValueError("checkpoint history exceeds schedule plan epochs")
            expected_updates = schedule_plan["epochs"][expected_epoch - 1][
                "update_count"
            ]
            if row["train_updates"] != expected_updates:
                raise ValueError("checkpoint history updates disagree with schedule plan")
    if payload["epoch"] != len(history):
        raise ValueError("checkpoint epoch does not match history length")
    if history:
        if payload["global_step"] != history[-1]["global_step"]:
            raise ValueError("checkpoint global_step does not match history")
        if not math.isfinite(float(payload["best_teacher_nll"])):
            raise ValueError("checkpoint best_teacher_nll must be finite after training")
        if float(payload["best_teacher_nll"]) != best:
            raise ValueError("checkpoint best_teacher_nll does not match history")
        if payload["stale_epochs"] != stale:
            raise ValueError("checkpoint stale_epochs does not match history")
    elif not (
        payload["epoch"] == 0
        and payload["global_step"] == 0
        and payload["stale_epochs"] == 0
        and math.isinf(float(payload["best_teacher_nll"]))
    ):
        raise ValueError("untrained checkpoint progress fields are inconsistent")
    if payload["global_step"] > payload["total_updates"]:
        raise ValueError("checkpoint global_step exceeds total_updates")


def _validate_rng_state_structure(states) -> None:
    if not isinstance(states, dict) or set(states) != {"python", "numpy", "torch", "cuda"}:
        raise ValueError("checkpoint RNG states have an invalid schema")
    numpy_state = states["numpy"]
    if not isinstance(numpy_state, dict) or set(numpy_state) != {
        "bit_generator",
        "keys",
        "position",
        "has_gauss",
        "cached_gaussian",
    }:
        raise ValueError("checkpoint NumPy RNG state has an invalid schema")
    if not torch.is_tensor(states["torch"]) or states["torch"].dtype != torch.uint8:
        raise ValueError("checkpoint Torch RNG state is invalid")
    if not isinstance(states["cuda"], list) or any(
        not torch.is_tensor(state) or state.dtype != torch.uint8
        for state in states["cuda"]
    ):
        raise ValueError("checkpoint CUDA RNG states are invalid")
    try:
        random.Random().setstate(states["python"])
        probe_numpy = np.random.RandomState()
        probe_numpy.set_state(
            (
                numpy_state["bit_generator"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        )
        torch.Generator(device="cpu").set_state(states["torch"].cpu())
    except (TypeError, RuntimeError, ValueError) as error:
        raise ValueError("checkpoint RNG states are malformed") from error


def _history_row(
    epoch: int,
    global_step: int,
    learning_rate: float,
    train: EpochMetrics,
    validation: EpochMetrics,
) -> dict:
    row = {
        "epoch": epoch,
        "global_step": global_step,
        "learning_rate": float(learning_rate),
    }
    for prefix, metrics in (("train", train), ("validation", validation)):
        for name in (
            "teacher_nll",
            "direct_nll",
            "transition_nll",
            "total_nll",
            "teacher_accuracy",
            "direct_accuracy",
            "transition_accuracy",
            "teacher_count",
            "direct_count",
            "transition_count",
            "examples",
            "tokens",
            "batches",
        ):
            row[f"{prefix}_{name}"] = getattr(metrics, name)
    row["train_updates"] = train.updates
    row["train_skipped_batches"] = train.skipped_batches
    return row


def _history_bytes(history: list[dict]) -> bytes:
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=_HISTORY_COLUMNS, lineterminator="\n", extrasaction="raise"
    )
    writer.writeheader()
    writer.writerows(history)
    return buffer.getvalue().encode("utf-8")


def _write_history(path: Path, history: list[dict]) -> None:
    _atomic_write_bytes(path, _history_bytes(history))


def _validate_committed_artifact_set(
    output: Path,
    last: dict,
    model: LimbTransformer,
    expected_mode: str,
    expected_dataset_checksum: str,
) -> None:
    if _read_regular_bytes(output / "history.csv") != _history_bytes(last["history"]):
        raise ValueError("history.csv does not match the last checkpoint history")
    if not last["history"]:
        raise ValueError("resume checkpoint has no committed training epoch")
    best_epoch = min(
        last["history"],
        key=lambda row: (row["validation_teacher_nll"], row["epoch"]),
    )["epoch"]
    best = _safe_torch_load(output / "best.pt")
    best_model_config, best_training_config, best_stats = _validate_checkpoint_payload(
        best, expected_mode, expected_dataset_checksum
    )
    identity_fields = (
        "model_config",
        "mode",
        "seed",
        "dataset_checksum",
        "normalization_stats",
        "training_config",
        "schedule_plan",
        "schedule_plan_hash",
        "total_updates",
        "smoke_batches",
        "model_parameter_count",
        "versions",
    )
    requested_model_config = asdict(model.config)
    if (
        last["model_config"] != requested_model_config
        or best["model_config"] != requested_model_config
        or best_model_config != model.config
        or any(best[field] != last[field] for field in identity_fields)
        or best_training_config.to_dict() != last["training_config"]
        or best_stats.to_dict() != last["normalization_stats"]
    ):
        raise ValueError("best/last run identity is inconsistent with the requested model")
    if (
        best["epoch"] != best_epoch
        or best["best_teacher_nll"] != last["best_teacher_nll"]
        or best["history"] != last["history"][:best_epoch]
    ):
        raise ValueError("best.pt is inconsistent with the committed last checkpoint")
    _validate_optimizer_scheduler_compatibility(
        model, best, best_training_config
    )


def _commit_epoch_artifacts(
    output: Path,
    *,
    epoch: int,
    improved: bool,
    model: LimbTransformer,
    normalization_stats: NormalizationStats,
    dataset_checksum: str,
    seed: int,
    history: list[dict],
    checkpoint_arguments: dict,
) -> None:
    """Stage and commit history/best/last as one recoverable epoch version."""

    transaction = output / _EPOCH_TRANSACTION_NAME
    try:
        transaction.mkdir(mode=0o700)
        (transaction / "previous").mkdir(mode=0o700)
        next_directory = transaction / "next"
        next_directory.mkdir(mode=0o700)
        _fsync_directory(output)
        _write_history(next_directory / "history.csv", history)
        if improved:
            save_checkpoint(
                next_directory / "best.pt",
                model,
                normalization_stats,
                dataset_checksum,
                seed,
                **checkpoint_arguments,
            )
        else:
            _atomic_write_bytes(
                next_directory / "best.pt", _read_regular_bytes(output / "best.pt")
            )
        save_checkpoint(
            next_directory / "last.pt",
            model,
            normalization_stats,
            dataset_checksum,
            seed,
            **checkpoint_arguments,
        )
        _commit_prepared_epoch_transaction(output, transaction, epoch)
    except BaseException:
        # A journal means installation began and the transaction helper either
        # recovered the old version or deliberately retained recovery evidence.
        if transaction.exists() and not (transaction / "journal.json").exists():
            _retire_transaction_tree(output, transaction)
        raise


def _set_sampler_epoch(data_loader, epoch: int) -> None:
    for candidate in (
        getattr(data_loader, "batch_sampler", None),
        getattr(data_loader, "sampler", None),
    ):
        setter = getattr(candidate, "set_epoch", None)
        if callable(setter):
            setter(epoch)
            return


def _optimizer_to(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def restore_training_checkpoint(
    path,
    model: LimbTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    expected_mode: str,
    expected_dataset_checksum: str,
    training_config: TrainingConfig,
    seed: int,
    schedule_plan: dict | None = None,
    smoke_batches: int | None = None,
    device="cpu",
) -> dict:
    """Validate and restore model, optimizer, scheduler, and RNG state."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    cap = _validated_smoke_batches(smoke_batches)
    payload = _safe_torch_load(path)
    model_config, stored_config, _ = _validate_checkpoint_payload(
        payload, expected_mode, expected_dataset_checksum
    )
    if model.config != model_config:
        raise ValueError("resume checkpoint model config does not match requested model")
    if stored_config != training_config:
        raise ValueError("resume checkpoint training config does not match requested config")
    if payload["seed"] != seed:
        raise ValueError("resume checkpoint seed does not match requested seed")
    if schedule_plan is not None:
        expected_plan = _validated_schedule_plan(schedule_plan)
        if payload["schedule_plan_hash"] != expected_plan["plan_hash"]:
            raise ValueError("resume checkpoint schedule plan does not match requested run")
    if payload["smoke_batches"] != cap:
        raise ValueError("resume checkpoint smoke_batches does not match requested run")
    if payload["optimizer_state"] is None or payload["scheduler_state"] is None:
        raise ValueError("resume checkpoint lacks optimizer or scheduler state")
    _validate_optimizer_scheduler_compatibility(model, payload, stored_config)
    try:
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
    except (KeyError, RuntimeError, ValueError) as error:
        raise ValueError(f"resume checkpoint training state is incompatible: {error}") from error
    if scheduler.last_epoch != payload["global_step"]:
        raise ValueError("resume checkpoint scheduler step does not match global_step")
    selected_device = _device(device)
    model.to(selected_device)
    _optimizer_to(optimizer, selected_device)
    restore_rng_states(payload["rng_states"])
    return payload


def train_model(
    model: LimbTransformer,
    train_loader,
    validation_loader,
    normalization_stats: NormalizationStats,
    dataset_checksum: str,
    seed: int,
    output_root,
    *,
    device="cpu",
    config: TrainingConfig | None = None,
    resume: bool = False,
    smoke_batches: int | None = None,
) -> dict:
    """Train with strict teacher-NLL selection and exact last-checkpoint resume.

    In smoke mode one invocation performs exactly one epoch, capped at
    ``smoke_batches`` train batches and the same validation-batch cap.
    """

    if not isinstance(model, LimbTransformer):
        raise TypeError("model must be a LimbTransformer")
    selected_config = config if config is not None else TrainingConfig()
    if not isinstance(selected_config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    cap = _validated_smoke_batches(smoke_batches)
    _normalization_dict(normalization_stats)
    if not isinstance(dataset_checksum, str) or not dataset_checksum:
        raise ValueError("dataset_checksum must be a non-empty string")
    selected_device = _device(device)
    output = _validated_output_root(output_root)
    output.parent.mkdir(parents=True, exist_ok=True)

    with _output_lock(output):
        if output.is_symlink():
            raise ValueError(f"output root must not be a symbolic link: {output}")
        if resume:
            if not output.is_dir():
                raise FileNotFoundError(f"resume output root is not a directory: {output}")
            _cleanup_epoch_transaction_garbage(output)
            if any(path.is_symlink() for path in output.rglob("*")):
                raise ValueError(f"resume output must not contain symbolic links: {output}")
            _recover_epoch_transaction(output)
            if not (output / "last.pt").is_file():
                raise FileNotFoundError(
                    f"resume requires the exact last checkpoint: {output / 'last.pt'}"
                )
        else:
            if output.exists():
                raise FileExistsError(f"training output already exists: {output}")
            output.mkdir()

        if resume:
            probe = _safe_torch_load(output / "last.pt")
            probe_model_config, probe_training_config, probe_stats = (
                _validate_checkpoint_payload(
                    probe, model.config.mode, dataset_checksum
                )
            )
            if probe_model_config != model.config:
                raise ValueError(
                    "resume checkpoint model config does not match requested model"
                )
            if probe_training_config != selected_config:
                raise ValueError(
                    "resume checkpoint training config does not match requested config"
                )
            if probe["seed"] != seed:
                raise ValueError("resume checkpoint seed does not match requested seed")
            if probe_stats != normalization_stats:
                raise ValueError(
                    "resume checkpoint normalization statistics do not match requested stats"
                )
            if probe["smoke_batches"] != cap:
                raise ValueError(
                    "resume checkpoint smoke_batches does not match requested run"
                )
            _validate_committed_artifact_set(
                output,
                probe,
                model,
                model.config.mode,
                dataset_checksum,
            )
            _validate_optimizer_scheduler_compatibility(
                model, probe, probe_training_config
            )
            terminal = (
                probe["stale_epochs"] >= selected_config.patience
                or probe["epoch"] >= selected_config.max_epochs
                or (cap is not None and probe["epoch"] >= 1)
            )
            if terminal:
                terminal_history = list(probe["history"])
                best_epoch = min(
                    terminal_history,
                    key=lambda row: (
                        row["validation_teacher_nll"],
                        row["epoch"],
                    ),
                )["epoch"] if terminal_history else None
                return {
                    "output_root": str(
                        output.relative_to(_repository_root().resolve(strict=True))
                    ),
                    "mode": model.config.mode,
                    "seed": seed,
                    "dataset_checksum": dataset_checksum,
                    "epochs_completed": probe["epoch"],
                    "global_step": probe["global_step"],
                    "best_epoch": best_epoch,
                    "best_teacher_nll": probe["best_teacher_nll"],
                    "stale_epochs": probe["stale_epochs"],
                    "schedule_plan_hash": probe["schedule_plan_hash"],
                    "total_updates": probe["total_updates"],
                    "smoke_batches": cap,
                    "history": terminal_history,
                }

        schedule_plan = build_schedule_plan(
            train_loader,
            max_epochs=selected_config.max_epochs,
            smoke_batches=cap,
        )
        total_updates = schedule_plan["total_updates"]

        seed_everything(seed)
        model.to(selected_device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=selected_config.learning_rate,
            weight_decay=selected_config.weight_decay,
        )
        scheduler = build_scheduler(
            optimizer, total_updates, selected_config.warmup_fraction
        )
        start_epoch = 0
        global_step = 0
        best_teacher_nll = math.inf
        stale_epochs = 0
        history: list[dict] = []
        if resume:
            payload = restore_training_checkpoint(
                output / "last.pt",
                model,
                optimizer,
                scheduler,
                expected_mode=model.config.mode,
                expected_dataset_checksum=dataset_checksum,
                training_config=selected_config,
                seed=seed,
                schedule_plan=schedule_plan,
                smoke_batches=cap,
                device=selected_device,
            )
            stored_stats = NormalizationStats.from_dict(payload["normalization_stats"])
            if stored_stats != normalization_stats:
                raise ValueError(
                    "resume checkpoint normalization statistics do not match requested stats"
                )
            start_epoch = payload["epoch"]
            global_step = payload["global_step"]
            best_teacher_nll = float(payload["best_teacher_nll"])
            stale_epochs = payload["stale_epochs"]
            history = list(payload["history"])

        run_stop = schedule_plan["planned_epochs"]
        for epoch_index in range(start_epoch, run_stop):
            _set_sampler_epoch(train_loader, epoch_index)
            train_metrics = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                selected_device,
                selected_config,
                smoke_batches=cap,
            )
            global_step += train_metrics.updates
            expected_updates = schedule_plan["epochs"][epoch_index]["update_count"]
            if train_metrics.updates != expected_updates:
                raise RuntimeError(
                    "actual optimizer updates do not match the persisted schedule plan"
                )
            if scheduler.last_epoch != global_step:
                raise RuntimeError(
                    "scheduler step count diverged from successful optimizer updates"
                )
            validation_metrics = evaluate_epoch(
                model,
                validation_loader,
                selected_device,
                selected_config,
                smoke_batches=cap,
            )
            if validation_metrics.teacher_count == 0:
                raise ValueError("validation epoch has zero known teacher targets")
            epoch = epoch_index + 1
            row = _history_row(
                epoch,
                global_step,
                optimizer.param_groups[0]["lr"],
                train_metrics,
                validation_metrics,
            )
            history.append(row)
            improved = validation_metrics.teacher_nll < best_teacher_nll
            if improved:
                best_teacher_nll = validation_metrics.teacher_nll
                stale_epochs = 0
            else:
                stale_epochs += 1
            checkpoint_arguments = {
                "optimizer": optimizer,
                "scheduler": scheduler,
                "training_config": selected_config,
                "epoch": epoch,
                "global_step": global_step,
                "best_teacher_nll": best_teacher_nll,
                "stale_epochs": stale_epochs,
                "history": history,
                "schedule_plan": schedule_plan,
                "smoke_batches": cap,
            }
            _commit_epoch_artifacts(
                output,
                epoch=epoch,
                improved=improved,
                model=model,
                normalization_stats=normalization_stats,
                dataset_checksum=dataset_checksum,
                seed=seed,
                history=history,
                checkpoint_arguments=checkpoint_arguments,
            )
            if stale_epochs >= selected_config.patience:
                break

    best_epoch = min(
        history,
        key=lambda row: (row["validation_teacher_nll"], row["epoch"]),
    )["epoch"] if history else None
    return {
        "output_root": str(output.relative_to(_repository_root().resolve(strict=True))),
        "mode": model.config.mode,
        "seed": seed,
        "dataset_checksum": dataset_checksum,
        "epochs_completed": history[-1]["epoch"] if history else start_epoch,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_teacher_nll": best_teacher_nll,
        "stale_epochs": stale_epochs,
        "schedule_plan_hash": schedule_plan["plan_hash"],
        "total_updates": total_updates,
        "smoke_batches": cap,
        "history": history,
    }

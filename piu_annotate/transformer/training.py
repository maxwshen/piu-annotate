"""Deterministic optimization and portable checkpoints for limb transformers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager, nullcontext
import csv
import errno
import fcntl
import importlib.metadata
import math
import numbers
import os
from pathlib import Path
import random
import secrets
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
    # Keep a zero-gradient edge to every head without allowing arbitrary
    # unknown/padded values (including NaN/Inf) to enter the numeric objective.
    zero = sum(
        (torch.nan_to_num(item).sum() * 0.0 for item in logits),
        output.teacher_logits.new_zeros(()),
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
        teacher = zero
        direct = zero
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
        transition = zero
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
    if total_updates <= 0:
        raise ValueError("total_updates must be positive")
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
        if update_index >= total_updates:
            return 0.0
        if update_index < warmup_updates:
            return (update_index + 1) / warmup_updates
        if decay_updates <= 1:
            return 1.0
        progress = (update_index - warmup_updates) / decay_updates
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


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
    output = model(batch, batch["labels"])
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
    for batch_index, cpu_batch in enumerate(data_loader):
        if cap is not None and batch_index >= cap:
            break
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
        for batch_index, cpu_batch in enumerate(data_loader):
            if cap is not None and batch_index >= cap:
                break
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
) -> dict:
    """Atomically save a portable inference and exact-resume checkpoint."""

    if not isinstance(model, LimbTransformer):
        raise TypeError("model must be a LimbTransformer")
    if not isinstance(dataset_checksum, str) or not dataset_checksum:
        raise ValueError("dataset_checksum must be a non-empty string")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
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
        "model_parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "versions": _versions(),
    }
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
        "model_parameter_count",
        "versions",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"checkpoint is missing required field: {missing[0]}")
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
    if payload["dataset_checksum"] != expected_dataset_checksum:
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
    for name in ("seed", "epoch", "global_step", "stale_epochs", "model_parameter_count"):
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"checkpoint {name} must be a nonnegative integer")
    if sum(value.numel() for value in state.values()) != payload[
        "model_parameter_count"
    ]:
        raise ValueError(
            "checkpoint model state tensor sizes do not match model_parameter_count"
        )
    if not isinstance(payload["history"], list):
        raise ValueError("checkpoint history must be a list")
    if not isinstance(payload["versions"], dict) or not all(
        isinstance(payload["versions"].get(name), str)
        for name in ("torch", "cuda", "numpy", "piu_annotate")
    ):
        raise ValueError("checkpoint versions are missing or invalid")
    return model_config, training_config, stats


def load_checkpoint(path, expected_mode: str, expected_dataset_checksum: str):
    """Safely load a validated checkpoint onto CPU for inference."""

    payload = _safe_torch_load(path)
    model_config, _, stats = _validate_checkpoint_payload(
        payload, expected_mode, expected_dataset_checksum
    )
    model = LimbTransformer(model_config)
    try:
        model.load_state_dict(payload["model_state"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"checkpoint model state is incompatible: {error}") from error
    actual_count = sum(parameter.numel() for parameter in model.parameters())
    if payload["model_parameter_count"] != actual_count:
        raise ValueError(
            "checkpoint model parameter count does not match its model config"
        )
    model.eval()
    metadata = {key: value for key, value in payload.items() if key != "model_state"}
    return model, stats, metadata


def seed_everything(seed: int) -> None:
    """Seed every training RNG and request deterministic Torch algorithms."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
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


def _write_history(path: Path, history: list[dict]) -> None:
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=_HISTORY_COLUMNS, lineterminator="\n", extrasaction="raise"
    )
    writer.writeheader()
    writer.writerows(history)
    _atomic_write_bytes(path, buffer.getvalue().encode("utf-8"))


def _set_sampler_epoch(data_loader, epoch: int) -> None:
    for candidate in (
        getattr(data_loader, "batch_sampler", None),
        getattr(data_loader, "sampler", None),
    ):
        setter = getattr(candidate, "set_epoch", None)
        if callable(setter):
            setter(epoch)
            return


def _loader_batch_count(data_loader, smoke_batches: int | None) -> int:
    try:
        count = len(data_loader)
    except TypeError as error:
        raise TypeError("training data loader must define its batch count") from error
    if count <= 0:
        raise ValueError("training data loader must contain at least one batch")
    return min(count, smoke_batches) if smoke_batches is not None else count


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
    device="cpu",
) -> dict:
    """Validate and restore model, optimizer, scheduler, and RNG state."""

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
    if payload["optimizer_state"] is None or payload["scheduler_state"] is None:
        raise ValueError("resume checkpoint lacks optimizer or scheduler state")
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
    cap = _validated_smoke_batches(smoke_batches)
    _normalization_dict(normalization_stats)
    if not isinstance(dataset_checksum, str) or not dataset_checksum:
        raise ValueError("dataset_checksum must be a non-empty string")
    selected_device = _device(device)
    output = _validated_output_root(output_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    total_batches_per_epoch = _loader_batch_count(train_loader, cap)
    total_updates = selected_config.max_epochs * total_batches_per_epoch

    with _output_lock(output):
        if output.is_symlink():
            raise ValueError(f"output root must not be a symbolic link: {output}")
        if resume:
            if not output.is_dir():
                raise FileNotFoundError(f"resume output root is not a directory: {output}")
            if any(path.is_symlink() for path in output.rglob("*")):
                raise ValueError(f"resume output must not contain symbolic links: {output}")
            if not (output / "last.pt").is_file():
                raise FileNotFoundError(
                    f"resume requires the exact last checkpoint: {output / 'last.pt'}"
                )
        else:
            if output.exists():
                raise FileExistsError(f"training output already exists: {output}")
            output.mkdir()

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

        run_stop = selected_config.max_epochs
        if cap is not None:
            run_stop = min(run_stop, start_epoch + 1)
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
            _write_history(output / "history.csv", history)
            checkpoint_arguments = {
                "optimizer": optimizer,
                "scheduler": scheduler,
                "training_config": selected_config,
                "epoch": epoch,
                "global_step": global_step,
                "best_teacher_nll": best_teacher_nll,
                "stale_epochs": stale_epochs,
                "history": history,
            }
            if improved:
                save_checkpoint(
                    output / "best.pt",
                    model,
                    normalization_stats,
                    dataset_checksum,
                    seed,
                    **checkpoint_arguments,
                )
            save_checkpoint(
                output / "last.pt",
                model,
                normalization_stats,
                dataset_checksum,
                seed,
                **checkpoint_arguments,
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
        "history": history,
    }

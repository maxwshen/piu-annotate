"""Leak-free bidirectional transformer for per-arrow limb-use prediction.

The chart encoder is wholly label-free.  Ground-truth labels enter exactly once,
through :class:`LeakFreeLabelContext`: static label-conditioned keys and values
are attended with the target position's diagonal masked.  A label-free sentinel
key/value keeps the attention well-defined for one-token charts.

``transition_logits[:, index]`` classifies the adjacent token pair
``(index, index + 1)`` with class 0 meaning alternate limbs and class 1 meaning
the same limb.  Consumers should keep transitions for which both corresponding
entries of ``padding_mask`` (and, for supervised loss, both label masks) are
false.  Padding masks remain part of the input batch rather than the output.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import numbers

import torch
from torch import nn

from .dataset import (
    ACTION_VOCAB_SIZE,
    BINARY_FEATURES,
    CONTINUOUS_FEATURES,
    LINE_STATE_VOCAB_SIZE,
    PANEL_VOCAB_SIZES,
)


_LEVEL_VOCAB_SIZE = 100
_LABEL_VOCAB_SIZE = 3
_UNKNOWN_LABEL_ID = 2
_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}


@dataclass(frozen=True)
class LimbTransformerConfig:
    """Serializable architecture configuration for one chart mode."""

    mode: str
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ff_dim: int = 512
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str):
            raise TypeError("mode must be a string")
        if self.mode not in PANEL_VOCAB_SIZES:
            raise ValueError("mode must be singles or doubles")
        for name in ("d_model", "n_heads", "n_layers", "ff_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if isinstance(self.dropout, bool) or not isinstance(
            self.dropout, numbers.Real
        ):
            raise TypeError("dropout must be a real number")
        if not math.isfinite(float(self.dropout)) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")
        object.__setattr__(self, "dropout", float(self.dropout))

    @property
    def panel_count(self) -> int:
        """Number of target panels and line-state positions for this mode."""

        return PANEL_VOCAB_SIZES[self.mode]

    @property
    def line_state_width(self) -> int:
        return self.panel_count


@dataclass(frozen=True)
class LimbTransformerOutput:
    """Unmasked logits; validity is described by the input padding/label masks."""

    teacher_logits: torch.Tensor
    direct_logits: torch.Tensor
    transition_logits: torch.Tensor


def _require_tensor(name: str, value) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a torch.Tensor")
    return value


def _require_integer(name: str, value: torch.Tensor) -> None:
    if value.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype")


def _first_bad_index(mask: torch.Tensor) -> tuple[int, ...]:
    return tuple(int(component) for component in mask.nonzero(as_tuple=False)[0].tolist())


def _validate_range(
    name: str,
    value: torch.Tensor,
    real_mask: torch.Tensor,
    minimum: int | float,
    maximum: int | float,
) -> None:
    bad = real_mask & ((value < minimum) | (value > maximum))
    if bad.any():
        index = _first_bad_index(bad)
        actual = value[index].item()
        raise ValueError(
            f"{name} at index {index} has value {actual!r}; "
            f"expected real-token values in [{minimum}, {maximum}]"
        )


def _sinusoidal_position_encoding(
    length: int, width: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return the standard deterministic sinusoid without a length limit."""

    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / width)
    )
    encoding = torch.zeros((length, width), device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * frequency)
    odd_width = encoding[:, 1::2].shape[1]
    encoding[:, 1::2] = torch.cos(position * frequency[:odd_width])
    return encoding.to(dtype=dtype)


class LeakFreeLabelContext(nn.Module):
    """One static diagonal-masked label-attention operation.

    Token keys and values contain chart hidden state plus one of three distinct
    left/right/unknown embeddings.  Queries contain chart hidden state only.
    There is no label-conditioned recurrence or self-attention after this call,
    so a token's masked key/value cannot influence its own teacher logits either
    directly or indirectly.  All accepted integer label dtypes are normalized
    to ``torch.long``.  Unsigned labels can represent known 0/1 labels and
    arbitrary padding, but real unknown labels must use signed ``-1``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if (
            isinstance(d_model, bool)
            or not isinstance(d_model, int)
            or d_model <= 0
        ):
            raise ValueError("d_model must be a positive integer")
        if (
            isinstance(n_heads, bool)
            or not isinstance(n_heads, int)
            or n_heads <= 0
        ):
            raise ValueError("n_heads must be a positive integer")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, numbers.Real)
            or not math.isfinite(float(dropout))
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be finite and in [0, 1)")

        self.label_embedding = nn.Embedding(_LABEL_VOCAB_SIZE, d_model)
        self.sentinel_key = nn.Parameter(torch.empty(1, 1, d_model))
        self.sentinel_value = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.sentinel_key, std=d_model**-0.5)
        nn.init.normal_(self.sentinel_value, std=d_model**-0.5)
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=float(dropout), batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_tensor(hidden) or hidden.ndim != 3:
            raise ValueError("hidden must have shape (batch, length, d_model)")
        if not hidden.dtype.is_floating_point:
            raise TypeError("hidden must have a floating dtype")
        if not torch.is_tensor(labels) or labels.shape != hidden.shape[:2]:
            raise ValueError("labels must have shape (batch, length)")
        _require_integer("labels", labels)
        if not torch.is_tensor(padding_mask) or padding_mask.shape != hidden.shape[:2]:
            raise ValueError("padding_mask must have shape (batch, length)")
        if padding_mask.dtype != torch.bool:
            raise TypeError("padding_mask must have bool dtype")
        if labels.device != hidden.device or padding_mask.device != hidden.device:
            raise ValueError("hidden, labels, and padding_mask must share a device")

        labels = labels.to(torch.long)
        real = ~padding_mask
        bad_labels = real & ~((labels == -1) | (labels == 0) | (labels == 1))
        if bad_labels.any():
            index = _first_bad_index(bad_labels)
            raise ValueError(
                f"labels at index {index} has value {labels[index].item()!r}; "
                "expected -1 (unknown), 0 (left), or 1 (right)"
            )
        safe_labels = torch.where(padding_mask, torch.full_like(labels, -1), labels)
        label_ids = torch.where(
            safe_labels >= 0,
            safe_labels,
            torch.full_like(safe_labels, _UNKNOWN_LABEL_ID),
        )
        token_context = hidden + self.label_embedding(label_ids)

        batch_size, length, _ = hidden.shape
        key = torch.cat(
            (token_context, self.sentinel_key.expand(batch_size, -1, -1)), dim=1
        )
        value = torch.cat(
            (token_context, self.sentinel_value.expand(batch_size, -1, -1)), dim=1
        )
        diagonal_mask = torch.zeros(
            (length, length + 1), device=hidden.device, dtype=torch.bool
        )
        diagonal_mask[:, :length] = torch.eye(
            length, device=hidden.device, dtype=torch.bool
        )
        key_padding_mask = torch.cat(
            (
                padding_mask,
                torch.zeros((batch_size, 1), device=hidden.device, dtype=torch.bool),
            ),
            dim=1,
        )
        attended, _ = self.attention(
            hidden,
            key,
            value,
            attn_mask=diagonal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.norm(hidden + attended)


class LimbTransformer(nn.Module):
    """Bidirectional chart encoder with isolated teacher/direct/transition heads."""

    _BATCH_FIELDS = (
        "panel",
        "action",
        "line_state",
        "binary",
        "continuous",
        "continuous_missing",
        "within_row",
        "row_size",
        "level",
        "padding_mask",
    )

    def __init__(self, config: LimbTransformerConfig):
        super().__init__()
        if not isinstance(config, LimbTransformerConfig):
            raise TypeError("config must be a LimbTransformerConfig")
        self.config = config
        width = config.d_model
        panel_count = config.panel_count

        self.panel_embedding = nn.Embedding(panel_count, width)
        self.action_embedding = nn.Embedding(ACTION_VOCAB_SIZE, width)
        self.line_state_embeddings = nn.ModuleList(
            nn.Embedding(LINE_STATE_VOCAB_SIZE, width)
            for _ in range(panel_count)
        )
        self.within_row_embedding = nn.Embedding(panel_count, width)
        self.row_size_embedding = nn.Embedding(panel_count + 1, width)
        self.level_embedding = nn.Embedding(_LEVEL_VOCAB_SIZE, width)
        self.binary_embeddings = nn.ModuleList(
            nn.Embedding(2, width) for _ in BINARY_FEATURES
        )
        self.continuous_missing_embeddings = nn.ModuleList(
            nn.Embedding(2, width) for _ in CONTINUOUS_FEATURES
        )
        self.continuous_projection = nn.Linear(len(CONTINUOUS_FEATURES), width)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=config.n_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        encoder_options = {"norm": nn.LayerNorm(width)}
        try:
            self.chart_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=config.n_layers,
                enable_nested_tensor=False,
                **encoder_options,
            )
        except TypeError:  # pragma: no cover - compatibility with older PyTorch
            self.chart_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=config.n_layers, **encoder_options
            )

        self.label_context = LeakFreeLabelContext(
            width, config.n_heads, config.dropout
        )
        self.teacher_head = nn.Linear(width, 2)
        self.direct_head = nn.Linear(width, 2)
        self.transition_head = nn.Linear(2 * width, 2)

    def _validate_batch(self, batch: Mapping[str, object]) -> dict[str, torch.Tensor]:
        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping")
        missing = [name for name in self._BATCH_FIELDS if name not in batch]
        if missing:
            raise KeyError(f"batch is missing required field: {missing[0]}")

        tensors = {
            name: _require_tensor(name, batch[name]) for name in self._BATCH_FIELDS
        }
        padding_mask = tensors["padding_mask"]
        if padding_mask.ndim != 2:
            raise ValueError("padding_mask must have shape (batch, length)")
        if padding_mask.dtype != torch.bool:
            raise TypeError("padding_mask must have bool dtype")
        batch_size, length = padding_mask.shape
        if batch_size == 0 or length == 0:
            raise ValueError("batch and sequence length must be positive")
        if padding_mask.all(dim=1).any():
            batch_index = int(padding_mask.all(dim=1).nonzero()[0, 0])
            raise ValueError(f"padding_mask batch {batch_index} has no real tokens")
        device = padding_mask.device
        for name, value in tensors.items():
            if value.device != device:
                raise ValueError(f"{name} must be on device {device}")

        panel_count = self.config.panel_count
        feature_shapes = {
            "panel": (batch_size, length),
            "action": (batch_size, length),
            "line_state": (batch_size, length, panel_count),
            "binary": (batch_size, length, len(BINARY_FEATURES)),
            "continuous": (batch_size, length, len(CONTINUOUS_FEATURES)),
            "continuous_missing": (
                batch_size,
                length,
                len(CONTINUOUS_FEATURES),
            ),
            "within_row": (batch_size, length),
            "row_size": (batch_size, length),
            "level": (batch_size,),
        }
        for name, expected in feature_shapes.items():
            if tensors[name].shape != expected:
                raise ValueError(f"{name} must have shape {expected}")

        index_names = (
            "panel",
            "action",
            "line_state",
            "within_row",
            "row_size",
            "level",
        )
        for name in index_names:
            _require_integer(name, tensors[name])
            tensors[name] = tensors[name].to(torch.long)
        if not tensors["continuous"].dtype.is_floating_point:
            raise TypeError("continuous must have a floating dtype")
        if tensors["continuous_missing"].dtype != torch.bool:
            raise TypeError("continuous_missing must have bool dtype")
        binary = tensors["binary"]
        if binary.dtype.is_complex:
            raise TypeError("binary must have a real numeric or bool dtype")

        modes = batch.get("modes")
        if modes is not None:
            if (
                not isinstance(modes, (list, tuple))
                or len(modes) != batch_size
                or any(mode != self.config.mode for mode in modes)
            ):
                raise ValueError(
                    f"batch mode must match configured mode {self.config.mode!r}"
                )

        real = ~padding_mask
        real_features = real.unsqueeze(-1)
        _validate_range("panel", tensors["panel"], real, 0, panel_count - 1)
        _validate_range("action", tensors["action"], real, 1, ACTION_VOCAB_SIZE - 1)
        _validate_range(
            "line_state",
            tensors["line_state"],
            real_features,
            0,
            LINE_STATE_VOCAB_SIZE - 1,
        )
        finite_binary = (
            torch.isfinite(binary)
            if binary.dtype != torch.bool
            else torch.ones_like(binary)
        )
        bad_binary = real_features & (
            ~finite_binary | ((binary != 0) & (binary != 1))
        )
        if bad_binary.any():
            index = _first_bad_index(bad_binary)
            raise ValueError(
                f"binary at index {index} has value {binary[index].item()!r}; "
                "expected real-token values in [0, 1]"
            )
        _validate_range(
            "within_row", tensors["within_row"], real, 0, panel_count - 1
        )
        _validate_range("row_size", tensors["row_size"], real, 1, panel_count)
        level_real = torch.ones_like(tensors["level"], dtype=torch.bool)
        _validate_range(
            "level", tensors["level"], level_real, 1, _LEVEL_VOCAB_SIZE - 1
        )

        continuous = tensors["continuous"]
        bad_continuous = real_features & ~torch.isfinite(continuous)
        if bad_continuous.any():
            index = _first_bad_index(bad_continuous)
            raise ValueError(
                f"continuous at index {index} has nonfinite value "
                f"{continuous[index].item()!r}"
            )
        return tensors

    @staticmethod
    def _safe_tokens(
        value: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        mask = padding_mask
        while mask.ndim < value.ndim:
            mask = mask.unsqueeze(-1)
        return torch.where(mask, torch.zeros_like(value), value)

    def _encode_chart(self, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
        padding_mask = tensors["padding_mask"]
        panel = self._safe_tokens(tensors["panel"], padding_mask)
        action = self._safe_tokens(tensors["action"], padding_mask)
        line_state = self._safe_tokens(tensors["line_state"], padding_mask)
        binary = self._safe_tokens(
            tensors["binary"].to(torch.long), padding_mask
        )
        continuous = self._safe_tokens(tensors["continuous"], padding_mask)
        continuous_missing = self._safe_tokens(
            tensors["continuous_missing"].to(torch.long), padding_mask
        )
        within_row = self._safe_tokens(tensors["within_row"], padding_mask)
        row_size = self._safe_tokens(tensors["row_size"], padding_mask)

        hidden = self.panel_embedding(panel) + self.action_embedding(action)
        for panel_index, embedding in enumerate(self.line_state_embeddings):
            hidden = hidden + embedding(line_state[..., panel_index])
        hidden = hidden + self.within_row_embedding(within_row)
        hidden = hidden + self.row_size_embedding(row_size)
        hidden = hidden + self.level_embedding(tensors["level"]).unsqueeze(1)
        for feature_index, embedding in enumerate(self.binary_embeddings):
            hidden = hidden + embedding(binary[..., feature_index])
        for feature_index, embedding in enumerate(
            self.continuous_missing_embeddings
        ):
            hidden = hidden + embedding(continuous_missing[..., feature_index])
        hidden = hidden + self.continuous_projection(continuous)
        hidden = hidden + _sinusoidal_position_encoding(
            hidden.shape[1],
            hidden.shape[2],
            device=hidden.device,
            dtype=hidden.dtype,
        ).unsqueeze(0)
        return self.chart_encoder(hidden, src_key_padding_mask=padding_mask)

    def encode_chart(self, batch: Mapping[str, object]) -> torch.Tensor:
        """Validate and encode label-free chart features exactly once."""
        return self._encode_chart(self._validate_batch(batch))

    def teacher_logits_from_hidden(
        self,
        hidden: torch.Tensor,
        label_context: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate candidate label context without re-encoding the chart."""
        teacher_hidden = self.label_context(hidden, label_context, padding_mask)
        return self.teacher_head(teacher_hidden)

    def heads_from_hidden(
        self,
        hidden: torch.Tensor,
        label_context: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> LimbTransformerOutput:
        """Evaluate all prediction heads from an already encoded chart."""
        # Direct and transition branches are computed before labels are read.
        direct_logits = self.direct_head(hidden)
        adjacent = torch.cat((hidden[:, :-1], hidden[:, 1:]), dim=-1)
        transition_logits = self.transition_head(adjacent)
        teacher_logits = self.teacher_logits_from_hidden(
            hidden, label_context, padding_mask
        )
        return LimbTransformerOutput(
            teacher_logits=teacher_logits,
            direct_logits=direct_logits,
            transition_logits=transition_logits,
        )

    def forward(
        self, batch: Mapping[str, object], label_context: torch.Tensor
    ) -> LimbTransformerOutput:
        tensors = self._validate_batch(batch)
        hidden = self._encode_chart(tensors)
        return self.heads_from_hidden(
            hidden, label_context, tensors["padding_mask"]
        )

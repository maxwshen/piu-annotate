from dataclasses import asdict
import fcntl
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from piu_annotate.transformer.dataset import NormalizationStats
from piu_annotate.transformer.model import (
    LimbTransformer,
    LimbTransformerConfig,
    LimbTransformerOutput,
)
import piu_annotate.transformer.training as training
import piu_annotate.transformer as transformer
from piu_annotate.transformer.training import (
    EpochMetrics,
    TrainingConfig,
    build_scheduler,
    compute_losses,
    evaluate_epoch,
    load_checkpoint,
    save_checkpoint,
    train_epoch,
    train_model,
)


def _output(teacher, direct, transition):
    return LimbTransformerOutput(
        teacher_logits=torch.tensor(teacher, dtype=torch.float32, requires_grad=True),
        direct_logits=torch.tensor(direct, dtype=torch.float32, requires_grad=True),
        transition_logits=torch.tensor(
            transition, dtype=torch.float32, requires_grad=True
        ),
    )


def test_training_api_is_available_from_transformer_package():
    assert transformer.TrainingConfig is TrainingConfig
    assert transformer.compute_losses is compute_losses
    assert transformer.train_epoch is train_epoch
    assert transformer.evaluate_epoch is evaluate_epoch
    assert transformer.save_checkpoint is save_checkpoint
    assert transformer.load_checkpoint is load_checkpoint
    assert transformer.train_model is train_model


def test_training_config_defaults_validate_and_round_trip_as_plain_dict():
    config = TrainingConfig()

    assert asdict(config) == {
        "learning_rate": 3e-4,
        "weight_decay": 1e-2,
        "max_batch_tokens": 8192,
        "warmup_fraction": 0.05,
        "max_epochs": 50,
        "patience": 7,
        "grad_clip": 1.0,
        "teacher_loss_weight": 1.0,
        "direct_loss_weight": 0.5,
        "transition_loss_weight": 0.25,
    }
    assert TrainingConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"learning_rate": True}, "learning_rate"),
        ({"learning_rate": 0}, "learning_rate"),
        ({"weight_decay": -1}, "weight_decay"),
        ({"max_batch_tokens": 1.5}, "max_batch_tokens"),
        ({"warmup_fraction": 1.0}, "warmup_fraction"),
        ({"max_epochs": 0}, "max_epochs"),
        ({"patience": 0}, "patience"),
        ({"grad_clip": float("inf")}, "grad_clip"),
        ({"teacher_loss_weight": -0.1}, "teacher_loss_weight"),
    ],
)
def test_training_config_rejects_invalid_types_and_ranges(changes, message):
    with pytest.raises((TypeError, ValueError), match=message):
        TrainingConfig(**changes)


def test_losses_use_only_known_real_targets_and_exact_transition_convention():
    output = _output(
        teacher=[[[2, 0], [20, -20], [0, 2], [-20, 20]]],
        direct=[[[1, 0], [-20, 20], [0, 1], [20, -20]]],
        transition=[[[3, 0], [0, 3], [4, 0]]],
    )
    labels = torch.tensor([[0, -1, 1, 0]])
    # Position 3 is padded even though the caller deliberately supplied a label.
    label_mask = torch.tensor([[True, False, True, True]])
    padding_mask = torch.tensor([[False, False, False, True]])

    losses = compute_losses(output, labels, label_mask, padding_mask)

    expected_teacher = F.cross_entropy(
        output.teacher_logits[0, [0, 2]], torch.tensor([0, 1])
    )
    expected_direct = F.cross_entropy(
        output.direct_logits[0, [0, 2]], torch.tensor([0, 1])
    )
    torch.testing.assert_close(losses.teacher, expected_teacher)
    torch.testing.assert_close(losses.direct, expected_direct)
    assert losses.transition.item() == 0.0
    torch.testing.assert_close(
        losses.total, expected_teacher + 0.5 * expected_direct
    )
    assert (losses.teacher_count, losses.direct_count, losses.transition_count) == (
        2,
        2,
        0,
    )
    assert losses.teacher_correct == 2
    assert losses.direct_correct == 2


def test_transition_class_one_means_same_and_requires_adjacent_known_real_labels():
    output = _output(
        teacher=[[[0, 0], [0, 0], [0, 0], [0, 0]]],
        direct=[[[0, 0], [0, 0], [0, 0], [0, 0]]],
        transition=[[[0, 4], [4, 0], [0, 4]]],
    )
    labels = torch.tensor([[0, 0, 1, 1]])
    known = torch.ones_like(labels, dtype=torch.bool)

    losses = compute_losses(output, labels, known)

    assert losses.transition_count == 3
    assert losses.transition_correct == 3
    expected = F.cross_entropy(
        output.transition_logits[0], torch.tensor([1, 0, 1])
    )
    torch.testing.assert_close(losses.transition, expected)


def test_zero_known_targets_return_differentiable_zero_and_no_nan():
    output = _output(
        teacher=[[[2, 0], [0, 2]]],
        direct=[[[2, 0], [0, 2]]],
        transition=[[[0, 2]]],
    )
    labels = torch.tensor([[-1, -1]])
    known = torch.zeros_like(labels, dtype=torch.bool)

    losses = compute_losses(output, labels, known)
    losses.total.backward()

    assert losses.total.item() == 0.0
    assert losses.teacher.item() == 0.0
    assert losses.direct.item() == 0.0
    assert losses.transition.item() == 0.0
    assert losses.teacher_count == losses.transition_count == 0
    assert all(
        logits.grad is not None and torch.equal(logits.grad, torch.zeros_like(logits))
        for logits in (
            output.teacher_logits,
            output.direct_logits,
            output.transition_logits,
        )
    )


def test_nonfinite_logits_at_unknown_and_padded_positions_are_fully_ignored():
    output = _output(
        teacher=[[[2, 0], [float("nan"), float("inf")], [float("nan"), 0]]],
        direct=[[[2, 0], [float("-inf"), float("nan")], [0, float("nan")]]],
        transition=[[[float("nan"), float("inf")], [float("nan"), 0]]],
    )
    labels = torch.tensor([[0, -1, 1]])
    known = torch.tensor([[True, False, True]])
    padding = torch.tensor([[False, False, True]])

    losses = compute_losses(output, labels, known, padding)

    assert torch.isfinite(losses.total)
    assert losses.teacher_count == losses.direct_count == 1
    assert losses.transition_count == 0
    expected = F.cross_entropy(
        output.teacher_logits[0, :1], torch.tensor([0])
    ) + 0.5 * F.cross_entropy(output.direct_logits[0, :1], torch.tensor([0]))
    torch.testing.assert_close(losses.total, expected)
    losses.total.backward()
    for logits in (
        output.teacher_logits,
        output.direct_logits,
        output.transition_logits,
    ):
        assert torch.isfinite(logits.grad).all()
    assert torch.equal(
        output.teacher_logits.grad[0, 1:],
        torch.zeros_like(output.teacher_logits.grad[0, 1:]),
    )


def test_scheduler_steps_after_optimizer_updates_and_reaches_zero_after_plan():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=1.0)
    scheduler = build_scheduler(optimizer, total_updates=6, warmup_fraction=1 / 3)

    # The LR used by updates 1..6: two linear warmup values followed by cosine.
    used_lrs = []
    for _ in range(6):
        used_lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    expected = [
        0.5,
        1.0,
        1.0,
        0.5 * (1 + math.cos(math.pi / 4)),
        0.5,
        0.5 * (1 + math.cos(3 * math.pi / 4)),
    ]
    assert used_lrs == pytest.approx(expected)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)
    assert scheduler.last_epoch == 6


class _BatchLogitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch, label_context):
        teacher = batch["teacher_input"] * self.scale
        direct = batch["direct_input"] * self.scale
        transition = batch["transition_input"] * self.scale
        return LimbTransformerOutput(teacher, direct, transition)


def _metric_batch(labels, teacher, *, padding=None, known=None):
    labels = torch.tensor([labels], dtype=torch.long)
    length = labels.shape[1]
    padding_mask = torch.tensor(
        [padding if padding is not None else [False] * length], dtype=torch.bool
    )
    label_mask = torch.tensor(
        [known if known is not None else [value >= 0 for value in labels[0].tolist()]],
        dtype=torch.bool,
    )
    teacher_logits = torch.tensor([teacher], dtype=torch.float32)
    return {
        "labels": labels,
        "label_mask": label_mask,
        "padding_mask": padding_mask,
        "teacher_input": teacher_logits,
        "direct_input": teacher_logits.clone(),
        "transition_input": torch.zeros((1, max(length - 1, 0), 2)),
    }


def test_evaluate_epoch_aggregates_nll_by_target_count_not_batch_mean():
    batches = [
        _metric_batch([0], [[0.0, 0.0]]),
        _metric_batch([0, 1, 1], [[4.0, 0.0], [0.0, 4.0], [4.0, 0.0]]),
    ]
    model = _BatchLogitModel()

    metrics = evaluate_epoch(model, batches, device="cpu")

    first = math.log(2)
    second_losses = [
        -math.log(math.exp(4) / (math.exp(4) + 1)),
        -math.log(math.exp(4) / (math.exp(4) + 1)),
        -math.log(1 / (math.exp(4) + 1)),
    ]
    expected = (first + sum(second_losses)) / 4
    assert metrics.teacher_nll == pytest.approx(expected)
    assert metrics.direct_nll == pytest.approx(expected)
    assert metrics.teacher_count == metrics.direct_count == 4
    assert metrics.teacher_accuracy == pytest.approx(0.75)
    assert metrics.arrow_accuracy == metrics.teacher_accuracy
    assert metrics.examples == 2
    assert metrics.tokens == 4
    assert metrics.batches == 2
    assert metrics.updates == 0
    assert metrics.seconds >= 0
    assert metrics.total_nll == pytest.approx(
        metrics.teacher_nll
        + 0.5 * metrics.direct_nll
        + 0.25 * metrics.transition_nll
    )


def test_train_epoch_skips_all_unknown_batch_and_steps_scheduler_per_update():
    unknown = _metric_batch([-1, -1], [[0.0, 0.0], [0.0, 0.0]])
    known = _metric_batch([0], [[0.0, 1.0]])
    model = _BatchLogitModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = build_scheduler(optimizer, total_updates=2, warmup_fraction=0)
    before = model.scale.detach().clone()

    metrics = train_epoch(
        model,
        [unknown, known],
        optimizer,
        scheduler,
        device="cpu",
    )

    assert metrics.batches == 2
    assert metrics.skipped_batches == 1
    assert metrics.updates == 1
    assert scheduler.last_epoch == 1
    assert not torch.equal(before, model.scale.detach())
    assert torch.isfinite(model.scale)


def test_smoke_batch_cap_limits_train_and_evaluation_work():
    batches = [
        _metric_batch([0], [[1.0, 0.0]]),
        _metric_batch([1], [[1.0, 0.0]]),
    ]
    model = _BatchLogitModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = build_scheduler(optimizer, total_updates=1, warmup_fraction=0)

    trained = train_epoch(
        model,
        batches,
        optimizer,
        scheduler,
        device="cpu",
        smoke_batches=1,
    )
    evaluated = evaluate_epoch(model, batches, device="cpu", smoke_batches=1)

    assert trained.batches == trained.examples == trained.tokens == 1
    assert trained.updates == 1
    assert evaluated.batches == evaluated.examples == evaluated.tokens == 1


def _tiny_model(seed=7):
    torch.manual_seed(seed)
    return LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=8, n_heads=2, n_layers=1, ff_dim=16, dropout=0
        )
    )


def _stats():
    return NormalizationStats((0.0, 1.0, 2.0, 3.0), (1.0, 2.0, 3.0, 4.0))


def test_checkpoint_round_trip_preserves_config_stats_state_and_versions(tmp_path):
    path = tmp_path / "best.pt"
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = build_scheduler(optimizer, total_updates=3, warmup_fraction=0)

    save_checkpoint(
        path,
        model,
        _stats(),
        "dataset-abc",
        260831,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=2,
        global_step=1,
        best_teacher_nll=0.25,
        stale_epochs=1,
        history=[{"epoch": 1, "validation_teacher_nll": 0.25}],
    )
    loaded, stats, metadata = load_checkpoint(path, "singles", "dataset-abc")

    assert loaded.config == model.config
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected)
    assert stats == _stats()
    assert metadata["training_config"] == TrainingConfig().to_dict()
    assert metadata["seed"] == 260831
    assert metadata["epoch"] == 2
    assert metadata["global_step"] == 1
    assert metadata["model_parameter_count"] == sum(
        parameter.numel() for parameter in model.parameters()
    )
    assert set(metadata["versions"]) >= {"torch", "cuda", "numpy", "piu_annotate"}
    assert metadata["optimizer_state"] is not None
    assert metadata["scheduler_state"] is not None


@pytest.mark.parametrize(
    "mode,checksum,message",
    [
        ("doubles", "dataset-abc", "mode"),
        ("singles", "dataset-other", "dataset checksum"),
    ],
)
def test_checkpoint_rejects_expected_identity_mismatches(
    tmp_path, mode, checksum, message
):
    path = tmp_path / "best.pt"
    save_checkpoint(path, _tiny_model(), _stats(), "dataset-abc", 260831)

    with pytest.raises(ValueError, match=message):
        load_checkpoint(path, mode, checksum)


@pytest.mark.parametrize("mutation,message", [("schema", "schema"), ("shape", "state")])
def test_checkpoint_rejects_tampered_schema_and_state_shapes(
    tmp_path, mutation, message
):
    path = tmp_path / "best.pt"
    save_checkpoint(path, _tiny_model(), _stats(), "dataset-abc", 260831)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if mutation == "schema":
        payload["schema_version"] = "future"
    else:
        first = next(iter(payload["model_state"]))
        payload["model_state"][first] = payload["model_state"][first][0:1]
    torch.save(payload, path)

    with pytest.raises(ValueError, match=message):
        load_checkpoint(path, "singles", "dataset-abc")


def test_truncated_checkpoint_has_actionable_load_error(tmp_path):
    path = tmp_path / "best.pt"
    path.write_bytes(b"not a torch checkpoint")

    with pytest.raises(ValueError, match="could not safely load checkpoint"):
        load_checkpoint(path, "singles", "dataset-abc")


def test_atomic_checkpoint_failure_preserves_previous_file_and_cleans_temp(
    tmp_path, monkeypatch
):
    path = tmp_path / "best.pt"
    save_checkpoint(path, _tiny_model(1), _stats(), "dataset-abc", 260831)
    previous = path.read_bytes()

    def fail_after_partial_write(payload, file):
        file.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(training.torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, _tiny_model(2), _stats(), "dataset-abc", 260831)

    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".best.pt.tmp-*"))


def test_checkpoint_lock_fails_fast_and_symlink_target_is_rejected(tmp_path):
    path = tmp_path / "best.pt"
    lock = tmp_path / ".best.pt.lock"
    with lock.open("w+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="checkpoint write already in progress"):
            save_checkpoint(path, _tiny_model(), _stats(), "dataset-abc", 260831)

    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"safe")
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic link"):
        save_checkpoint(path, _tiny_model(), _stats(), "dataset-abc", 260831)
    assert outside.read_bytes() == b"safe"


def _model_batch(labels=(0, 1), *, mode="singles"):
    panel_count = 5 if mode == "singles" else 10
    length = len(labels)
    positions = torch.arange(length).unsqueeze(0)
    labels_tensor = torch.tensor([labels], dtype=torch.long)
    return {
        "panel": positions % panel_count,
        "action": 1 + positions % 2,
        "line_state": torch.zeros((1, length, panel_count), dtype=torch.long),
        "binary": torch.zeros((1, length, 6)),
        "continuous": torch.zeros((1, length, 4)),
        "continuous_missing": torch.zeros((1, length, 4), dtype=torch.bool),
        "within_row": positions % panel_count,
        "row_size": torch.ones((1, length), dtype=torch.long),
        "level": torch.tensor([10]),
        "padding_mask": torch.zeros((1, length), dtype=torch.bool),
        "labels": labels_tensor,
        "label_mask": labels_tensor >= 0,
        "modes": [mode],
    }


def _zero_metrics(teacher_nll):
    return EpochMetrics(
        teacher_nll=teacher_nll,
        direct_nll=teacher_nll,
        transition_nll=teacher_nll,
        total_nll=1.75 * teacher_nll,
        teacher_accuracy=0.5,
        direct_accuracy=0.5,
        transition_accuracy=0.5,
        teacher_count=2,
        direct_count=2,
        transition_count=1,
        examples=1,
        tokens=2,
        batches=1,
        updates=0,
        skipped_batches=0,
        seconds=0.01,
    )


def test_train_model_uses_strict_teacher_nll_ties_and_writes_checkpoints(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    values = iter([0.4, 0.4, 0.3])
    monkeypatch.setattr(training, "train_epoch", lambda *args, **kwargs: _zero_metrics(0.5))
    monkeypatch.setattr(
        training,
        "evaluate_epoch",
        lambda *args, **kwargs: _zero_metrics(next(values)),
    )
    output = tmp_path / "run"
    config = TrainingConfig(max_epochs=3, patience=1)

    result = train_model(
        _tiny_model(),
        [_model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-abc",
        260831,
        output,
        device="cpu",
        config=config,
    )

    assert result["epochs_completed"] == 2
    assert result["best_epoch"] == 1
    assert result["best_teacher_nll"] == pytest.approx(0.4)
    assert result["stale_epochs"] == 1
    assert (output / "history.csv").read_text().count("\n") == 3
    _, _, best = load_checkpoint(output / "best.pt", "singles", "dataset-abc")
    _, _, last = load_checkpoint(output / "last.pt", "singles", "dataset-abc")
    assert best["epoch"] == 1
    assert last["epoch"] == 2
    assert best["training_config"] == config.to_dict()
    assert last["history"] == result["history"]


def test_train_model_smoke_batches_are_total_for_one_invocation_epoch(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / "smoke"

    result = train_model(
        _tiny_model(),
        [_model_batch(), _model_batch(), _model_batch()],
        [_model_batch(), _model_batch(), _model_batch()],
        _stats(),
        "dataset-abc",
        260831,
        output,
        device="cpu",
        config=TrainingConfig(max_epochs=5, patience=5),
        smoke_batches=2,
    )

    assert result["epochs_completed"] == 1
    assert result["history"][0]["train_batches"] == 2
    assert result["history"][0]["validation_batches"] == 2
    assert result["global_step"] == 2
    load_checkpoint(output / "best.pt", "singles", "dataset-abc")
    load_checkpoint(output / "last.pt", "singles", "dataset-abc")


def test_resume_matches_uninterrupted_cpu_training_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    config = TrainingConfig(
        learning_rate=1e-3,
        max_epochs=2,
        patience=2,
        warmup_fraction=0,
    )
    train_batches = [_model_batch((0, 1)), _model_batch((1, 0))]
    validation_batches = [_model_batch((0, 1))]
    continuous = tmp_path / "continuous"
    split = tmp_path / "split"

    train_model(
        _tiny_model(44),
        train_batches,
        validation_batches,
        _stats(),
        "dataset-abc",
        91,
        continuous,
        device="cpu",
        config=config,
    )

    real_train_epoch = training.train_epoch
    calls = 0

    def interrupt_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return real_train_epoch(*args, **kwargs)

    monkeypatch.setattr(training, "train_epoch", interrupt_second_epoch)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_model(
            _tiny_model(44),
            train_batches,
            validation_batches,
            _stats(),
            "dataset-abc",
            91,
            split,
            device="cpu",
            config=config,
        )
    monkeypatch.setattr(training, "train_epoch", real_train_epoch)
    train_model(
        _tiny_model(999),
        train_batches,
        validation_batches,
        _stats(),
        "dataset-abc",
        91,
        split,
        device="cpu",
        config=config,
        resume=True,
    )

    uninterrupted = torch.load(
        continuous / "last.pt", map_location="cpu", weights_only=True
    )
    resumed = torch.load(split / "last.pt", map_location="cpu", weights_only=True)
    assert uninterrupted["global_step"] == resumed["global_step"] == 4
    assert uninterrupted["scheduler_state"] == resumed["scheduler_state"]
    assert uninterrupted["optimizer_state"].keys() == resumed["optimizer_state"].keys()
    assert uninterrupted["history"] == resumed["history"]
    for name, expected in uninterrupted["model_state"].items():
        torch.testing.assert_close(resumed["model_state"][name], expected, rtol=0, atol=0)


def test_train_model_rejects_existing_new_output_external_paths_and_bad_resume_config(
    tmp_path, monkeypatch
):
    repository = tmp_path / "repository"
    repository.mkdir()
    monkeypatch.setattr(training, "_repository_root", lambda: repository.resolve())
    existing = repository / "existing"
    existing.mkdir()
    arguments = (
        _tiny_model(),
        [_model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-abc",
        7,
    )

    with pytest.raises(FileExistsError, match="already exists"):
        train_model(*arguments, existing, device="cpu", config=TrainingConfig(max_epochs=1))
    with pytest.raises(ValueError, match="repository root"):
        train_model(
            *arguments,
            tmp_path / "external",
            device="cpu",
            config=TrainingConfig(max_epochs=1),
        )

    output = repository / "resume"
    train_model(
        *arguments,
        output,
        device="cpu",
        config=TrainingConfig(max_epochs=1),
    )
    with pytest.raises(ValueError, match="training config"):
        train_model(
            *arguments,
            output,
            device="cpu",
            config=TrainingConfig(max_epochs=2),
            resume=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_a100_bfloat16_train_eval_update_checkpoint_reload(tmp_path):
    device = torch.device("cuda:0")
    assert "A100" in torch.cuda.get_device_name(device).upper()
    torch.cuda.reset_peak_memory_stats(device)
    model = _tiny_model(51).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = build_scheduler(optimizer, total_updates=1, warmup_fraction=0)
    before = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
    }

    trained = train_epoch(
        model,
        [_model_batch((0, 1))],
        optimizer,
        scheduler,
        device,
    )
    evaluated = evaluate_epoch(model, [_model_batch((0, 1))], device)

    assert trained.updates == 1
    assert math.isfinite(trained.total_nll)
    assert math.isfinite(evaluated.total_nll)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert any(
        not torch.equal(before[name], parameter.detach().cpu())
        for name, parameter in model.named_parameters()
    )
    assert torch.cuda.max_memory_allocated(device) < 2 * 1024**3

    path = tmp_path / "cuda.pt"
    save_checkpoint(
        path,
        model,
        _stats(),
        "dataset-cuda",
        51,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        global_step=1,
    )
    loaded, stats, metadata = load_checkpoint(path, "singles", "dataset-cuda")
    assert stats == _stats()
    assert metadata["global_step"] == 1
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected.cpu())

from dataclasses import asdict
import fcntl
import math
import os
from pathlib import Path
import shutil

import pytest
import torch
import torch.nn.functional as F

from piu_annotate.transformer.dataset import LengthBucketBatchSampler, NormalizationStats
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
    build_schedule_plan,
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
    assert losses.total.requires_grad
    assert all(
        logits.grad is None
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
    ):
        assert torch.isfinite(logits.grad).all()
    assert output.transition_logits.grad is None
    assert torch.equal(
        output.teacher_logits.grad[0, 1:],
        torch.zeros_like(output.teacher_logits.grad[0, 1:]),
    )


@pytest.mark.parametrize(
    "head",
    ["teacher", "direct", "transition"],
)
def test_absent_objective_zero_never_reads_any_excluded_nonfinite_head(head):
    values = {
        "teacher": [[[0.0, 0.0], [0.0, 0.0]]],
        "direct": [[[0.0, 0.0], [0.0, 0.0]]],
        "transition": [[[0.0, 0.0]]],
    }
    if head == "teacher":
        values[head] = [
            [[float("nan"), float("inf")], [float("-inf"), float("nan")]]
        ]
    elif head == "direct":
        values[head] = [
            [[float("-inf"), float("nan")], [float("nan"), float("inf")]]
        ]
    else:
        values[head] = [[[float("nan"), float("-inf")]]]
    output = _output(values["teacher"], values["direct"], values["transition"])
    labels = torch.tensor([[-1, -1]])
    known = torch.tensor([[False, False]])

    losses = compute_losses(output, labels, known)

    assert losses.teacher.item() == 0
    assert losses.direct.item() == 0
    assert losses.transition.item() == 0
    assert losses.total.item() == 0
    assert torch.isfinite(losses.total)


class _ContextRecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.contexts = []

    def forward(self, batch, label_context):
        self.contexts.append(label_context.detach().clone())
        length = label_context.shape[1]
        context_score = label_context[:, 1:2].float() * self.scale
        teacher = torch.stack(
            (context_score.expand(-1, length), -context_score.expand(-1, length)),
            dim=-1,
        )
        direct = torch.zeros((*label_context.shape, 2), device=label_context.device)
        transition = torch.zeros(
            (label_context.shape[0], max(length - 1, 0), 2),
            device=label_context.device,
        )
        return LimbTransformerOutput(teacher, direct, transition)


def test_false_masked_raw_known_label_is_forced_unknown_before_teacher_context():
    first = _metric_batch(
        [0, 0], [[0.0, 0.0], [0.0, 0.0]], known=[True, False]
    )
    second = _metric_batch(
        [0, 1], [[0.0, 0.0], [0.0, 0.0]], known=[True, False]
    )
    model = _ContextRecordingModel()

    first_metrics = evaluate_epoch(model, [first], "cpu")
    second_metrics = evaluate_epoch(model, [second], "cpu")

    assert first_metrics.teacher_nll == second_metrics.teacher_nll
    assert torch.equal(model.contexts[0], torch.tensor([[0, -1]]))
    assert torch.equal(model.contexts[1], torch.tensor([[0, -1]]))


class _RaiseOnOverfetch:
    def __init__(self, batches, allowed):
        self.batches = batches
        self.allowed = allowed

    def __iter__(self):
        for index, batch in enumerate(self.batches):
            if index >= self.allowed:
                raise AssertionError("loader fetched smoke batch N+1")
            yield batch


def test_smoke_cap_never_fetches_or_collates_batch_n_plus_one():
    batches = [
        _metric_batch([0], [[1.0, 0.0]]),
        _metric_batch([1], [[0.0, 1.0]]),
        _metric_batch([0], [[1.0, 0.0]]),
    ]
    model = _BatchLogitModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = build_scheduler(optimizer, total_updates=2, warmup_fraction=0)

    trained = train_epoch(
        model,
        _RaiseOnOverfetch(batches, 2),
        optimizer,
        scheduler,
        "cpu",
        smoke_batches=2,
    )
    evaluated = evaluate_epoch(
        model, _RaiseOnOverfetch(batches, 2), "cpu", smoke_batches=2
    )

    assert trained.batches == evaluated.batches == 2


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


class _PlanningItem:
    def __init__(self, length, known=True):
        self.length = length
        self.label_mask = torch.full((length,), known, dtype=torch.bool).numpy()

    def __len__(self):
        return self.length


def test_schedule_plan_materializes_variable_epoch_packing_and_exact_updates():
    lengths = [9, 8, 7, 4, 3, 2, 1]
    items = [
        _PlanningItem(length, known=index != 0)
        for index, length in enumerate(lengths)
    ]
    sampler = LengthBucketBatchSampler(
        lengths, 16, bucket_size=len(lengths), seed=31
    )
    sampler.set_epoch(77)
    loader = torch.utils.data.DataLoader(
        items, batch_sampler=sampler, collate_fn=lambda batch: batch
    )

    plan = build_schedule_plan(loader, max_epochs=2, smoke_batches=None)

    assert [epoch["batch_count"] for epoch in plan["epochs"]] == [4, 5]
    assert [epoch["update_count"] for epoch in plan["epochs"]] == [3, 4]
    assert plan["total_updates"] == 7
    assert plan["smoke_batches"] is None
    assert sampler.epoch == 77
    assert plan["plan_hash"] == build_schedule_plan(
        loader, max_epochs=2, smoke_batches=None
    )["plan_hash"]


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
    scheduler = build_scheduler(optimizer, total_updates=1, warmup_fraction=0)
    optimizer.step()
    scheduler.step()
    history = [
        training._history_row(1, 1, 0.0, _zero_metrics(0.5), _zero_metrics(0.25)),
    ]
    history[0]["train_updates"] = 1

    save_checkpoint(
        path,
        model,
        _stats(),
        "dataset-abc",
        260831,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        global_step=1,
        best_teacher_nll=0.25,
        stale_epochs=0,
        history=history,
    )
    loaded, stats, metadata = load_checkpoint(path, "singles", "dataset-abc")

    assert loaded.config == model.config
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected)
    assert stats == _stats()
    assert metadata["training_config"] == TrainingConfig().to_dict()
    assert metadata["seed"] == 260831
    assert metadata["epoch"] == 1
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


def _prepared_epoch_transaction(output: Path, previous: dict, following: dict):
    output.mkdir(exist_ok=True)
    for name, content in previous.items():
        (output / name).write_bytes(content)
    transaction = output / training._EPOCH_TRANSACTION_NAME
    transaction.mkdir()
    (transaction / "previous").mkdir()
    (transaction / "next").mkdir()
    for name, content in following.items():
        (transaction / "next" / name).write_bytes(content)
    return transaction


@pytest.mark.parametrize(
    "failure_target", ["history.csv", "best.pt", "last.pt", "commit.marker"]
)
def test_epoch_transaction_failure_restores_previous_coherent_set(
    tmp_path, monkeypatch, failure_target
):
    names = training._EPOCH_ARTIFACTS
    previous = {name: f"old-{name}".encode() for name in names}
    following = {name: f"new-{name}".encode() for name in names}
    output = tmp_path / failure_target.replace(".", "-")
    transaction = _prepared_epoch_transaction(output, previous, following)
    original_install = training._install_transaction_artifact
    original_write = training._atomic_write_bytes

    def injected_install(output_path, transaction_path, name):
        if name == failure_target:
            raise OSError(f"injected {name} replacement failure")
        return original_install(output_path, transaction_path, name)

    def injected_write(path, content):
        if path.name == failure_target == "commit.marker":
            raise OSError("injected commit marker replacement failure")
        return original_write(path, content)

    monkeypatch.setattr(training, "_install_transaction_artifact", injected_install)
    monkeypatch.setattr(training, "_atomic_write_bytes", injected_write)
    with pytest.raises(OSError, match="injected"):
        training._commit_prepared_epoch_transaction(output, transaction, 2)

    assert not transaction.exists()
    assert {name: (output / name).read_bytes() for name in names} == previous


@pytest.mark.parametrize("committed", [False, True])
def test_leftover_epoch_transaction_recovers_at_defined_commit_point(
    tmp_path, monkeypatch, committed
):
    names = training._EPOCH_ARTIFACTS
    previous = {name: f"old-{name}".encode() for name in names}
    following = {name: f"new-{name}".encode() for name in names}
    output = tmp_path / ("committed" if committed else "prepared")
    transaction = _prepared_epoch_transaction(output, previous, following)
    original_retire = training._retire_transaction_tree
    original_rollback = training._rollback_epoch_transaction
    original_install = training._install_transaction_artifact
    if committed:
        monkeypatch.setattr(
            training,
            "_retire_transaction_tree",
            lambda *args: (_ for _ in ()).throw(OSError("injected cleanup failure")),
        )
        with pytest.raises(OSError, match="cleanup"):
            training._commit_prepared_epoch_transaction(output, transaction, 2)
    else:
        def fail_second(output_path, transaction_path, name):
            if name == "best.pt":
                raise OSError("injected interrupted install")
            return original_install(output_path, transaction_path, name)

        monkeypatch.setattr(training, "_install_transaction_artifact", fail_second)
        monkeypatch.setattr(
            training,
            "_rollback_epoch_transaction",
            lambda *args: (_ for _ in ()).throw(OSError("injected rollback interruption")),
        )
        with pytest.raises(OSError, match="rollback"):
            training._commit_prepared_epoch_transaction(output, transaction, 2)

    monkeypatch.setattr(training, "_retire_transaction_tree", original_retire)
    monkeypatch.setattr(training, "_rollback_epoch_transaction", original_rollback)
    monkeypatch.setattr(training, "_install_transaction_artifact", original_install)
    training._recover_epoch_transaction(output)

    expected = following if committed else previous
    assert not transaction.exists()
    assert {name: (output / name).read_bytes() for name in names} == expected


@pytest.mark.parametrize(
    "cleanup_step",
    ["rename", "retired_parent_fsync", "garbage_remove", "garbage_parent_fsync"],
)
def test_transaction_cleanup_is_crash_idempotent_at_every_step(
    tmp_path, monkeypatch, cleanup_step
):
    names = training._EPOCH_ARTIFACTS
    previous = {name: f"old-{name}".encode() for name in names}
    following = {name: f"new-{name}".encode() for name in names}
    output = tmp_path / cleanup_step
    transaction = _prepared_epoch_transaction(output, previous, following)
    hook_names = {
        "rename": "_rename_transaction_noreplace",
        "retired_parent_fsync": "_fsync_retired_transaction_parent",
        "garbage_remove": "_remove_garbage_tree",
        "garbage_parent_fsync": "_fsync_garbage_cleanup",
    }
    hook_name = hook_names[cleanup_step]
    original = getattr(training, hook_name)
    monkeypatch.setattr(
        training,
        hook_name,
        lambda *args: (_ for _ in ()).throw(OSError(f"crash at {cleanup_step}")),
    )

    if cleanup_step in {"rename", "retired_parent_fsync"}:
        with pytest.raises(OSError, match="crash"):
            training._commit_prepared_epoch_transaction(output, transaction, 2)
    else:
        training._commit_prepared_epoch_transaction(output, transaction, 2)
    monkeypatch.setattr(training, hook_name, original)

    training._recover_epoch_transaction(output)
    training._recover_epoch_transaction(output)

    assert not transaction.exists()
    assert not list(output.glob(f"{training._EPOCH_GARBAGE_PREFIX}*"))
    assert {name: (output / name).read_bytes() for name in names} == following


@pytest.mark.parametrize("symlink_is_root", [False, True])
def test_retired_garbage_symlinks_are_unlinked_without_following(
    tmp_path, symlink_is_root
):
    output = tmp_path / ("root-link" if symlink_is_root else "child-link")
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "protected.txt"
    protected.write_text("safe")
    garbage = output / f"{training._EPOCH_GARBAGE_PREFIX}leftover"
    if symlink_is_root:
        garbage.symlink_to(outside, target_is_directory=True)
    else:
        garbage.mkdir()
        (garbage / "outside-link").symlink_to(outside, target_is_directory=True)

    training._recover_epoch_transaction(output)
    training._recover_epoch_transaction(output)

    assert not garbage.exists()
    assert protected.read_text() == "safe"


@pytest.mark.parametrize("symlink_is_root", [False, True])
def test_resume_cleans_garbage_symlinks_before_active_output_sweep(
    tmp_path, monkeypatch, symlink_is_root
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / ("resume-root-garbage" if symlink_is_root else "resume-child-garbage")
    config = TrainingConfig(max_epochs=1, warmup_fraction=0)
    train_model(
        _tiny_model(91),
        [_model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-garbage",
        91,
        output,
        device="cpu",
        config=config,
    )
    outside = tmp_path / f"foreign-{symlink_is_root}"
    outside.mkdir()
    protected = outside / "protected.txt"
    protected.write_text("safe")
    garbage = output / f"{training._EPOCH_GARBAGE_PREFIX}resume"
    if symlink_is_root:
        garbage.symlink_to(outside, target_is_directory=True)
    else:
        garbage.mkdir()
        (garbage / "foreign-link").symlink_to(outside, target_is_directory=True)

    result = train_model(
        _tiny_model(91),
        [],
        [],
        _stats(),
        "dataset-garbage",
        91,
        output,
        device="cpu",
        config=config,
        resume=True,
    )

    assert result["epochs_completed"] == 1
    assert not garbage.exists()
    assert protected.read_text() == "safe"


def test_resume_survives_garbage_directory_swap_to_foreign_symlink(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / "resume-garbage-swap"
    config = TrainingConfig(max_epochs=1, warmup_fraction=0)
    train_model(
        _tiny_model(92),
        [_model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-garbage-swap",
        92,
        output,
        device="cpu",
        config=config,
    )
    outside = tmp_path / "foreign-swap"
    outside.mkdir()
    protected = outside / "protected.txt"
    protected.write_text("safe")
    garbage = output / f"{training._EPOCH_GARBAGE_PREFIX}swap"
    garbage.mkdir()
    original_rmtree = shutil.rmtree
    swapped = False

    def swap_then_remove(path, *args, dir_fd=None, **kwargs):
        nonlocal swapped
        if not swapped and path == garbage.name and dir_fd is not None:
            swapped = True
            os.rmdir(path, dir_fd=dir_fd)
            os.symlink(outside, path, dir_fd=dir_fd, target_is_directory=True)
        return original_rmtree(path, *args, dir_fd=dir_fd, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", swap_then_remove)
    result = train_model(
        _tiny_model(92),
        [],
        [],
        _stats(),
        "dataset-garbage-swap",
        92,
        output,
        device="cpu",
        config=config,
        resume=True,
    )

    assert swapped
    assert result["epochs_completed"] == 1
    assert not garbage.exists()
    assert protected.read_text() == "safe"


def test_resume_recovers_interrupted_epoch_before_loading_last_checkpoint(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / "resume-recovery"
    config = TrainingConfig(max_epochs=1, warmup_fraction=0)
    train_model(
        _tiny_model(82),
        [_model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-recovery",
        82,
        output,
        device="cpu",
        config=config,
    )
    previous = {
        name: (output / name).read_bytes() for name in training._EPOCH_ARTIFACTS
    }
    following = {name: f"partial-new-{name}".encode() for name in previous}
    transaction = _prepared_epoch_transaction(output, previous, following)
    original_install = training._install_transaction_artifact
    original_rollback = training._rollback_epoch_transaction

    def fail_second(output_path, transaction_path, name):
        if name == "best.pt":
            raise OSError("simulated process interruption")
        return original_install(output_path, transaction_path, name)

    monkeypatch.setattr(training, "_install_transaction_artifact", fail_second)
    monkeypatch.setattr(
        training,
        "_rollback_epoch_transaction",
        lambda *args: (_ for _ in ()).throw(OSError("simulated process exit")),
    )
    with pytest.raises(OSError, match="process exit"):
        training._commit_prepared_epoch_transaction(output, transaction, 2)
    monkeypatch.setattr(training, "_install_transaction_artifact", original_install)
    monkeypatch.setattr(training, "_rollback_epoch_transaction", original_rollback)

    class NoFetch:
        def __iter__(self):
            raise AssertionError("terminal recovery fetched a loader")

        def __len__(self):
            raise AssertionError("terminal recovery sized a loader")

    result = train_model(
        _tiny_model(82),
        NoFetch(),
        NoFetch(),
        _stats(),
        "dataset-recovery",
        82,
        output,
        device="cpu",
        config=config,
        resume=True,
    )
    assert result["epochs_completed"] == 1
    assert not transaction.exists()
    assert {
        name: (output / name).read_bytes() for name in training._EPOCH_ARTIFACTS
    } == previous


def test_resume_refuses_malformed_epoch_transaction_before_checkpoint_load(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / "malformed-recovery"
    output.mkdir()
    (output / "last.pt").write_bytes(b"would not load")
    transaction = output / training._EPOCH_TRANSACTION_NAME
    transaction.mkdir()
    (transaction / "journal.json").write_bytes(b"not-json")

    with pytest.raises(RuntimeError, match="journal is malformed"):
        train_model(
            _tiny_model(),
            [],
            [],
            _stats(),
            "dataset-recovery",
            1,
            output,
            device="cpu",
            config=TrainingConfig(max_epochs=1),
            resume=True,
        )


def test_resume_refuses_visible_history_outside_the_committed_artifact_set(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / "history-tamper"
    config = TrainingConfig(max_epochs=1, warmup_fraction=0)
    train_model(
        _tiny_model(84),
        [_model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-history",
        84,
        output,
        device="cpu",
        config=config,
    )
    (output / "history.csv").write_bytes(
        (output / "history.csv").read_bytes() + b"tampered\n"
    )

    with pytest.raises(ValueError, match="history.csv"):
        train_model(
            _tiny_model(84),
            [],
            [],
            _stats(),
            "dataset-history",
            84,
            output,
            device="cpu",
            config=config,
            resume=True,
        )


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("semantic_model_config", "model config|identity"),
        ("seed", "identity"),
        ("dataset_checksum", "dataset checksum"),
        ("normalization", "identity"),
        ("training_config", "identity"),
    ],
)
def test_resume_binds_best_and_last_run_identity(
    tmp_path, monkeypatch, mutation, message
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / f"identity-{mutation}"
    model_config = LimbTransformerConfig(
        "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0
    )
    config = TrainingConfig(max_epochs=1, warmup_fraction=0)
    train_model(
        LimbTransformer(model_config),
        [_model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-identity",
        93,
        output,
        device="cpu",
        config=config,
    )
    loaded, _, _ = load_checkpoint(
        output / "best.pt", "singles", "dataset-identity"
    )
    assert loaded.config == model_config

    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    if mutation == "semantic_model_config":
        best["model_config"]["n_heads"] = 8
    elif mutation == "seed":
        best["seed"] += 1
    elif mutation == "dataset_checksum":
        best["dataset_checksum"] = "different-dataset"
    elif mutation == "normalization":
        best["normalization_stats"]["mean"][0] = 9.0
    else:
        best["training_config"]["weight_decay"] = 0.2
    torch.save(best, output / "best.pt")

    with pytest.raises(ValueError, match=message):
        train_model(
            LimbTransformer(model_config),
            [],
            [],
            _stats(),
            "dataset-identity",
            93,
            output,
            device="cpu",
            config=config,
            resume=True,
        )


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

    class NoFetch:
        def __len__(self):
            return 1

        def __iter__(self):
            raise AssertionError("patience-boundary resume fetched a loader")

        def __getitem__(self, index):
            raise AssertionError("patience-boundary resume fetched a loader")

    resumed = train_model(
        _tiny_model(),
        NoFetch(),
        NoFetch(),
        _stats(),
        "dataset-abc",
        260831,
        output,
        device="cpu",
        config=config,
        resume=True,
    )
    assert resumed["epochs_completed"] == 2
    assert resumed["global_step"] == 2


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
    _, _, best = load_checkpoint(output / "best.pt", "singles", "dataset-abc")
    _, _, last = load_checkpoint(output / "last.pt", "singles", "dataset-abc")
    assert best["smoke_batches"] == last["smoke_batches"] == 2
    assert best["total_updates"] == last["total_updates"] == 2
    assert best["schedule_plan_hash"] == last["schedule_plan_hash"]
    assert last["schedule_plan"]["epochs"][0]["update_count"] == 2
    assert last["scheduler_state"]["_last_lr"] == [0.0]

    with pytest.raises(ValueError, match="smoke_batches|schedule plan"):
        train_model(
            _tiny_model(),
            [_model_batch(), _model_batch(), _model_batch()],
            [_model_batch(), _model_batch(), _model_batch()],
            _stats(),
            "dataset-abc",
            260831,
            output,
            device="cpu",
            config=TrainingConfig(max_epochs=5, patience=5),
            smoke_batches=1,
            resume=True,
        )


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


def test_negative_seed_is_rejected_by_seed_save_and_train(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="seed must be nonnegative"):
        training.seed_everything(-1)
    with pytest.raises(ValueError, match="seed must be nonnegative"):
        save_checkpoint(tmp_path / "bad.pt", _tiny_model(), _stats(), "abc", -1)

    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    with pytest.raises(ValueError, match="seed must be nonnegative"):
        train_model(
            _tiny_model(),
            [_model_batch()],
            [_model_batch()],
            _stats(),
            "abc",
            -1,
            tmp_path / "negative",
            device="cpu",
            config=TrainingConfig(max_epochs=1),
        )


@pytest.fixture
def valid_trained_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    output = tmp_path / "valid"
    train_model(
        _tiny_model(72),
        [_model_batch(), _model_batch()],
        [_model_batch()],
        _stats(),
        "dataset-valid",
        72,
        output,
        device="cpu",
        config=TrainingConfig(max_epochs=1, warmup_fraction=0),
    )
    return torch.load(output / "last.pt", map_location="cpu", weights_only=True)


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("history_schema", "history"),
        ("history_nan", "history"),
        ("history_order", "history"),
        ("best_infinite", "best_teacher_nll"),
        ("global_scheduler", "scheduler|global_step"),
        ("stale", "stale"),
        ("schedule_hash", "schedule plan"),
        ("version", "versions"),
        ("negative_seed", "seed"),
        ("optimizer_shape", "optimizer"),
        ("optimizer_lr", "optimizer.*lr|learning rate"),
        ("optimizer_weight_decay", "weight_decay"),
        ("optimizer_betas", "betas"),
        ("optimizer_eps", "eps"),
        ("optimizer_params", "parameter membership|params"),
        ("optimizer_params_missing", "parameter membership|params"),
        ("optimizer_group_count", "group count"),
        ("optimizer_initial_lr", "initial_lr"),
        ("optimizer_maximize", "maximize"),
        ("optimizer_state_missing", "state.*schema"),
        ("optimizer_state_extra", "state.*schema"),
        ("optimizer_wrong_step", "step"),
        ("scheduler_last_lr", "scheduler.*learning rate|_last_lr"),
        ("scheduler_base_lr", "base.*learning|base_lrs"),
    ],
)
def test_checkpoint_tamper_matrix_is_rejected(
    tmp_path, valid_trained_checkpoint, mutation, message
):
    payload = valid_trained_checkpoint
    if mutation == "history_schema":
        payload["history"][0].pop("train_tokens")
    elif mutation == "history_nan":
        payload["history"][0]["validation_teacher_nll"] = float("nan")
    elif mutation == "history_order":
        payload["history"].append(dict(payload["history"][0]))
        payload["epoch"] = 2
    elif mutation == "best_infinite":
        payload["best_teacher_nll"] = float("inf")
    elif mutation == "global_scheduler":
        payload["global_step"] += 1
    elif mutation == "stale":
        payload["stale_epochs"] = 1
    elif mutation == "schedule_hash":
        payload["schedule_plan_hash"] = "0" * 64
    elif mutation == "version":
        payload["versions"].pop("numpy")
    elif mutation == "negative_seed":
        payload["seed"] = -1
    elif mutation == "optimizer_shape":
        optimizer_state = payload["optimizer_state"]["state"]
        first = next(iter(optimizer_state.values()))
        first["exp_avg"] = first["exp_avg"].reshape(-1)[:1]
    elif mutation == "optimizer_lr":
        payload["optimizer_state"]["param_groups"][0]["lr"] = 1e-4
    elif mutation == "optimizer_weight_decay":
        payload["optimizer_state"]["param_groups"][0]["weight_decay"] = 0.2
    elif mutation == "optimizer_betas":
        payload["optimizer_state"]["param_groups"][0]["betas"] = (0.8, 0.999)
    elif mutation == "optimizer_eps":
        payload["optimizer_state"]["param_groups"][0]["eps"] = 1e-5
    elif mutation == "optimizer_params":
        group = payload["optimizer_state"]["param_groups"][0]
        group["params"] = list(reversed(group["params"]))
    elif mutation == "optimizer_params_missing":
        payload["optimizer_state"]["param_groups"][0]["params"].pop()
    elif mutation == "optimizer_group_count":
        payload["optimizer_state"]["param_groups"].append(
            dict(payload["optimizer_state"]["param_groups"][0])
        )
    elif mutation == "optimizer_initial_lr":
        payload["optimizer_state"]["param_groups"][0]["initial_lr"] = 1e-4
    elif mutation == "optimizer_maximize":
        payload["optimizer_state"]["param_groups"][0]["maximize"] = True
    elif mutation == "optimizer_state_missing":
        first = next(iter(payload["optimizer_state"]["state"].values()))
        first.pop("exp_avg")
    elif mutation == "optimizer_state_extra":
        first = next(iter(payload["optimizer_state"]["state"].values()))
        first["unexpected"] = torch.tensor(0.0)
    elif mutation == "optimizer_wrong_step":
        first = next(iter(payload["optimizer_state"]["state"].values()))
        first["step"] = torch.tensor(float(payload["global_step"] + 1))
    elif mutation == "scheduler_last_lr":
        payload["scheduler_state"]["_last_lr"] = [1e-4]
    else:
        payload["scheduler_state"]["base_lrs"] = [1e-4]
    path = tmp_path / f"tampered-{mutation}.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match=message):
        load_checkpoint(path, "singles", "dataset-valid")


def test_transition_head_without_gradients_has_no_adam_state_and_resumes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(training, "_repository_root", lambda: tmp_path.resolve())
    config = TrainingConfig(max_epochs=2, patience=2, warmup_fraction=0)
    output = tmp_path / "transition-no-gradient"
    batch = _model_batch((0,))
    original_train_epoch = training.train_epoch
    calls = 0

    def interrupt_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated epoch boundary interruption")
        return original_train_epoch(*args, **kwargs)

    monkeypatch.setattr(training, "train_epoch", interrupt_second_epoch)
    with pytest.raises(RuntimeError, match="boundary interruption"):
        train_model(
            _tiny_model(94),
            [batch],
            [batch],
            _stats(),
            "dataset-no-transition-gradient",
            94,
            output,
            device="cpu",
            config=config,
        )
    monkeypatch.setattr(training, "train_epoch", original_train_epoch)

    last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    parameter_names = [name for name, _ in _tiny_model(94).named_parameters()]
    transition_ids = {
        index
        for index, name in enumerate(parameter_names)
        if name.startswith("transition_head")
    }
    assert transition_ids
    assert transition_ids.isdisjoint(last["optimizer_state"]["state"])

    result = train_model(
        _tiny_model(94),
        [batch],
        [batch],
        _stats(),
        "dataset-no-transition-gradient",
        94,
        output,
        device="cpu",
        config=config,
        resume=True,
    )
    assert result["epochs_completed"] == 2
    assert result["global_step"] == 2


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("parameter_nan", "nonfinite"),
        ("parameter_inf", "nonfinite"),
        ("floating_buffer_inf", "nonfinite"),
        ("wrong_dtype", "dtype"),
        ("missing_key", "keys"),
        ("extra_key", "keys"),
    ],
)
def test_checkpoint_rejects_nonfinite_or_wrong_dtype_model_state(
    tmp_path, valid_trained_checkpoint, mutation, message
):
    payload = valid_trained_checkpoint
    first_name = next(iter(payload["model_state"]))
    if mutation == "parameter_nan":
        payload["model_state"][first_name].reshape(-1)[0] = float("nan")
    elif mutation == "parameter_inf":
        payload["model_state"][first_name].reshape(-1)[0] = float("inf")
    elif mutation == "floating_buffer_inf":
        payload["model_state"]["synthetic_floating_buffer"] = torch.tensor(
            float("inf")
        )
    elif mutation == "wrong_dtype":
        payload["model_state"][first_name] = payload["model_state"][first_name].to(
            torch.float64
        )
    elif mutation == "missing_key":
        payload["model_state"].pop(first_name)
    else:
        payload["model_state"]["synthetic_integer_buffer"] = torch.tensor(1)
    path = tmp_path / f"tampered-state-{mutation}.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match=message):
        load_checkpoint(path, "singles", "dataset-valid")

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
        training_config=TrainingConfig(learning_rate=1e-3),
        epoch=1,
        global_step=1,
        best_teacher_nll=evaluated.teacher_nll,
        stale_epochs=0,
        history=[
            training._history_row(
                1,
                1,
                optimizer.param_groups[0]["lr"],
                trained,
                evaluated,
            )
        ],
    )
    loaded, stats, metadata = load_checkpoint(path, "singles", "dataset-cuda")
    assert stats == _stats()
    assert metadata["global_step"] == 1
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected.cpu())

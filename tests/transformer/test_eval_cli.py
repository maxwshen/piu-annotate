import json
import hashlib
import builtins
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import cli.limbuse.eval_transformer as eval_cli
from cli.limbuse.eval_transformer import build_parser, main
from piu_annotate.formats.chart import ChartStruct
from piu_annotate.transformer.dataset import (
    NormalizationStats,
    chartstruct_to_sequence,
)
from piu_annotate.transformer.evaluation import (
    EVALUATION_MODES,
    MODEL_FAMILIES,
    EvaluationChart,
    FREEZE_SCHEMA_VERSION,
    VALIDATION_SUMMARY_SCHEMA_VERSION,
    append_transformer_freeze,
    create_baseline_freeze,
    evaluate_lightgbm_cold_start,
    evaluate_lightgbm_realistic,
    evaluate_lightgbm_teacher_forced,
    evaluate_transformer_cold_start,
    evaluate_transformer_realistic,
    evaluate_transformer_teacher_forced,
    measure_prediction_violations,
    records_to_frame,
    validate_test_freeze,
)
import piu_annotate.transformer.evaluation as evaluation
from piu_annotate.transformer.model import LimbTransformerOutput
from piu_annotate.transformer.model import LimbTransformer, LimbTransformerConfig
from piu_annotate.transformer.training import save_checkpoint


def _chart(tmp_path: Path) -> EvaluationChart:
    path = tmp_path / "tiny.csv"
    pd.DataFrame(
        {
            "Time": [0.0, 1.0, 2.0],
            "Beat": [0.0, 1.0, 2.0],
            "Line": ["`10000", "`01000", "`00100"],
            "Line with active holds": ["`10000", "`01000", "`00100"],
            "Limb annotation": ["l", "?", "r"],
            "Metadata": [json.dumps({"TITLE": "Tiny", "METER": "10"}), "", ""],
        }
    ).to_csv(path, index=False)
    chart = ChartStruct.from_file(str(path))
    return EvaluationChart("chart-a", chart, chartstruct_to_sequence("chart-a", chart))


class _FixedLGBM:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=np.float64)

    def predict_prob(self, points):
        probabilities = self.probabilities[: len(points)]
        return np.stack((1.0 - probabilities, probabilities), axis=1)

    def predict(self, points):
        return (self.predict_prob(points)[:, 1] >= 0.5).astype(np.int64)

    def predict_log_prob(self, points):
        return np.log(self.predict_prob(points))


class _FixedTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.config = SimpleNamespace(mode="singles")
        self.encode_calls = 0
        self.teacher_contexts = []

    def encode_chart(self, batch):
        self.encode_calls += 1
        return torch.zeros((1, 3, 2), device=self.weight.device)

    def teacher_logits_from_hidden(self, hidden, context, padding_mask):
        self.teacher_contexts.append(context.detach().cpu().clone())
        return torch.tensor(
            [[[0.0, 2.0], [1.0, 0.0], [2.0, 0.0]]],
            device=hidden.device,
        )

    def heads_from_hidden(self, hidden, context, padding_mask):
        return LimbTransformerOutput(
            teacher_logits=torch.zeros((1, 3, 2), device=hidden.device),
            direct_logits=torch.tensor(
                [[[2.0, 0.0], [0.0, 1.0], [0.0, 2.0]]],
                device=hidden.device,
            ),
            transition_logits=torch.zeros((1, 2, 2), device=hidden.device),
        )


def _suite():
    return SimpleNamespace(
        model_arrowlimbs_to_limb=_FixedLGBM([0.25, 0.75, 0.9]),
        model_arrows_to_limb=_FixedLGBM([0.2, 0.8, 0.6]),
        model_arrows_to_matchnext=_FixedLGBM([0.4, 0.6, 0.4]),
        model_arrows_to_matchprev=_FixedLGBM([0.6, 0.4, 0.6]),
    )


def _normalization():
    return NormalizationStats((0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0))


def test_model_families_share_prediction_schema_and_unknowns_are_excluded(tmp_path):
    item = _chart(tmp_path)
    lightgbm = evaluate_lightgbm_teacher_forced(
        [item], _suite(), split="val", model_id="lgbm-a", timer=lambda: 1.0
    )
    transformer = evaluate_transformer_teacher_forced(
        [item],
        _FixedTransformer(),
        _normalization(),
        split="val",
        model_id="transformer-a",
        seed=7,
        timer=lambda: 1.0,
    )

    left = records_to_frame(lightgbm)
    right = records_to_frame(transformer)
    assert list(left.columns) == list(right.columns)
    assert left.arrow_index.tolist() == [0, 2]
    assert right.arrow_index.tolist() == [0, 2]
    assert set(left.evaluation_mode) == {"teacher_forced"}
    assert set(right.evaluation_mode) == {"teacher_forced"}


def test_primary_and_cold_probabilities_use_the_requested_heads(tmp_path):
    item = _chart(tmp_path)
    model = _FixedTransformer()

    lgbm_teacher = records_to_frame(
        evaluate_lightgbm_teacher_forced(
            [item], _suite(), split="val", model_id="lgbm-a", timer=lambda: 1.0
        )
    )
    lgbm_cold = records_to_frame(
        evaluate_lightgbm_cold_start(
            [item], _suite(), split="val", model_id="lgbm-a", timer=lambda: 1.0
        )
    )
    transformer_teacher = records_to_frame(
        evaluate_transformer_teacher_forced(
            [item],
            model,
            _normalization(),
            split="val",
            model_id="transformer-a",
            seed=7,
            timer=lambda: 1.0,
        )
    )
    transformer_cold = records_to_frame(
        evaluate_transformer_cold_start(
            [item],
            _FixedTransformer(),
            _normalization(),
            split="val",
            model_id="transformer-a",
            seed=7,
            timer=lambda: 1.0,
        )
    )

    assert lgbm_teacher.prob_right.tolist() == [0.25, 0.9]
    assert lgbm_cold.prob_right.tolist() == [0.2, 0.6]
    assert transformer_teacher.prob_right.tolist() == pytest.approx(
        [0.8807970779778823, 0.11920292202211755]
    )
    assert transformer_cold.prob_right.tolist() == pytest.approx(
        [0.11920292202211755, 0.8807970779778823]
    )
    assert model.encode_calls == 1
    assert model.teacher_contexts[0].tolist() == [[0, -1, 1]]


def test_transformer_teacher_probability_is_invariant_to_its_own_gold_label(tmp_path):
    item = _chart(tmp_path)
    changed_labels = item.sequence.labels.copy()
    changed_labels[0] = 1
    changed = EvaluationChart(
        item.chart_id,
        item.chart,
        replace(item.sequence, labels=changed_labels),
    )
    torch.manual_seed(9)
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=8, n_heads=2, n_layers=1, ff_dim=16, dropout=0.0
        )
    ).eval()

    original = records_to_frame(
        evaluate_transformer_teacher_forced(
            [item],
            model,
            _normalization(),
            split="val",
            model_id="checkpoint-a",
            seed=9,
        )
    )
    modified = records_to_frame(
        evaluate_transformer_teacher_forced(
            [changed],
            model,
            _normalization(),
            split="val",
            model_id="checkpoint-a",
            seed=9,
        )
    )

    assert original.loc[original.arrow_index == 0, "prob_right"].iloc[0] == (
        modified.loc[modified.arrow_index == 0, "prob_right"].iloc[0]
    )


def test_violation_measurement_does_not_mutate_labels_or_chart(tmp_path):
    item = _chart(tmp_path)
    labels = np.asarray([0, 1, 1], dtype=np.int64)
    original_labels = labels.copy()
    original_frame = item.chart.df.copy(deep=True)

    result = measure_prediction_violations(item.chart, labels)

    np.testing.assert_array_equal(labels, original_labels)
    pd.testing.assert_frame_equal(item.chart.df, original_frame)
    assert set(result) == {
        "multihit_same_limb",
        "active_hold_conflict",
        "bracketability_hold_start",
        "run_pattern",
        "total",
        "reasons",
    }


def _five_arrow_chart(tmp_path: Path) -> EvaluationChart:
    path = tmp_path / "five.csv"
    lines = ["`10000", "`01000", "`00100", "`00010", "`00001"]
    pd.DataFrame(
        {
            "Time": np.arange(5, dtype=float),
            "Beat": np.arange(5, dtype=float),
            "Line": lines,
            "Line with active holds": lines,
            "Limb annotation": ["l", "r", "l", "r", "l"],
            "Metadata": [json.dumps({"TITLE": "Five", "METER": "10"})] + [""] * 4,
        }
    ).to_csv(path, index=False)
    chart = ChartStruct.from_file(str(path))
    return EvaluationChart("chart-five", chart, chartstruct_to_sequence("chart-five", chart))


def test_realistic_records_keep_calibrated_raw_and_explicit_hard_final_probabilities(
    tmp_path,
):
    item = _five_arrow_chart(tmp_path)
    probabilities = [0.2, 0.8, 0.3, 0.7, 0.4]
    suite = SimpleNamespace(
        model_arrows_to_limb=_FixedLGBM(probabilities),
        model_arrowlimbs_to_limb=_FixedLGBM(probabilities),
        model_arrows_to_matchnext=_FixedLGBM([0.4] * 5),
        model_arrows_to_matchprev=_FixedLGBM([0.4] * 5),
    )

    result = evaluate_lightgbm_realistic(
        [item], suite, split="val", model_id="lgbm-a"
    )
    frame = records_to_frame(result)
    raw = frame.loc[~frame.post_tactics]
    final = frame.loc[frame.post_tactics]

    assert raw.prob_right.tolist() == probabilities
    assert set(final.prob_right).issubset({0.0, 1.0})
    assert len(raw) == len(final) == 5
    assert result.metadata["probability_source"]["post_tactics_true"] == (
        "hard_final_label_0_or_1"
    )
    assert result.metadata["runtime"]["arrow_count"] == 5


def test_transformer_realistic_uses_raw_and_final_stages(tmp_path):
    item = _five_arrow_chart(tmp_path)
    torch.manual_seed(3)
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=8, n_heads=2, n_layers=1, ff_dim=16, dropout=0.0
        )
    )

    result = evaluate_transformer_realistic(
        [item],
        model,
        _normalization(),
        split="val",
        model_id="checkpoint-a",
        seed=3,
    )
    frame = records_to_frame(result)

    assert set(frame.post_tactics) == {False, True}
    assert len(frame) == 10
    assert result.metadata["legacy_pipeline_skipped_count"] == 0
    assert set(result.metadata["violations"]) == {"raw", "final"}


def test_cuda_timing_synchronizes_only_immediately_around_inference(monkeypatch):
    events = []
    times = iter((10.0, 10.25))
    monkeypatch.setattr(
        evaluation,
        "_synchronize_cuda",
        lambda device: events.append(("synchronize", str(device))),
    )

    value, elapsed = evaluation._timed_inference(
        lambda: events.append(("inference",)) or 7,
        torch.device("cuda:2"),
        lambda: events.append(("timer",)) or next(times),
    )

    assert value == 7
    assert elapsed == 0.25
    assert events == [
        ("synchronize", "cuda:2"),
        ("timer",),
        ("inference",),
        ("synchronize", "cuda:2"),
        ("timer",),
    ]


@pytest.mark.cuda
def test_transformer_evaluator_runs_cuda_bfloat16_with_peak_memory(tmp_path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 evaluation requires a supported CUDA GPU")
    item = _chart(tmp_path)
    model = LimbTransformer(
        LimbTransformerConfig(
            "singles", d_model=16, n_heads=4, n_layers=1, ff_dim=32, dropout=0.0
        )
    ).cuda().to(torch.bfloat16).train()

    result = evaluate_transformer_cold_start(
        [item],
        model,
        _normalization(),
        split="val",
        model_id="cuda-checkpoint",
        seed=3,
    )

    assert len(result) == 2
    assert result.metadata["runtime"]["device"] == "cuda:0"
    assert result.metadata["runtime"]["peak_cuda_memory_bytes"] > 0
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())


def test_cli_help_has_six_matrix_combinations_and_common_paths(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit, match="0"):
        parser.parse_args(["--help"])
    output = capsys.readouterr().out
    for option in (
        "--model_family",
        "--evaluation_mode",
        "--split",
        "--singles_or_doubles",
        "--dataset_root",
        "--model_root",
        "--model_config",
        "--checkpoint",
        "--output_root",
        "--frozen_config",
    ):
        assert option in output
    assert len(MODEL_FAMILIES) * len(EVALUATION_MODES) == 6


def test_cli_rejects_family_specific_missing_model_before_dataset_access(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("dataset must not be accessed")

    monkeypatch.setattr(
        "piu_annotate.transformer.evaluation.load_selected_evaluation_charts",
        forbidden,
    )
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--model_family",
                "transformer",
                "--evaluation_mode",
                "cold_start",
                "--split",
                "val",
                "--singles_or_doubles",
                "singles",
                "--dataset_root",
                "missing",
                "--output_root",
                "artifacts/evaluations/missing",
            ]
        )


@pytest.mark.parametrize("family", MODEL_FAMILIES)
@pytest.mark.parametrize("evaluation_mode", EVALUATION_MODES)
def test_cli_dispatches_every_family_mode_combination(
    family, evaluation_mode, monkeypatch, capsys
):
    calls = []
    fake_result = SimpleNamespace(records=(object(),), metadata={"runtime": {}})
    monkeypatch.setattr(eval_cli, "precomputed_dataset_checksum", lambda root: "d" * 64)
    monkeypatch.setattr(eval_cli, "load_selected_evaluation_charts", lambda *args: (object(),))
    monkeypatch.setattr(
        eval_cli,
        "load_clean_model_suite",
        lambda *args: (object(), {"model_hashes": {}}),
    )
    monkeypatch.setattr(
        eval_cli,
        "load_transformer_for_evaluation",
        lambda *args, **kwargs: (
            object(),
            _normalization(),
            {
                "schema_version": "checkpoint-v1",
                "model_config": {},
                "training_config": {},
                "seed": 7,
            },
            "c" * 64,
        ),
    )

    def evaluator(*args, **kwargs):
        calls.append((family, evaluation_mode, kwargs["model_id"]))
        return fake_result

    monkeypatch.setattr(eval_cli, f"evaluate_{family}_{evaluation_mode}", evaluator)
    monkeypatch.setattr(
        eval_cli,
        "write_evaluation",
        lambda records, output, **kwargs: {
            "chart_count": 1,
            "predictions_sha256": "a" * 64,
            "record_count": 2,
        },
    )
    monkeypatch.setattr(eval_cli, "evaluation_revision", lambda: "e" * 64)
    arguments = [
        "--model_family",
        family,
        "--evaluation_mode",
        evaluation_mode,
        "--split",
        "val",
        "--singles_or_doubles",
        "singles",
        "--dataset_root",
        "artifacts/dataset",
        "--output_root",
        "artifacts/output",
        "--seed",
        "7",
    ]
    if family == "lightgbm":
        arguments += [
            "--model_root",
            "artifacts/models",
            "--model_config",
            "artifacts/models/model-config.yaml",
        ]
    else:
        arguments += ["--checkpoint", "artifacts/checkpoints/best.pt"]

    assert main(arguments) == 0
    assert calls == [
        (
            family,
            evaluation_mode,
            "artifacts/models"
            if family == "lightgbm"
            else "artifacts/checkpoints/best.pt",
        )
    ]
    assert json.loads(capsys.readouterr().out)["model_family"] == family


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def freeze_repository(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    repository.mkdir()
    monkeypatch.setattr(evaluation, "_repository_root", lambda: repository)
    for relative in (
        "piu_annotate/transformer/evaluation.py",
        "cli/limbuse/eval_transformer.py",
    ):
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative + "\n")

    dataset = repository / "artifacts/dataset"
    dataset.mkdir(parents=True)
    manifest = dataset / "manifest.csv"
    manifest.write_text("chart_id,split,mode\n")
    manifest_hash = _sha256(manifest)
    checksums = dataset / "checksums.sha256"
    checksums.write_text(f"{manifest_hash}  manifest.csv\n")
    dataset_metadata = {
        "schema_version": "limbuse-canonical-dataset-v1",
        "seed": 17,
        "split_ratios": {"train": 0.5, "val": 0.25, "test": 0.25},
        "hashes": {"manifest_sha256": manifest_hash},
    }
    (dataset / "dataset.json").write_text(
        json.dumps(dataset_metadata, sort_keys=True) + "\n"
    )
    checksum = hashlib.sha256(checksums.read_bytes()).hexdigest()

    model_root = repository / "artifacts/models"
    model_root.mkdir(parents=True)
    tasks = (
        "arrows_to_limb",
        "arrowlimbs_to_limb",
        "arrows_to_matchnext",
        "arrows_to_matchprev",
    )
    config = {
        "model": "lightgbm",
        "model.name": "models",
        "model.dir": "artifacts/models",
    }
    models = {}
    modes = {}
    for mode in ("singles", "doubles"):
        task_metadata = {}
        for task in tasks:
            filename = f"{mode}-{task}.txt"
            path = model_root / filename
            path.write_text(f"{mode}/{task}\n")
            config[f"model.{task}-{mode}"] = filename
            models[filename] = {"sha256": _sha256(path)}
            task_metadata[task] = {"feature_names_sha256": "1" * 64}
        modes[mode] = {"tasks": task_metadata}
    model_config = model_root / "model-config.yaml"
    import yaml

    model_config.write_text(yaml.safe_dump(config, sort_keys=False))
    (model_root / "training-metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "limbuse-clean-lightgbm-v1",
                "dataset_checksum": checksum,
                "models": models,
                "modes": modes,
            },
            sort_keys=True,
        )
        + "\n"
    )

    artifact = repository / "artifacts/validation/metrics.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}\n")
    summary = repository / "artifacts/validation/summary.json"
    summary.write_text(
        json.dumps(
            {
                "schema_version": VALIDATION_SUMMARY_SCHEMA_VERSION,
                "dataset_checksum": checksum,
                "split": "val",
                "model_family": "lightgbm",
                "selection_criteria": {"metric": "teacher_nll", "rule": "minimum"},
                "artifacts": [
                    {
                        "path": "artifacts/validation/metrics.json",
                        "sha256": _sha256(artifact),
                    }
                ],
            },
            sort_keys=True,
        )
        + "\n"
    )
    monkeypatch.setattr(evaluation, "_git_revision", lambda: "a" * 40)
    return repository, dataset, model_root, model_config, summary


def test_baseline_freeze_is_strict_atomic_idempotent_and_guards_exact_request(
    freeze_repository,
):
    repository, dataset, model_root, model_config, summary = freeze_repository
    frozen = repository / "artifacts/frozen.json"

    first = create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=summary,
    )
    second = create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=summary,
    )

    assert first == second
    assert first["schema_version"] == FREEZE_SCHEMA_VERSION
    assert len(first["models"]["lightgbm"]["models"]["singles"]) == 4
    validated = validate_test_freeze(
        frozen,
        dataset_root="artifacts/dataset",
        model_family="lightgbm",
        evaluation_mode="teacher_forced",
        mode="singles",
        model_id="artifacts/models",
        model_root="artifacts/models",
        model_config="artifacts/models/model-config.yaml",
    )
    assert validated == first


def test_test_guard_rejects_request_mismatch_before_any_referenced_path_stat(
    freeze_repository, monkeypatch
):
    repository, dataset, model_root, model_config, summary = freeze_repository
    frozen = repository / "artifacts/frozen.json"
    create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=summary,
    )
    real = evaluation._path_below_repository
    seen = []

    def spy(path, description, *, kind):
        seen.append(description)
        return real(path, description, kind=kind)

    monkeypatch.setattr(evaluation, "_path_below_repository", spy)
    with pytest.raises(ValueError, match="model_id"):
        validate_test_freeze(
            frozen,
            dataset_root="artifacts/dataset",
            model_family="lightgbm",
            evaluation_mode="teacher_forced",
            mode="singles",
            model_id="wrong",
            model_root="artifacts/models",
            model_config="artifacts/models/model-config.yaml",
        )
    assert seen == ["frozen config"]


def test_test_guard_rejects_unknown_freeze_field_and_hash_changes(freeze_repository):
    repository, dataset, model_root, model_config, summary = freeze_repository
    frozen = repository / "artifacts/frozen.json"
    create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=summary,
    )
    value = json.loads(frozen.read_text())
    value["ambiguous"] = True
    frozen.write_text(json.dumps(value) + "\n")
    with pytest.raises(ValueError, match="ambiguous"):
        validate_test_freeze(
            frozen,
            dataset_root="artifacts/dataset",
            model_family="lightgbm",
            evaluation_mode="teacher_forced",
            mode="singles",
            model_id="artifacts/models",
            model_root="artifacts/models",
            model_config="artifacts/models/model-config.yaml",
        )


def test_test_guard_detects_frozen_model_hash_change(freeze_repository):
    repository, dataset, model_root, model_config, summary = freeze_repository
    frozen = repository / "artifacts/frozen.json"
    create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=summary,
    )
    (model_root / "singles-arrows_to_limb.txt").write_text("changed\n")

    with pytest.raises(ValueError, match="hash mismatch"):
        validate_test_freeze(
            frozen,
            dataset_root="artifacts/dataset",
            model_family="lightgbm",
            evaluation_mode="cold_start",
            mode="singles",
            model_id="artifacts/models",
            model_root="artifacts/models",
            model_config="artifacts/models/model-config.yaml",
        )


def test_valid_test_guard_never_stats_or_opens_test_chart_subtree(
    freeze_repository, monkeypatch
):
    repository, dataset, model_root, model_config, summary = freeze_repository
    forbidden = dataset / "charts/test/singles"
    forbidden.mkdir(parents=True)
    (forbidden / "never.csv").write_text("secret\n")
    frozen = repository / "artifacts/frozen.json"
    create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=summary,
    )
    real_open = builtins.open
    real_path_open = Path.open
    real_stat = os.stat
    real_lstat = os.lstat

    def blocked(value) -> bool:
        if isinstance(value, int):
            return False
        try:
            Path(os.fspath(value)).absolute().relative_to(forbidden.absolute())
            return True
        except (TypeError, ValueError):
            return False

    def guard(function):
        def wrapped(value, *args, **kwargs):
            if blocked(value):
                raise AssertionError(f"test chart access: {value}")
            return function(value, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(builtins, "open", guard(real_open))
    monkeypatch.setattr(Path, "open", guard(real_path_open))
    monkeypatch.setattr(os, "stat", guard(real_stat))
    monkeypatch.setattr(os, "lstat", guard(real_lstat))

    validate_test_freeze(
        frozen,
        dataset_root="artifacts/dataset",
        model_family="lightgbm",
        evaluation_mode="teacher_forced",
        mode="singles",
        model_id="artifacts/models",
        model_root="artifacts/models",
        model_config="artifacts/models/model-config.yaml",
    )


def test_frozen_config_symlink_and_duplicate_json_keys_fail_closed(freeze_repository):
    repository, dataset, model_root, model_config, summary = freeze_repository
    frozen = repository / "artifacts/frozen.json"
    create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=summary,
    )
    link = repository / "artifacts/frozen-link.json"
    link.symlink_to(frozen)
    with pytest.raises(ValueError, match="symbolic link"):
        validate_test_freeze(
            link,
            dataset_root="artifacts/dataset",
            model_family="lightgbm",
            evaluation_mode="teacher_forced",
            mode="singles",
            model_id="artifacts/models",
            model_root="artifacts/models",
            model_config="artifacts/models/model-config.yaml",
        )

    text = frozen.read_text()
    frozen.write_text(text.replace("{", '{"schema_version":"duplicate",', 1))
    with pytest.raises(ValueError, match="duplicate key"):
        validate_test_freeze(
            frozen,
            dataset_root="artifacts/dataset",
            model_family="lightgbm",
            evaluation_mode="teacher_forced",
            mode="singles",
            model_id="artifacts/models",
            model_root="artifacts/models",
            model_config="artifacts/models/model-config.yaml",
        )


def test_transformer_freeze_append_is_idempotent_and_binds_each_mode_checkpoint(
    freeze_repository,
):
    repository, dataset, model_root, model_config, baseline_summary = freeze_repository
    frozen = repository / "artifacts/frozen.json"
    baseline = create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=baseline_summary,
    )
    checksum = baseline["dataset"]["checksum"]
    checkpoints = {}
    for mode in ("singles", "doubles"):
        path = repository / f"artifacts/checkpoints/{mode}/best.pt"
        path.parent.mkdir(parents=True)
        model = LimbTransformer(
            LimbTransformerConfig(
                mode, d_model=8, n_heads=2, n_layers=1, ff_dim=16, dropout=0.0
            )
        )
        save_checkpoint(path, model, _normalization(), checksum, 11)
        checkpoints[mode] = path
    artifact = repository / "artifacts/validation/transformer-metrics.json"
    artifact.write_text("{}\n")
    summary = repository / "artifacts/validation/transformer-summary.json"
    summary.write_text(
        json.dumps(
            {
                "schema_version": VALIDATION_SUMMARY_SCHEMA_VERSION,
                "dataset_checksum": checksum,
                "split": "val",
                "model_family": "transformer",
                "selection_criteria": {"metric": "teacher_nll", "rule": "minimum"},
                "artifacts": [
                    {
                        "path": "artifacts/validation/transformer-metrics.json",
                        "sha256": _sha256(artifact),
                    }
                ],
            },
            sort_keys=True,
        )
        + "\n"
    )

    first = append_transformer_freeze(
        frozen, checkpoints_by_mode=checkpoints, validation_summary=summary
    )
    second = append_transformer_freeze(
        frozen, checkpoints_by_mode=checkpoints, validation_summary=summary
    )
    baseline_retry = create_baseline_freeze(
        frozen,
        dataset_root=dataset,
        model_root=model_root,
        model_config=model_config,
        validation_summary=baseline_summary,
    )

    assert first == second
    assert baseline_retry == first
    selected = "artifacts/checkpoints/singles/best.pt"
    assert first["models"]["transformer"]["modes"]["singles"]["selected"] == {
        evaluation_mode: selected for evaluation_mode in EVALUATION_MODES
    }
    validated = validate_test_freeze(
        frozen,
        dataset_root="artifacts/dataset",
        model_family="transformer",
        evaluation_mode="cold_start",
        mode="singles",
        model_id=selected,
        checkpoint=selected,
        seed=11,
    )
    assert validated == first

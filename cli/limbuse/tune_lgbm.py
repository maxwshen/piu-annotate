"""Tune clean-split LightGBM limb models on the validation split.

The canonical feature rows are built once per mode/task.  Each candidate is
trained on the canonical train rows and scored on validation; the selected
candidate for each task is written as a normal clean LightGBM suite so the
existing evaluator can consume it.  Test data is never loaded by this CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import lightgbm as lgb
import numpy as np
import yaml

from piu_annotate.transformer.artifacts import atomic_replace_directory
from piu_annotate.transformer.baseline import (
    LGBM_TASKS,
    MODES,
    LGBMSplit,
    build_lgbm_split,
)
from piu_annotate.transformer.dataset import dataset_checksum


BASELINE_ROOT = Path("artifacts/models/limbuse-clean-v1")
DEFAULT_OUTPUT = Path("artifacts/models/limbuse-lgbm-tuned-v1")


def _candidates() -> list[dict]:
    # Keep the sweep deliberately small: enough to probe capacity, leaf
    # regularization, learning rate, and row/feature subsampling without
    # spending the entire tuning budget on redundant points.
    return [
        {"name": "baseline", "num_boost_round": 100},
        {
            "name": "leaves15_lr05_200",
            "num_leaves": 15,
            "learning_rate": 0.05,
            "num_boost_round": 200,
        },
        {
            "name": "leaves31_minleaf50_lr05_200",
            "num_leaves": 31,
            "min_data_in_leaf": 50,
            "learning_rate": 0.05,
            "num_boost_round": 200,
        },
        {
            "name": "leaves63_minleaf50_lr05_200",
            "num_leaves": 63,
            "min_data_in_leaf": 50,
            "learning_rate": 0.05,
            "num_boost_round": 200,
        },
        {
            "name": "leaves127_minleaf100_lr05_200",
            "num_leaves": 127,
            "min_data_in_leaf": 100,
            "learning_rate": 0.05,
            "num_boost_round": 200,
        },
        {
            "name": "leaves31_subsample_lr05_200",
            "num_leaves": 31,
            "min_data_in_leaf": 50,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "learning_rate": 0.05,
            "num_boost_round": 200,
        },
        {
            "name": "leaves63_minleaf100_lr03_300",
            "num_leaves": 63,
            "min_data_in_leaf": 100,
            "learning_rate": 0.03,
            "num_boost_round": 300,
        },
    ]


def _params(candidate: dict, seed: int) -> tuple[dict, int]:
    values = dict(candidate)
    rounds = int(values.pop("num_boost_round"))
    values.update(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "force_col_wise": True,
            "verbosity": -1,
            "num_threads": 8,
            "seed": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "data_random_seed": seed,
        }
    )
    return values, rounds


def _train(train: LGBMSplit, validation: LGBMSplit, candidate: dict, seed: int):
    if train.feature_names != validation.feature_names:
        raise ValueError("training and validation feature names differ")
    params, rounds = _params(candidate, seed)
    categorical = [name for name in train.feature_names if name.startswith("cat.")]
    train_data = lgb.Dataset(
        train.points,
        label=train.labels,
        feature_name=train.feature_names,
        categorical_feature=categorical,
        free_raw_data=False,
    )
    validation_data = lgb.Dataset(
        validation.points,
        label=validation.labels,
        feature_name=validation.feature_names,
        categorical_feature=categorical,
        reference=train_data,
        free_raw_data=False,
    )
    booster = lgb.train(params, train_data, num_boost_round=rounds)
    probability = np.asarray(booster.predict(validation.points), dtype=np.float64)
    probability = np.clip(probability, 1e-15, 1 - 1e-15)
    logloss = float(
        -(validation.labels * np.log(probability)
          + (1 - validation.labels) * np.log1p(-probability)).mean()
    )
    accuracy = float(((probability >= 0.5).astype(np.int64) == validation.labels).mean())
    return booster, {"logloss": logloss, "accuracy": accuracy, "rounds": rounds}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _feature_hash(names: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(names, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _write_suite(
    baseline_root: Path,
    output_root: Path,
    staged_root: Path,
    dataset_digest: str,
    selected: dict,
    splits: dict,
    candidate_grid: list[dict],
    seed: int,
):
    shutil.copytree(baseline_root, staged_root)
    config_path = staged_root / "model-config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["model.name"] = output_root.name
    config["model.dir"] = output_root.resolve().relative_to(Path.cwd().resolve()).as_posix()
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    metadata_path = staged_root / "training-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["dataset_checksum"] = dataset_digest
    metadata["code_revision"] = _git_revision()
    metadata["lightgbm"] = {
        "boosting_rounds": "candidate-specific",
        "boosting_rounds_source": "tuning_grid",
        "params": {"objective": "binary", "metric": "binary_logloss", "force_col_wise": True},
    }
    metadata["tuning"] = {
        "selection": "minimum validation binary logloss per mode/task",
        "seed": seed,
        "candidates": candidate_grid,
    }

    for mode in MODES:
        mode_meta = metadata["modes"][mode]["tasks"]
        for task in LGBM_TASKS:
            if mode not in selected or task not in selected[mode]:
                continue
            filename = f"{mode}-{task}.txt"
            selected[mode][task]["booster"].save_model(str(staged_root / filename))
            split = splits[(mode, task)]
            mode_meta[task] = {
                "categorical_features": [name for name in split["train"].feature_names if name.startswith("cat.")],
                "feature_names": split["train"].feature_names,
                "feature_names_sha256": _feature_hash(split["train"].feature_names),
                "train_rows": len(split["train"].labels),
                "validation_rows": len(split["val"].labels),
                "selected_candidate": selected[mode][task]["candidate"],
                "validation_logloss": selected[mode][task]["metrics"]["logloss"],
                "validation_accuracy": selected[mode][task]["metrics"]["accuracy"],
            }

    model_hashes = {}
    for mode in MODES:
        for task in LGBM_TASKS:
            filename = f"{mode}-{task}.txt"
            model_hashes[filename] = {"sha256": _sha256(staged_root / filename)}
    metadata["models"] = model_hashes
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "schema_version": "limbuse-lightgbm-tuning-v1",
        "dataset_checksum": dataset_digest,
        "seed": seed,
        "selection": "minimum validation binary logloss per mode/task",
        "candidates": candidate_grid,
        "results": {
            mode: {
                task: {
                    "candidate": selected[mode][task]["candidate"],
                    "metrics": selected[mode][task]["metrics"],
                }
                for task in LGBM_TASKS
            }
            for mode in MODES
        },
    }
    (staged_root / "tuning-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def tune(dataset_root: Path, output_root: Path, baseline_root: Path, seed: int, rebuild: bool):
    dataset_root = dataset_root.resolve(strict=True)
    baseline_root = baseline_root.resolve(strict=True)
    output_root = output_root.absolute()
    if output_root.exists() and not rebuild:
        raise FileExistsError(f"output exists; pass --rebuild to replace it: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    dataset_digest = dataset_checksum(dataset_root)
    grid = _candidates()
    splits = {}
    selected = {mode: {} for mode in MODES}
    started = time.monotonic()
    for mode in MODES:
        for task in LGBM_TASKS:
            train = build_lgbm_split(dataset_root, "train", mode, task)
            validation = build_lgbm_split(dataset_root, "val", mode, task)
            splits[(mode, task)] = {"train": train, "val": validation}
            best = None
            for candidate in grid:
                booster, metrics = _train(train, validation, candidate, seed)
                record = {"candidate": candidate["name"], "metrics": metrics, "booster": booster}
                if best is None or metrics["logloss"] < best["metrics"]["logloss"]:
                    best = record
            selected[mode][task] = best
            print(json.dumps({"mode": mode, "task": task, "best": {k: v for k, v in best.items() if k != "booster"}}, sort_keys=True), flush=True)

    staged_root = output_root.with_name(f"{output_root.name}.staging")
    if staged_root.exists():
        raise FileExistsError(f"staging output exists: {staged_root}")
    summary = _write_suite(
        baseline_root,
        output_root,
        staged_root,
        dataset_digest,
        selected,
        splits,
        grid,
        seed,
    )
    atomic_replace_directory(staged_root, output_root, rebuild=output_root.exists())
    summary["elapsed_seconds"] = time.monotonic() - started
    print(json.dumps({"output_root": output_root.as_posix(), "elapsed_seconds": summary["elapsed_seconds"], "results": summary["results"]}, sort_keys=True))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, default=Path("artifacts/limbuse-dataset-v1"))
    parser.add_argument("--baseline_root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=260901)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    tune(args.dataset_root, args.output_root, args.baseline_root, args.seed, args.rebuild)


if __name__ == "__main__":
    raise SystemExit(main())

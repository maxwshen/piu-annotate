"""Tune clean-split LightGBM limb models on the validation split.

The canonical feature rows are built once per mode/task.  Each candidate is
trained on the canonical train rows and scored on validation; the selected
candidate for each task is written as a normal clean LightGBM suite so the
existing evaluator can consume it.  Test data is never loaded by this CLI.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from datetime import datetime, timezone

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
    """Return a moderate factorial grid for an unattended overnight sweep."""
    candidates = [{"name": "baseline", "num_boost_round": 100}]
    for leaves in (15, 31, 63, 127):
        for min_leaf in (20, 50, 100):
            candidates.append(
                {
                    "name": f"leaves{leaves}_minleaf{min_leaf}_lr05_200",
                    "num_leaves": leaves,
                    "min_data_in_leaf": min_leaf,
                    "learning_rate": 0.05,
                    "num_boost_round": 200,
                }
            )
    for leaves in (31, 63, 127):
        candidates.append(
            {
                "name": f"leaves{leaves}_minleaf50_lr03_300",
                "num_leaves": leaves,
                "min_data_in_leaf": 50,
                "learning_rate": 0.03,
                "num_boost_round": 300,
            }
        )
    return candidates


def _params(candidate: dict, seed: int, num_threads: int) -> tuple[dict, int]:
    values = dict(candidate)
    rounds = int(values.pop("num_boost_round"))
    values.update(
        {
            "objective": "binary",
            "metric": "binary_logloss",
            "force_col_wise": True,
            "verbosity": -1,
            "num_threads": num_threads,
            "seed": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
            "data_random_seed": seed,
        }
    )
    return values, rounds


def _train(
    train: LGBMSplit,
    validation: LGBMSplit,
    candidate: dict,
    seed: int,
    num_threads: int,
):
    if train.feature_names != validation.feature_names:
        raise ValueError("training and validation feature names differ")
    params, rounds = _params(candidate, seed, num_threads)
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


TRIAL_COLUMNS = (
    "timestamp",
    "mode",
    "task",
    "candidate",
    "logloss",
    "accuracy",
    "rounds",
    "elapsed_seconds",
    "seed",
    "num_threads",
)


def _read_trials(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _append_trial(results_root: Path, record: dict) -> None:
    results_root.mkdir(parents=True, exist_ok=True)
    jsonl = results_root / "trials.jsonl"
    with jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    csv_path = results_root / "trials.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: record.get(key) for key in TRIAL_COLUMNS})
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def tune(
    dataset_root: Path,
    output_root: Path,
    baseline_root: Path,
    results_root: Path,
    seed: int,
    num_threads: int,
    rebuild: bool,
    resume: bool,
):
    dataset_root = dataset_root.resolve(strict=True)
    baseline_root = baseline_root.resolve(strict=True)
    output_root = output_root.absolute()
    if output_root.exists() and not rebuild:
        raise FileExistsError(f"output exists; pass --rebuild to replace it: {output_root}")
    results_root = results_root.absolute()
    if results_root.exists() and not resume:
        raise FileExistsError(f"results exists; pass --resume to continue it: {results_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)
    dataset_digest = dataset_checksum(dataset_root)
    grid = _candidates()
    trial_path = results_root / "trials.jsonl"
    existing_trials = _read_trials(trial_path) if resume else []
    completed = {
        (record["mode"], record["task"], record["candidate"]): record
        for record in existing_trials
    }
    config = {
        "schema_version": "limbuse-lightgbm-tuning-v1",
        "dataset_checksum": dataset_digest,
        "dataset_root": dataset_root.as_posix(),
        "baseline_root": baseline_root.as_posix(),
        "output_root": output_root.as_posix(),
        "seed": seed,
        "num_threads": num_threads,
        "selection": "minimum validation binary logloss per mode/task",
        "candidates": grid,
        "total_trials": len(MODES) * len(LGBM_TASKS) * len(grid),
    }
    _write_json(results_root / "sweep-config.json", config)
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
                key = (mode, task, candidate["name"])
                if key in completed:
                    record = completed[key]
                    metrics = {
                        "logloss": float(record["logloss"]),
                        "accuracy": float(record["accuracy"]),
                        "rounds": int(record["rounds"]),
                    }
                else:
                    trial_started = time.monotonic()
                    booster, metrics = _train(train, validation, candidate, seed, num_threads)
                    record = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "mode": mode,
                        "task": task,
                        "candidate": candidate["name"],
                        "logloss": metrics["logloss"],
                        "accuracy": metrics["accuracy"],
                        "rounds": metrics["rounds"],
                        "elapsed_seconds": time.monotonic() - trial_started,
                        "seed": seed,
                        "num_threads": num_threads,
                    }
                    _append_trial(results_root, record)
                    completed[key] = record
                    del booster
                candidate_record = {
                    "candidate": candidate["name"],
                    "metrics": metrics,
                }
                if best is None or metrics["logloss"] < best["metrics"]["logloss"]:
                    best = candidate_record
                _write_json(
                    results_root / "sweep-status.json",
                    {
                        **config,
                        "completed_trials": len(completed),
                        "elapsed_seconds": time.monotonic() - started,
                        "last_trial": record,
                        "best_so_far": best,
                    },
                )
            selected[mode][task] = best
            print(json.dumps({"mode": mode, "task": task, "best": best}, sort_keys=True), flush=True)

    # Refit only the selected candidates so the final suite has the same
    # train-only data contract as the clean baseline.
    for mode in MODES:
        for task in LGBM_TASKS:
            candidate = next(item for item in grid if item["name"] == selected[mode][task]["candidate"])
            booster, _ = _train(
                splits[(mode, task)]["train"],
                splits[(mode, task)]["val"],
                candidate,
                seed,
                num_threads,
            )
            selected[mode][task]["booster"] = booster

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
    _write_json(results_root / "tuning-summary.json", summary)
    _write_json(results_root / "sweep-status.json", {**config, "completed_trials": len(completed), "finished": True, "elapsed_seconds": summary["elapsed_seconds"], "output_root": output_root.as_posix()})
    print(json.dumps({"output_root": output_root.as_posix(), "elapsed_seconds": summary["elapsed_seconds"], "results": summary["results"]}, sort_keys=True))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, default=Path("artifacts/limbuse-dataset-v1"))
    parser.add_argument("--baseline_root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--output_root", type=Path, default=Path("artifacts/models/limbuse-lgbm-tuned-v2"))
    parser.add_argument("--results_root", type=Path, default=Path("artifacts/models/limbuse-lgbm-sweep-v2"))
    parser.add_argument("--seed", type=int, default=260901)
    parser.add_argument("--num_threads", type=int, default=32)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    tune(
        args.dataset_root,
        args.output_root,
        args.baseline_root,
        args.results_root,
        args.seed,
        args.num_threads,
        args.rebuild,
        args.resume,
    )


if __name__ == "__main__":
    raise SystemExit(main())

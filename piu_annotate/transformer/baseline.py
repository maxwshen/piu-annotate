"""Leakage-free LightGBM datasets and training on canonical chart splits."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import shutil
import subprocess

import lightgbm as lgb
import numpy as np
import yaml

from piu_annotate.formats.chart import ChartStruct
from piu_annotate.ml.featurizers import ChartStructFeaturizer

from .artifacts import atomic_replace_directory
from .dataset import dataset_checksum, load_manifest


LGBM_TASKS = (
    "arrows_to_limb",
    "arrowlimbs_to_limb",
    "arrows_to_matchnext",
    "arrows_to_matchprev",
)
MODES = ("singles", "doubles")
TRAINING_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "force_col_wise": True,
}
SCHEMA_VERSION = "limbuse-clean-lightgbm-v1"


@dataclass(frozen=True)
class LGBMSplit:
    """Feature rows and stable canonical coordinates for one model task."""

    points: np.ndarray
    labels: np.ndarray
    feature_names: list[str]
    chart_ids: np.ndarray
    arrow_indices: np.ndarray


def _resolved_chart_path(dataset_root: Path, resolved_root: Path, relative_path) -> Path:
    path = dataset_root / Path(relative_path)
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"canonical chart resolves outside dataset root: {relative_path}"
        ) from error
    return resolved


def _limb_labels(featurizer: ChartStructFeaturizer) -> np.ndarray:
    labels = []
    for coordinate in featurizer.pred_coords:
        annotation = featurizer.cs.df.iloc[coordinate.row_idx].get(
            "Limb annotation", ""
        )
        symbol = (
            annotation[coordinate.limb_idx]
            if isinstance(annotation, str) and coordinate.limb_idx < len(annotation)
            else "?"
        )
        labels.append({"l": 0, "r": 1}.get(symbol, -1))
    return np.asarray(labels, dtype=np.int64)


def _task_rows(
    featurizer: ChartStructFeaturizer,
    task: str,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    limb_labels = _limb_labels(featurizer)
    known = limb_labels >= 0
    count = len(limb_labels)

    if task == "arrowlimbs_to_limb":
        points = featurizer.featurize_arrowlimbs_with_context(limb_labels)
        feature_names = featurizer.get_arrowlimb_context_feature_names()
        labels = limb_labels
        eligible = known
    else:
        points = featurizer.featurize_arrows_with_context()
        feature_names = featurizer.get_arrow_context_feature_names()
        if task == "arrows_to_limb":
            labels = limb_labels
            eligible = known
        elif task == "arrows_to_matchnext":
            labels = np.zeros(count, dtype=np.int64)
            eligible = np.zeros(count, dtype=np.bool_)
            if count > 1:
                labels[:-1] = limb_labels[:-1] == limb_labels[1:]
                eligible[:-1] = known[:-1] & known[1:]
            if count:
                # Match the current featurizer's forced-false chart boundary.
                eligible[-1] = known[-1]
        elif task == "arrows_to_matchprev":
            labels = np.zeros(count, dtype=np.int64)
            eligible = np.zeros(count, dtype=np.bool_)
            if count:
                # Match the current featurizer's forced-false chart boundary.
                eligible[0] = known[0]
            if count > 1:
                labels[1:] = limb_labels[1:] == limb_labels[:-1]
                eligible[1:] = known[1:] & known[:-1]
        else:  # Validated by build_lgbm_split; keep this helper total.
            raise ValueError(f"unsupported LightGBM task: {task}")

    if len(points) != count:
        raise ValueError(
            f"featurizer returned {len(points)} feature rows for {count} prediction coordinates"
        )
    if len(feature_names) != points.shape[1]:
        raise ValueError(
            f"featurizer returned {len(feature_names)} names for {points.shape[1]} features"
        )
    indices = np.flatnonzero(eligible).astype(np.int64, copy=False)
    return points[indices], labels[indices], feature_names, indices


def build_lgbm_split(dataset_root, split: str, mode: str, task: str) -> LGBMSplit:
    """Build one task exclusively from exact canonical manifest rows.

    Unknown annotations remain ``-1`` in teacher-forced feature context but
    rows whose task target touches an unknown label are excluded.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of: train, val, test")
    if mode not in MODES:
        raise ValueError("mode must be singles or doubles")
    if task not in LGBM_TASKS:
        raise ValueError(f"task must be one of: {', '.join(LGBM_TASKS)}")

    root = Path(dataset_root)
    resolved_root = root.resolve(strict=True)
    manifest = load_manifest(root)
    selected = manifest.loc[
        (manifest["split"] == split) & (manifest["mode"] == mode)
    ].sort_values("chart_id", kind="stable")
    if selected.empty:
        raise ValueError(
            f"no canonical charts for split {split}, mode {mode}, task {task}"
        )

    point_chunks = []
    label_chunks = []
    chart_ids = []
    arrow_indices = []
    expected_feature_names = None
    for row in selected.itertuples(index=False):
        chart_id = str(row.chart_id)
        path = _resolved_chart_path(root, resolved_root, row.canonical_path)
        try:
            chart = ChartStruct.from_file(str(path))
            featurizer = ChartStructFeaturizer(chart)
        except Exception as error:
            raise ValueError(
                f"could not featurize canonical chart {chart_id}: {path}"
            ) from error
        if featurizer.singles_or_doubles != mode:
            raise ValueError(
                f"canonical chart {chart_id} has mode {featurizer.singles_or_doubles}, "
                f"manifest declares {mode}"
            )
        if len(featurizer.pred_coords) != int(row.arrow_count):
            raise ValueError(
                f"canonical chart {chart_id} contains {len(featurizer.pred_coords)} "
                f"prediction coordinates, manifest declares {row.arrow_count}"
            )

        points, labels, feature_names, indices = _task_rows(featurizer, task)
        if expected_feature_names is None:
            expected_feature_names = feature_names
        elif feature_names != expected_feature_names:
            raise ValueError(
                f"canonical chart {chart_id} produced inconsistent feature names for "
                f"mode {mode}, task {task}"
            )
        if not len(indices):
            continue
        point_chunks.append(points)
        label_chunks.append(labels)
        chart_ids.extend([chart_id] * len(indices))
        arrow_indices.append(indices)

    if not point_chunks:
        raise ValueError(
            f"no eligible rows for split {split}, mode {mode}, task {task}; "
            "all canonical task targets are unknown"
        )
    points = np.concatenate(point_chunks, axis=0)
    labels = np.concatenate(label_chunks).astype(np.int64, copy=False)
    ids = np.asarray(chart_ids, dtype=str)
    indices = np.concatenate(arrow_indices).astype(np.int64, copy=False)
    if not (
        len(points) == len(labels) == len(ids) == len(indices)
        and expected_feature_names is not None
    ):
        raise ValueError(
            f"misaligned LightGBM rows for split {split}, mode {mode}, task {task}"
        )
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError(
            f"non-binary targets remain for split {split}, mode {mode}, task {task}"
        )
    return LGBMSplit(points, labels, expected_feature_names, ids, indices)


def _train_unchanged(train: LGBMSplit, validation: LGBMSplit):
    if train.feature_names != validation.feature_names:
        raise ValueError("training and validation feature names do not match")
    categorical = [
        name for name in train.feature_names if name.startswith("cat.")
    ]
    train_data = lgb.Dataset(
        train.points,
        label=train.labels,
        feature_name=train.feature_names,
        categorical_feature=categorical,
    )
    validation_data = lgb.Dataset(
        validation.points,
        label=validation.labels,
        feature_name=validation.feature_names,
        categorical_feature=[
            name for name in validation.feature_names if name.startswith("cat.")
        ],
    )
    return lgb.train(TRAINING_PARAMS, train_data, valid_sets=[validation_data])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_hash(feature_names: list[str]) -> str:
    payload = json.dumps(
        feature_names, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _package_versions() -> dict[str, str]:
    versions = {}
    for distribution in ("lightgbm", "numpy", "pandas", "scikit-learn"):
        try:
            versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            versions[distribution] = "unknown"
    return versions


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _repository_relative(path: Path) -> str:
    repository = _repository_root()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(repository)
    except ValueError as error:
        raise ValueError(
            "output root must resolve strictly below repository root "
            f"{repository}: {resolved}"
        ) from error
    if relative == Path("."):
        raise ValueError(
            "output root must resolve strictly below repository root "
            f"{repository}: {resolved}"
        )
    return relative.as_posix()


def _git_revision() -> str:
    repository = _repository_root()
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _model_filename(mode: str, task: str) -> str:
    return f"{mode}-{task}.txt"


def _read_owned_metadata(output_root: Path) -> dict:
    metadata_path = output_root / "training-metadata.json"
    if not metadata_path.is_file():
        raise FileExistsError(
            f"output already exists and is not a clean LightGBM artifact: {output_root}"
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid training metadata: {metadata_path}") from error
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"incompatible training metadata schema in {metadata_path}: "
            f"{metadata.get('schema_version')!r}"
        )
    return metadata


@contextmanager
def _output_lock(output_root: Path):
    lock_path = output_root.with_name(f".{output_root.name}.lock")
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(lock_path, flags, 0o644)
    except OSError as error:
        raise RuntimeError(f"could not open model training lock: {lock_path}") from error
    with os.fdopen(descriptor, "r+b") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN}:
                raise RuntimeError(
                    f"model training already in progress for output: {output_root}"
                ) from error
            raise
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _write_config(staged_root: Path, output_root: Path) -> None:
    config = {
        "model": "lightgbm",
        "model.name": output_root.name,
        "model.dir": _repository_relative(output_root),
    }
    for mode in MODES:
        for task in LGBM_TASKS:
            filename = _model_filename(mode, task)
            if (staged_root / filename).is_file():
                config[f"model.{task}-{mode}"] = filename
    (staged_root / "model-config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )


def train_clean_suite(
    dataset_root,
    output_root,
    mode: str,
    *,
    rebuild: bool = False,
) -> dict:
    """Train one mode's four unchanged models into a shared atomic suite.

    Existing artifacts for the other mode are preserved. Replacing the four
    models for ``mode`` requires ``rebuild=True``; a failed run leaves the
    installed output byte-for-byte unchanged.
    """
    if mode not in MODES:
        raise ValueError("mode must be singles or doubles")
    dataset = Path(dataset_root)
    output = Path(output_root).absolute()
    if not dataset.is_dir():
        raise FileNotFoundError(f"dataset root is not a directory: {dataset}")
    _repository_relative(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with _output_lock(output):
        if output.is_symlink():
            raise ValueError(f"output must not be a symbolic link: {output}")
        existing_metadata = None
        if output.exists():
            if not output.is_dir():
                raise ValueError(f"output must be a directory: {output}")
            if any(path.is_symlink() for path in output.rglob("*")):
                raise ValueError(
                    f"output artifact must not contain symbolic links: {output}"
                )
            existing_metadata = _read_owned_metadata(output)
            mode_paths = [
                output / _model_filename(mode, task) for task in LGBM_TASKS
            ]
            if any(path.exists() for path in mode_paths) and not rebuild:
                raise FileExistsError(
                    f"{mode} LightGBM suite already exists in output: {output}"
                )

        checksum = dataset_checksum(dataset)
        if (
            existing_metadata is not None
            and existing_metadata.get("dataset_checksum") != checksum
        ):
            raise ValueError(
                "existing LightGBM suite uses a different canonical dataset checksum"
            )

        staged = output.with_name(f"{output.name}.staging")
        if staged.exists() or staged.is_symlink():
            raise FileExistsError(f"staging output already exists: {staged}")
        try:
            if output.exists():
                shutil.copytree(output, staged)
            else:
                staged.mkdir()

            for task in LGBM_TASKS:
                (staged / _model_filename(mode, task)).unlink(missing_ok=True)

            task_metadata = {}
            for task in LGBM_TASKS:
                train = build_lgbm_split(dataset, "train", mode, task)
                validation = build_lgbm_split(dataset, "val", mode, task)
                booster = _train_unchanged(train, validation)
                filename = _model_filename(mode, task)
                booster.save_model(str(staged / filename))
                if not (staged / filename).is_file():
                    raise RuntimeError(
                        f"LightGBM did not write expected model file: {filename}"
                    )
                task_metadata[task] = {
                    "categorical_features": [
                        name
                        for name in train.feature_names
                        if name.startswith("cat.")
                    ],
                    "feature_names": train.feature_names,
                    "feature_names_sha256": _feature_hash(train.feature_names),
                    "train_rows": len(train.labels),
                    "validation_rows": len(validation.labels),
                }

            modes = dict((existing_metadata or {}).get("modes", {}))
            modes[mode] = {"tasks": task_metadata}
            model_metadata = {}
            model_files = []
            for candidate_mode in MODES:
                for task in LGBM_TASKS:
                    filename = _model_filename(candidate_mode, task)
                    path = staged / filename
                    if path.is_file():
                        model_files.append(filename)
                        model_metadata[filename] = {"sha256": _sha256_file(path)}
            metadata = {
                "schema_version": SCHEMA_VERSION,
                "dataset_checksum": checksum,
                "code_revision": _git_revision(),
                "lightgbm": {
                    "boosting_rounds": 100,
                    "boosting_rounds_source": "library_default",
                    "params": TRAINING_PARAMS,
                },
                "packages": _package_versions(),
                "modes": {key: modes[key] for key in MODES if key in modes},
                "models": model_metadata,
            }
            (staged / "training-metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _write_config(staged, output)
            atomic_replace_directory(staged, output, rebuild=output.exists())
        except BaseException as error:
            if staged.is_symlink() or (staged.exists() and not staged.is_dir()):
                raise RuntimeError(
                    f"owned staging path changed type during failed training: {staged}"
                ) from error
            if staged.exists():
                shutil.rmtree(staged)
            raise

    return {
        "dataset_checksum": checksum,
        "mode": mode,
        "model_files": sorted(model_files),
    }

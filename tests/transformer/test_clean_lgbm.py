import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
import yaml

import piu_annotate.transformer as transformer
from piu_annotate.formats.chart import ChartStruct
from piu_annotate.ml.featurizers import ChartStructFeaturizer
from piu_annotate.transformer.baseline import (
    LGBM_TASKS,
    LGBMSplit,
    build_lgbm_split,
    train_clean_suite,
)
from piu_annotate.transformer.dataset import (
    DatasetBuildConfig,
    build_canonical_dataset,
    dataset_checksum,
    load_manifest,
)


def test_clean_lgbm_api_is_available_from_transformer_package():
    assert transformer.LGBMSplit is LGBMSplit
    assert transformer.build_lgbm_split is build_lgbm_split
    assert transformer.train_clean_suite is train_clean_suite


def _write_source_chart(path, *, mode, labels, song_index):
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "singles":
        lines = ["`10000", "`01000", "`00100", "`00010"]
    else:
        lines = [
            "`1000000000",
            "`0100000000",
            "`0010000000",
            "`0001000000",
        ]
    metadata = json.dumps(
        {"TITLE": f"Song {song_index}", "ARTIST": "Artist", "METER": "10"}
    )
    pd.DataFrame(
        {
            "Time": np.arange(1.0, 5.0) + song_index * 10,
            "Beat": np.arange(1.0, 5.0),
            "Line": lines,
            "Line with active holds": lines,
            "Comment": ["", "", "", ""],
            "Limb annotation": list(labels),
            "Metadata": [metadata, "", "", ""],
        }
    ).to_csv(path, index=False)


@pytest.fixture
def built_dataset(tmp_path):
    source = tmp_path / "source"
    for song_index in range(8):
        for mode, code in (("singles", "S10"), ("doubles", "D10")):
            _write_source_chart(
                source / "101824" / f"song-{song_index}_{code}_ARCADE.csv",
                mode=mode,
                labels="l?rr",
                song_index=song_index,
            )
    output = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(source, output))
    return output


@pytest.fixture
def isolated_output_repository(tmp_path, monkeypatch):
    import piu_annotate.transformer.baseline as baseline

    monkeypatch.setattr(baseline, "_repository_root", lambda: tmp_path.resolve())
    return tmp_path


@pytest.fixture
def repository_model_output():
    repository = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(
        prefix=".test-clean-lgbm-", dir=repository / "artifacts"
    ) as directory:
        yield Path(directory) / "nested" / "models" / "limbuse-clean-v1"


def _canonical_chart(dataset_root, chart_id):
    row = load_manifest(dataset_root).set_index("chart_id").loc[chart_id]
    return ChartStruct.from_file(str(dataset_root / row.canonical_path))


def test_chart_level_fallback_accepts_lowercase_canonical_filename(tmp_path):
    path = tmp_path / "hash_xeroize_fe_s21_arcade.csv"
    lines = ["`10000", "`01000"]
    pd.DataFrame(
        {
            "Time": [1.0, 2.0],
            "Beat": [1.0, 2.0],
            "Line": lines,
            "Line with active holds": lines,
            "Comment": ["", ""],
            "Limb annotation": ["l", "r"],
            "Metadata": [json.dumps({"TITLE": "Xeroize", "ARTIST": "FE"}), ""],
        }
    ).to_csv(path, index=False)

    assert ChartStruct.from_file(str(path)).get_chart_level() == 21


def test_arrowlimb_split_filters_unknown_target_but_keeps_unknown_context(
    built_dataset,
):
    split = build_lgbm_split(
        built_dataset, "train", "singles", "arrowlimbs_to_limb"
    )

    assert set(np.unique(split.labels)) <= {0, 1}
    chart_mask = split.chart_ids == split.chart_ids[0]
    assert 1 not in split.arrow_indices[chart_mask]
    first_row = np.flatnonzero(chart_mask & (split.arrow_indices == 0))[0]
    unknown_neighbor = split.feature_names.index("limb_nearby_arrow_20")
    assert split.points[first_row, unknown_neighbor] == -1
    assert np.any(split.points[:, -57:] == -1)


def test_split_uses_only_exact_manifest_split_and_mode(built_dataset):
    rogue = built_dataset / "rogue.csv"
    rogue.write_text("this file must never be discovered\n", encoding="utf-8")
    split = build_lgbm_split(
        built_dataset, "train", "singles", "arrows_to_limb"
    )
    manifest = load_manifest(built_dataset)
    expected = set(
        manifest.loc[
            (manifest["split"] == "train") & (manifest["mode"] == "singles"),
            "chart_id",
        ]
    )

    assert set(split.chart_ids) == expected
    assert not (
        set(split.chart_ids)
        & set(manifest.loc[manifest["split"] != "train", "chart_id"])
    )
    assert not (
        set(split.chart_ids)
        & set(manifest.loc[manifest["mode"] != "singles", "chart_id"])
    )


def test_split_rejects_manifest_chart_that_resolves_outside_dataset_root(
    built_dataset, tmp_path
):
    row = load_manifest(built_dataset).query(
        "split == 'train' and mode == 'singles'"
    ).iloc[0]
    canonical = built_dataset / row.canonical_path
    outside = tmp_path / "outside.csv"
    outside.write_bytes(canonical.read_bytes())
    canonical.unlink()
    canonical.symlink_to(outside)

    with pytest.raises(ValueError, match="resolves outside dataset root"):
        build_lgbm_split(built_dataset, "train", "singles", "arrows_to_limb")


@pytest.mark.parametrize("mode", ("singles", "doubles"))
@pytest.mark.parametrize("task", LGBM_TASKS)
def test_split_features_and_names_match_current_featurizer_exactly(
    built_dataset, mode, task
):
    split = build_lgbm_split(built_dataset, "train", mode, task)
    chart_id = sorted(set(split.chart_ids))[0]
    chart = _canonical_chart(built_dataset, chart_id)
    featurizer = ChartStructFeaturizer(chart)
    limb_labels = np.array([0, -1, 1, 1])

    if task == "arrowlimbs_to_limb":
        expected_points = featurizer.featurize_arrowlimbs_with_context(limb_labels)
        expected_names = featurizer.get_arrowlimb_context_feature_names()
    else:
        expected_points = featurizer.featurize_arrows_with_context()
        expected_names = featurizer.get_arrow_context_feature_names()

    chart_mask = split.chart_ids == chart_id
    expected_indices = split.arrow_indices[chart_mask]
    np.testing.assert_array_equal(
        split.points[chart_mask], expected_points[expected_indices]
    )
    assert split.feature_names == expected_names
    assert (
        len(split.points)
        == len(split.labels)
        == len(split.chart_ids)
        == len(split.arrow_indices)
    )


@pytest.mark.parametrize("task", ("arrows_to_limb", "arrowlimbs_to_limb"))
def test_direct_limb_tasks_keep_literal_left_and_right_targets(
    built_dataset, task
):
    split = build_lgbm_split(built_dataset, "train", "singles", task)
    chart_id = sorted(set(split.chart_ids))[0]
    chart_mask = split.chart_ids == chart_id

    assert split.arrow_indices[chart_mask].tolist() == [0, 2, 3]
    assert split.labels[chart_mask].tolist() == [0, 1, 1]


def test_match_tasks_drop_unknown_transitions_and_keep_false_chart_boundaries(
    built_dataset,
):
    next_split = build_lgbm_split(
        built_dataset, "train", "singles", "arrows_to_matchnext"
    )
    prev_split = build_lgbm_split(
        built_dataset, "train", "singles", "arrows_to_matchprev"
    )
    chart_id = sorted(set(next_split.chart_ids))[0]

    next_mask = next_split.chart_ids == chart_id
    assert next_split.arrow_indices[next_mask].tolist() == [2, 3]
    assert next_split.labels[next_mask].tolist() == [1, 0]
    prev_mask = prev_split.chart_ids == chart_id
    assert prev_split.arrow_indices[prev_mask].tolist() == [0, 3]
    assert prev_split.labels[prev_mask].tolist() == [0, 1]


def test_split_rejects_empty_eligible_target_set_with_task_context(tmp_path):
    source = tmp_path / "source"
    _write_source_chart(
        source / "101824" / "unknown_S10_ARCADE.csv",
        mode="singles",
        labels="????",
        song_index=0,
    )
    output = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(source, output))

    with pytest.raises(
        ValueError,
        match="no eligible rows.*split train.*mode singles.*task arrows_to_limb",
    ):
        build_lgbm_split(output, "train", "singles", "arrows_to_limb")


def test_arrow_indices_are_prediction_coordinates_for_multi_arrow_rows(tmp_path):
    source = tmp_path / "source"
    path = source / "101824" / "multi_S10_ARCADE.csv"
    path.parent.mkdir(parents=True)
    metadata = json.dumps(
        {"TITLE": "Multi", "ARTIST": "Artist", "METER": "10"}
    )
    pd.DataFrame(
        {
            "Time": [1.0, 2.0],
            "Beat": [1.0, 2.0],
            "Line": ["`11000", "`00100"],
            "Line with active holds": ["`11000", "`00100"],
            "Limb annotation": ["lr", "r"],
            "Metadata": [metadata, ""],
        }
    ).to_csv(path, index=False)
    output = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(source, output))

    split = build_lgbm_split(output, "train", "singles", "arrows_to_limb")
    chart = _canonical_chart(output, split.chart_ids[0])

    assert [coordinate.row_idx for coordinate in chart.get_prediction_coordinates()] == [
        0,
        0,
        1,
    ]
    assert split.arrow_indices.tolist() == [0, 1, 2]
    assert split.labels.tolist() == [0, 1, 1]


class _DatasetSpy:
    calls = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.calls.append(self)


class _BoosterSpy:
    def __init__(self, model_number):
        self.model_number = model_number

    def save_model(self, filename):
        Path(filename).write_text(
            f"deterministic fake model {self.model_number}\n", encoding="utf-8"
        )


def _install_lgb_spy(monkeypatch):
    import piu_annotate.transformer.baseline as baseline

    _DatasetSpy.calls = []
    train_calls = []

    def train_spy(*args, **kwargs):
        train_calls.append((args, kwargs))
        return _BoosterSpy(len(train_calls))

    monkeypatch.setattr(baseline.lgb, "Dataset", _DatasetSpy)
    monkeypatch.setattr(baseline.lgb, "train", train_spy)
    return train_calls


def test_training_call_is_unchanged_and_two_modes_write_portable_eight_model_suite(
    built_dataset, isolated_output_repository, monkeypatch
):
    train_calls = _install_lgb_spy(monkeypatch)
    output = isolated_output_repository / "models" / "limbuse-clean-v1"

    train_clean_suite(built_dataset, output, "singles")
    result = train_clean_suite(built_dataset, output, "doubles")

    assert len(train_calls) == 8
    assert len(_DatasetSpy.calls) == 16
    for call_number, (args, kwargs) in enumerate(train_calls):
        assert len(args) == 2
        assert args[0] == {
            "objective": "binary",
            "metric": "binary_logloss",
            "force_col_wise": True,
        }
        assert kwargs == {"valid_sets": [_DatasetSpy.calls[call_number * 2 + 1]]}
        train_dataset = _DatasetSpy.calls[call_number * 2]
        validation_dataset = _DatasetSpy.calls[call_number * 2 + 1]
        for dataset in (train_dataset, validation_dataset):
            assert len(dataset.args) == 1
            assert set(dataset.kwargs) == {
                "label",
                "feature_name",
                "categorical_feature",
            }
            names = dataset.kwargs["feature_name"]
            assert dataset.kwargs["categorical_feature"] == [
                name for name in names if name.startswith("cat.")
            ]

    expected_names = {
        f"{mode}-{task}.txt"
        for mode in ("singles", "doubles")
        for task in LGBM_TASKS
    }
    assert {path.name for path in output.glob("*.txt")} == expected_names
    config = yaml.safe_load((output / "model-config.yaml").read_text(encoding="utf-8"))
    assert set(config) == {
        "model",
        "model.name",
        "model.dir",
        *{
            f"model.{task}-{mode}"
            for mode in ("singles", "doubles")
            for task in LGBM_TASKS
        },
    }
    assert config["model"] == "lightgbm"
    assert not Path(config["model.dir"]).is_absolute()
    assert set(config.values()) >= expected_names
    serialized_config = (output / "model-config.yaml").read_text(encoding="utf-8")
    assert str(built_dataset.resolve()) not in serialized_config

    metadata = json.loads((output / "training-metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset_checksum"] == dataset_checksum(built_dataset)
    assert metadata["lightgbm"] == {
        "boosting_rounds": 100,
        "boosting_rounds_source": "library_default",
        "params": {
            "objective": "binary",
            "metric": "binary_logloss",
            "force_col_wise": True,
        },
    }
    assert set(metadata["modes"]) == {"singles", "doubles"}
    for filename in expected_names:
        assert metadata["models"][filename]["sha256"] == hashlib.sha256(
            (output / filename).read_bytes()
        ).hexdigest()
    assert result["model_files"] == sorted(expected_names)
    assert str(output.resolve()) not in json.dumps(metadata)
    assert str(built_dataset.resolve()) not in json.dumps(metadata)


def test_generated_config_loads_existing_model_suite_from_repository_cwd(
    built_dataset, repository_model_output, monkeypatch
):
    _install_lgb_spy(monkeypatch)
    output = repository_model_output
    train_clean_suite(built_dataset, output, "singles")
    train_clean_suite(built_dataset, output, "doubles")
    config_path = output / "model-config.yaml"
    repository = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["model.dir"] == output.resolve().relative_to(
        repository.resolve()
    ).as_posix()
    assert ".." not in Path(config["model.dir"]).parts

    script = """
import json
from pathlib import Path
import sys
import yaml
from hackerargs import args
from piu_annotate.ml.models import LGBModel, ModelSuite

config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
for key, value in config.items():
    args[key] = value
loaded = []
def fake_load(filename):
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(path)
    loaded.append(path.resolve().name)
    return object()
LGBModel.load = staticmethod(fake_load)
ModelSuite("singles")
ModelSuite("doubles")
print(json.dumps(sorted(loaded)))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(config_path)],
        cwd=repository,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == sorted(
        f"{mode}-{task}.txt"
        for mode in ("singles", "doubles")
        for task in LGBM_TASKS
    )


def test_external_output_is_rejected_before_lock_staging_or_training(
    built_dataset, tmp_path, monkeypatch
):
    train_calls = _install_lgb_spy(monkeypatch)
    output = tmp_path / "external" / "models"
    lock = output.with_name(f".{output.name}.lock")
    staged = output.with_name(f"{output.name}.staging")

    with pytest.raises(
        ValueError, match="output root must resolve strictly below repository root"
    ):
        train_clean_suite(built_dataset, output, "singles")

    assert train_calls == []
    assert _DatasetSpy.calls == []
    assert not output.parent.exists()
    assert not output.exists()
    assert not lock.exists()
    assert not staged.exists()


def test_training_refuses_mode_overwrite_before_training_and_failed_rebuild_is_atomic(
    built_dataset, isolated_output_repository, monkeypatch
):
    train_calls = _install_lgb_spy(monkeypatch)
    output = isolated_output_repository / "models"
    train_clean_suite(built_dataset, output, "singles")
    before = {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }

    with pytest.raises(FileExistsError, match="singles.*already exists"):
        train_clean_suite(built_dataset, output, "singles")
    assert len(train_calls) == 4

    def fail_train(*args, **kwargs):
        if len(train_calls) == 5:
            raise RuntimeError("synthetic training failure")
        train_calls.append((args, kwargs))
        return _BoosterSpy(len(train_calls))

    import piu_annotate.transformer.baseline as baseline

    monkeypatch.setattr(baseline.lgb, "train", fail_train)
    with pytest.raises(RuntimeError, match="synthetic training failure"):
        train_clean_suite(built_dataset, output, "singles", rebuild=True)

    after = {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    assert after == before
    assert not output.with_name(f"{output.name}.staging").exists()


def test_partial_copy_failure_cleans_staging_preserves_output_and_allows_retry(
    built_dataset, isolated_output_repository, monkeypatch
):
    _install_lgb_spy(monkeypatch)
    output = isolated_output_repository / "models"
    train_clean_suite(built_dataset, output, "singles")
    before = {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    staged = output.with_name(f"{output.name}.staging")

    import piu_annotate.transformer.baseline as baseline

    real_copytree = baseline.shutil.copytree

    def partial_copy_failure(source, destination):
        Path(destination).mkdir()
        (Path(destination) / "partial-copy.txt").write_text(
            "incomplete", encoding="utf-8"
        )
        raise OSError("synthetic copy failure")

    monkeypatch.setattr(baseline.shutil, "copytree", partial_copy_failure)
    with pytest.raises(OSError, match="synthetic copy failure"):
        train_clean_suite(built_dataset, output, "doubles")

    after_failure = {
        path.relative_to(output).as_posix(): path.read_bytes()
        for path in output.rglob("*")
        if path.is_file()
    }
    assert after_failure == before
    assert not staged.exists()

    monkeypatch.setattr(baseline.shutil, "copytree", real_copytree)
    result = train_clean_suite(built_dataset, output, "doubles")
    assert len(result["model_files"]) == 8
    assert not staged.exists()

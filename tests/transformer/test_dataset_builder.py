import fcntl
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from piu_annotate.transformer import artifacts as artifact_primitives
from piu_annotate.transformer.dataset import (
    DatasetBuildConfig,
    assign_group_splits,
    build_canonical_dataset,
    dataset_checksum,
    load_manifest,
)


def _set_metadata(path, metadata):
    frame = pd.read_csv(path, keep_default_na=False)
    frame.loc[0, "Metadata"] = json.dumps(metadata)
    frame.to_csv(path, index=False)


def _set_chart_identity(path, *, offset=0.0, doubles=False):
    frame = pd.read_csv(path, keep_default_na=False)
    frame["Time"] = frame["Time"] + offset
    frame["Beat"] = frame["Beat"] + offset
    if doubles:
        frame["Line"] = ["`1000000000", "`0000000001"]
        frame["Line with active holds"] = ["`1000000000", "`0000000001"]
    frame.to_csv(path, index=False)


def _files_below(root):
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_builder_deduplicates_masks_and_prevents_song_leakage(write_chart, tmp_path):
    write_chart("092124/song_a_S10_ARCADE.csv", ("l", "r"), "A")
    write_chart("101824/song_a_S10_ARCADE.csv", ("e", "r"), "A")
    double = write_chart("101824/song_a_D10_ARCADE.csv", ("l", "r"), "A")
    _set_chart_identity(double, doubles=True)
    for idx in range(12):
        path = write_chart(f"101824/song_{idx}_S10_ARCADE.csv", title=f"Song {idx}")
        _set_chart_identity(path, offset=idx + 1)

    output = tmp_path / "dataset-v1"
    metadata = build_canonical_dataset(DatasetBuildConfig(tmp_path, output))
    manifest = load_manifest(output)

    assert manifest["input_hash"].is_unique
    assert manifest.groupby("song_group_id")["split"].nunique().max() == 1
    selected = manifest.loc[manifest.source_path.str.contains("song_a_S10")].iloc[0]
    canonical = pd.read_csv(output / selected.canonical_path, keep_default_na=False)
    assert canonical["Limb annotation"].iloc[0] == "?"
    assert selected.source_path == "101824/song_a_S10_ARCADE.csv"
    assert metadata["counts"] == {
        "canonical_charts": 14,
        "conflict_candidates": 2,
        "duplicate_sources": 0,
        "masked_downpress_targets": 1,
        "masked_labels": 1,
        "source_charts": 15,
    }
    assert dataset_checksum(output) == metadata["dataset_checksum"]

    conflicts = pd.read_csv(
        output / "audits/annotation-conflicts.csv", keep_default_na=False
    )
    assert conflicts["selected"].tolist() == [False, True]
    assert conflicts["label_disagreement_count"].tolist() == [1, 0]
    masked = pd.read_csv(output / "audits/masked-labels.csv", keep_default_na=False)
    assert masked[
        ["row_idx", "limb_idx", "arrow_pos", "original_symbol", "is_downpress"]
    ].values.tolist() == [[0, 0, 0, "e", True]]


def test_builder_refuses_unrequested_overwrite_and_rebuilds_explicitly(
    write_chart, tmp_path
):
    write_chart("101824/song_S10_ARCADE.csv")
    config = DatasetBuildConfig(tmp_path, tmp_path / "dataset-v1")
    build_canonical_dataset(config)
    sentinel = config.output_root / "sentinel.txt"
    sentinel.write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError, match="output already exists"):
        build_canonical_dataset(config)

    assert sentinel.read_text(encoding="utf-8") == "old"
    build_canonical_dataset(
        DatasetBuildConfig(tmp_path, config.output_root, rebuild=True)
    )
    assert not sentinel.exists()
    assert len(load_manifest(config.output_root)) == 1


def test_failed_rebuild_cleans_owned_staging_and_allows_retry(
    write_chart, tmp_path, monkeypatch
):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    output = tmp_path / "dataset-v1"
    config = DatasetBuildConfig(source, output, rebuild=True)
    build_canonical_dataset(config)
    sentinel = output / "sentinel.txt"
    sentinel.write_text("old output", encoding="utf-8")
    staged = output.with_name(f"{output.name}.staging")
    backup = output.with_name(f".{output.name}.backup")
    owner = output.with_name(f".{output.name}.backup-owner.json")
    original_rename = artifact_primitives._rename_noreplace
    failed = False

    def fail_staged_install(parent_fd, source_name, target_name):
        nonlocal failed
        if (
            source_name.startswith(".artifact-claim-")
            and Path(target_name).name == output.name
            and (tmp_path / source_name / "manifest.csv").is_file()
            and not failed
        ):
            failed = True
            raise OSError("injected staged install failure")
        return original_rename(parent_fd, source_name, target_name)

    with monkeypatch.context() as patch:
        patch.setattr(
            artifact_primitives, "_rename_noreplace", fail_staged_install
        )
        with pytest.raises(OSError, match="injected staged install failure"):
            build_canonical_dataset(config)

    assert sentinel.read_text(encoding="utf-8") == "old output"
    assert not staged.exists()
    assert not backup.exists()
    assert not owner.exists()

    build_canonical_dataset(config)
    assert not sentinel.exists()
    assert len(load_manifest(output)) == 1


def test_rebuild_commits_when_old_backup_cleanup_is_deferred(
    write_chart, tmp_path, monkeypatch
):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    output = tmp_path / "dataset-v1"
    config = DatasetBuildConfig(source, output, rebuild=True)
    build_canonical_dataset(config)
    (output / "sentinel.txt").write_text("old output", encoding="utf-8")
    old = _files_below(output)
    backup = output.with_name(f".{output.name}.backup")
    owner = output.with_name(f".{output.name}.backup-owner.json")
    original_rmtree = artifact_primitives.shutil.rmtree
    failed = False

    def fail_first_backup_cleanup(path, *args, **kwargs):
        nonlocal failed
        if Path(path).name.startswith(".artifact-claim-") and not failed:
            failed = True
            raise OSError("injected committed cleanup failure")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(
        artifact_primitives.shutil, "rmtree", fail_first_backup_cleanup
    )

    build_canonical_dataset(config)

    assert not (output / "sentinel.txt").exists()
    assert _files_below(backup) == old
    assert owner.is_file()

    build_canonical_dataset(config)
    assert not backup.exists()
    assert not owner.exists()
    assert len(load_manifest(output)) == 1


def test_builder_never_removes_preexisting_staging(write_chart, tmp_path):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    output = tmp_path / "dataset-v1"
    staged = output.with_name(f"{output.name}.staging")
    staged.mkdir()
    sentinel = staged / "belongs-to-another-invocation.txt"
    sentinel.write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError, match="staging output already exists"):
        build_canonical_dataset(DatasetBuildConfig(source, output))

    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_concurrent_builder_fails_nonblocking_and_retries_after_lock_release(
    write_chart, tmp_path
):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    output = tmp_path / "dataset-v1"
    lock_path = output.with_name(f".{output.name}.lock")
    lock_path.touch()

    with lock_path.open("a+", encoding="utf-8") as held_lock:
        fcntl.flock(held_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="dataset build already in progress"):
            build_canonical_dataset(DatasetBuildConfig(source, output))
        assert not output.exists()

    build_canonical_dataset(DatasetBuildConfig(source, output))
    assert len(load_manifest(output)) == 1
    assert lock_path.is_file()


def test_unchanged_inputs_reproduce_byte_identical_files(write_chart, tmp_path):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    first = tmp_path / "outputs" / "first"
    second = tmp_path / "outputs" / "second"

    build_canonical_dataset(DatasetBuildConfig(source, first))
    build_canonical_dataset(DatasetBuildConfig(source, second))

    assert _files_below(first) == _files_below(second)


def test_equivalent_source_trees_in_different_checkouts_are_byte_identical(tmp_path):
    def write_equivalent_tree(checkout):
        source = checkout / "source"
        chart = source / "101824/song_S10_ARCADE.csv"
        chart.parent.mkdir(parents=True)
        pd.DataFrame(
            {
                "Time": [1.0, 2.0],
                "Beat": [1.0, 2.0],
                "Line": ["`10000", "`00001"],
                "Line with active holds": ["`10000", "`00001"],
                "Limb annotation": ["l", "r"],
                "Metadata": [
                    json.dumps(
                        {"TITLE": "Song", "ARTIST": "Artist", "METER": "10"}
                    ),
                    "",
                ],
            }
        ).to_csv(chart, index=False)
        output = checkout / "dataset-v1"
        build_canonical_dataset(DatasetBuildConfig(source, output))
        return output

    first = write_equivalent_tree(tmp_path / "checkout-a")
    second = write_equivalent_tree(tmp_path / "checkout-b")

    assert _files_below(first) == _files_below(second)
    metadata = json.loads((first / "dataset.json").read_text(encoding="utf-8"))
    assert metadata["source_root_name"] == "source"
    assert "source_root" not in metadata


def test_nested_output_and_exclude_directories_are_not_discovered(write_chart, tmp_path):
    source = tmp_path / "source"
    write_chart("source/101824/kept_S10_ARCADE.csv")
    write_chart("source/exclude/101824/ignored_S10_ARCADE.csv")
    output = source / "generated" / "dataset-v1"
    output.mkdir(parents=True)
    (output / "not-a-source.csv").write_text("invalid", encoding="utf-8")

    result = build_canonical_dataset(
        DatasetBuildConfig(source, output, rebuild=True)
    )

    assert result["counts"]["source_charts"] == 1
    assert load_manifest(output)["source_path"].tolist() == [
        "101824/kept_S10_ARCADE.csv"
    ]


def test_source_symlink_cannot_escape_resolved_source_root(write_chart, tmp_path):
    source = tmp_path / "source"
    outside = write_chart("outside/101824/outside_S10_ARCADE.csv")
    escaped = source / "101824/escaped_S10_ARCADE.csv"
    escaped.parent.mkdir(parents=True)
    escaped.symlink_to(outside)

    with pytest.raises(ValueError) as error:
        build_canonical_dataset(DatasetBuildConfig(source, tmp_path / "dataset-v1"))

    assert "101824/escaped_S10_ARCADE.csv" in str(error.value)
    assert "resolves outside source root" in str(error.value)


def test_builder_preserves_atomic_replacement_symlink_guard(write_chart, tmp_path):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    target = tmp_path / "unrelated-target"
    target.mkdir()
    sentinel = target / "sentinel.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    output = tmp_path / "dataset-v1"
    output.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic links"):
        build_canonical_dataset(DatasetBuildConfig(source, output, rebuild=True))

    assert output.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_song_group_priority_and_normalization_keep_chart_variants_together(
    write_chart, tmp_path
):
    ssc_single = write_chart("101824/unrelated_S10_ARCADE.csv", title="Wrong")
    ssc_double = write_chart("101824/another_D20_REMIX.csv", title="Also Wrong")
    title_single = write_chart("101824/title_one_S10_ARCADE.csv", title="Café Song")
    title_double = write_chart("101824/title_two_D20_REMIX.csv", title="Café Song")
    fallback_single = write_chart("101824/Fallback_Name_S10_ARCADE.csv")
    fallback_double = write_chart("101824/Fallback Name_D20_REMIX.csv")
    for single, double, offset in (
        (ssc_single, ssc_double, 1.0),
        (title_single, title_double, 2.0),
        (fallback_single, fallback_double, 3.0),
    ):
        _set_chart_identity(single, offset=offset)
        _set_chart_identity(double, offset=offset, doubles=True)
    for path in (ssc_single, ssc_double):
        _set_metadata(
            path,
            {
                "ssc_file": "/different/machines/001 - Shared Song.ssc",
                "TITLE": "Wrong",
                "ARTIST": "Wrong",
                "METER": "10",
            },
        )
    for path in (title_single, title_double):
        frame = pd.read_csv(path, keep_default_na=False)
        title = json.loads(frame.loc[0, "Metadata"])["TITLE"]
        _set_metadata(path, {"TITLE": title, "ARTIST": "The Artist", "METER": "10"})
    for path in (fallback_single, fallback_double):
        _set_metadata(path, {"METER": "10"})

    output = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(tmp_path, output))
    manifest = load_manifest(output)

    for basis, paths in {
        "ssc_basename": (ssc_single, ssc_double),
        "title_artist": (title_single, title_double),
        "filename": (fallback_single, fallback_double),
    }.items():
        names = {path.relative_to(tmp_path).as_posix() for path in paths}
        rows = manifest.loc[manifest.source_path.isin(names)]
        assert rows["song_group_basis"].tolist() == [basis, basis]
        assert rows["song_group_id"].nunique() == 1
        assert rows["split"].nunique() == 1


def test_legacy_chart_without_metadata_uses_filename_identity_and_level(
    write_chart, tmp_path
):
    source = write_chart("piucenter-manual-090624/Legacy_Song_D21_ARCADE.csv")
    frame = pd.read_csv(source, keep_default_na=False).drop(columns=["Metadata"])
    frame["Line"] = ["`1000000000", "`0000000001"]
    frame["Line with active holds"] = ["`1000000000", "`0000000001"]
    frame.to_csv(source, index=False)

    output = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(tmp_path, output))
    row = load_manifest(output).iloc[0]

    assert row.song_group_basis == "filename"
    assert row.song_group_value == "legacy-song"
    assert row.level == 21
    assert row["mode"] == "doubles"


def test_group_split_assignment_has_literal_seeded_result_and_rounding():
    assignments = assign_group_splits([f"song-{idx}" for idx in range(20)], 260831)

    assert assignments == {
        "song-0": "train",
        "song-1": "train",
        "song-10": "test",
        "song-11": "train",
        "song-12": "train",
        "song-13": "val",
        "song-14": "val",
        "song-15": "val",
        "song-16": "train",
        "song-17": "train",
        "song-18": "train",
        "song-19": "test",
        "song-2": "train",
        "song-3": "train",
        "song-4": "test",
        "song-5": "train",
        "song-6": "train",
        "song-7": "train",
        "song-8": "train",
        "song-9": "train",
    }


@pytest.mark.parametrize(
    ("size", "expected_counts"),
    [
        (0, {}),
        (1, {"train": 1}),
        (2, {"train": 1, "test": 1}),
        (3, {"train": 2, "test": 1}),
        (4, {"train": 3, "val": 1}),
    ],
)
def test_small_group_counts_follow_python_round_and_may_leave_empty_splits(
    size, expected_counts
):
    assignments = assign_group_splits(
        [f"song-{index}" for index in range(size)], 260831
    )
    actual_counts = {
        split: list(assignments.values()).count(split)
        for split in ("train", "val", "test")
        if split in assignments.values()
    }

    assert actual_counts == expected_counts


@pytest.mark.parametrize(
    ("case", "mutate", "message"),
    [
        (
            "missing column",
            lambda frame: frame.drop(columns=["Beat"]),
            "missing required columns: Beat",
        ),
        (
            "bad line width",
            lambda frame: frame.assign(Line=["`1000", "`0000"]),
            "row 0: Line width",
        ),
        (
            "bad metadata",
            lambda frame: frame.assign(Metadata=["not json", ""]),
            "metadata is not valid JSON",
        ),
        (
            "bad level",
            lambda frame: frame.assign(
                Metadata=[json.dumps({"TITLE": "Song", "METER": "x"}), ""]
            ),
            "chart level",
        ),
        (
            "bad annotation symbol",
            lambda frame: frame.assign(**{"Limb annotation": ["x", "r"]}),
            "row 0: illegal Limb annotation",
        ),
        (
            "empty predictions",
            lambda frame: frame.assign(
                Line=["`30000", "`00003"],
                **{
                    "Line with active holds": ["`30000", "`00003"],
                    "Limb annotation": ["l", "r"],
                },
            ),
            "no downpress prediction coordinates",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_validation_errors_name_the_source_chart(
    write_chart, tmp_path, case, mutate, message
):
    del case
    source = write_chart("101824/broken_S10_ARCADE.csv")
    frame = pd.read_csv(source, keep_default_na=False)
    mutate(frame).to_csv(source, index=False)

    with pytest.raises(ValueError) as error:
        build_canonical_dataset(DatasetBuildConfig(tmp_path, tmp_path / "out"))

    assert "101824/broken_S10_ARCADE.csv" in str(error.value)
    assert message in str(error.value)


@pytest.mark.parametrize("target", ["canonical", "manifest"])
def test_dataset_checksum_detects_authoritative_file_changes(
    write_chart, tmp_path, target
):
    write_chart("101824/song_S10_ARCADE.csv")
    output = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(tmp_path, output))
    manifest = load_manifest(output)
    path = (
        output / manifest.iloc[0].canonical_path
        if target == "canonical"
        else output / "manifest.csv"
    )
    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="checksum mismatch"):
        dataset_checksum(output)


def test_load_manifest_rejects_cross_split_song_leakage(write_chart, tmp_path):
    write_chart("101824/song_S10_ARCADE.csv")
    output = tmp_path / "dataset-v1"
    build_canonical_dataset(DatasetBuildConfig(tmp_path, output))
    manifest_path = output / "manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    leaked = manifest.iloc[0].copy()
    leaked["chart_id"] = "different-chart"
    leaked["input_hash"] = "f" * 64
    leaked["split"] = "test" if leaked["split"] != "test" else "train"
    pd.concat([manifest, leaked.to_frame().T], ignore_index=True).to_csv(
        manifest_path, index=False
    )

    with pytest.raises(ValueError, match="song groups occur in multiple splits"):
        load_manifest(output)


def test_cli_builds_dataset(write_chart, tmp_path):
    source = tmp_path / "source"
    write_chart("source/101824/song_S10_ARCADE.csv")
    output = tmp_path / "dataset-v1"

    result = subprocess.run(
        [
            sys.executable,
            "cli/limbuse/build_dataset.py",
            "--source_root",
            str(source),
            "--output_root",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["counts"]["canonical_charts"] == 1
    assert len(load_manifest(output)) == 1

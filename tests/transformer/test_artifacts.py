from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import piu_annotate.transformer as transformer
from piu_annotate.transformer import artifacts
from piu_annotate.transformer.artifacts import (
    annotation_hash,
    atomic_replace_directory,
    chart_input_hash,
    choose_canonical,
    mask_special_labels,
    source_revision_date,
)


def test_input_hash_ignores_annotations(write_chart):
    a = pd.read_csv(write_chart("092124/chart.csv", ("l", "r")), keep_default_na=False)
    b = pd.read_csv(write_chart("101824/chart.csv", ("r", "l")), keep_default_na=False)

    assert chart_input_hash(a) == chart_input_hash(b)


def test_annotation_hash_changes_when_annotation_changes(write_chart):
    a = pd.read_csv(write_chart("092124/chart.csv", ("l", "r")), keep_default_na=False)
    b = pd.read_csv(write_chart("101824/chart.csv", ("r", "l")), keep_default_na=False)

    assert annotation_hash(a) != annotation_hash(b)


def test_choose_canonical_uses_newest_revision(write_chart):
    old = write_chart("piucenter-manual-090624/chart.csv")
    new = write_chart("101824/chart.csv")

    assert choose_canonical([new, old]) == new


def test_choose_canonical_breaks_equal_revision_dates_by_path_string(write_chart):
    first = write_chart("101824/a.csv")
    last = write_chart("101824/z.csv")

    assert choose_canonical([first, last]) == last


def test_transformer_package_reexports_artifact_api():
    assert transformer.MaskedLabel is artifacts.MaskedLabel
    assert transformer.atomic_replace_directory is artifacts.atomic_replace_directory
    assert transformer.chart_input_hash is artifacts.chart_input_hash


def test_source_revision_date_treats_manual_export_as_september_sixth(write_chart):
    path = write_chart("piucenter-manual-090624/chart.csv")

    assert source_revision_date(path) == date(2024, 9, 6)


def test_mask_special_labels_preserves_positions_and_audit_symbols():
    labels = pd.DataFrame({"Limb annotation": ["lerh?", "erhl"]})

    masked, audit = mask_special_labels(labels)

    assert masked["Limb annotation"].tolist() == ["l?r??", "?r?l"]
    assert [(x.row_idx, x.limb_idx, x.symbol) for x in audit] == [
        (0, 1, "e"),
        (0, 3, "h"),
        (1, 0, "e"),
        (1, 2, "h"),
    ]
    assert labels["Limb annotation"].tolist() == ["lerh?", "erhl"]


def test_atomic_replace_directory_refuses_existing_output_without_rebuild(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")

    with pytest.raises(FileExistsError):
        atomic_replace_directory(staged, output, rebuild=False)

    assert (staged / "new.txt").read_text() == "new"
    assert (output / "old.txt").read_text() == "old"


def test_atomic_replace_directory_installs_staged_directory_and_removes_backup(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")

    atomic_replace_directory(staged, output, rebuild=True)

    assert not staged.exists()
    assert (output / "new.txt").read_text() == "new"
    assert not (output / "old.txt").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["output"]


def test_atomic_replace_cleanup_failure_is_committed_with_recoverable_backup(
    tmp_path, monkeypatch
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    original_rmtree = artifacts.shutil.rmtree
    failed = False

    def fail_first_backup_cleanup(path, *args, **kwargs):
        nonlocal failed
        if Path(path).name == backup.name and not failed:
            failed = True
            raise KeyboardInterrupt("injected committed cleanup interruption")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(artifacts.shutil, "rmtree", fail_first_backup_cleanup)

    result = atomic_replace_directory(staged, output, rebuild=True)

    assert result.committed is True
    assert result.cleanup_pending is True
    assert result.backup_path == backup
    assert (output / "new.txt").read_text() == "new"
    assert (backup / "old.txt").read_text() == "old"

    next_staged = tmp_path / "next-staged"
    next_staged.mkdir()
    (next_staged / "newer.txt").write_text("newer")
    next_result = atomic_replace_directory(next_staged, output, rebuild=True)

    assert next_result.committed is True
    assert next_result.cleanup_pending is False
    assert next_result.backup_path is None
    assert (output / "newer.txt").read_text() == "newer"
    assert not backup.exists()


def test_atomic_replace_never_follows_a_backup_symlink(tmp_path):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    outside = tmp_path / "outside"
    backup = tmp_path / ".output.backup"
    staged.mkdir()
    output.mkdir()
    outside.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    (outside / "keep.txt").write_text("keep")
    backup.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="backup must be a directory, not a link"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (output / "old.txt").read_text() == "old"
    assert (outside / "keep.txt").read_text() == "keep"
    assert backup.is_symlink()


def test_atomic_replace_directory_restores_output_when_install_rename_fails(
    tmp_path, monkeypatch
):
    staged = tmp_path / "staged"
    output = tmp_path / "output"
    backup = tmp_path / ".output.backup"
    staged.mkdir()
    output.mkdir()
    (staged / "new.txt").write_text("new")
    (output / "old.txt").write_text("old")
    original_rename = artifacts.os.rename

    def fail_only_staged_install(source, target, *args, **kwargs):
        if Path(source).name == staged.name and Path(target).name == output.name:
            raise OSError("injected staged install failure")
        return original_rename(source, target, *args, **kwargs)

    monkeypatch.setattr(artifacts.os, "rename", fail_only_staged_install)

    with pytest.raises(OSError, match="injected staged install failure"):
        atomic_replace_directory(staged, output, rebuild=True)

    assert (staged / "new.txt").read_text() == "new"
    assert (output / "old.txt").read_text() == "old"
    assert not backup.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["output", "staged"]


def test_atomic_replace_directory_rejects_a_root_output(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()

    with pytest.raises(ValueError):
        atomic_replace_directory(staged, tmp_path.anchor, rebuild=False)

"""Deterministic primitives shared by limb-use artifact builders."""

from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import os
from pathlib import Path
import shutil
import stat


IDENTITY_COLUMNS = ("Time", "Beat", "Line", "Line with active holds")


@dataclass(frozen=True)
class MaskedLabel:
    row_idx: int
    limb_idx: int
    symbol: str


@dataclass(frozen=True)
class AtomicReplaceResult:
    """Outcome after the atomic install commit point."""

    committed: bool
    cleanup_pending: bool
    backup_path: Path | None


def chart_input_hash(df):
    """Hash the chart fields that identify an unannotated chart input."""
    payload = df.loc[:, IDENTITY_COLUMNS].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def annotation_hash(df):
    """Hash chart identity fields together with limb annotations."""
    columns = (*IDENTITY_COLUMNS, "Limb annotation")
    payload = df.loc[:, columns].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_revision_date(path):
    """Return the revision date encoded in a source chart's parent directory."""
    path = Path(path)
    if path.parent.name == "piucenter-manual-090624":
        return date(2024, 9, 6)
    return datetime.strptime(path.parent.name, "%m%d%y").date()


def choose_canonical(paths):
    """Choose the newest source revision, breaking ties by path string."""
    return max(paths, key=lambda path: (source_revision_date(path), str(path)))


def mask_special_labels(df):
    """Replace only unsupported e/h labels and record their exact positions."""
    masked = df.copy(deep=True)
    audit = []
    labels = masked["Limb annotation"]

    for row_idx, label in enumerate(labels):
        if not isinstance(label, str):
            continue
        replacement = []
        for limb_idx, symbol in enumerate(label):
            if symbol in {"e", "h"}:
                audit.append(MaskedLabel(row_idx, limb_idx, symbol))
                replacement.append("?")
            else:
                replacement.append(symbol)
        masked.iloc[row_idx, masked.columns.get_loc("Limb annotation")] = "".join(replacement)

    return masked, audit


def _validate_sibling_directories(staged, output):
    staged_input = Path(staged)
    output_input = Path(output)
    if output_input.name in {"", ".", ".."}:
        raise ValueError("output must name a directory, not a root or parent path")
    if staged_input.is_symlink() or output_input.is_symlink():
        raise ValueError("staged and output must not be symbolic links")

    try:
        staged_parent = staged_input.parent.resolve(strict=True)
        output_parent = output_input.parent.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError("staged and output parents must exist") from error

    staged_path = staged_parent / staged_input.name
    output_path = output_parent / output_input.name
    if not staged_path.is_dir():
        raise ValueError("staged must be an existing directory")
    if staged_parent != output_parent:
        raise ValueError("staged and output must be sibling directories")
    if staged_path == output_path:
        raise ValueError("staged and output must be different directories")
    return staged_path, output_path


def _component_name(name, description: str) -> str:
    value = os.fspath(name)
    if value in {"", ".", ".."} or Path(value).name != value:
        raise ValueError(f"{description} must be one directory entry name")
    return value


def _directory_entry_exists(parent_fd: int, name: str, description: str) -> bool:
    try:
        metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"{description} must be a directory, not a link: {name}")
    return True


def _fd_child_path(parent_fd: int, name: str) -> Path:
    return Path("/proc/self/fd") / str(parent_fd) / name


def atomic_replace_directory_at(
    parent_fd: int,
    staged_name,
    output_name,
    rebuild,
    *,
    backup_display_path: Path | None = None,
) -> AtomicReplaceResult:
    """Install sibling directory entries relative to one pinned parent inode."""
    staged_name = _component_name(staged_name, "staged")
    output_name = _component_name(output_name, "output")
    if staged_name == output_name:
        raise ValueError("staged and output must be different directories")
    if not _directory_entry_exists(parent_fd, staged_name, "staged"):
        raise ValueError("staged must be an existing directory")

    backup_name = f".{output_name}.backup"
    backup_path = backup_display_path or _fd_child_path(parent_fd, backup_name)
    output_exists = _directory_entry_exists(parent_fd, output_name, "output")
    if output_exists and not rebuild:
        raise FileExistsError(f"output already exists: {output_name}")

    backup_exists = _directory_entry_exists(parent_fd, backup_name, "backup")
    if backup_exists:
        if output_exists:
            try:
                shutil.rmtree(_fd_child_path(parent_fd, backup_name))
            except Exception as error:
                raise RuntimeError(
                    f"previous committed backup cleanup is still pending: {backup_path}"
                ) from error
        else:
            os.rename(
                backup_name,
                output_name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            output_exists = True
            if not rebuild:
                raise FileExistsError(f"recovered output already exists: {output_name}")

    if not output_exists:
        os.rename(
            staged_name,
            output_name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        return AtomicReplaceResult(True, False, None)

    os.rename(
        output_name,
        backup_name,
        src_dir_fd=parent_fd,
        dst_dir_fd=parent_fd,
    )
    try:
        os.rename(
            staged_name,
            output_name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
    except BaseException:
        os.rename(
            backup_name,
            output_name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        raise
    try:
        shutil.rmtree(_fd_child_path(parent_fd, backup_name))
    except BaseException:
        return AtomicReplaceResult(True, True, backup_path)
    return AtomicReplaceResult(True, False, None)


def atomic_replace_directory(staged, output, rebuild):
    """Install a sibling staged directory with an explicit rename commit point.

    Before ``staged`` is renamed to ``output``, failures restore the old output
    and propagate. After that rename, the new output is committed: failure to
    remove the exact old ``.backup`` is returned as cleanup-pending success.
    A later rebuild clears such a stale backup before touching the output.
    """
    staged_path, output_path = _validate_sibling_directories(staged, output)
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    parent_fd = os.open(staged_path.parent, flags)
    try:
        return atomic_replace_directory_at(
            parent_fd,
            staged_path.name,
            output_path.name,
            rebuild,
            backup_display_path=output_path.with_name(
                f".{output_path.name}.backup"
            ),
        )
    finally:
        os.close(parent_fd)

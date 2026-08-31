"""Deterministic primitives shared by limb-use artifact builders."""

from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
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


def _entry_metadata(parent_fd: int, name: str):
    try:
        return os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _backup_owner_name(output_name: str) -> str:
    return f".{output_name}.backup-owner.json"


def _write_all(descriptor: int, payload: bytes) -> None:
    remaining = memoryview(payload)
    while remaining:
        try:
            written = os.write(descriptor, remaining)
        except InterruptedError:
            continue
        if written == 0:
            raise OSError("could not write backup ownership sidecar")
        remaining = remaining[written:]


def _same_identity(metadata, expected) -> bool:
    return (
        metadata is not None
        and metadata.st_dev == expected.st_dev
        and metadata.st_ino == expected.st_ino
        and stat.S_IFMT(metadata.st_mode) == stat.S_IFMT(expected.st_mode)
    )


def _unlink_if_same(parent_fd: int, name: str, expected) -> None:
    metadata = _entry_metadata(parent_fd, name)
    if not _same_identity(metadata, expected):
        raise RuntimeError(f"owned sibling changed identity before removal: {name}")
    os.unlink(name, dir_fd=parent_fd)


class _BackupOwnerCreationError(RuntimeError):
    def __init__(self, owner_metadata):
        super().__init__("could not create backup ownership sidecar")
        self.owner_metadata = owner_metadata


def _create_backup_owner(
    parent_fd: int,
    output_name: str,
    backup_name: str,
    backup_metadata,
):
    owner_name = _backup_owner_name(output_name)
    payload = (
        json.dumps(
            {
                "backup_dev": backup_metadata.st_dev,
                "backup_ino": backup_metadata.st_ino,
                "backup_name": backup_name,
                "output_name": output_name,
                "version": 1,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    descriptor = None
    owner_metadata = None
    try:
        descriptor = os.open(owner_name, flags, 0o600, dir_fd=parent_fd)
        owner_metadata = os.fstat(descriptor)
        if not stat.S_ISREG(owner_metadata.st_mode):
            raise RuntimeError("backup ownership sidecar must be a regular file")
        _write_all(descriptor, payload)
        os.fsync(descriptor)
        os.fsync(parent_fd)
    except BaseException as error:
        if descriptor is not None:
            os.close(descriptor)
            descriptor = None
        raise _BackupOwnerCreationError(owner_metadata) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return owner_metadata


def _read_backup_owner(
    parent_fd: int,
    output_name: str,
    backup_name: str,
    backup_metadata,
):
    owner_name = _backup_owner_name(output_name)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        descriptor = os.open(owner_name, flags, dir_fd=parent_fd)
    except OSError as error:
        raise RuntimeError(
            f"backup exists without a valid ownership sidecar: {backup_name}"
        ) from error
    try:
        owner_metadata = os.fstat(descriptor)
        if not stat.S_ISREG(owner_metadata.st_mode):
            raise RuntimeError("invalid backup ownership sidecar: not a regular file")
        chunks = []
        size = 0
        while True:
            chunk = os.read(descriptor, 4097 - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            if size > 4096:
                raise RuntimeError("invalid backup ownership sidecar: too large")
    except BaseException:
        os.close(descriptor)
        raise
    os.close(descriptor)
    try:
        owner = json.loads(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("invalid backup ownership sidecar") from error
    expected_keys = {
        "backup_dev",
        "backup_ino",
        "backup_name",
        "output_name",
        "version",
    }
    if not isinstance(owner, dict) or set(owner) != expected_keys:
        raise RuntimeError("invalid backup ownership sidecar")
    if (
        owner["version"] != 1
        or isinstance(owner["version"], bool)
        or owner["output_name"] != output_name
        or owner["backup_name"] != backup_name
        or not isinstance(owner["backup_dev"], int)
        or isinstance(owner["backup_dev"], bool)
        or not isinstance(owner["backup_ino"], int)
        or isinstance(owner["backup_ino"], bool)
    ):
        raise RuntimeError("invalid backup ownership sidecar")
    if (
        owner["backup_dev"] != backup_metadata.st_dev
        or owner["backup_ino"] != backup_metadata.st_ino
    ):
        raise RuntimeError("backup ownership sidecar does not match backup inode")
    return owner_metadata


def _remove_backup_owner(parent_fd: int, output_name: str, owner_metadata) -> None:
    _unlink_if_same(
        parent_fd,
        _backup_owner_name(output_name),
        owner_metadata,
    )
    os.fsync(parent_fd)


def _fd_child_path(parent_fd: int, name: str) -> Path:
    return Path("/proc/self/fd") / str(parent_fd) / name


def atomic_replace_directory_at(
    parent_fd: int,
    staged_name,
    output_name,
    rebuild,
    *,
    backup_display_path: Path | None = None,
    expected_staged_identity: tuple[int, int] | None = None,
) -> AtomicReplaceResult:
    """Install sibling directory entries relative to one pinned parent inode."""
    staged_name = _component_name(staged_name, "staged")
    output_name = _component_name(output_name, "output")
    if staged_name == output_name:
        raise ValueError("staged and output must be different directories")
    staged_metadata = _entry_metadata(parent_fd, staged_name)
    if staged_metadata is None or not stat.S_ISDIR(staged_metadata.st_mode):
        raise ValueError("staged must be an existing directory")
    if expected_staged_identity is not None and (
        staged_metadata.st_dev,
        staged_metadata.st_ino,
    ) != expected_staged_identity:
        raise RuntimeError("staging directory identity changed before installation")

    backup_name = f".{output_name}.backup"
    backup_path = backup_display_path or _fd_child_path(parent_fd, backup_name)
    output_exists = _directory_entry_exists(parent_fd, output_name, "output")
    backup_metadata = _entry_metadata(parent_fd, backup_name)
    owner_metadata = _entry_metadata(parent_fd, _backup_owner_name(output_name))
    if backup_metadata is None and owner_metadata is not None:
        raise RuntimeError("backup ownership sidecar exists without its backup")
    if backup_metadata is not None:
        if not stat.S_ISDIR(backup_metadata.st_mode):
            raise ValueError(
                f"backup must be a directory, not a link: {backup_name}"
            )
        owner_metadata = _read_backup_owner(
            parent_fd,
            output_name,
            backup_name,
            backup_metadata,
        )
    if output_exists and not rebuild:
        raise FileExistsError(f"output already exists: {output_name}")

    if backup_metadata is not None:
        if output_exists:
            try:
                shutil.rmtree(_fd_child_path(parent_fd, backup_name))
            except Exception as error:
                raise RuntimeError(
                    f"previous committed backup cleanup is still pending: {backup_path}"
                ) from error
            try:
                _remove_backup_owner(parent_fd, output_name, owner_metadata)
            except BaseException as error:
                raise RuntimeError(
                    "backup was removed but its ownership sidecar cleanup failed; "
                    "manual inspection is required"
                ) from error
        else:
            os.rename(
                backup_name,
                output_name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            try:
                _remove_backup_owner(parent_fd, output_name, owner_metadata)
            except BaseException as error:
                raise RuntimeError(
                    "owned backup was recovered but its ownership sidecar cleanup "
                    "failed; manual inspection is required"
                ) from error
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
    backup_metadata = os.stat(
        backup_name,
        dir_fd=parent_fd,
        follow_symlinks=False,
    )
    try:
        owner_metadata = _create_backup_owner(
            parent_fd,
            output_name,
            backup_name,
            backup_metadata,
        )
    except _BackupOwnerCreationError as error:
        os.rename(
            backup_name,
            output_name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
        )
        if error.owner_metadata is not None:
            try:
                _remove_backup_owner(
                    parent_fd,
                    output_name,
                    error.owner_metadata,
                )
            except BaseException as cleanup_error:
                raise RuntimeError(
                    "old output was restored but incomplete ownership sidecar "
                    "cleanup failed; manual inspection is required"
                ) from cleanup_error
        if error.__cause__ is not None:
            raise error.__cause__
        raise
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
        try:
            _remove_backup_owner(parent_fd, output_name, owner_metadata)
        except BaseException as cleanup_error:
            raise RuntimeError(
                "old output was restored but its ownership sidecar cleanup failed; "
                "manual inspection is required"
            ) from cleanup_error
        raise
    try:
        shutil.rmtree(_fd_child_path(parent_fd, backup_name))
        _remove_backup_owner(parent_fd, output_name, owner_metadata)
    except BaseException:
        return AtomicReplaceResult(True, True, backup_path)
    return AtomicReplaceResult(True, False, None)


def atomic_replace_directory(staged, output, rebuild):
    """Install a sibling staged directory with an explicit rename commit point.

    Before ``staged`` is renamed to ``output``, failures restore the old output
    and propagate. After that rename, the new output is committed: failure to
    remove the exact old ``.backup`` is returned as cleanup-pending success.
    A later rebuild clears such a stale backup only when its persistent sibling
    ownership sidecar still matches the backup device and inode. Ambiguous crash
    states are left untouched for explicit inspection.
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

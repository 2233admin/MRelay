"""Replace the installed add-on with a staged release: all files, or none.

Windows refuses to replace or rename a file that another handle keeps open
without ``FILE_SHARE_DELETE``; FFmpeg keeps the welcome video open that way
while it plays.  The installer therefore

* leaves files whose content is already identical untouched,
* moves each changed file aside before writing the new one, so a refused move
  marks a file as in use while nothing has been changed yet,
* parks the new content of an in-use file under ``PENDING_DIR_NAME`` in the
  add-on root and swaps it in on the next start, before anything opens it, and
* restores every file it moved when any other step fails.

Parked files must share the add-on's volume for an atomic rename, which is why
they live inside the install folder rather than the app-data folder.
"""
import filecmp
import os
import shutil
from pathlib import Path, PurePath

from .logger import logger

PENDING_DIR_NAME = ".update-pending"


def _changed_files(staged_root: Path, addon_root: Path) -> list[PurePath]:
    changed: list[PurePath] = []
    for source in sorted(staged_root.rglob("*")):
        if source.is_dir():
            continue
        relative = source.relative_to(staged_root)
        destination = addon_root / relative
        if destination.is_file() and filecmp.cmp(source, destination, shallow=False):
            continue
        changed.append(relative)
    return changed


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        logger.error(f"Could not remove update file {path}: {error}")


class _Transaction:
    """Undo log of the moves one install made inside the add-on root."""

    def __init__(self, addon_root: Path, work_dir: Path) -> None:
        self.addon_root = addon_root
        self.work_dir = work_dir
        self.temporaries: list[Path] = []
        self.replaced: list[tuple[Path, Path | None]] = []  # (destination, moved-aside original)
        self.parked: list[Path] = []
        self.previous_pending: Path | None = None

    def rollback(self) -> None:
        for destination, original in reversed(self.replaced):
            try:
                if original is None:
                    destination.unlink(missing_ok=True)
                else:
                    os.replace(original, destination)
            except OSError as error:
                logger.error(f"Could not restore {destination} after a failed update: {error}")
        for path in self.parked + self.temporaries:
            _remove_quietly(path)
        pending_root = self.addon_root / PENDING_DIR_NAME
        shutil.rmtree(pending_root, ignore_errors=True)
        if self.previous_pending is not None:
            try:
                os.replace(self.previous_pending, pending_root)
            except OSError as error:
                logger.error(f"Could not restore the files waiting for restart: {error}")


def install_staged_update(staged_root: Path, addon_root: Path, work_dir: Path) -> list[PurePath]:
    """Install ``staged_root`` over ``addon_root``; return the files that finish on the next start.

    ``work_dir`` is an empty folder on the add-on's volume that the caller removes
    afterwards; originals that were moved aside wait there.  On any error every
    installed file is restored before the error propagates.
    """
    changed = _changed_files(staged_root, addon_root)
    transaction = _Transaction(addon_root, work_dir)
    pending_root = addon_root / PENDING_DIR_NAME
    deferred: list[PurePath] = []
    try:
        # Write every new file next to its destination first: a full disk or a
        # read-only folder fails here, before any installed file changes.
        for relative in changed:
            destination = addon_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.update-{os.getpid()}")
            transaction.temporaries.append(temporary)
            shutil.copy2(staged_root / relative, temporary)

        # Files parked by an earlier, not yet restarted update are superseded:
        # every destination is compared with the installed file again below.
        if pending_root.exists():
            transaction.previous_pending = work_dir / "previous-pending"
            os.replace(pending_root, transaction.previous_pending)

        for relative, temporary in zip(changed, transaction.temporaries):
            destination = addon_root / relative
            original: Path | None = None
            if destination.exists():
                original = work_dir / "originals" / relative
                original.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(destination, original)
                except PermissionError:
                    parked = pending_root / relative
                    parked.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(temporary, parked)
                    transaction.parked.append(parked)
                    deferred.append(relative)
                    logger.info(f"{relative} is in use; it is replaced when Blender restarts")
                    continue
            transaction.replaced.append((destination, original))
            os.replace(temporary, destination)
    except BaseException:
        transaction.rollback()
        raise
    return deferred


def apply_pending_update(addon_root: Path) -> list[PurePath]:
    """Swap in files a previous update parked; return those still in use.

    Runs when the add-on loads, before any module opens its assets.  A file
    another Blender process still holds stays parked for the next start.
    """
    pending_root = addon_root / PENDING_DIR_NAME
    if not pending_root.is_dir():
        return []
    remaining: list[PurePath] = []
    for parked in sorted(pending_root.rglob("*")):
        if parked.is_dir():
            continue
        relative = parked.relative_to(pending_root)
        destination = addon_root / relative
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(parked, destination)
        except OSError as error:
            remaining.append(relative)
            logger.error(f"Could not finish updating {relative}: {error}")
    if not remaining:
        shutil.rmtree(pending_root, ignore_errors=True)
    else:
        logger.info(f"{len(remaining)} updated files wait for the next start")
    return remaining

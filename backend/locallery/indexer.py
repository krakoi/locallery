"""Ordinary incremental scans; source files are never modified."""

import os
import time
from pathlib import Path, PurePosixPath

from .db import folder_id, save_folder, transaction
from .images import SUPPORTED
from .pipeline import ImagePipeline, VideoPipeline
from .videos import SUPPORTED_VIDEOS


def is_trash(entry):
    """Trashed files are gone to the user, even on a drive with its own trash."""
    if entry.name == ".Trash" or entry.name.startswith(".Trash-"):
        return True
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return entry.name == "Trash" and Path(entry.path) == data / "Trash"


def initial_progress():
    return dict(
        busy=True,
        stage="starting",
        discovered=0,
        processed=0,
        total=0,
        unchanged=0,
        indexed=0,
        skipped=0,
        failed=0,
        rate=0,
        etaSeconds=None,
        message="Opening library",
        errors=[],
        unavailable=[],
        startedAt=int(time.time() * 1000),
    )


def scan(
    config,
    gallery,
    db,
    embedder,
    report,
    check_running=lambda: None,
    confirm_empty=False,
):
    """Index one gallery and record whether its folder is available.

    A folder that cannot be listed, or that suddenly holds no media, is most likely
    an unmounted drive, so its records stay until the user confirms it is empty.
    """
    progress = initial_progress()
    progress.update(
        stage="discovering",
        message="Discovering images and videos"
        if config.video.enabled
        else "Discovering images (video scanning disabled)",
    )
    complete, available = True, True
    files, seen, found_folders = [], set(), {}

    def emit():
        report(progress | {"errors": list(progress["errors"])})

    def error(path, exception):
        progress["failed"] += 1
        if len(progress["errors"]) < 30:
            progress["errors"].append({"path": str(path), "message": str(exception)})

    def storable(path):
        """SQLite and JSON need UTF-8; report other names without stopping."""
        try:
            path.encode()
            return True
        except UnicodeEncodeError:
            error(
                path.encode(errors="backslashreplace").decode(),
                "Name is not valid UTF-8; rename it to include it",
            )
            return False

    def walk(relative="", parent=None):
        check_running()
        nonlocal complete, available
        identifier = folder_id(gallery.id, relative)
        found_folders[identifier] = (relative, parent)
        try:
            with os.scandir(gallery.path / relative) as entries:
                for entry in entries:
                    check_running()
                    path = f"{relative}/{entry.name}" if relative else entry.name
                    if entry.name == ".locallery" or entry.is_symlink():
                        progress["skipped"] += 1
                    elif entry.is_dir(follow_symlinks=False):
                        if is_trash(entry):
                            progress["skipped"] += 1
                        elif storable(path):
                            walk(path, identifier)
                    elif entry.is_file(follow_symlinks=False):
                        suffix = PurePosixPath(entry.name).suffix.lower()
                        if suffix not in SUPPORTED | SUPPORTED_VIDEOS:
                            progress["skipped"] += 1
                        elif not storable(path):
                            continue
                        elif suffix in SUPPORTED_VIDEOS and not config.video.enabled:
                            # Keep previously indexed videos that still exist.
                            seen.add(path)
                            progress["skipped"] += 1
                        else:
                            files.append(path)
                            seen.add(path)
                            progress["discovered"] += 1
                    if (progress["discovered"] + progress["skipped"]) % 100 == 0:
                        emit()
        except OSError as exception:
            complete = False
            available = available and bool(relative)
            error(relative or gallery.path, exception)

    def finish(status, message):
        db.execute("UPDATE galleries SET status=? WHERE id=?", (status, gallery.id))
        progress["message"] = message
        emit()

    emit()
    walk()
    with transaction(db):
        for relative, parent in found_folders.values():
            save_folder(db, gallery, relative, parent)
    if not available:
        finish("missing", "Folder unavailable; previous records preserved")
        return False
    if complete and not seen and not confirm_empty:
        known = "SELECT 1 FROM images WHERE gallery_id=? LIMIT 1"
        if db.execute(known, (gallery.id,)).fetchone():
            finish("empty", "Folder is empty; previous records preserved")
            return False
    progress.update(
        stage="processing",
        total=len(files),
        message="Checking files and generating media embeddings",
    )
    emit()
    started = time.monotonic()

    def finish_file():
        progress["processed"] += 1
        elapsed = time.monotonic() - started
        progress["rate"] = progress["processed"] / elapsed if elapsed else 0
        progress["etaSeconds"] = (
            (progress["total"] - progress["processed"]) / progress["rate"]
            if progress["rate"]
            else None
        )
        emit()

    def result(kind, path, exception):
        if kind == "message":
            progress["message"] = path
            emit()
            return
        if kind == "failed":
            error(path, exception)
        else:
            progress[kind] += 1
        finish_file()

    for pipeline, suffixes in (
        (ImagePipeline, SUPPORTED),
        (VideoPipeline, SUPPORTED_VIDEOS),
    ):
        chosen = [p for p in files if PurePosixPath(p).suffix.lower() in suffixes]
        if chosen:
            pipeline(config, gallery, db, embedder, result, check_running).run(chosen)
    check_running()
    if complete:
        with transaction(db):
            db.executemany(
                "DELETE FROM images WHERE gallery_id=? AND path=?",
                [
                    (gallery.id, row["path"])
                    for row in db.execute(
                        "SELECT path FROM images WHERE gallery_id=?", (gallery.id,)
                    ).fetchall()
                    if row["path"] not in seen
                ],
            )
            db.executemany(
                "DELETE FROM folders WHERE id=?",
                [
                    (row["id"],)
                    for row in db.execute(
                        "SELECT id FROM folders WHERE gallery_id=?", (gallery.id,)
                    ).fetchall()
                    if row["id"] not in found_folders
                ],
            )
    finish(
        "ready",
        "Scan finished" if complete else "Scan incomplete; previous records preserved",
    )
    return complete

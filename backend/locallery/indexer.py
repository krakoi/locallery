"""Ordinary incremental scans; source files are never modified."""

import os
import time
from pathlib import Path, PurePosixPath

from .cancellation import ScanCancelled
from .db import folder_id, save_folder, save_image
from .images import SUPPORTED
from .pipeline import ImagePipeline, hash_file
from .videos import SUPPORTED_VIDEOS, cache_exists, prepare_video, video_fingerprint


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
    files, seen, seen_folders = [], set(), set()
    fingerprint = embedder.fingerprint
    video_fp = video_fingerprint(fingerprint, config.video)
    db.execute(
        "UPDATE images SET status='pending' WHERE gallery_id=? AND asset_id IN (SELECT id FROM assets WHERE fingerprint<>CASE WHEN media_type='video' THEN ? ELSE ? END)",
        (gallery.id, video_fp, fingerprint),
    )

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
        seen_folders.add(identifier)
        save_folder(db, gallery, relative, parent)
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

    def image_result(kind, path, exception):
        if kind in ("batch", "preparing"):
            progress["message"] = path
            emit()
            return
        if kind == "failed":
            error(path, exception)
        else:
            progress[kind] += 1
        finish_file()

    pipeline = ImagePipeline(config, gallery, db, embedder, image_result, check_running)
    pipeline.run(
        path for path in files if PurePosixPath(path).suffix.lower() in SUPPORTED
    )
    for path in files:
        if PurePosixPath(path).suffix.lower() not in SUPPORTED_VIDEOS:
            continue
        check_running()
        size, mtime, digest = 0, "", None
        try:
            source = gallery.path / path
            is_video = source.suffix.lower() in SUPPORTED_VIDEOS
            current_fp = video_fp if is_video else fingerprint
            stat = source.lstat()
            if source.is_symlink():
                raise ValueError("Source changed to a symlink; rescan")
            size, mtime = stat.st_size, str(stat.st_mtime_ns)
            old = db.execute(
                "SELECT i.*,a.fingerprint,a.cache,a.video_manifest FROM images i LEFT JOIN assets a ON a.id=i.asset_id WHERE i.gallery_id=? AND i.path=?",
                (gallery.id, path),
            ).fetchone()
            if (
                old
                and old["status"] == "ready"
                and old["size"] == size
                and old["mtime"] == mtime
                and old["fingerprint"] == current_fp
                and os.path.isfile(old["cache"])
                and (not is_video or cache_exists(old["video_manifest"]))
            ):
                progress["unchanged"] += 1
            else:
                digest = hash_file(source, check_running)
                check_running()
                asset_id = digest + "-" + current_fp
                cached = db.execute(
                    "SELECT cache,video_manifest FROM assets WHERE id=?", (asset_id,)
                ).fetchone()
                if (
                    cached
                    and os.path.isfile(cached["cache"])
                    and (not is_video or cache_exists(cached["video_manifest"]))
                ):
                    progress["unchanged"] += 1
                else:
                    duration, manifest = None, None
                    if is_video:

                        def report_frame(message):
                            progress["message"] = message
                            emit()

                        cache, width, height, duration, manifest = prepare_video(
                            source,
                            asset_id,
                            config.storage,
                            config.video,
                            report_frame,
                            check_running,
                        )
                        progress["message"] = f"Embedding sampled video · {source.name}"
                        emit()
                        check_running()
                        vector = embedder.embed(video=manifest)
                    check_running()
                    db.execute(
                        "INSERT OR REPLACE INTO assets(id,hash,fingerprint,cache,width,height,vector,media_type,duration,video_manifest) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (
                            asset_id,
                            digest,
                            current_fp,
                            cache,
                            width,
                            height,
                            vector.astype("<f4").tobytes(),
                            "video" if is_video else "image",
                            duration,
                            manifest,
                        ),
                    )
                    progress["indexed"] += 1
                save_image(db, gallery, path, size, mtime, digest, asset_id)
        except ScanCancelled:
            raise
        except Exception as exception:
            error(path, exception)
            save_image(db, gallery, path, size, mtime, digest, error=exception)
        finish_file()
    check_running()
    if complete:
        db.execute("BEGIN")
        try:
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
                    if row["id"] not in seen_folders
                ],
            )
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
    finish(
        "ready",
        "Scan finished" if complete else "Scan incomplete; previous records preserved",
    )
    return complete

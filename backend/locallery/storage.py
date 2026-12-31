"""Report and reclaim Locallery's own derived data. Never touches source media."""

import shutil

from .db import transaction

COMPACT_SHARE, COMPACT_BYTES = 0.25, 100_000_000


def tree_size(path):
    if path.is_dir():
        return sum(tree_size(child) for child in path.iterdir())
    return path.stat().st_size if path.is_file() else 0


def content_sizes(db, storage, condition):
    """Map each matching content to its bytes, counting a video's frames."""
    return {
        row["id"]: row["bytes"]
        + (
            tree_size(storage / "videos" / row["hash"])
            if row["media_type"] == "video"
            else 0
        )
        for row in db.execute(
            f"SELECT c.id,c.hash,c.media_type,length(c.vector)+ifnull(length(t.data),0) AS bytes FROM contents c LEFT JOIN thumbnails t ON t.content_id=c.id WHERE {condition}"
        )
    }


UNUSED = "NOT EXISTS (SELECT 1 FROM images i WHERE i.content_id=c.id)"


def orphans(db, storage):
    """Frame folders that no video owns, such as leftovers of interrupted scans."""
    owned = {
        row["hash"]
        for row in db.execute("SELECT hash FROM contents WHERE media_type='video'")
    }
    folder = storage / "videos"
    if not folder.is_dir():
        return []
    return [path for path in folder.iterdir() if path.name not in owned]


def summary(db, storage, open_ids):
    """List galleries that this run did not open, and data that no image uses."""
    closed = {
        row["id"]: dict(row) | dict(bytes=0)
        for row in db.execute(
            "SELECT g.id,g.name,g.path,count(i.key) AS count FROM galleries g LEFT JOIN images i ON i.gallery_id=g.id GROUP BY g.id ORDER BY g.name"
        )
        if row["id"] not in open_ids
    }
    owners = {}
    for row in db.execute(
        "SELECT DISTINCT content_id,gallery_id FROM images WHERE content_id IS NOT NULL"
    ):
        owners.setdefault(row["content_id"], set()).add(row["gallery_id"])
    # Data that several closed galleries share goes only once all of them are gone.
    shared = {}
    for content, size in content_sizes(db, storage, f"NOT {UNUSED}").items():
        galleries = owners[content]
        if not galleries <= closed.keys():
            continue
        if len(galleries) == 1:
            closed[next(iter(galleries))]["bytes"] += size
        else:
            key = tuple(sorted(galleries))
            shared[key] = shared.get(key, 0) + size
    unused = sum(content_sizes(db, storage, UNUSED).values())
    unused += sum(tree_size(path) for path in orphans(db, storage))
    return dict(
        galleries=list(closed.values()),
        shared=[dict(galleryIds=list(key), bytes=size) for key, size in shared.items()],
        unusedBytes=unused,
    )


def clean_up(db, storage, gallery_ids, open_ids):
    """Forget the given closed galleries, then drop everything left unused."""
    known = {row["id"] for row in db.execute("SELECT id FROM galleries")}
    for gallery_id in gallery_ids:
        if gallery_id in open_ids:
            raise ValueError("An open gallery cannot be forgotten")
        if gallery_id not in known:
            raise ValueError("Gallery not found")
    with transaction(db):
        for gallery_id in gallery_ids:
            for table in ("images", "folders", "groups"):
                db.execute(f"DELETE FROM {table} WHERE gallery_id=?", (gallery_id,))
            db.execute("DELETE FROM galleries WHERE id=?", (gallery_id,))
        db.execute(f"DELETE FROM contents AS c WHERE {UNUSED}")
        db.execute(
            "DELETE FROM thumbnails WHERE content_id NOT IN (SELECT id FROM contents)"
        )
    # Records go first: an interrupted cleanup leaves orphans, not broken videos.
    for path in orphans(db, storage):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    compact(db, storage)


def compact(db, storage):
    """Give unused space back to the disk once enough of the file is unused."""
    page, pages, free = (
        db.execute(f"PRAGMA {name}").fetchone()[0]
        for name in ("page_size", "page_count", "freelist_count")
    )
    if free * page < COMPACT_BYTES or free < COMPACT_SHARE * pages:
        return
    # SQLite writes the used part twice: to a temporary copy, and to its log.
    needed = 2 * (pages - free) * page
    if shutil.disk_usage(storage).free < needed:
        print(
            f"The index has {free * page // 1_000_000} MB of unused space, but the disk lacks room to compact it",
            flush=True,
        )
        return
    db.execute("VACUUM")
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()

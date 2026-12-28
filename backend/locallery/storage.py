"""Report and reclaim Locallery's own derived data. Never touches source media."""

import shutil
from pathlib import Path


def tree_size(path):
    if path.is_dir():
        return sum(tree_size(child) for child in path.iterdir())
    return path.stat().st_size if path.is_file() else 0


def cache_path(storage, asset):
    """A video keeps a folder of frames; an image keeps one preview."""
    root = "videos" if asset["media_type"] == "video" else "previews"
    path = Path(asset["cache"])
    path = path.parent if asset["media_type"] == "video" else path
    return path if path.parent == storage / root else None


def asset_size(storage, asset):
    path = cache_path(storage, asset)
    return asset["vector_size"] + (tree_size(path) if path else 0)


def assets(db, condition, args=()):
    return db.execute(
        f"SELECT id,cache,media_type,length(vector) AS vector_size FROM assets a WHERE {condition}",
        args,
    ).fetchall()


UNUSED = "NOT EXISTS (SELECT 1 FROM images i WHERE i.asset_id=a.id)"


def orphans(db, storage):
    """Cache entries that no asset owns, such as leftovers of interrupted scans."""
    owned = {cache_path(storage, asset) for asset in assets(db, "1")}
    return [
        path
        for root in ("previews", "videos")
        if (storage / root).is_dir()
        for path in (storage / root).iterdir()
        if path not in owned
    ]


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
        "SELECT DISTINCT asset_id,gallery_id FROM images WHERE asset_id IS NOT NULL"
    ):
        owners.setdefault(row["asset_id"], set()).add(row["gallery_id"])
    # Data that several closed galleries share goes only once all of them are gone.
    shared = {}
    for asset in assets(db, f"NOT {UNUSED}"):
        galleries = owners[asset["id"]]
        if not galleries <= closed.keys():
            continue
        size = asset_size(storage, asset)
        if len(galleries) == 1:
            closed[next(iter(galleries))]["bytes"] += size
        else:
            key = tuple(sorted(galleries))
            shared[key] = shared.get(key, 0) + size
    unused = sum(asset_size(storage, asset) for asset in assets(db, UNUSED))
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
    db.execute("BEGIN")
    try:
        for gallery_id in gallery_ids:
            for table in ("images", "folders", "groups"):
                db.execute(f"DELETE FROM {table} WHERE gallery_id=?", (gallery_id,))
            db.execute("DELETE FROM galleries WHERE id=?", (gallery_id,))
        db.execute(f"DELETE FROM assets AS a WHERE {UNUSED}")
        db.execute("COMMIT")
    except Exception:
        db.execute("ROLLBACK")
        raise
    # Records go first: an interrupted cleanup leaves orphans, not broken images.
    for path in orphans(db, storage):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    db.execute("VACUUM")

"""SQLite index shared by every gallery; each record names the gallery it belongs to."""

import hashlib
import sqlite3
from pathlib import PurePosixPath

import numpy as np

from .config import Config

# Changing the record format rebuilds the records. Assets are keyed by content, so
# the scan that follows reuses their previews and embeddings.
FORMAT = 2
IMAGE_SELECT = "SELECT i.id,i.path,i.gallery_id AS galleryId,i.folder_id AS folderId,a.width,a.height,a.media_type AS mediaType,a.duration FROM images i JOIN assets a ON a.id=i.asset_id WHERE i.status='ready'"


def opaque(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def folder_id(gallery_id, path=""):
    """The gallery's own ID doubles as its root folder ID."""
    return opaque(f"folder:{gallery_id}:{path}") if path else gallery_id


def parent_folder_id(gallery_id, path):
    parent = str(PurePosixPath(path).parent)
    return folder_id(gallery_id, "" if parent == "." else parent)


def image_id(gallery_id, path):
    return opaque(f"image:{gallery_id}:{path}")


def open_database(config: Config):
    config.storage.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(
        config.storage / "library.sqlite", timeout=5, isolation_level=None
    )
    db.row_factory = sqlite3.Row
    if db.execute("PRAGMA user_version").fetchone()[0] != FORMAT:
        db.executescript(f"""
        DROP TABLE IF EXISTS settings;
        DROP TABLE IF EXISTS galleries;
        DROP TABLE IF EXISTS folders;
        DROP TABLE IF EXISTS images;
        DROP TABLE IF EXISTS groups;
        PRAGMA user_version={FORMAT};
        """)
    db.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS galleries (id TEXT PRIMARY KEY,path TEXT UNIQUE NOT NULL,name TEXT NOT NULL,status TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS folders (id TEXT PRIMARY KEY,gallery_id TEXT NOT NULL,path TEXT NOT NULL,parent_id TEXT,name TEXT NOT NULL,UNIQUE(gallery_id,path));
    CREATE TABLE IF NOT EXISTS assets (id TEXT PRIMARY KEY,hash TEXT NOT NULL,fingerprint TEXT NOT NULL,cache TEXT NOT NULL,width INTEGER NOT NULL,height INTEGER NOT NULL,vector BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS images (key INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT UNIQUE NOT NULL,gallery_id TEXT NOT NULL,path TEXT NOT NULL,folder_id TEXT NOT NULL,size INTEGER NOT NULL,mtime TEXT NOT NULL,hash TEXT,status TEXT NOT NULL,error TEXT,asset_id TEXT,group_id INTEGER,UNIQUE(gallery_id,path));
    CREATE INDEX IF NOT EXISTS image_folder ON images(folder_id);
    CREATE INDEX IF NOT EXISTS image_asset ON images(asset_id);
    CREATE INDEX IF NOT EXISTS image_group ON images(gallery_id,group_id);
    CREATE TABLE IF NOT EXISTS groups (gallery_id TEXT NOT NULL,id INTEGER NOT NULL,count INTEGER NOT NULL,representatives TEXT NOT NULL,PRIMARY KEY(gallery_id,id));
    """)
    columns = {row["name"] for row in db.execute("PRAGMA table_info(assets)")}
    for name, declaration in (
        ("media_type", "TEXT NOT NULL DEFAULT 'image'"),
        ("duration", "REAL"),
        ("video_manifest", "TEXT"),
    ):
        if name not in columns:
            db.execute(f"ALTER TABLE assets ADD COLUMN {name} {declaration}")
    # Galleries left out of this run keep their records but are not opened.
    for gallery in config.galleries:
        db.execute(
            "INSERT INTO galleries VALUES (?,?,?,'missing') ON CONFLICT(id) DO UPDATE SET name=excluded.name",
            (gallery.id, str(gallery.path), gallery.name),
        )
        save_folder(db, gallery, "", None)
    return db


def save_folder(db, gallery, path, parent_id):
    db.execute(
        "INSERT OR REPLACE INTO folders(id,gallery_id,path,parent_id,name) VALUES (?,?,?,?,?)",
        (
            folder_id(gallery.id, path),
            gallery.id,
            path,
            parent_id,
            PurePosixPath(path).name if path else gallery.name,
        ),
    )


def save_image(db, gallery, path, size, mtime, digest, asset_id=None, error=None):
    """Record a scan result, keeping the existing key and ID of a known path."""
    db.execute(
        """INSERT INTO images(id,gallery_id,path,folder_id,size,mtime,hash,status,error,asset_id)
        VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(gallery_id,path) DO UPDATE SET
        folder_id=excluded.folder_id,size=excluded.size,mtime=excluded.mtime,
        hash=excluded.hash,status=excluded.status,error=excluded.error,
        asset_id=excluded.asset_id""",
        (
            image_id(gallery.id, path),
            gallery.id,
            path,
            parent_folder_id(gallery.id, path),
            size,
            mtime,
            digest,
            "ready" if error is None else "error",
            None if error is None else str(error),
            asset_id,
        ),
    )


def to_image(row):
    result = dict(row)
    result["name"] = result["path"].rsplit("/", 1)[-1]
    return result


def folders(db, gallery_id):
    return [
        dict(row)
        for row in db.execute(
            "SELECT f.id,f.path,f.name,f.parent_id AS parentId,COUNT(i.key) AS count FROM folders f LEFT JOIN images i ON i.folder_id=f.id AND i.status='ready' WHERE f.gallery_id=? GROUP BY f.id ORDER BY f.path COLLATE NOCASE",
            (gallery_id,),
        )
    ]


def folder_scope(db, folder):
    """Resolve a folder ID to its gallery ID and gallery-relative path."""
    row = db.execute(
        "SELECT gallery_id,path FROM folders WHERE id=?", (folder,)
    ).fetchone()
    if not row:
        raise ValueError("Folder not found")
    return row["gallery_id"], row["path"]


def scope_clause(scope):
    """Match a folder and its descendants within one gallery."""
    gallery_id, path = scope
    if not path:
        return " AND i.gallery_id=?", (gallery_id,)
    return (
        " AND i.gallery_id=? AND substr(i.path,1,length(?))=?",
        (gallery_id, path + "/", path + "/"),
    )


def vector_from(blob):
    return np.frombuffer(blob, dtype="<f4")


def vector_batches(db, scope, size=1024):
    clause, args = scope_clause(scope)
    last = 0
    while rows := db.execute(
        f"SELECT i.key,a.vector FROM images i JOIN assets a ON a.id=i.asset_id WHERE i.status='ready' AND i.key>?{clause} ORDER BY i.key LIMIT ?",
        (last, *args, size),
    ).fetchall():
        yield rows
        last = rows[-1]["key"]

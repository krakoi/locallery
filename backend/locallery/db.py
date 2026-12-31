"""SQLite index shared by every gallery; each record names the gallery it belongs to."""

import hashlib
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import PurePosixPath

import numpy as np

from .config import Config

# The index version. Raise it when stored records, the model, image preparation or
# the embedding calculation change; the user is then asked to index everything again.
FORMAT = 3
IMAGE_SELECT = "SELECT i.id,i.path,i.gallery_id AS galleryId,i.folder_id AS folderId,c.width,c.height,c.media_type AS mediaType,c.duration FROM images i JOIN contents c ON c.id=i.content_id WHERE i.status='ready'"
SCHEMA = f"""
BEGIN;
CREATE TABLE galleries (id TEXT PRIMARY KEY,path TEXT UNIQUE NOT NULL,name TEXT NOT NULL,status TEXT NOT NULL);
CREATE TABLE folders (id TEXT PRIMARY KEY,gallery_id TEXT NOT NULL,path TEXT NOT NULL,parent_id TEXT,name TEXT NOT NULL,UNIQUE(gallery_id,path));
CREATE TABLE contents (id INTEGER PRIMARY KEY,hash TEXT UNIQUE NOT NULL,pixel_hash TEXT,profile_hash TEXT,width INTEGER NOT NULL,height INTEGER NOT NULL,vector BLOB NOT NULL,media_type TEXT NOT NULL,duration REAL,manifest TEXT,sampling TEXT);
CREATE TABLE thumbnails (content_id INTEGER PRIMARY KEY,data BLOB NOT NULL);
CREATE TABLE images (key INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT UNIQUE NOT NULL,gallery_id TEXT NOT NULL,path TEXT NOT NULL,folder_id TEXT NOT NULL,size INTEGER NOT NULL,mtime TEXT NOT NULL,hash TEXT,status TEXT NOT NULL,error TEXT,content_id INTEGER,group_id INTEGER,UNIQUE(gallery_id,path));
CREATE INDEX image_folder ON images(folder_id);
CREATE INDEX image_content ON images(content_id);
CREATE INDEX image_group ON images(gallery_id,group_id);
CREATE TABLE groups (gallery_id TEXT NOT NULL,id INTEGER NOT NULL,count INTEGER NOT NULL,representatives TEXT NOT NULL,PRIMARY KEY(gallery_id,id));
PRAGMA user_version={FORMAT};
COMMIT;
"""


@dataclass
class Content:
    """One unique file, however many copies of it exist."""

    hash: str
    width: int
    height: int
    thumbnail: bytes
    vector: np.ndarray | None = None
    pixel_hash: str | None = None
    profile_hash: str | None = None
    media_type: str = "image"
    duration: float | None = None
    manifest: str | None = None
    sampling: str | None = None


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


def index_file(config):
    return config.storage / "library.sqlite"


def is_new(db):
    return not db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0]


def outdated_galleries(config):
    """List what an index of another version holds, or None if it can be used."""
    if not index_file(config).is_file():
        return None
    with closing(sqlite3.connect(index_file(config), timeout=5)) as db:
        if is_new(db) or db.execute("PRAGMA user_version").fetchone()[0] == FORMAT:
            return None
        try:
            return db.execute(
                "SELECT id,path,name,EXISTS(SELECT 1 FROM images WHERE gallery_id=g.id) FROM galleries g ORDER BY name"
            ).fetchall()
        except sqlite3.OperationalError:
            # The first versions had a single gallery and no table for it.
            return []


def delete_index(config):
    """Delete Locallery's own derived data. The user's media lie elsewhere."""
    file = index_file(config)
    # The main file goes before the caches: without it, a new index is created,
    # which removes whatever an interrupted deletion left behind.
    for suffix in ("-wal", "-shm", ""):
        file.with_name(file.name + suffix).unlink(missing_ok=True)
    delete_caches(config)


def delete_caches(config):
    for name in ("previews", "videos"):
        path = config.storage / name
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)


def open_database(config: Config):
    config.storage.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(index_file(config), timeout=5, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    # Flushing every commit stalls scans on hard drives. In WAL mode, a power cut can
    # then lose the last commits but not corrupt the index, and a rescan restores them.
    db.execute("PRAGMA synchronous=NORMAL")
    if is_new(db):
        delete_caches(config)
        db.executescript(SCHEMA)
    elif db.execute("PRAGMA user_version").fetchone()[0] != FORMAT:
        db.close()
        raise ValueError("The index was made by another version of Locallery")
    # Galleries left out of this run keep their records but are not opened.
    for gallery in config.galleries:
        db.execute(
            "INSERT INTO galleries VALUES (?,?,?,'missing') ON CONFLICT(id) DO UPDATE SET name=excluded.name",
            (gallery.id, str(gallery.path), gallery.name),
        )
        save_folder(db, gallery, "", None)
    return db


@contextmanager
def transaction(db):
    db.execute("BEGIN")
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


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


def save_image(db, gallery, path, size, mtime, digest, content_id=None, error=None):
    """Record a scan result, keeping the existing key and ID of a known path."""
    db.execute(
        """INSERT INTO images(id,gallery_id,path,folder_id,size,mtime,hash,status,error,content_id)
        VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(gallery_id,path) DO UPDATE SET
        folder_id=excluded.folder_id,size=excluded.size,mtime=excluded.mtime,
        hash=excluded.hash,status=excluded.status,error=excluded.error,
        content_id=excluded.content_id""",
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
            content_id,
        ),
    )


def save_content(db, content):
    """Store a content with its thumbnail, replacing an earlier version in place."""
    key = db.execute(
        """INSERT INTO contents(hash,pixel_hash,profile_hash,width,height,vector,media_type,duration,manifest,sampling)
        VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(hash) DO UPDATE SET
        pixel_hash=excluded.pixel_hash,profile_hash=excluded.profile_hash,
        width=excluded.width,height=excluded.height,vector=excluded.vector,
        media_type=excluded.media_type,duration=excluded.duration,
        manifest=excluded.manifest,sampling=excluded.sampling RETURNING id""",
        (
            content.hash,
            content.pixel_hash,
            content.profile_hash,
            content.width,
            content.height,
            content.vector.astype("<f4").tobytes(),
            content.media_type,
            content.duration,
            content.manifest,
            content.sampling,
        ),
    ).fetchall()[0]["id"]
    db.execute(
        "INSERT OR REPLACE INTO thumbnails VALUES (?,?)", (key, content.thumbnail)
    )
    return key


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
        f"SELECT i.key,c.vector FROM images i JOIN contents c ON c.id=i.content_id WHERE i.status='ready' AND i.key>?{clause} ORDER BY i.key LIMIT ?",
        (last, *args, size),
    ).fetchall():
        yield rows
        last = rows[-1]["key"]

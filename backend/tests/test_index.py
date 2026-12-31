"""Index version, the re-index notice, compaction, and settings of old versions."""

import sqlite3
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from locallery import storage
from locallery.config import Config, Gallery, read_config
from locallery.db import FORMAT, delete_index, open_database, outdated_galleries
from locallery.embedding import normalize
from locallery.server import create_app
from PIL import Image


class FakeEmbedder:
    loaded = 0

    def __init__(self, config=None):
        pass

    def load(self):
        FakeEmbedder.loaded += 1

    def prepare_image(self, bitmap):
        return bitmap

    def embed_images(self, bitmaps):
        return np.stack([normalize(np.ones(768)) for _ in bitmaps])


@pytest.fixture
def old(tmp_path, monkeypatch):
    """An index of the previous version, with an offline and an unopened gallery."""
    monkeypatch.setattr(FakeEmbedder, "loaded", 0)
    for name in ("photos", "empty"):
        (tmp_path / name).mkdir()
    Image.new("RGB", (8, 8), "red").save(tmp_path / "photos/a.png")
    galleries = [
        Gallery(tmp_path / name, name.title())
        for name in ("photos", "drive", "empty", "closed")
    ]
    config = Config(tuple(galleries[:3]), tmp_path / "data")
    for folder in ("previews", "videos/clip"):
        (config.storage / folder).mkdir(parents=True)
        (config.storage / folder / "x.jpg").write_bytes(b"x")
    with sqlite3.connect(config.storage / "library.sqlite") as db:
        db.executescript(
            "CREATE TABLE galleries (id TEXT,path TEXT,name TEXT,status TEXT);"
            "CREATE TABLE images (gallery_id TEXT);"
            "PRAGMA user_version=2;"
        )
        for gallery in galleries:
            row = (gallery.id, str(gallery.path), gallery.name)
            db.execute("INSERT INTO galleries VALUES (?,?,?,'ready')", row)
            db.execute("INSERT INTO images VALUES (?)", (gallery.id,))
    db.close()
    return config


def wait(client):
    deadline = time.monotonic() + 10
    while (progress := client.get("/api/status").json())["busy"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return progress


def test_old_index_waits_for_the_user_and_is_then_replaced(old, capsys):
    before = {path: path.stat().st_size for path in old.storage.rglob("*")}
    app = create_app(old, FakeEmbedder)
    with TestClient(app, base_url="http://localhost:3000") as client:
        progress = wait(client)
        assert progress["stage"] == "outdated" and FakeEmbedder.loaded == 0
        # Offline, suddenly empty, and not opened in this run.
        assert [name.split()[0] for name in progress["unavailable"]] == [
            "Drive",
            "Empty",
            "Closed",
        ]
        assert "confirm to start" in capsys.readouterr().out
        # Neither browsing nor a normal scan touches the old index.
        gallery = old.galleries[0].id
        assert client.get(f"/api/folders?galleryId={gallery}").status_code == 400
        assert client.post("/api/rescan").status_code == 202
        assert wait(client)["stage"] == "outdated"
        assert {p: p.stat().st_size for p in old.storage.rglob("*")} == before
        assert client.post("/api/reindex").status_code == 202
        progress = wait(client)
        assert progress["stage"] == "ready"
        galleries = client.get("/api/galleries").json()
        assert [(g["status"], g["count"]) for g in galleries] == [
            ("ready", 1),
            ("missing", 0),
            ("ready", 0),
        ]
        assert not (old.storage / "previews").exists()
        assert not (old.storage / "videos").exists()
        assert (old.galleries[0].path / "a.png").exists()
        assert client.post("/api/reindex").status_code == 409
        assert client.get("/api/index").json()["galleries"] == []
    assert outdated_galleries(old) is None


def test_new_library_never_sees_the_notice(tmp_path):
    (tmp_path / "photos").mkdir()
    config = Config((Gallery(tmp_path / "photos", "Photos"),), tmp_path / "data")
    with TestClient(
        create_app(config, FakeEmbedder), base_url="http://localhost:3000"
    ) as client:
        assert wait(client)["stage"] == "ready"
    db = sqlite3.connect(tmp_path / "data/library.sqlite")
    assert db.execute("PRAGMA user_version").fetchone()[0] == FORMAT
    db.close()


def test_very_old_index_without_a_gallery_table_is_recognized(tmp_path):
    config = Config((), tmp_path)
    with sqlite3.connect(tmp_path / "library.sqlite") as db:
        db.execute("CREATE TABLE images (id TEXT)")
    db.close()
    assert outdated_galleries(config) == []
    with pytest.raises(ValueError, match="another version"):
        open_database(config)


def test_interrupted_deletion_is_finished_by_the_next_start(old, monkeypatch):
    monkeypatch.setattr("locallery.db.delete_caches", lambda config: None)
    delete_index(old)
    monkeypatch.undo()
    assert (old.storage / "previews/x.jpg").exists()
    assert outdated_galleries(old) is None
    open_database(old).close()
    assert not (old.storage / "previews").exists()


# Compaction


def fill(db, count):
    db.execute("BEGIN")
    for number in range(count):
        db.execute("INSERT INTO thumbnails VALUES (?,?)", (number, bytes(20000)))
    db.execute("COMMIT")


@pytest.mark.parametrize(
    "deleted, minimum, room, compacted",
    [(60, 10**5, True, True), (5, 10**5, True, False), (60, 10**9, True, False)]
    + [(60, 10**5, False, False)],
)
def test_compaction_needs_enough_unused_space_and_room(
    tmp_path, monkeypatch, capsys, deleted, minimum, room, compacted
):
    db = open_database(Config((), tmp_path))
    fill(db, 100)
    db.execute("DELETE FROM thumbnails WHERE content_id<?", (deleted,))
    monkeypatch.setattr(storage, "COMPACT_BYTES", minimum)
    if not room:
        usage = storage.shutil.disk_usage(tmp_path)._replace(free=1000)
        monkeypatch.setattr(storage.shutil, "disk_usage", lambda path: usage)
    storage.compact(db, tmp_path)
    free = db.execute("PRAGMA freelist_count").fetchone()[0]
    assert (free == 0) == compacted
    assert ("lacks room" in capsys.readouterr().out) == (not room)
    assert db.execute("SELECT count(*) FROM thumbnails").fetchone()[0] == 100 - deleted
    db.close()


# Settings


def test_settings_of_old_versions_are_ignored_with_a_message(tmp_path, capsys):
    folder = tmp_path / "global"
    folder.mkdir()
    (folder / "config.yml").write_text(
        "embedding:\n  model: ./elsewhere\n  revision: main\n  dtype: float16\n"
        "  concurrency: 2\n  device: cpu\n  batch_size: 2\n"
    )
    config = read_config(tmp_path, folder)
    assert (config.device, config.batch_size) == ("cpu", 2)
    output = capsys.readouterr().out
    for name in ("model", "revision", "dtype", "concurrency"):
        assert f"Ignoring embedding.{name}:" in output

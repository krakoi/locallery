"""Regressions found by reviewing real-world files, clients, and signals."""

import os

import numpy as np
import pytest
from locallery.config import Config
from locallery.db import open_database
from locallery.embedding import normalize
from locallery.indexer import scan
from PIL import Image


class FakeEmbedder:
    fingerprint = "regression-fixture"

    def __init__(self, config=None):
        pass

    def load(self):
        pass

    def embed_images(self, paths):
        return np.stack([normalize(np.ones(768)) for _ in paths])


# Indexing


def test_non_utf8_names_are_reported_without_stopping_the_scan(tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    Image.new("RGB", (8, 8), "red").save(library / "good.png")
    data = (library / "good.png").read_bytes()
    root = os.fsencode(library)
    try:
        with open(root + b"/caf\xe9.png", "wb") as file:
            file.write(data)
        os.mkdir(root + b"/dir\xe9")
    except OSError:
        pytest.skip("Filesystem requires UTF-8 names")
    with open(root + b"/dir\xe9/inside.png", "wb") as file:
        file.write(data)
    config = Config(library, tmp_path / "data")
    db = open_database(config)
    reports = []
    try:
        assert scan(config, db, FakeEmbedder(), reports.append)
        paths = [row["path"] for row in db.execute("SELECT path FROM images")]
    finally:
        db.close()
    assert paths == ["good.png"]
    assert reports[-1]["failed"] == 2
    assert sorted(e["path"] for e in reports[-1]["errors"]) == [
        r"caf\udce9.png",
        r"dir\udce9",
    ]

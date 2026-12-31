"""Threads, queues, batching, copies, failures and stopping of the indexing steps."""

import shutil
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
from locallery import pipeline as module
from locallery.cancellation import ScanCancelled
from locallery.config import Config, Gallery, read_config
from locallery.db import open_database, vector_from
from locallery.embedding import Embedder, normalize
from locallery.indexer import scan
from locallery.pipeline import ImagePipeline, batch_size_for
from PIL import Image


class BatchEmbedder:
    device = "cpu"

    def __init__(self):
        self.batches = []
        self.threads = set()
        self.cleared = 0

    def prepare_image(self, bitmap):
        return np.asarray(bitmap).mean(axis=(0, 1)) / 255

    def embed_images(self, prepared):
        self.batches.append(len(prepared))
        self.threads.add(threading.current_thread().name)
        vectors = np.zeros((len(prepared), 768), dtype=np.float32)
        vectors[:, :3] = prepared
        return np.stack([normalize(vector) for vector in vectors])

    def release_device_cache(self):
        self.cleared += 1


@pytest.fixture
def setup(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = Config((Gallery(source, "Library"),), tmp_path / "data", batch_size=3)
    db = open_database(config)
    yield config, db, BatchEmbedder()
    db.close()
    assert not [t for t in threading.enumerate() if t.name.startswith("locallery-")]


def files(config, count):
    paths = []
    for number in range(count):
        path = f"{number}.png"
        Image.new("RGB", (20 + number, 10 + number), (20 + number * 5, 80, 180)).save(
            config.galleries[0].path / path
        )
        paths.append(path)
    return paths


def copy(config, source, target):
    folder = config.galleries[0].path
    shutil.copy(folder / source, folder / target)
    return target


def pipeline(setup, config=None, check=lambda: None):
    base, db, embedder = setup
    results = []

    def report(kind, path, error):
        if kind != "message":
            results.append((kind, path, error))

    runner = ImagePipeline(
        config or base, base.galleries[0], db, embedder, report, check
    )
    return runner, results


def kinds(results):
    return [kind for kind, _, _ in results]


def ready(db):
    return {
        row["path"]
        for row in db.execute("SELECT path FROM images WHERE status='ready'")
    }


# Normal scans


def test_batches_records_and_unchanged_files(setup):
    config, db, embedder = setup
    paths = files(config, 7)
    runner, results = pipeline(setup)
    runner.run(paths)
    assert embedder.batches == [3, 3, 1]
    assert embedder.threads == {"locallery-embed"}
    assert kinds(results) == ["indexed"] * 7
    rows = db.execute(
        "SELECT i.path,c.*,length(t.data) AS thumbnail FROM images i JOIN contents c ON c.id=i.content_id JOIN thumbnails t ON t.content_id=c.id"
    ).fetchall()
    assert len(rows) == 7
    for row in rows:
        number = int(row["path"].removesuffix(".png"))
        color = np.array([20 + number * 5, 80, 180])
        assert np.allclose(
            vector_from(row["vector"])[:3], color / np.linalg.norm(color), atol=1e-6
        )
        assert (row["width"], row["height"]) == (20 + number, 10 + number)
        assert row["thumbnail"] > 0 and row["pixel_hash"]
    restarted, results = pipeline(setup, replace(config, preparation_workers=4))
    restarted.run(paths)
    assert kinds(results) == ["unchanged"] * 7
    assert len(embedder.batches) == 3


def test_steps_use_their_own_threads_and_overlap(setup, monkeypatch):
    config, _, embedder = setup
    names = {"read": set(), "prepare": set()}
    inferring, prepared = threading.Event(), threading.Event()
    hash_file, prepare = module.hash_file, embedder.prepare_image
    embed = embedder.embed_images

    def record_hash(*args):
        names["read"].add(threading.get_ident())
        return hash_file(*args)

    def record_prepare(bitmap):
        names["prepare"].add(threading.get_ident())
        if inferring.is_set():
            prepared.set()
        return prepare(bitmap)

    def infer(inputs):
        inferring.set()
        assert prepared.wait(5), "Preparation did not run during model inference"
        return embed(inputs)

    monkeypatch.setattr(module, "hash_file", record_hash)
    monkeypatch.setattr(embedder, "prepare_image", record_prepare)
    monkeypatch.setattr(embedder, "embed_images", infer)
    monkeypatch.setattr(module, "FILES", 2)
    runner, _ = pipeline(setup, replace(config, batch_size=1, preparation_workers=4))
    runner.run(files(config, 40))
    assert len(names["read"]) == 1 and names["prepare"]
    assert not names["read"] & names["prepare"]
    assert threading.get_ident() not in names["read"] | names["prepare"]


def test_full_queues_make_earlier_steps_wait(setup, monkeypatch):
    config, _, embedder = setup
    monkeypatch.setattr(module, "FILES", 2)
    monkeypatch.setattr(ImagePipeline, "waiting_limit", 3)
    hashed, hash_file = [], module.hash_file
    embed = embedder.embed_images

    def record(*args):
        hashed.append(args[0])
        return hash_file(*args)

    def infer(inputs):
        if not embedder.batches:
            time.sleep(0.5)
            # Embedding 1, 3 + 2 queued, 2 being prepared, and 1 just read.
            assert len(hashed) <= 1 + 3 + 2 + 2 + 1
        return embed(inputs)

    monkeypatch.setattr(module, "hash_file", record)
    monkeypatch.setattr(embedder, "embed_images", infer)
    runner, results = pipeline(setup, replace(config, batch_size=1))
    runner.run(files(config, 20))
    assert kinds(results) == ["indexed"] * 20


# Copies


def test_copies_are_prepared_and_embedded_once(setup):
    config, db, embedder = setup
    paths = files(config, 8)
    paths.insert(1, copy(config, "0.png", "early.png"))
    paths.append(copy(config, "0.png", "late.png"))
    runner, results = pipeline(setup)
    runner.run(paths)
    assert sum(embedder.batches) == 8
    assert kinds(results).count("indexed") == 8
    assert kinds(results).count("unchanged") == 2
    assert ready(db) == set(paths)
    assert db.execute("SELECT count(*) FROM contents").fetchone()[0] == 8
    # A copy added later only needs its hash.
    copy(config, "3.png", "new.png")
    pipeline(setup)[0].run([*paths, "new.png"])
    assert sum(embedder.batches) == 8 and "new.png" in ready(db)


def test_copies_share_the_failure_of_their_first_file(setup):
    config, db, embedder = setup
    paths = files(config, 1)
    for name in ("bad.png", "copy.png"):
        (config.galleries[0].path / name).write_bytes(b"bad image")
    runner, results = pipeline(setup)
    runner.run([*paths, "bad.png", "copy.png"])
    failed = {path: error for kind, path, error in results if kind == "failed"}
    assert set(failed) == {"bad.png", "copy.png"}
    assert failed["bad.png"] == failed["copy.png"]
    for name in failed:
        copy(config, paths[0], name)
    pipeline(setup)[0].run(["bad.png", "copy.png"])
    assert len(ready(db)) == 3 and sum(embedder.batches) == 1


def test_file_changed_after_hashing_is_redone(setup, monkeypatch):
    config, db, embedder = setup
    (path,) = files(config, 1)
    prepare = embedder.prepare_image

    def change(bitmap):
        Image.new("RGB", (90, 90), "white").save(config.galleries[0].path / path)
        return prepare(bitmap)

    with monkeypatch.context() as patch:
        patch.setattr(embedder, "prepare_image", change)
        runner, results = pipeline(setup)
        runner.run([path])
    assert "changed while" in results[0][2] and not ready(db)
    pipeline(setup)[0].run([path])
    assert db.execute("SELECT width FROM contents").fetchone()[0] == 90


# Failures


@pytest.mark.parametrize("failure", ["exception", "invalid", "shape"])
def test_batch_failures_isolate_one_image(setup, monkeypatch, failure):
    config, db, embedder = setup
    paths = files(config, 5)
    original = embedder.embed_images
    bad = 20 / 255

    def infer(inputs):
        vectors = original(inputs)
        for index, value in enumerate(inputs):
            if np.isclose(value[0], bad):
                if failure == "exception":
                    raise ValueError("one bad image")
                if failure == "shape":
                    return vectors[:, :10]
                vectors[index, 0] = np.nan
        return vectors

    monkeypatch.setattr(embedder, "embed_images", infer)
    runner, results = pipeline(setup)
    runner.run(paths)
    assert ready(db) == set(paths[1:])
    assert [path for kind, path, _ in results if kind == "failed"] == ["0.png"]


def test_preparation_failures_isolate_one_image(setup, monkeypatch):
    config, db, embedder = setup
    paths = files(config, 5)
    original = embedder.prepare_image

    def prepare(bitmap):
        if bitmap.width == 20:
            raise RuntimeError("bad model input")
        return original(bitmap)

    monkeypatch.setattr(embedder, "prepare_image", prepare)
    runner, results = pipeline(setup)
    runner.run(paths)
    assert ready(db) == set(paths[1:])
    assert ("failed", "0.png", "bad model input") in results


@pytest.mark.parametrize("backend", ["torch", "mps"])
def test_oom_halves_batch_size_for_remainder(setup, monkeypatch, backend):
    import torch

    config, db, embedder = setup
    calls, original = [], embedder.embed_images

    def infer(inputs):
        calls.append(len(inputs))
        if len(inputs) > 2:
            if backend == "mps":
                raise RuntimeError("MPS backend out of memory (simulated)")
            raise torch.OutOfMemoryError("simulated allocation failure")
        return original(inputs)

    monkeypatch.setattr(embedder, "embed_images", infer)
    runner, _ = pipeline(setup, replace(config, batch_size=4))
    runner.run(files(config, 12))
    assert calls[0] == 4 and max(calls[1:]) == 2
    assert runner.batch_size == 2 and embedder.cleared == 1
    assert len(ready(db)) == 12


def test_singleton_oom_records_error_and_continues(setup, monkeypatch):
    import torch

    config, db, embedder = setup
    calls, original = [], embedder.embed_images

    def infer(inputs):
        calls.append(len(inputs))
        if len(calls) == 1:
            raise torch.OutOfMemoryError("simulated singleton failure")
        return original(inputs)

    monkeypatch.setattr(embedder, "embed_images", infer)
    runner, results = pipeline(setup, replace(config, batch_size=1))
    runner.run(files(config, 3))
    assert kinds(results).count("failed") == 1 and len(ready(db)) == 2


@pytest.mark.parametrize("step", ["read", "prepare", "embed", "save"])
def test_unexpected_error_in_any_step_ends_the_scan(setup, monkeypatch, step):
    config, db, embedder = setup

    def broken(*args, **kwargs):
        raise KeyError("unexpected")

    if step == "read":
        monkeypatch.setattr(module, "hash_file", broken)
    elif step == "prepare":
        # Outside the part that expects bad photos.
        monkeypatch.setattr(module, "Failed", broken)
        monkeypatch.setattr(embedder, "prepare_image", broken)
    elif step == "embed":
        monkeypatch.setattr(ImagePipeline, "embed_batch", broken)
    else:
        monkeypatch.setattr(module, "save_content", broken)
    runner, _ = pipeline(setup)
    with pytest.raises(KeyError, match="unexpected"):
        runner.run(files(config, 40))
    assert not ready(db) and not db.in_transaction


# Stopping


@pytest.mark.parametrize("step", ["read", "prepare", "embed", "save"])
def test_stopping_at_each_step(setup, monkeypatch, step):
    config, db, embedder = setup
    stopped = threading.Event()
    owner, name = {
        "read": (module, "hash_file"),
        "prepare": (embedder, "prepare_image"),
        "embed": (embedder, "embed_images"),
        "save": (module, "save_content"),
    }[step]
    original, calls = getattr(owner, name), []

    def stop(*args):
        calls.append(1)
        if len(calls) == 6:
            stopped.set()
        return original(*args)

    def check():
        if stopped.is_set():
            raise ScanCancelled()

    monkeypatch.setattr(owner, name, stop)
    paths = files(config, 45)
    runner, results = pipeline(setup, replace(config, batch_size=1), check)
    started = time.monotonic()
    with pytest.raises(ScanCancelled):
        runner.run(paths)
    assert time.monotonic() - started < 2
    assert "failed" not in kinds(results) and not db.in_transaction
    # Every embedding that was finished is kept, and only the rest is redone.
    done = sum(embedder.batches)
    assert len(ready(db)) == done < 45
    monkeypatch.undo()
    pipeline(setup)[0].run(paths)
    assert sum(embedder.batches) == 45 and len(ready(db)) == 45


def test_finished_embeddings_are_saved_while_a_step_is_stuck(setup, monkeypatch):
    config, db, embedder = setup
    stopped, saved = threading.Event(), threading.Event()
    original = embedder.embed_images

    def stuck(inputs):
        if embedder.batches:
            stopped.set()
            assert saved.wait(5), "The saver waited for the stuck step"
        return original(inputs)

    commit = ImagePipeline.commit

    def record(self):
        commit(self)
        if ready(db):
            saved.set()

    def check():
        if stopped.is_set():
            raise ScanCancelled()

    monkeypatch.setattr(embedder, "embed_images", stuck)
    monkeypatch.setattr(ImagePipeline, "commit", record)
    with pytest.raises(ScanCancelled):
        pipeline(setup, check=check)[0].run(files(config, 9))
    assert len(ready(db)) == 6


def test_batched_inputs_padding_float32_pooling_and_order():
    from types import SimpleNamespace

    import torch

    recorded, batches = [], []

    class Tokenizer:
        def pad(self, encoded, return_tensors):
            assert return_tensors == "pt"
            return {
                key: torch.nn.utils.rnn.pad_sequence(values, batch_first=True)
                for key, values in encoded.items()
            }

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(self, messages, **kwargs):
            recorded.append((messages, kwargs))
            wide = messages[0]["content"][0]["image"] == "wide.jpg"
            length = 2 if wide else 1
            return dict(
                input_ids=torch.ones((1, length), dtype=torch.int64),
                attention_mask=torch.ones((1, length), dtype=torch.int64),
                pixel_values=torch.full((1, 4), float(length)),
            )

    class Model:
        def __call__(self, **kwargs):
            batches.append(kwargs)
            tokens = torch.zeros((2, 2, 768), dtype=torch.bfloat16)
            tokens[0, 0, 0], tokens[0, 1, 1] = 2, 2
            tokens[1, 0, 3], tokens[1, 1, 4] = 3, 100
            return SimpleNamespace(last_hidden_state=tokens)

    embedder = Embedder(None)
    embedder.processor, embedder.model, embedder.device = Processor(), Model(), "cpu"
    prepared = [embedder.prepare_image(path) for path in ("wide.jpg", "tall.jpg")]
    result = embedder.embed_images(prepared)
    assert result.shape == (2, 768) and result.dtype == np.float32
    assert result[0, 0] == result[0, 1] > 0
    assert result[1, 3] == 1 and result[1, 4] == 0
    assert batches[0]["attention_mask"].tolist() == [[1, 1], [1, 0]]
    assert batches[0]["pixel_values"][:, 0].tolist() == [2, 1]
    messages, kwargs = recorded[1]
    assert messages[0]["content"] == [{"type": "image", "image": "tall.jpg"}]
    # Padding would change the tokenizer that preparation threads share.
    assert "padding" not in kwargs and "processor_kwargs" not in kwargs
    assert embedder.embed_images([]).shape == (0, 768)


@pytest.mark.parametrize(
    "device,expected", [("cpu", 1), ("mps", 1), ("cuda", 4), ("cuda:1", 4)]
)
def test_device_aware_batch_default(tmp_path, device, expected):
    embedder = BatchEmbedder()
    embedder.device = device
    config = Config((Gallery(tmp_path, "Library"),), tmp_path / "data")
    assert batch_size_for(config, embedder) == expected
    assert batch_size_for(replace(config, batch_size=8), embedder) == 8


@pytest.mark.parametrize(
    "setting,value",
    [
        ("batch_size", True),
        ("batch_size", False),
        ("batch_size", 0),
        ("batch_size", 65),
        ("batch_size", 1.5),
        ("batch_size", "4"),
        ("batch_size", None),
        ("preparation_workers", True),
        ("preparation_workers", 0),
        ("preparation_workers", 17),
        ("preparation_workers", 1.5),
        ("preparation_workers", "2"),
    ],
)
def test_invalid_pipeline_settings(tmp_path, setting, value):
    import yaml

    global_dir = tmp_path / "global"
    global_dir.mkdir()
    section = "embedding" if setting == "batch_size" else "indexing"
    (global_dir / "config.yml").write_text(yaml.safe_dump({section: {setting: value}}))
    with pytest.raises(ValueError, match=setting):
        read_config(tmp_path, global_dir)


def test_pipeline_settings_defaults_local_overrides(tmp_path):
    config = read_config(tmp_path, tmp_path / "global")
    assert config.batch_size == "auto" and config.preparation_workers == 2
    (tmp_path / ".locallery" / "config.yaml").write_text(
        "embedding:\n  batch_size: 8\nindexing:\n  preparation_workers: 4\n"
    )
    config = read_config(tmp_path, tmp_path / "global")
    assert config.batch_size == 8 and config.preparation_workers == 4


def test_interrupted_scan_preserves_records_and_reconciles_on_restart(setup):
    config, db, embedder = setup
    gallery = config.galleries[0]
    (old,) = files(config, 1)
    pipeline(setup)[0].run([old])
    new = files(config, 50)[1:]
    (gallery.path / old).unlink()
    stopped = threading.Event()

    def check():
        if stopped.is_set():
            raise ScanCancelled()

    def report(progress):
        if progress["processed"] >= 1:
            stopped.set()

    with pytest.raises(ScanCancelled):
        scan(config, gallery, db, embedder, report, check)
    assert old in ready(db) and 2 <= len(ready(db)) < 50
    assert scan(config, gallery, db, embedder, lambda progress: None)
    assert ready(db) == set(new)

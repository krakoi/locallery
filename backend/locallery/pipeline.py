"""Index files through a reader, preparation, an embedder and a saver.

Bounded queues connect the steps, each on its own threads. The saver is the thread
that calls run(), so the service thread stays the only one that uses SQLite.
"""

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import numpy as np
import xxhash
from PIL import Image

from . import avif
from .cancellation import ScanCancelled
from .db import Content, save_content, save_image
from .embedding import is_device_oom, normalize
from .images import make_thumbnail, read_picture
from .videos import cache_exists, prepare_video, sampling_key

# How much may wait before each step. A prepared photo takes about 8 MB; the frames
# of a prepared video are on disk.
FILES, PHOTOS, VIDEOS, RESULTS = 64, 32, 4, 256
TRANSACTION = 32
WAIT = 0.1
DONE = object()


def batch_size_for(config, embedder):
    if config.batch_size != "auto":
        return config.batch_size
    device = getattr(embedder, "device", config.device)
    return 4 if device.startswith("cuda") else 1


def hash_file(source, check_running=lambda: None):
    digest = xxhash.xxh3_128()
    with source.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            check_running()
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class File:
    path: str
    size: int = 0
    mtime: str = ""
    digest: str | None = None


@dataclass
class Prepared:
    file: File
    content: Content
    # Model inputs of a photo, or the frame manifest of a video.
    inputs: object


@dataclass
class Unchanged:
    """The records of this path are up to date."""

    file: File


@dataclass
class Copy:
    """The file's content is stored already, or on its way through the pipeline."""

    file: File


@dataclass
class Failed:
    file: File
    error: str


class ImagePipeline:
    """Index photos. `report(kind, path, error)` is called on the saver's thread."""

    waiting_limit = PHOTOS

    def __init__(
        self, config, gallery, db, embedder, report, check_running=lambda: None
    ):
        self.config, self.gallery = config, gallery
        self.db, self.embedder = db, embedder
        self.report, self.scan_running = report, check_running
        self.workers = config.preparation_workers
        self.batch_size = batch_size_for(config, embedder)
        self.stopping, self.lock = Event(), Lock()
        self.error = self.save_error = None
        self.message = "Reading files"
        self.metrics = dict(
            hash_seconds=0.0, preparation_seconds=0.0, inference_seconds=0.0
        )

    # Shared by every step

    def check_running(self):
        if self.stopping.is_set():
            raise ScanCancelled("Another step stopped")
        self.scan_running()

    def put(self, queue, item):
        while True:
            self.check_running()
            try:
                return queue.put(item, timeout=WAIT)
            except Full:
                continue

    def get(self, queue):
        while True:
            self.check_running()
            try:
                return queue.get(timeout=WAIT)
            except Empty:
                continue

    @contextmanager
    def timed(self, name):
        started = time.monotonic()
        try:
            yield
        finally:
            with self.lock:
                self.metrics[name] += time.monotonic() - started

    def guard(self, step):
        """Run a step; an unexpected error stops all the others."""
        try:
            step()
        except ScanCancelled:
            self.stopping.set()
        except BaseException as error:
            with self.lock:
                self.error = self.error or error
            self.stopping.set()

    def run(self, paths):
        self.paths = paths
        self.load_known()
        self.files = Queue(FILES)
        self.waiting = Queue(self.waiting_limit)
        self.results = Queue(RESULTS)
        self.preparing = self.workers
        steps = [self.read, *[self.prepare] * self.workers, self.embed]
        threads = [
            Thread(target=self.guard, args=(step,), name=f"locallery-{step.__name__}")
            for step in steps
        ]
        for thread in threads:
            thread.start()
        try:
            self.save()
        except BaseException as error:
            self.stopping.set()
            # Embeddings are expensive, so keep the finished ones. Do it before
            # joining: a step may be busy for longer than a shutdown waits.
            if error is not self.save_error:
                self.save_finished()
            raise self.error or error from None
        finally:
            for thread in threads:
                thread.join()
            if self.save_error is None:
                self.save_finished()

    def load_known(self):
        """Copy what is known, so that the reader never needs the database."""
        self.contents, self.usable = {}, set()
        sampling = sampling_key(self.config.video)
        for row in self.db.execute(
            "SELECT id,hash,media_type,manifest,sampling FROM contents"
        ):
            self.contents[row["hash"]] = row["id"]
            if row["media_type"] == "image" or (
                row["sampling"] == sampling and cache_exists(row["manifest"])
            ):
                self.usable.add(row["hash"])
        self.known = {
            row["path"]: (row["size"], row["mtime"], row["hash"])
            for row in self.db.execute(
                "SELECT path,size,mtime,hash FROM images WHERE gallery_id=? AND status='ready'",
                (self.gallery.id,),
            )
        }

    # Reader

    def read(self):
        sent = set(self.usable)
        for path in self.paths:
            self.check_running()
            file = File(path)
            try:
                source = self.gallery.path / path
                stat = source.lstat()
                if source.is_symlink():
                    raise ValueError("Source changed to a symlink; rescan")
                file.size, file.mtime = stat.st_size, str(stat.st_mtime_ns)
                size, mtime, digest = self.known.get(path, (None, None, None))
                if (size, mtime) == (file.size, file.mtime) and digest in self.usable:
                    self.put(self.results, Unchanged(file))
                    continue
                with self.timed("hash_seconds"):
                    file.digest = hash_file(source, self.check_running)
            except (OSError, ValueError) as error:
                self.put(self.results, Failed(file, str(error)))
                continue
            if file.digest in sent:
                self.put(self.results, Copy(file))
            else:
                sent.add(file.digest)
                self.put(self.files, file)
        self.put(self.files, DONE)
        self.put(self.results, DONE)

    # Preparation

    def prepare(self):
        while (file := self.get(self.files)) is not DONE:
            source = self.gallery.path / file.path
            try:
                with self.timed("preparation_seconds"):
                    prepared = self.prepare_file(file, source)
                stat = source.lstat()
                if (stat.st_size, str(stat.st_mtime_ns)) != (file.size, file.mtime):
                    raise ValueError("File changed while it was indexed; rescan")
            except ScanCancelled:
                raise
            except Exception as error:
                # Decoders raise many error types; none should end the scan.
                self.put(self.results, Failed(file, str(error) or repr(error)))
                continue
            self.put(self.waiting, prepared)
        with self.lock:
            self.preparing -= 1
            last = not self.preparing
        if last:
            self.put(self.waiting, DONE)
        else:
            self.put(self.files, DONE)

    def prepare_file(self, file, source):
        picture = read_picture(source, self.check_running)
        inputs = self.embedder.prepare_image(picture.bitmap)
        self.check_running()
        content = Content(
            file.digest,
            picture.width,
            picture.height,
            avif.encode(make_thumbnail(picture.bitmap)),
            pixel_hash=picture.pixel_hash,
            profile_hash=picture.profile_hash,
        )
        return Prepared(file, content, inputs)

    # Embedding

    def embed(self):
        batch, done = [], False
        while not done:
            item = self.get(self.waiting)
            done = item is DONE
            if not done:
                batch.append(item)
            if batch and (done or len(batch) >= self.batch_size):
                self.message = f"Embedding photos in batches of {self.batch_size}"
                self.embed_batch(batch)
                batch = []
        self.put(self.results, DONE)

    def infer(self, items):
        return self.embedder.embed_images([item.inputs for item in items])

    def embed_batch(self, items):
        self.check_running()
        message, out_of_memory = None, False
        try:
            with self.timed("inference_seconds"):
                vectors = np.asarray(self.infer(items), dtype=np.float32)
            if vectors.shape != (len(items), 768):
                raise ValueError("The model returned an unexpected embedding shape")
            vectors = [normalize(vector) for vector in vectors]
        except ScanCancelled:
            raise
        except Exception as error:
            message, out_of_memory = str(error) or repr(error), is_device_oom(error)
        # Leave the except block before clearing cache: its traceback owns failed tensors.
        if message is None:
            for item, vector in zip(items, vectors):
                item.content.vector = vector
                self.put_embedded(item)
            return
        if out_of_memory:
            self.batch_size = min(self.batch_size, max(1, len(items) // 2))
            release = getattr(self.embedder, "release_device_cache", None)
            if release:
                release()
        if len(items) == 1:
            self.put(self.results, Failed(items[0].file, message))
            return
        size = min(self.batch_size, max(1, len(items) // 2))
        for start in range(0, len(items), size):
            self.embed_batch(items[start : start + size])

    def put_embedded(self, item):
        """Hand over a finished embedding even while stopping, if there is room."""
        item.inputs = None
        try:
            self.results.put_nowait(item)
        except Full:
            self.put(self.results, item)

    # Saver

    def save(self):
        self.held, self.failures = defaultdict(list), {}
        self.unsaved = 0
        # The reader and the embedder each finish once.
        running, message = 2, None
        while running:
            self.check_running()
            if self.message != message:
                message = self.message
                self.report("message", message, None)
            try:
                item = self.results.get(timeout=WAIT)
            except Empty:
                continue
            if item is DONE:
                running -= 1
                continue
            for kind, path, error in self.store(item):
                self.report(kind, path, error)
        self.commit()

    def save_finished(self):
        """Save what already has an embedding, without waiting for more."""
        while True:
            try:
                item = self.results.get_nowait()
            except Empty:
                break
            if item is not DONE:
                self.store(item)
        self.commit()

    def store(self, item):
        """Write one result, and return what to report about it."""
        try:
            return self.write(item)
        except Exception as error:
            self.save_error = error
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def write(self, item):
        file = item.file
        if isinstance(item, Unchanged):
            # Avoid rewriting metadata on unchanged scans.
            return [("unchanged", file.path, None)]
        if isinstance(item, Prepared):
            self.begin()
            key = self.contents[file.digest] = save_content(self.db, item.content)
            self.usable.add(file.digest)
            self.save_file(file, key)
            copies = self.held.pop(file.digest, [])
            for copy in copies:
                self.save_file(copy, key)
            reports = [("indexed", file.path, None)]
            reports += [("unchanged", copy.path, None) for copy in copies]
        elif isinstance(item, Failed):
            self.begin()
            failed = [file]
            if file.digest:
                self.failures[file.digest] = item.error
                failed += self.held.pop(file.digest, [])
            for other in failed:
                self.save_file(other, error=item.error)
            reports = [("failed", other.path, item.error) for other in failed]
        elif file.digest in self.failures:
            return self.write(Failed(file, self.failures[file.digest]))
        elif file.digest in self.usable:
            self.begin()
            self.save_file(file, self.contents[file.digest])
            reports = [("unchanged", file.path, None)]
        else:
            self.held[file.digest].append(file)
            return []
        self.unsaved += 1
        if self.unsaved >= TRANSACTION:
            self.commit()
        return reports

    def begin(self):
        if not self.db.in_transaction:
            self.db.execute("BEGIN")

    def commit(self):
        self.unsaved = 0
        if self.db.in_transaction:
            self.db.execute("COMMIT")

    def save_file(self, file, content_id=None, error=None):
        save_image(
            self.db,
            self.gallery,
            file.path,
            file.size,
            file.mtime,
            file.digest,
            content_id,
            error,
        )


class VideoPipeline(ImagePipeline):
    """Embed videos one at a time, sampling the next ones while the model is busy."""

    waiting_limit = VIDEOS

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        # Sampling one video already runs several processes.
        self.workers, self.batch_size = 2, 1

    def prepare_file(self, file, source):
        self.message = f"Sampling and embedding videos · {source.name}"
        settings = self.config.video
        video = prepare_video(
            source, file.digest, self.config.storage, settings, self.check_running
        )
        with Image.open(video.poster) as poster:
            thumbnail = avif.encode(make_thumbnail(poster.convert("RGB")))
        content = Content(
            file.digest,
            video.width,
            video.height,
            thumbnail,
            media_type="video",
            duration=video.duration,
            manifest=video.manifest,
            sampling=sampling_key(settings),
        )
        return Prepared(file, content, video.manifest)

    def infer(self, items):
        return [self.embedder.embed(video=item.inputs) for item in items]

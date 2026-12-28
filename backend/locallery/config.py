"""Global defaults and working-directory library configuration."""

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from .videos import VideoSettings

PREPROCESS = "pillow-jpegli-q90-srgb-white-oriented-fit1280-v2"
# JSON lists of folders chosen at launch, inherited by reload workers.
LIBRARY_VARIABLE = "LOCALLERY_LIBRARIES"
ADDED_LIBRARY_VARIABLE = "LOCALLERY_ADDED_LIBRARIES"
SOURCE_ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {
    "server": {"host": "127.0.0.1", "port": 3000},
    "embedding": {
        "model": "google/embeddinggemma-2",
        "device": "auto",
        "dtype": "auto",
        "cache_dir": None,
        "batch_size": "auto",
    },
    "indexing": {"preparation_workers": 2},
    "video": {
        "enabled": True,
        "fps": 1,
        "max_frames": 32,
        "overflow_strategy": "uniform",
        "add_timestamps": True,
    },
}


@dataclass(frozen=True)
class Gallery:
    path: Path
    name: str

    @property
    def id(self):
        """Stable across runs and config order, so records survive both."""
        return hashlib.sha256(f"gallery:{self.path}".encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Config:
    galleries: tuple[Gallery, ...]
    storage: Path
    host: str = "127.0.0.1"
    port: int = 3000
    model: str = "google/embeddinggemma-2"
    revision: str | None = None
    device: str = "auto"
    dtype: str = "auto"
    video: VideoSettings = field(default_factory=VideoSettings)
    cache_dir: Path | None = None
    batch_size: int | str = "auto"
    preparation_workers: int = 2


def inside(root: Path, path: Path) -> bool:
    return path.is_relative_to(root)


def mapping(value, name):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping")
    return value


def directory(path: Path):
    if path.is_symlink():
        raise ValueError(f"Application directory must not be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load(path: Path):
    return mapping(yaml.safe_load(path.read_text()), str(path)) if path.exists() else {}


def local_config_file(directory: Path) -> Path:
    """Prefer config.yaml while retaining compatibility with config.yml."""
    path = directory / "config.yaml"
    return path if path.exists() else directory / "config.yml"


def global_config_directory() -> Path:
    return Path(os.environ.get("LOCALLERY_HOME", Path.home() / ".locallery")).absolute()


def library_entries(raw):
    """Configured (path, name) pairs, or None when the file sets no library."""
    library = mapping(raw.get("library"), "library")
    if unknown := set(library) - {"path", "galleries"}:
        raise ValueError(f"Unknown library settings: {', '.join(sorted(unknown))}")
    if "path" in library and "galleries" in library:
        raise ValueError("Set either library.path or library.galleries, not both")
    if "path" in library:
        return [(library["path"], None)]
    if "galleries" not in library:
        return None
    entries = library["galleries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("library.galleries must be a nonempty list")
    result = []
    for entry in entries:
        if isinstance(entry, str):
            entry = {"path": entry}
        if not isinstance(entry, dict) or set(entry) - {"path", "name"}:
            raise ValueError(
                "Each library.galleries entry needs a path and may name it"
            )
        result.append((entry.get("path"), entry.get("name")))
    return result


def resolve_galleries(entries, cwd, storage):
    """Turn (path, name) pairs into distinct, separate galleries."""
    galleries = {}
    for value, name in entries:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("library.path must be a nonempty string")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("Gallery name must be a nonempty string")
        path = (cwd / Path(value).expanduser()).resolve()
        if inside(storage, path) or path == storage.parent:
            raise ValueError("library.path must be outside application storage")
        # Adding an already configured folder keeps its configured name.
        galleries.setdefault(path, Gallery(path, name or path.name or str(path)))
    # A nested gallery would list the same file twice, making it its own duplicate.
    for outer in galleries:
        for inner in galleries:
            if inner != outer and inside(outer, inner):
                raise ValueError(
                    f"Galleries must not overlap: {inner} is inside {outer}"
                )
    names = [gallery.name for gallery in galleries.values()]
    return tuple(
        replace(gallery, name=f"{gallery.name} ({gallery.path.parent})")
        if names.count(gallery.name) > 1
        else gallery
        for gallery in galleries.values()
    )


def choose_library(value: str | None = None) -> Path | None:
    """Remember a prompted album; leave defaults and CLI overrides transient."""
    if value is not None:
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"Album folder is not an existing directory: {path}")
        return path
    local_dir = Path.cwd() / ".locallery"
    if local_dir.is_symlink():
        raise ValueError(f"Application directory must not be a symlink: {local_dir}")
    if local_dir.is_dir():
        return None
    entries = library_entries(load(global_config_directory() / "config.yml"))
    if entries and entries[0][0] is not None:
        return None
    if not sys.stdin.isatty():
        return Path.cwd().resolve()
    while True:
        try:
            print(
                f"Photo/video album folder [{Path.cwd()}]: ",
                end="",
                file=sys.stderr,
                flush=True,
            )
            answer = input().strip()
        except EOFError:
            answer = ""
        path = Path(answer or ".").expanduser().resolve()
        if path.is_dir():
            if path != Path.cwd().resolve():
                directory(local_dir)
                (local_dir / "config.yaml").write_text(
                    yaml.safe_dump({"library": {"path": str(path)}}, sort_keys=False)
                )
            return path
        print(f"Folder does not exist or is not a directory: {path}", file=sys.stderr)


def read_config(cwd: Path | None = None, global_directory: Path | None = None):
    cwd = (cwd or Path.cwd()).resolve()
    global_directory = (global_directory or global_config_directory()).absolute()
    directory(global_directory)
    global_file = global_directory / "config.yml"
    if not global_file.exists():
        try:
            with global_file.open("x") as file:
                yaml.safe_dump(DEFAULTS, file, sort_keys=False)
        except FileExistsError:
            pass
    local_dir = cwd / ".locallery"
    directory(local_dir)
    directory(local_dir / "data")
    global_raw, local_raw = load(global_file), load(local_config_file(local_dir))
    for raw in (global_raw, local_raw):
        if "storage" in raw:
            raise ValueError("storage is automatic; remove storage from config.yml")
        for section in ("library", "server", "embedding", "video", "indexing"):
            mapping(raw.get(section), section)
    server = (
        DEFAULTS["server"]
        | mapping(global_raw.get("server"), "server")
        | mapping(local_raw.get("server"), "server")
    )
    embedding = (
        DEFAULTS["embedding"]
        | mapping(global_raw.get("embedding"), "embedding")
        | mapping(local_raw.get("embedding"), "embedding")
    )
    # Old llama-server connection settings are harmless during migration.
    for name in ("base_url", "timeout_seconds", "concurrency"):
        if name in embedding:
            print(
                f"Ignoring legacy embedding.{name}; inference now runs in Python",
                flush=True,
            )
    allowed = {
        "model",
        "revision",
        "device",
        "dtype",
        "cache_dir",
        "batch_size",
        "base_url",
        "timeout_seconds",
        "concurrency",
    }
    if unknown := set(embedding) - allowed:
        raise ValueError(f"Unknown embedding settings: {', '.join(sorted(unknown))}")
    batch_size = embedding["batch_size"]
    if batch_size != "auto" and (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or not 1 <= batch_size <= 64
    ):
        raise ValueError("embedding.batch_size must be auto or an integer from 1 to 64")
    indexing = (
        DEFAULTS["indexing"]
        | mapping(global_raw.get("indexing"), "indexing")
        | mapping(local_raw.get("indexing"), "indexing")
    )
    if set(indexing) - set(DEFAULTS["indexing"]):
        raise ValueError("Unknown indexing settings")
    workers = indexing["preparation_workers"]
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or not 1 <= workers <= 16
    ):
        raise ValueError("indexing.preparation_workers must be an integer from 1 to 16")

    def text(value, name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
        return value

    host = text(server["host"], "server.host")
    port = server["port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("server.port must be an integer between 1 and 65535")
    configured = [library_entries(raw) for raw in (local_raw, global_raw)]
    selected, added = (
        [(path, None) for path in json.loads(os.environ.get(name) or "[]")]
        for name in (LIBRARY_VARIABLE, ADDED_LIBRARY_VARIABLE)
    )
    entries = selected or configured[0] or configured[1] or [(".", None)]
    storage = (local_dir / "data").resolve()
    galleries = resolve_galleries(entries + added, cwd, storage)
    model = text(embedding["model"], "embedding.model")
    # Explicit filesystem model paths are relative to the working directory.
    if model.startswith((".", "/", "~")):
        model = str((cwd / Path(model).expanduser()).resolve())
    revision = embedding.get("revision")
    if revision is not None:
        revision = text(revision, "embedding.revision")
    cache_dir = embedding.get("cache_dir")
    if cache_dir is not None:
        cache_dir = (
            SOURCE_ROOT / Path(text(cache_dir, "embedding.cache_dir")).expanduser()
        ).resolve()
    device = text(embedding["device"], "embedding.device")
    if device not in ("auto", "cpu", "cuda", "mps") and not (
        device.startswith("cuda:") and device[5:].isdigit()
    ):
        raise ValueError("embedding.device must be auto, cpu, cuda, cuda:N, or mps")
    dtype = embedding["dtype"]
    if dtype not in ("auto", "float32", "bfloat16"):
        raise ValueError(
            "embedding.dtype must be auto, float32, or bfloat16; float16 is unsafe for this model"
        )
    video = (
        DEFAULTS["video"]
        | mapping(global_raw.get("video"), "video")
        | mapping(local_raw.get("video"), "video")
    )
    if set(video) - set(DEFAULTS["video"]):
        raise ValueError("Unknown video settings")
    if not isinstance(video["enabled"], bool):
        raise ValueError("video.enabled must be true or false")
    fps = video["fps"]
    if isinstance(fps, bool) or not isinstance(fps, (float, int)) or not 0 < fps <= 60:
        raise ValueError("video.fps must be greater than 0 and at most 60")
    frames = video["max_frames"]
    if isinstance(frames, bool) or not isinstance(frames, int) or not 1 <= frames <= 48:
        raise ValueError("video.max_frames must be an integer between 1 and 48")
    if video["overflow_strategy"] not in ("uniform", "truncate"):
        raise ValueError("video.overflow_strategy must be uniform or truncate")
    if not isinstance(video["add_timestamps"], bool):
        raise ValueError("video.add_timestamps must be true or false")
    return Config(
        galleries,
        storage,
        host,
        port,
        model,
        revision,
        device,
        dtype,
        VideoSettings(**video),
        cache_dir,
        batch_size,
        workers,
    )

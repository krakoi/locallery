"""Global defaults and working-directory library configuration."""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .videos import VideoSettings

PREPROCESS = "pillow-jpegli-q90-srgb-white-oriented-fit1280-v2"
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
class Config:
    library: Path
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


def library_setting(raw):
    return mapping(raw.get("library"), "library").get("path")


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
    if library_setting(load(global_config_directory() / "config.yml")) is not None:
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
    library_path = os.environ.get("LOCALLERY_LIBRARY")
    if not library_path:
        library_path = "."
        for raw in (global_raw, local_raw):
            if "path" in mapping(raw.get("library"), "library"):
                library_path = raw["library"]["path"]
    library = (cwd / Path(text(library_path, "library.path")).expanduser()).resolve()
    storage = (local_dir / "data").resolve()
    if inside(storage, library) or library == local_dir.resolve():
        raise ValueError("library.path must be outside application storage")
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
        library,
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

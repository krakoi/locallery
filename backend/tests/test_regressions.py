"""Regressions found by reviewing real-world files, clients, and signals."""

import io
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from locallery.config import Config, Gallery, choose_library, read_config
from locallery.db import open_database
from locallery.embedding import normalize
from locallery.images import read_picture
from locallery.indexer import scan
from locallery.server import create_app, host_allowed, origin_allowed
from locallery.service import Service
from locallery.videos import VideoSettings, prepare_video, probe_video
from PIL import Image, ImageCms

REPO = Path(__file__).resolve().parents[2]


class FakeEmbedder:
    def __init__(self, config=None):
        pass

    def load(self):
        pass

    def prepare_image(self, bitmap):
        return bitmap

    def embed_images(self, bitmaps):
        return np.stack([normalize(np.ones(768)) for _ in bitmaps])


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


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
    config = Config((Gallery(library, "Library"),), tmp_path / "data")
    db = open_database(config)
    reports = []
    try:
        assert scan(config, config.galleries[0], db, FakeEmbedder(), reports.append)
        paths = [row["path"] for row in db.execute("SELECT path FROM images")]
    finally:
        db.close()
    assert paths == ["good.png"]
    assert reports[-1]["failed"] == 2
    assert sorted(e["path"] for e in reports[-1]["errors"]) == [
        r"caf\udce9.png",
        r"dir\udce9",
    ]


def gradient():
    return Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (32, 1)))


def bitmap_row(source):
    return np.asarray(read_picture(source).bitmap.convert("L"))[16].astype(int)


@pytest.mark.parametrize("mode", ["L", "LA", "P", "RGB", "RGBA"])
@pytest.mark.parametrize("corrupt", [False, True])
def test_unusual_color_profiles_keep_the_image(tmp_path, mode, corrupt):
    profile = (
        b"not a profile" * 20
        if corrupt
        else ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    )
    image = gradient()
    image = image.convert("RGB").quantize(256) if mode == "P" else image.convert(mode)
    source = tmp_path / "source.png"
    image.save(source, icc_profile=profile)
    assert np.abs(bitmap_row(source) - np.arange(256)).max() <= 2


@pytest.mark.parametrize("extension", ["png", "tif"])
def test_sixteen_bit_grayscale_is_scaled_not_clipped(tmp_path, extension):
    source = tmp_path / f"source.{extension}"
    values = np.tile(np.arange(256, dtype=np.uint16) * 257, (32, 1))
    Image.fromarray(values).save(source)
    assert np.abs(bitmap_row(source) - np.arange(256)).max() <= 2


@pytest.mark.parametrize("extension", ["mkv", "webm"])
def test_video_shorter_than_its_audio_uses_the_video_duration(tmp_path, extension):
    source = tmp_path / f"source.{extension}"
    ffmpeg(
        *("-f", "lavfi", "-i", "testsrc=d=2:s=64x48:r=10"),
        *("-f", "lavfi", "-i", "sine=d=5", source),
    )
    assert probe_video(source)["duration"] == pytest.approx(2, abs=0.2)
    prepare_video(source, "clip", tmp_path / "data", VideoSettings())


@pytest.mark.parametrize("limit", [0, 120])
def test_no_frame_is_sampled_past_the_end(tmp_path, monkeypatch, limit):
    source = tmp_path / "source.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc=d=2:s=64x48:r=10", source)
    metadata = probe_video(source) | {"duration": 5.0, "total_num_frames": 50}
    monkeypatch.setattr("locallery.videos.probe_video", lambda *args: metadata)
    monkeypatch.setattr("locallery.videos.SINGLE_PASS_SECONDS", limit)
    prepare_video(source, "clip", tmp_path / "data", VideoSettings())
    assert len(list((tmp_path / "data/videos/clip").glob("*.jpg"))) == 2


@pytest.mark.parametrize(
    ("size", "ratio", "expected"),
    [
        ("64x48", "2", (128, 48)),
        ("64x48", "1", (64, 48)),
        ("1000x480", "2", (2000, 480)),
    ],
)
def test_anamorphic_video_keeps_its_display_shape(tmp_path, size, ratio, expected):
    source = tmp_path / "source.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc=d=1:s={size}:r=5",
        "-vf",
        f"setsar={ratio}",
        source,
    )
    video = prepare_video(source, "clip", tmp_path / "data", VideoSettings())
    assert (video.width, video.height) == expected
    with Image.open(video.poster) as poster:
        assert max(poster.size) <= 1280
        assert poster.width / poster.height == pytest.approx(
            expected[0] / expected[1], rel=0.01
        )


def test_failed_scan_logs_a_traceback(tmp_path, capsys):
    class Broken(FakeEmbedder):
        def load(self):
            raise RuntimeError("broken checkpoint")

    service = Service(
        Config((Gallery(tmp_path, "Library"),), tmp_path / "data"),
        lambda progress: None,
        Broken,
    )
    service.rescan()
    service.close()
    assert service.progress["stage"] == "error"
    error = capsys.readouterr().err
    assert "Traceback" in error and "broken checkpoint" in error


# HTTP


def images_url(client):
    gallery = client.get("/api/galleries").json()[0]
    return f"/api/images?galleryId={gallery['id']}"


@pytest.fixture
def client(tmp_path):
    library = tmp_path / "library"
    library.mkdir()
    Image.new("RGB", (8, 8), "red").save(library / "a.png")
    app = create_app(
        Config((Gallery(library, "Library"),), tmp_path / "data"), FakeEmbedder
    )
    with TestClient(app, base_url="http://localhost:3000") as client:
        deadline = time.monotonic() + 10
        while client.get("/api/status").json()["busy"]:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        yield client


def test_foreign_hosts_and_origins_are_rejected(client):
    assert client.get(images_url(client)).status_code == 200
    for path in ("/api/images", "/api/status", "/"):
        response = client.get(path, headers={"host": "evil.example:3000"})
        assert response.status_code == 403
    for origin in ("http://evil.example", "null"):
        response = client.post("/api/rescan", headers={"origin": origin})
        assert response.status_code == 403
    response = client.post("/api/rescan", headers={"origin": "http://localhost:3000"})
    assert response.status_code == 202


@pytest.mark.parametrize(
    ("host", "configured", "allowed"),
    [
        ("localhost:3000", "127.0.0.1", True),
        ("127.0.0.1:3000", "127.0.0.1", True),
        ("[::1]:3000", "::1", True),
        ("192.168.1.5:3000", "0.0.0.0", True),
        ("Gallery.lan:3000", "gallery.lan", True),
        ("evil.example", "127.0.0.1", False),
        ("localhost.evil.example", "127.0.0.1", False),
        ("127.0.0.1.evil.example", "127.0.0.1", False),
        ("[broken", "127.0.0.1", False),
        ("", "127.0.0.1", False),
    ],
)
def test_host_policy(host, configured, allowed):
    assert host_allowed(host, configured) is allowed


def test_origin_policy():
    assert origin_allowed(None, "localhost:3000")
    assert origin_allowed("http://192.168.1.5:3000", "192.168.1.5:3000")
    assert origin_allowed("http://127.0.0.1:5173", "127.0.0.1:3000")
    assert not origin_allowed("http://192.168.1.9", "192.168.1.5:3000")
    assert not origin_allowed("http://localhost.evil.example", "localhost:3000")


def test_photos_are_not_stored_by_the_browser(client):
    item = client.get(images_url(client)).json()["items"][0]
    for kind, media_type in (
        ("thumbnail", "image/avif"),
        ("view", "image/png"),
        ("original", "image/png"),
    ):
        response = client.get(f"/api/images/{item['id']}/{kind}")
        assert response.status_code == 200
        assert response.headers["content-type"] == media_type
        assert response.headers["cache-control"] == "no-store"
    assert client.get(f"/api/images/{item['id']}/preview").status_code == 404


def test_tiff_is_converted_only_for_viewing(tmp_path, client):
    Image.new("RGB", (3000, 40), "blue").save(tmp_path / "library/scan.tif")
    client.post("/api/rescan")
    while client.get("/api/status").json()["busy"]:
        time.sleep(0.02)
    items = client.get(images_url(client)).json()["items"]
    url = f"/api/images/{items[-1]['id']}"
    shown = client.get(f"{url}/view")
    assert shown.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(shown.content)) as image:
        assert image.size == (3000, 40)
    data = client.get(f"{url}/original").content
    assert data == (tmp_path / "library/scan.tif").read_bytes()


# Configuration and launch


def test_global_library_path_is_a_default(tmp_path, monkeypatch):
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    (home / "config.yml").write_text(f"library:\n  path: {tmp_path / 'album'}\n")
    monkeypatch.setenv("LOCALLERY_HOME", str(home))
    monkeypatch.delenv("LOCALLERY_LIBRARIES", raising=False)
    monkeypatch.chdir(cwd)
    assert choose_library() is None
    assert read_config().galleries[0].path == tmp_path / "album"
    (cwd / ".locallery/config.yaml").write_text("library:\n  path: local\n")
    assert read_config().galleries[0].path == cwd / "local"


@pytest.mark.skipif(not shutil.which("bun"), reason="Bun is not installed")
def test_ctrl_c_through_the_bun_launcher_shuts_down_cleanly(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    (tmp_path / "bogus").mkdir()
    (tmp_path / ".locallery").mkdir()
    # An empty model cache keeps the server up without loading a model.
    (tmp_path / ".locallery/config.yaml").write_text(
        f"server:\n  port: {port}\nembedding:\n  cache_dir: {tmp_path / 'bogus'}\n  device: cpu\n"
    )
    process = subprocess.Popen(
        ["bun", str(REPO / "scripts/start.ts")],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": str(REPO / "backend"), "HF_HUB_OFFLINE": "1"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                url = f"http://127.0.0.1:{port}/api/status"
                with urllib.request.urlopen(url, timeout=1) as response:
                    if b'"error"' in response.read():
                        break
            except OSError:
                pass
            assert time.monotonic() < deadline, "Server did not start"
            time.sleep(0.05)
        # Terminals signal the whole foreground group; the launcher forwards too.
        os.killpg(process.pid, signal.SIGINT)
        output, _ = process.communicate(timeout=10)
        assert process.returncode == 0, output
        assert "Application shutdown complete" in output
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()

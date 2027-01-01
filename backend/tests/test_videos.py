import json
import subprocess
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient
from locallery import videos
from locallery.config import Config, Gallery, read_config
from locallery.db import image_id, open_database
from locallery.embedding import normalize
from locallery.indexer import scan
from locallery.server import create_app
from locallery.service import Service
from locallery.vectors import Vectors
from locallery.videos import (
    VideoSettings,
    cache_exists,
    load_video_cache,
    prepare_video,
    sampling_key,
)
from PIL import Image
from transformers.models.embedding_gemma2.video_processing_embedding_gemma2 import (
    EmbeddingGemma2VideoProcessor,
)
from transformers.video_utils import VideoMetadata


class VideoEmbedder:
    def __init__(self, config=None):
        self.calls = []

    def load(self):
        pass

    def prepare_image(self, bitmap):
        return bitmap

    def embed_images(self, bitmaps):
        return np.stack([self.embed(image=bitmap) for bitmap in bitmaps])

    def embed(self, query=None, image=None, video=None):
        self.calls.append((query, image, video))
        vector = np.zeros(768, dtype=np.float32)
        if video:
            frames, metadata = load_video_cache(video)
            assert frames.shape[0] == len(metadata.frames_indices)
            vector[:3] = frames.mean(axis=(0, 1, 2)) / 255
        elif image:
            vector[:3] = np.array(image.resize((1, 1)))[0, 0] / 255
        if query:
            vector[0] += 1
        return normalize(vector)


@pytest.fixture
def video_library(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    file = source / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x96:r=10:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(file),
        ],
        check=True,
    )
    config = Config((Gallery(source, "Library"),), tmp_path / "data")
    db = open_database(config)
    yield config, db, file
    db.close()


def test_reference_uniform_sampling_for_hour_long_video():
    metadata = VideoMetadata(total_num_frames=108000, fps=30, duration=3600)
    processor = EmbeddingGemma2VideoProcessor()
    indices = processor.sample_frames(
        metadata, fps=1, max_frames=32, overflow_strategy="uniform"
    )
    assert len(indices) == 32
    assert indices[0] == 0 and indices[-1] / 30 == 3599
    assert np.all(np.diff(indices) > 0)
    truncated = processor.sample_frames(
        metadata, fps=1, max_frames=32, overflow_strategy="truncate"
    )
    assert truncated[-1] / 30 == 31


def test_cached_frames_duration_poster_and_read_only_source(video_library):
    config, db, source = video_library
    before = source.read_bytes(), source.stat().st_mtime_ns
    video = prepare_video(source, "video", config.storage, VideoSettings())
    assert (video.width, video.height) == (160, 96)
    assert video.duration == 2
    assert cache_exists(video.manifest)
    assert [path.name for path in (config.storage / "videos").iterdir()] == ["video"]
    frames, metadata = load_video_cache(video.manifest)
    assert frames.shape == (2, 96, 160, 3)
    assert metadata.timestamps == [0, 1]
    assert metadata.total_num_frames == 20 and metadata.fps == 10
    with Image.open(video.poster) as poster:
        assert poster.format == "JPEG"
    assert before == (source.read_bytes(), source.stat().st_mtime_ns)


def test_video_incremental_cache_reuse_and_video_only_invalidation(video_library):
    config, db, source = video_library
    Image.new("RGB", (20, 10), "blue").save(config.galleries[0].path / "photo.png")
    embedder = VideoEmbedder()
    progress = []
    scan(config, config.galleries[0], db, embedder, progress.append)
    assert progress[-1]["indexed"] == 2 and progress[-1]["failed"] == 0
    assert len(embedder.calls) == 2
    scan(config, config.galleries[0], db, embedder, progress.append)
    assert progress[-1]["indexed"] == 0 and len(embedder.calls) == 2
    duplicate = config.galleries[0].path / "copy.mp4"
    duplicate.write_bytes(source.read_bytes())
    scan(config, config.galleries[0], db, embedder, progress.append)
    assert len(embedder.calls) == 2
    changed = replace(config, video=VideoSettings(max_frames=1))
    scan(changed, changed.galleries[0], db, embedder, progress.append)
    assert progress[-1]["indexed"] == 1
    assert len(embedder.calls) == 3 and embedder.calls[-1][2]
    # Missing sampled data rebuilds once for both content-identical videos.
    manifest = db.execute(
        "SELECT manifest FROM contents WHERE media_type='video' AND sampling=?",
        (sampling_key(changed.video),),
    ).fetchone()[0]
    data = json.loads(Path(manifest).read_text())
    (Path(manifest).parent / data["frames"][0]).unlink()
    scan(changed, changed.galleries[0], db, embedder, progress.append)
    assert progress[-1]["indexed"] == 1 and len(embedder.calls) == 4
    duplicate.unlink()
    source.unlink()
    scan(changed, changed.galleries[0], db, embedder, progress.append)
    assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 1


def test_video_refinement_uses_full_video_not_poster(video_library):
    config, db, source = video_library
    embedder = VideoEmbedder()
    scan(config, config.galleries[0], db, embedder, lambda progress: None)
    service = Service(config, lambda progress: None)
    service.db, service.embedder, service.vectors = db, embedder, Vectors(db)
    service.vectors.rebuild(config.galleries[0].id)
    service.progress["stage"] = "ready"
    reference = image_id(config.galleries[0].id, "clip.mp4")
    assert service.get_image(reference)["mediaType"] == "video"
    assert service.get_image(reference)["duration"] == 2
    assert (
        service.search(
            {"galleryId": config.galleries[0].id, "referenceImageId": reference}
        )["total"]
        == 0
    )
    service.search(
        {
            "galleryId": config.galleries[0].id,
            "referenceImageId": reference,
            "query": "outside",
        }
    )
    assert embedder.calls[-1][0] == "outside"
    assert embedder.calls[-1][1] is None and embedder.calls[-1][2].endswith(
        "frames.json"
    )


def test_corrupt_video_is_reported_and_retried(video_library):
    config, db, source = video_library
    invalid = config.galleries[0].path / "broken.mov"
    invalid.write_bytes(b"broken")
    embedder = VideoEmbedder()
    progress = []
    scan(config, config.galleries[0], db, embedder, progress.append)
    assert progress[-1]["failed"] == 1
    invalid.write_bytes(source.read_bytes())
    scan(config, config.galleries[0], db, embedder, progress.append)
    assert progress[-1]["failed"] == 0
    assert len(embedder.calls) == 1


def test_video_yaml_validation(tmp_path):
    local = tmp_path / ".locallery"
    local.mkdir()
    file = local / "config.yml"
    for value in (
        "max_frames: 0",
        "max_frames: 49",
        "fps: 0",
        "overflow_strategy: wrong",
        "add_timestamps: 1",
    ):
        file.write_text("video:\n  " + value + "\n")
        with pytest.raises(ValueError, match="video"):
            read_config(tmp_path, tmp_path / "global")
    file.write_text("video:\n  fps: 0.5\n  max_frames: 16\n  add_timestamps: false\n")
    settings = read_config(tmp_path, tmp_path / "global").video
    assert settings == VideoSettings(fps=0.5, max_frames=16, add_timestamps=False)


def test_video_original_supports_byte_range_requests(video_library):
    import time

    config, _, source = video_library
    app = create_app(config, VideoEmbedder)
    with TestClient(app, base_url="http://localhost") as client:
        deadline = time.monotonic() + 15
        while client.get("/api/status").json()["busy"] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert client.get("/api/status").json()["stage"] == "ready"
        image = client.get(f"/api/images?galleryId={config.galleries[0].id}").json()[
            "items"
        ][0]
        response = client.get(
            f"/api/images/{image['id']}/original", headers={"Range": "bytes=0-99"}
        )
        assert response.status_code == 206
        assert response.headers["content-type"] == "video/mp4"
        assert response.content == source.read_bytes()[:100]
        assert response.headers["accept-ranges"] == "bytes"
        assert response.headers["cache-control"] == "no-store"


def frames_of(video):
    folder = Path(video.manifest).parent
    return [path.read_bytes() for path in sorted(folder.glob("*.jpg"))]


def test_both_ways_of_sampling_give_the_frames_and_their_real_times(
    tmp_path, monkeypatch
):
    # Three seconds without any frame, as in variable-rate recordings.
    source = tmp_path / "gap.mkv"
    command = "ffmpeg -v error -f lavfi -i testsrc=d=6:s=64x48:r=10 -fps_mode vfr -vf"
    gap = "setpts='if(lt(N,30),PTS,PTS+3/TB)'"
    subprocess.run([*command.split(), gap, str(source)], check=True)
    results = []
    for limit in (120, 0):
        monkeypatch.setattr(videos, "SINGLE_PASS_SECONDS", limit)
        video = prepare_video(source, str(limit), tmp_path, VideoSettings())
        _, metadata = load_video_cache(video.manifest)
        assert list(metadata.timestamps) == [0, 1, 2, 6, 7, 8]
        results.append(frames_of(video))
    assert results[0] == results[1] and len(set(results[0])) == 6


@pytest.mark.parametrize("name", ["clip.mp4", "clip.mts"])
def test_keyframes_replace_decoding_and_have_their_real_times(
    tmp_path, monkeypatch, name
):
    source = tmp_path / name
    # A keyframe every 0.8 seconds. The .mts file does not start at time zero and has
    # no seek index, so some of its keyframes are missed.
    command = "ffmpeg -v error -f lavfi -i testsrc=d=9:s=64x48:r=10 -g 8"
    subprocess.run([*command.split(), str(source)], check=True)
    exact, decoded = videos.read_by_seeking, []

    def record(source, targets, *args):
        decoded.extend(targets)
        return exact(source, targets, *args)

    monkeypatch.setattr(videos, "read_by_seeking", record)
    monkeypatch.setattr(videos, "read_once", record)
    settings = VideoSettings(max_frames=5)
    video = prepare_video(source, "keys", tmp_path, settings)
    _, metadata = load_video_cache(video.manifest)
    indices = list(metadata.frames_indices)
    assert len(indices) == 5 and len(decoded) < 5
    if name == "clip.mp4":
        assert decoded == [] and all(index % 8 == 0 for index in indices)
    # Decoding exactly those frames gives the same pictures.
    monkeypatch.setattr(
        videos, "read_keyframes", lambda _, targets, *rest: ([], targets)
    )
    monkeypatch.setattr(
        "transformers.models.embedding_gemma2.video_processing_embedding_gemma2."
        "EmbeddingGemma2VideoProcessor.sample_frames",
        lambda *args, **options: np.array(indices),
    )
    again = prepare_video(source, "exact", tmp_path, settings)
    assert decoded
    assert frames_of(video) == frames_of(again)


def test_rotated_video_reports_its_displayed_shape(video_library, tmp_path):
    _, _, source = video_library
    rotated = tmp_path / "rotated.mp4"
    command = ["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(source)]
    subprocess.run([*command, "-c", "copy", str(rotated)], check=True)
    video = prepare_video(rotated, "rotated", tmp_path / "data", VideoSettings())
    assert (video.width, video.height) == (96, 160)


def test_next_video_is_sampled_while_the_model_is_busy(video_library, monkeypatch):
    config, db, source = video_library
    other = config.galleries[0].path / "other.mp4"
    other.write_bytes(source.read_bytes() + bytes(8))
    embedder, prepared = VideoEmbedder(), []
    both, embed = Event(), embedder.embed

    def record(*args):
        result = prepare_video(*args)
        prepared.append(result)
        if len(prepared) == 2:
            both.set()
        return result

    def busy(**inputs):
        assert both.wait(10), "The next video waited for the model"
        return embed(**inputs)

    monkeypatch.setattr("locallery.pipeline.prepare_video", record)
    monkeypatch.setattr(embedder, "embed", busy)
    progress = []
    scan(config, config.galleries[0], db, embedder, progress.append)
    assert progress[-1]["indexed"] == 2


def test_missing_tools_are_named(video_library, monkeypatch):
    config, _, source = video_library
    monkeypatch.setattr(videos, "TOOLS", ("ffmpeg", "no-such-tool"))
    with pytest.raises(ValueError, match="Install no-such-tool"):
        prepare_video(source, "x", config.storage, VideoSettings())


def test_video_processor_receives_original_metadata_without_resampling(video_library):
    from types import SimpleNamespace

    import torch
    from locallery.embedding import Embedder

    config, db, source = video_library
    manifest = prepare_video(
        source, "prompt-test", config.storage, VideoSettings()
    ).manifest
    recorded = {}

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            recorded["messages"] = messages
            assert kwargs["tokenize"] is False
            return "<|video|>task: search result | query: red"

        def __call__(self, **kwargs):
            recorded.update(kwargs)
            return Inputs(
                input_ids=torch.ones((1, 2), dtype=torch.int64),
                attention_mask=torch.ones((1, 2)),
            )

    class Model:
        def __call__(self, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.ones((1, 2, 768)))

    embedder = Embedder(config)
    embedder.model, embedder.processor, embedder.device = Model(), Processor(), "cpu"
    vector = embedder.embed(query="red", video=manifest)
    assert np.isclose(np.linalg.norm(vector), 1)
    assert recorded["do_sample_frames"] is False
    assert recorded["add_timestamps"] is True
    assert recorded["videos"][0].shape[0] == 2
    assert recorded["video_metadata"][0].timestamps == [0, 1]
    assert recorded["messages"][0]["content"][0] == {"type": "video"}
    assert recorded["text"].startswith("<|video|>")


@pytest.mark.parametrize("previously_indexed", [False, True])
def test_disabled_video_scanning(video_library, monkeypatch, previously_indexed):
    config, db, source = video_library
    embedder = VideoEmbedder()
    progress = []
    if previously_indexed:
        scan(config, config.galleries[0], db, embedder, progress.append)
    calls_before = len(embedder.calls)
    Image.new("RGB", (20, 10), "blue").save(config.galleries[0].path / "photo.png")
    disabled = replace(config, video=replace(config.video, enabled=False))
    assert sampling_key(disabled.video) == sampling_key(config.video)

    def unexpected_video(*args, **kwargs):
        pytest.fail("Disabled video scanning must not decode video frames")

    with monkeypatch.context() as patch:
        patch.setattr("locallery.pipeline.prepare_video", unexpected_video)
        scan(disabled, disabled.galleries[0], db, embedder, progress.append)
    assert progress[-1]["total"] == 1
    assert progress[-1]["indexed"] == 1
    assert progress[-1]["failed"] == 0
    assert progress[-1]["skipped"] >= 1
    assert len(embedder.calls) == calls_before + 1
    assert embedder.calls[-1][1] and not embedder.calls[-1][2]
    assert db.execute("SELECT count(*) FROM images").fetchone()[0] == (
        2 if previously_indexed else 1
    )
    scan(config, config.galleries[0], db, embedder, progress.append)
    assert progress[-1]["indexed"] == (0 if previously_indexed else 1)
    source.unlink()
    scan(disabled, disabled.galleries[0], db, embedder, progress.append)
    assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 1


def test_video_enabled_config_validation(tmp_path):
    local = tmp_path / ".locallery"
    local.mkdir()
    file = local / "config.yaml"
    file.write_text("video:\n  enabled: false\n")
    assert read_config(tmp_path, tmp_path / "global").video.enabled is False
    for value in ["1", "null", '"false"']:
        file.write_text(f"video:\n  enabled: {value}\n")
        with pytest.raises(ValueError, match="video.enabled"):
            read_config(tmp_path, tmp_path / "global")

"""Bounded frame sampling with official Gemma selection and FFmpeg."""

import json
import math
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from .cancellation import run_command

SUPPORTED_VIDEOS = {
    ".mp4",
    ".m4v",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".mpeg",
    ".mpg",
    ".mts",
    ".m2ts",
    ".3gp",
}
TOOLS = ("ffmpeg", "ffprobe", "cjpegli")
# Without keyframes near the wanted times, reading a short video once is fastest.
# In a longer one, jumping to each frame avoids decoding everything in between.
SINGLE_PASS_SECONDS = 120
PARALLEL_FRAMES = 8
SCALE = "scale=w='max(1,trunc(iw*sar))':h=ih,setsar=1,scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease"
FRAME_TIME = re.compile(r"\bn: *\d+ +pts: *\S+ +pts_time:(\S+)")


@dataclass(frozen=True)
class VideoSettings:
    fps: float = 1
    max_frames: int = 32
    overflow_strategy: str = "uniform"
    add_timestamps: bool = True
    enabled: bool = True


@dataclass
class SampledVideo:
    """Frames on disk; width and height are those of the video as displayed."""

    width: int
    height: int
    duration: float
    manifest: str
    poster: Path


def sampling_key(settings):
    """The settings that change which frames the model sees."""
    sampling = asdict(settings)
    # Whether videos are scanned does not change those already indexed.
    sampling.pop("enabled")
    return json.dumps(sampling, sort_keys=True)


def tagged_duration(stream):
    """Matroska/WebM keep per-stream durations in tags such as 00:00:04.000."""
    for name, value in stream.get("tags", {}).items():
        if name.upper().split("-")[0] == "DURATION":
            try:
                hours, minutes, seconds = value.split(":")
                return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            except ValueError:
                continue
    return None


def probe_video(source, check_running=lambda: None):
    result = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,nb_frames,duration:stream_tags:format=duration",
            "-of",
            "json",
            str(source),
        ],
        timeout=60,
        check_running=check_running,
    )
    if result.returncode:
        raise ValueError(
            f"ffprobe failed: {result.stderr.decode(errors='replace').strip()}"
        )
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise ValueError("Video contains no video stream")
    stream = data["streams"][0]
    rate = stream.get("avg_frame_rate", "0/0")
    try:
        fps = float(Fraction(rate))
    except (ValueError, ZeroDivisionError):
        fps = float(Fraction(stream.get("r_frame_rate", "0/1")))
    duration = 0.0
    # The container duration may include audio that outlasts the video.
    for value in (
        stream.get("duration"),
        tagged_duration(stream),
        data.get("format", {}).get("duration"),
    ):
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed) and parsed > 0:
            duration = parsed
            break
    if (
        not math.isfinite(fps)
        or fps <= 0
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError(
            "Video needs a valid frame rate and duration for sampling and timestamps"
        )
    total = (
        int(stream["nb_frames"])
        if stream.get("nb_frames", "N/A") != "N/A"
        else max(1, round(duration * fps))
    )
    if total <= 0:
        raise ValueError("Video contains no frames")
    try:
        ratio = float(Fraction(stream["sample_aspect_ratio"].replace(":", "/"))) or 1
    except (KeyError, ValueError, ZeroDivisionError):
        ratio = 1
    return dict(
        total_num_frames=total,
        fps=fps,
        duration=duration,
        height=stream["height"],
        width=max(1, int(stream["width"] * ratio)),
        video_backend="ffmpeg",
    )


def run_ffmpeg(before, source, filters, output, count, timeout, check_running):
    """Write up to `count` frames and return their times, relative to `before`."""
    result = run_command(
        [
            *("ffmpeg", "-hide_banner", "-nostats", "-nostdin", "-v", "info"),
            *before,
            *("-i", str(source), "-map", "0:v:0"),
            *("-vf", ",".join([*filters, "showinfo=checksum=0", SCALE])),
            *("-fps_mode", "passthrough", "-frames:v", str(count)),
            *("-c:v", "ppm", "-pix_fmt", "rgb24", "-f", "image2", str(output)),
        ],
        timeout=timeout,
        check_running=check_running,
    )
    log = result.stderr.decode(errors="replace")
    if result.returncode:
        raise ValueError(f"FFmpeg failed: {' '.join(log.strip().splitlines()[-2:])}")
    return [float(time) for time in FRAME_TIME.findall(log)]


def read_once(source, targets, directory, pool, check_running):
    """Pick every frame in one pass: the first at or after each target time."""
    wanted = "+".join(
        f"lt(prev_t,{target:.6f})*gte(t,{target:.6f})" for target in targets
    )
    times = run_ffmpeg(
        (),
        source,
        [f"select='isnan(prev_t)+{wanted}'"],
        directory / "%03d.ppm",
        len(targets),
        600,
        check_running,
    )
    return [
        (time, directory / f"{number:03}.ppm")
        for number, time in enumerate(times, start=1)
    ]


def read_by_seeking(source, targets, directory, pool, check_running):
    """Jump to each target separately; targets past the end give no frame."""

    def read(numbered):
        number, target = numbered
        file = directory / f"{number:03}.ppm"
        # Seeking decodes a few frames near each target instead of the whole video.
        times = run_ffmpeg(
            ("-ss", f"{target:.6f}"), source, [], file, 1, 120, check_running
        )
        return [(target + time, file) for time in times[:1]]

    return [frame for frames in pool.map(read, enumerate(targets)) for frame in frames]


def read_keyframes(source, targets, directory, pool, check_running):
    """Take a keyframe for each target that has one nearby; also return the rest.

    A keyframe is decoded alone. Any other frame needs all frames since the last
    keyframe, which takes minutes of processor time for a short 4K video.
    """
    gaps = [after - before for before, after in zip(targets, targets[1:])]
    # Half the smallest gap, so that two targets never share a keyframe.
    nearby = min(gaps, default=1.0) / 2

    def read(numbered):
        number, target = numbered
        file = directory / f"key-{number:03}.ppm"
        latest = target + nearby
        options = ("-threads", "1", "-skip_frame", "nokey", "-noaccurate_seek")
        try:
            times = run_ffmpeg(
                (*options, "-ss", f"{latest:.6f}"),
                source,
                [],
                file,
                1,
                120,
                check_running,
            )
        except ValueError:
            return None
        # FFmpeg goes to the last keyframe before `latest`, however old it is.
        if times and file.exists() and abs(latest + times[0] - target) <= nearby:
            return max(0.0, latest + times[0]), file
        return None

    found = list(pool.map(read, enumerate(targets)))
    return (
        [frame for frame in found if frame],
        [target for target, frame in zip(targets, found) if not frame],
    )


def read_frames(source, targets, duration, directory, pool, check_running):
    frames, missing = read_keyframes(source, targets, directory, pool, check_running)
    if missing:
        # One pass decodes everything, so it only pays off for most of the frames.
        single = duration <= SINGLE_PASS_SECONDS and len(missing) * 2 > len(targets)
        read = read_once if single else read_by_seeking
        frames += read(source, missing, directory, pool, check_running)
    # Several targets can meet one frame, as in variable-rate videos.
    return sorted(dict(frames).items())


def encode_frame(source, target, check_running):
    result = run_command(
        ["cjpegli", str(source), str(target), "--quality=90"],
        timeout=120,
        check_running=check_running,
    )
    if result.returncode:
        raise ValueError(
            f"cjpegli failed: {result.stderr.decode(errors='replace').strip()}"
        )
    source.unlink()


def prepare_video(
    source: Path,
    digest: str,
    storage: Path,
    settings: VideoSettings,
    check_running=lambda: None,
):
    """Sample a video into JPEG frames that the model reads later."""
    from transformers.models.embedding_gemma2.video_processing_embedding_gemma2 import (
        EmbeddingGemma2VideoProcessor,
    )
    from transformers.video_utils import VideoMetadata

    if missing := [tool for tool in TOOLS if not shutil.which(tool)]:
        raise ValueError(f"Install {' and '.join(missing)} to index videos")
    metadata = probe_video(source, check_running)
    fps = metadata["fps"]
    # Use the reference processor's index selection rather than reproducing its policy.
    indices = EmbeddingGemma2VideoProcessor().sample_frames(
        VideoMetadata(**metadata),
        fps=settings.fps,
        max_frames=settings.max_frames,
        overflow_strategy=settings.overflow_strategy,
    )
    # Aim half a frame early, so rounding never skips the intended frame.
    targets = sorted({max(0.0, (int(index) - 0.5) / fps) for index in indices})
    videos = storage / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="prepare-", dir=videos) as temporary,
        ThreadPoolExecutor(PARALLEL_FRAMES) as pool,
    ):
        work, ready = Path(temporary), Path(temporary) / "ready"
        ready.mkdir()
        frames = read_frames(
            source, targets, metadata["duration"], work, pool, check_running
        )
        if not frames:
            raise ValueError("FFmpeg found no frame to sample")
        names = [f"{number:03}.jpg" for number in range(len(frames))]
        with Image.open(frames[0][1]) as frame:
            size = frame.size
        list(
            pool.map(
                lambda frame, name: encode_frame(frame[1], ready / name, check_running),
                frames,
                names,
            )
        )
        width, height = metadata["width"], metadata["height"]
        if (width > height) != (size[0] > size[1]) and size[0] != size[1]:
            # FFmpeg applies the rotation that phones store beside the picture.
            width, height = height, width
        # The model is told when the frames it gets were really shown.
        metadata.update(
            frames_indices=[round(time * fps) for time, _ in frames],
            width=size[0],
            height=size[1],
        )
        (ready / "frames.json").write_text(
            json.dumps(dict(metadata=metadata, frames=names))
        )
        directory = videos / digest
        if directory.exists():
            shutil.rmtree(directory)
        ready.replace(directory)
    return SampledVideo(
        width,
        height,
        metadata["duration"],
        str(directory / "frames.json"),
        directory / names[len(names) // 2],
    )


def cache_exists(manifest):
    try:
        file = Path(manifest)
        data = json.loads(file.read_text())
        frames = data["frames"]
        return (
            bool(frames)
            and len(frames) <= 48
            and all((file.parent / name).is_file() for name in frames)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def load_video_cache(manifest):
    from transformers.video_utils import VideoMetadata

    file = Path(manifest)
    data = json.loads(file.read_text())
    frames = []
    for name in data["frames"]:
        path = (file.parent / name).resolve()
        if not path.is_relative_to(file.parent.resolve()):
            raise ValueError("Frame is outside the video cache")
        with Image.open(path) as image:
            frames.append(np.array(image.convert("RGB")))
    return np.stack(frames), VideoMetadata(**data["metadata"])

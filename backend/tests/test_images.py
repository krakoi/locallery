"""Bitmaps, thumbnails, both AVIF encoders, and the compiled model's fallback."""

import io

import numpy as np
import pytest
from locallery import avif
from locallery.embedding import Embedder
from locallery.images import make_thumbnail, read_picture
from PIL import Image

NEEDS_SVT = pytest.mark.skipif(
    not avif.LIBRARY.is_file(), reason="SVT-AV1-HDR is not built"
)


def photo(size=(320, 213)):
    x, y = np.meshgrid(np.linspace(0, 255, size[0]), np.linspace(0, 255, size[1]))
    return Image.fromarray(np.stack([x, y, 255 - x], axis=-1).astype(np.uint8))


def decode(data):
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "AVIF"
        return np.asarray(image.convert("RGB")).astype(int)


@pytest.fixture
def encoder():
    """Restore the encoder that other tests use."""
    previous = avif._library
    yield avif.choose_encoder
    avif._library = previous


@pytest.mark.parametrize(
    "name", ["Pillow", pytest.param("SVT-AV1-HDR", marks=NEEDS_SVT)]
)
def test_encoders_keep_colours_and_size(encoder, tmp_path, capsys, name):
    encoder(tmp_path / "missing.so" if name == "Pillow" else avif.LIBRARY)
    assert f"Thumbnail encoder: {name}" in capsys.readouterr().out
    image = photo()
    data = avif.encode(image)
    result = decode(data)
    height, width = result.shape[:2]
    # SVT-AV1-HDR needs even sides.
    assert width == 320 and height in (212, 213)
    assert np.abs(result - np.asarray(image)[:height]).mean() < 4
    assert (avif._library is None) == (name == "Pillow")


@NEEDS_SVT
def test_tiny_images_are_left_to_pillow(encoder):
    encoder()
    for size in ((1, 1), (15, 200), (17, 15)):
        assert decode(avif.encode(photo(size))).shape[:2] == size[::-1]
    with pytest.raises(ValueError, match="too small"):
        avif.encode_with_svt(avif._library, photo((17, 15)))


def test_unusable_library_falls_back_to_pillow(encoder, tmp_path, capsys):
    broken = tmp_path / "broken.so"
    broken.write_bytes(b"not a library")
    encoder(broken)
    assert "Pillow (SVT-AV1-HDR does not work here" in capsys.readouterr().out
    assert decode(avif.encode(photo())).shape == (213, 320, 3)


@pytest.mark.parametrize(
    "size, bitmap, thumbnail",
    [
        ((2600, 1300), (1280, 640), (640, 320)),
        ((1000, 500), (1000, 500), (640, 320)),
        ((300, 500), (300, 500), (300, 500)),
    ],
)
def test_bitmap_and_thumbnail_sizes(tmp_path, size, bitmap, thumbnail):
    photo(size).save(tmp_path / "photo.png")
    picture = read_picture(tmp_path / "photo.png")
    assert (picture.width, picture.height) == size
    assert picture.bitmap.size == bitmap
    assert make_thumbnail(picture.bitmap).size == thumbnail
    # Making the thumbnail must not change what the model sees.
    assert picture.bitmap.size == bitmap


def test_failed_compilation_uses_the_normal_model(monkeypatch, capsys):
    class Layer:
        _compiled_call_impl = "compiled"

    embedder, layer = Embedder(None), Layer()
    embedder.compiled = [layer]

    def run(inputs):
        if layer._compiled_call_impl:
            raise RuntimeError("no compiler\ndetails")
        return "vectors"

    monkeypatch.setattr(embedder, "_run", run)
    text = {"input_ids": np.zeros((1, 3))}
    with pytest.raises(RuntimeError):
        embedder._pool(text)
    assert embedder._pool(text | {"pixel_values": 1}) == "vectors"
    assert "without compilation: no compiler\n" in capsys.readouterr().out
    assert embedder.compiled == []


def test_errors_after_successful_compilation_are_not_hidden(monkeypatch):
    embedder = Embedder(None)
    embedder.compiled = [object()]
    monkeypatch.setattr(embedder, "_run", lambda inputs: "vectors")
    inputs = {"input_ids": np.zeros((1, 3)), "pixel_values": 1}
    assert embedder._pool(inputs) == "vectors"

    def fail(inputs):
        raise ValueError("bad photo")

    monkeypatch.setattr(embedder, "_run", fail)
    with pytest.raises(ValueError, match="bad photo"):
        embedder._pool(inputs)

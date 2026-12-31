"""AVIF thumbnails from SVT-AV1-HDR, or from Pillow where it cannot be used."""

import ctypes
import io
import struct
import subprocess
import sys
from pathlib import Path

from PIL import Image

LIBRARY = Path(__file__).resolve().parents[2] / "native/build/libsvt_avif.so"
CRF, PRESET = 40, 10
PILLOW_OPTIONS = dict(quality=45, speed=10, max_threads=1)
# SVT-AV1-HDR corrupts memory on tiny images.
MINIMUM_SIDE = 16

_library = None


def load(path):
    library = ctypes.CDLL(str(path))
    library.svt_avif_encode.restype = ctypes.c_int
    library.svt_avif_encode.argtypes = [
        *[ctypes.c_char_p] * 3,
        *[ctypes.c_uint32] * 2,
        *[ctypes.c_int] * 2,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.svt_avif_free.restype = None
    library.svt_avif_free.argtypes = [ctypes.c_void_p]
    return library


def choose_encoder(path=LIBRARY):
    """Use SVT-AV1-HDR if it works on this machine, and report the choice.

    The library is built for one processor. On an older one it would end the whole
    app, so a separate process tries it first.
    """
    global _library
    _library, reason = None, "SVT-AV1-HDR is not built"
    if path.is_file():
        try:
            # -P keeps files in the working directory from being imported.
            test = subprocess.run(
                [sys.executable, "-P", "-m", "locallery.avif", str(path)],
                capture_output=True,
                timeout=30,
            )
            if test.returncode == 0:
                _library = load(path)
            reason = "SVT-AV1-HDR does not work here; run install.sh again"
        except (OSError, subprocess.TimeoutExpired) as error:
            reason = f"SVT-AV1-HDR could not be tested: {error}"
    name = "SVT-AV1-HDR" if _library else f"Pillow ({reason})"
    print(f"Thumbnail encoder: {name}", flush=True)


def encode(image):
    """Encode an RGB image. Safe on several threads."""
    if _library is None or min(image.size) < MINIMUM_SIDE:
        return encode_with_pillow(image)
    return encode_with_svt(_library, image)


def encode_with_pillow(image):
    output = io.BytesIO()
    image.save(output, "AVIF", **PILLOW_OPTIONS)
    return output.getvalue()


def encode_with_svt(library, image):
    # 4:2:0 needs even sides; an odd one loses its last row or column.
    width, height = image.width & ~1, image.height & ~1
    if min(width, height) < MINIMUM_SIDE:
        raise ValueError("Image is too small for SVT-AV1-HDR")
    if image.size != (width, height):
        image = image.crop((0, 0, width, height))
    y, cb, cr = image.convert("YCbCr").split()
    planes = [plane.tobytes() for plane in (y, cb.reduce(2), cr.reduce(2))]
    data, size = ctypes.c_void_p(), ctypes.c_size_t()
    if library.svt_avif_encode(
        *planes, width, height, CRF, PRESET, ctypes.byref(data), ctypes.byref(size)
    ):
        raise ValueError("SVT-AV1-HDR could not encode the thumbnail")
    try:
        return pack(ctypes.string_at(data, size.value), width, height)
    finally:
        library.svt_avif_free(data)


# The encoder returns a bare AV1 stream; the rest of this file wraps it as AVIF.


def units(stream):
    """Yield (type, payload, whole unit) for each AV1 unit."""
    at = 0
    while at < len(stream):
        start, header = at, stream[at]
        at += 2 if header & 4 else 1
        length = shift = 0
        while True:
            byte = stream[at]
            at += 1
            length |= (byte & 127) << shift
            shift += 7
            if not byte & 128:
                break
        yield header >> 3 & 15, stream[at : at + length], stream[start : at + length]
        at += length


def box(kind, *parts):
    body = b"".join(parts)
    return struct.pack(">I", len(body) + 8) + kind + body


def pack(stream, width, height):
    parts = list(units(stream))
    sequence = next(payload for kind, payload, _ in parts if kind == 1)
    if not sequence[0] & 8:
        raise ValueError("SVT-AV1-HDR did not return a still picture")
    level = (sequence[0] & 7) << 2 | sequence[1] >> 6
    # AVIF leaves out the temporal delimiter (type 2).
    image = b"".join(unit for kind, _, unit in parts if kind != 2)
    full, one = bytes(4), struct.pack(">H", 1)
    properties = box(
        b"ipco",
        box(b"ispe", full, struct.pack(">II", width, height)),
        box(b"pixi", full, b"\x03\x08\x08\x08"),
        box(b"av1C", bytes([0x81, sequence[0] >> 5 << 5 | level, 0x0C, 0])),
        # sRGB with full-range BT.601 YCbCr, as Pillow converts it.
        box(b"colr", b"nclx", struct.pack(">HHHB", 1, 13, 6, 128)),
    )

    def meta(offset):
        location = struct.pack(">II", offset, len(image))
        entry = box(b"infe", b"\x02\0\0\0", one, bytes(2), b"av01", b"\0")
        order = struct.pack(">I", 1) + one + b"\x04\x01\x02\x83\x04"
        return box(
            b"meta",
            full,
            box(b"hdlr", bytes(8), b"pict", bytes(13)),
            box(b"pitm", full, one),
            box(b"iloc", full, b"\x44\x00", one, one, bytes(2), one, location),
            box(b"iinf", full, one, entry),
            box(b"iprp", properties, box(b"ipma", full, order)),
        )

    kind = box(b"ftyp", b"avif", bytes(4), b"avifmif1miafMA1B")
    return kind + meta(len(kind) + len(meta(0)) + 8) + box(b"mdat", image)


if __name__ == "__main__":
    test = encode_with_svt(load(sys.argv[1]), Image.new("RGB", (64, 48), "orange"))
    with Image.open(io.BytesIO(test)) as decoded:
        decoded.load()

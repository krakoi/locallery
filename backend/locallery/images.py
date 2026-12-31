"""Read-only decoding: the model's bitmap, thumbnails, and full-resolution hashes."""

import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xxhash
from PIL import Image, ImageCms, ImageOps

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".gif", ".tif", ".tiff"}
BITMAP_SIDE, THUMBNAIL_SIDE = 1280, 640
Image.MAX_IMAGE_PIXELS = 134201344

# Pillow decodes these without dropping precision. Others, such as 32-bit integers
# and floats, would be clipped to 8 bits and make different pictures look equal.
EXACT_MODES = {"1", "L", "LA", "P", "PA", "RGB", "RGBA", "RGBX", "CMYK", "YCbCr"}


@dataclass
class Picture:
    """A decoded photo. Width, height and hashes describe the original."""

    bitmap: Image.Image
    width: int
    height: int
    pixel_hash: str | None
    profile_hash: str | None


def read_picture(source, check_running=lambda: None):
    """Decode a photo into an oriented sRGB bitmap on white, at most 1,280 pixels."""
    check_running()
    with Image.open(source) as original:
        # Checking counts the frames, so return to the first one afterwards.
        exact = is_exact(original, source)
        original.seek(0)
        profile = original.info.get("icc_profile")
        image = ImageOps.exif_transpose(original)
    check_running()
    pixel_hash = hash_pixels(image) if exact else None
    check_running()
    width, height = image.size
    return Picture(
        _to_bitmap(image, profile, (BITMAP_SIDE, BITMAP_SIDE)),
        width,
        height,
        pixel_hash,
        xxhash.xxh3_128_hexdigest(profile) if profile else None,
    )


def make_thumbnail(bitmap):
    """Shrink a bitmap to at most 640 pixels, without enlarging or oversharpening."""
    if max(bitmap.size) == 2 * THUMBNAIL_SIDE:
        return bitmap.reduce(2)
    image = bitmap.copy()
    image.thumbnail((THUMBNAIL_SIDE, THUMBNAIL_SIDE), Image.Resampling.BICUBIC)
    return image


def is_tiff(source):
    """Browsers cannot show TIFF files, whatever their extension."""
    with Path(source).open("rb") as file:
        return file.read(4) in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")


def to_jpeg(source):
    """Convert an original that browsers cannot show, at full resolution."""
    with Image.open(source) as original:
        profile = original.info.get("icc_profile")
        image = _to_bitmap(ImageOps.exif_transpose(original), profile)
    output = io.BytesIO()
    image.save(output, "JPEG", quality=92)
    return output.getvalue()


def _to_bitmap(image, profile, limit=None):
    image = _flatten_depth(image)
    if limit:
        image.thumbnail(limit, Image.Resampling.LANCZOS)
    if profile:
        alpha = (
            image.convert("RGBA").getchannel("A") if "A" in image.getbands() else None
        )
        image = to_srgb(image, profile)
        if alpha is not None:
            image.putalpha(alpha)
    rgba = image.convert("RGBA")
    background = Image.new("RGB", image.size, "white")
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def _flatten_depth(image):
    """Return an 8-bit image, with palettes expanded before resampling."""
    if image.mode.startswith("I;16"):
        # Pillow clips 16-bit samples to 255 instead of scaling them.
        return Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    if image.mode in ("P", "PA"):
        return image.convert("RGBA" if image.has_transparency_data else "RGB")
    return image.convert("L") if image.mode == "1" else image


def to_srgb(image, profile):
    """Apply an embedded profile, ignoring one that is corrupt or mismatched."""
    if image.mode in ("LA", "RGBA"):
        image = image.convert(image.mode[:-1])
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        if image.mode == "L" and source.profile.xcolor_space.strip() == "RGB":
            image = image.convert("RGB")
        return ImageCms.profileToProfile(
            image, source, ImageCms.createProfile("sRGB"), outputMode="RGB"
        )
    except (OSError, ValueError, ImageCms.PyCMSError):
        return image.convert("RGB")


def hash_pixels(image):
    """Identify a full-resolution picture as displayed, before colour conversion."""
    if image.mode.startswith("I;16"):
        # One byte order, whatever the file used.
        pixels = np.asarray(image).astype("<u2", copy=False)
        depth = 16
    else:
        depth = 8
        clear = image.has_transparency_data
        pixels = np.array(image.convert("RGBA" if clear else "RGB"))
        if clear and pixels[..., 3].min() == 255:
            pixels = pixels[..., :3]
        elif clear:
            # Colours under fully transparent pixels are never drawn.
            pixels[pixels[..., 3] == 0] = 0
    height, width = pixels.shape[:2]
    channels = pixels.shape[2] if pixels.ndim == 3 else 1
    digest = xxhash.xxh3_128(f"{width}x{height}x{channels}x{depth}:".encode())
    digest.update(np.ascontiguousarray(pixels))
    return digest.hexdigest()


def is_exact(image, source):
    """Whether Pillow decodes this still image without losing precision."""
    # Phones store extra pictures, such as gain maps, behind a normal JPEG.
    if image.format != "MPO" and getattr(image, "n_frames", 1) > 1:
        return False
    if image.mode.startswith("I;16"):
        return True
    modes = [
        tile[3] if isinstance(tile[3], str) else (tile[3] or [""])[0]
        for tile in image.tile
    ]
    if image.mode not in EXACT_MODES or any(";16" in str(mode) for mode in modes):
        return False
    return image.format != "AVIF" or not is_deep_avif(source)


def is_deep_avif(source):
    """Read the bit depth from the AV1 configuration, as Pillow always gives 8 bits."""
    data = Path(source).read_bytes()
    # The third configuration byte holds the high-bit-depth flag (10 or 12 bits).
    flags = re.findall(rb"av1C\x81.(.)", data, re.DOTALL)
    return not flags or any(flag[0] & 0x40 for flag in flags)

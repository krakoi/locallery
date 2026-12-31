"""Find images that two folders share, or one folder repeats, and move chosen copies to the Trash.

Embeddings propose candidates; they cannot tell a resized copy from the next shot
of a burst. Only file hashes and full-resolution pixels establish a real copy.
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from send2trash import send2trash

from .cancellation import ScanCancelled
from .db import IMAGE_SELECT, folder_scope, scope_clause, to_image, vector_from
from .images import _to_srgb

MINIMUM_THRESHOLD = 0.9
# Equal pixels give equal previews and embeddings, up to batch rounding.
PIXEL_CANDIDATE = 0.999
KINDS = ("similar", "pixels", "file")
BLOCK = 2048


def check_separate(left, right):
    """Nested folders share files, which would match themselves."""
    if left[0] == right[0]:
        first, second = (f"{path}/" if path else "" for _, path in (left, right))
        if first.startswith(second) or second.startswith(first):
            raise ValueError("Choose one folder, or two that do not contain each other")


def load_images(db, scope):
    clause, args = scope_clause(scope)
    return db.execute(
        f"""SELECT i.key,i.id,i.path,i.size,i.hash,i.asset_id,a.cache,a.width,a.height,a.vector
        FROM images i JOIN assets a ON a.id=i.asset_id
        WHERE i.status='ready' AND a.media_type='image'{clause}
        ORDER BY i.path COLLATE NOCASE""",
        args,
    ).fetchall()


# Pillow decodes these without dropping precision. Others, such as 32-bit integers
# and floats, would be clipped to 8 bits and make different pictures look equal.
EXACT_MODES = {"1", "L", "LA", "P", "PA", "RGB", "RGBA", "RGBX", "CMYK", "YCbCr"}


def deep_avif(source):
    """Read the bit depth from the AV1 configuration, as Pillow always gives 8 bits."""
    data = Path(source).read_bytes()
    # The third configuration byte holds the high-bit-depth flag (10 or 12 bits).
    flags = re.findall(rb"av1C\x81.(.)", data, re.DOTALL)
    return not flags or any(flag[0] & 0x40 for flag in flags)


def drawn(source):
    """Open a still image and its colour profile, or None if 8-bit pixels lose data."""
    with Image.open(source) as image:
        # Phones store extra pictures, such as gain maps, behind a normal JPEG.
        if image.format != "MPO" and getattr(image, "n_frames", 1) > 1:
            return None
        if not image.mode.startswith("I;16"):
            modes = [
                tile[3] if isinstance(tile[3], str) else (tile[3] or [""])[0]
                for tile in image.tile
            ]
            if image.mode not in EXACT_MODES or any(
                ";16" in str(mode) for mode in modes
            ):
                return None
            if image.format == "AVIF" and deep_avif(source):
                return None
        return ImageOps.exif_transpose(image), image.info.get("icc_profile")


def same_pixels(left, right, check_running=lambda: None):
    """Compare the full-resolution pictures as displayed, ignoring other metadata."""
    check_running()
    first, second = drawn(left), drawn(right)
    if first is None or second is None:
        return False
    (first, first_profile), (second, second_profile) = first, second
    if first.size != second.size:
        return False
    deep = [image.mode.startswith("I;16") for image in (first, second)]
    if any(deep):
        return (
            all(deep)
            and first_profile == second_profile
            and np.array_equal(np.asarray(first), np.asarray(second))
        )
    check_running()

    def pixels(image, profile):
        rgba = image.convert("RGBA")
        if first_profile != second_profile and profile:
            alpha = rgba.getchannel("A")
            rgba = _to_srgb(image, profile).convert("RGBA")
            rgba.putalpha(alpha)
        return np.asarray(rgba)

    first, second = pixels(first, first_profile), pixels(second, second_profile)
    # Colours under fully transparent pixels are never drawn.
    return np.array_equal(first[..., 3], second[..., 3]) and not np.any(
        (first[..., :3] != second[..., :3]).any(axis=-1) & (first[..., 3] > 0)
    )


def original_size(source):
    try:
        with Image.open(source) as image:
            width, height = image.size
            rotated = image.getexif().get(274, 1) in (5, 6, 7, 8)
            return (height, width) if rotated else (width, height)
    except Exception:
        return None, None


class Links:
    """Union-find over both folders' images."""

    def __init__(self, count):
        self.parent = list(range(count))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, first, second):
        self.parent[self.find(first)] = self.find(second)


def compare(db, roots, left_folder, right_folder, threshold, workers, check_running):
    """Group matching images; `roots` maps available gallery IDs to their paths.

    Choosing the same folder twice finds repeats within it, listed on the left only.
    """
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not MINIMUM_THRESHOLD <= threshold <= 1
    ):
        raise ValueError(f"Threshold must be between {MINIMUM_THRESHOLD} and 1")
    scopes = [folder_scope(db, folder) for folder in (left_folder, right_folder)]
    if any(gallery not in roots for gallery, _ in scopes):
        raise ValueError("Gallery is unavailable; reconnect its folder and rescan")
    within = scopes[0] == scopes[1]
    if not within:
        check_separate(*scopes)
    left = load_images(db, scopes[0])
    right = left if within else load_images(db, scopes[1])
    result = dict(groups=[], leftCount=len(left), rightCount=len(right))
    if not left or not right:
        return result

    def source(side, row):
        return roots[scopes[side][0]] / row["path"]

    # Positions count the left images and then the right ones, or one shared list.
    offset = 0 if within else len(left)
    links = Links(offset + len(right))
    # Strongest kind and score of each image.
    kind = np.zeros(offset + len(right), dtype=np.int8)
    score = np.full(offset + len(right), -1, dtype=np.float32)
    copies = [[] for _ in kind]
    # Pairs of distinct assets to compare pixel by pixel, with their image pairs.
    candidates = {}
    floor = min(threshold, PIXEL_CANDIDATE)
    left_vectors, right_vectors = (
        np.stack([vector_from(row["vector"]) for row in rows]) for rows in (left, right)
    )

    def match(first, second, value, new_kind=0):
        other = offset + second
        links.join(first, other)
        for item, partner, row in (
            (first, other, right[second]),
            (other, first, left[first]),
        ):
            score[item] = max(score[item], value)
            kind[item] = max(kind[item], new_kind)
            if new_kind:
                copies[item].append(row["id"])

    for top in range(0, len(left), BLOCK):
        # Within one folder, earlier blocks already covered these pairs.
        for start in range(top if within else 0, len(right), BLOCK):
            check_running()
            values = (
                left_vectors[top : top + BLOCK] @ right_vectors[start : start + BLOCK].T
            )
            for row, column in np.argwhere(values >= floor).tolist():
                first, second = top + row, start + column
                if within and first >= second:
                    # Skip an image matching itself, and pairs seen the other way.
                    continue
                value = min(1.0, float(values[row, column]))
                a, b = left[first], right[second]
                if a["hash"] == b["hash"]:
                    match(first, second, 1.0, KINDS.index("file"))
                    continue
                if value >= threshold:
                    match(first, second, value)
                if value >= PIXEL_CANDIDATE and (a["width"], a["height"]) == (
                    b["width"],
                    b["height"],
                ):
                    pair = a["asset_id"], b["asset_id"]
                    candidates.setdefault(pair, []).append((first, second, value))

    def identical(pairs):
        first, second, _ = pairs[0]
        a, b = left[first], right[second]
        files = source(0, a), source(1, b)
        try:
            with Image.open(files[0]) as one, Image.open(files[1]) as two:
                same_profile = one.info.get("icc_profile") == two.info.get(
                    "icc_profile"
                )
            # Previews are deterministic, so with equal profiles differing previews
            # already prove differing pixels. Skip decoding the originals.
            if same_profile and (
                Path(a["cache"]).read_bytes() != Path(b["cache"]).read_bytes()
            ):
                return False
            return same_pixels(*files, check_running)
        except ScanCancelled:
            raise
        except Exception:
            # Decoders raise many error types; one bad file must not end the comparison.
            return False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pairs, same in zip(
            candidates.values(), pool.map(identical, candidates.values())
        ):
            check_running()
            if same:
                for first, second, value in pairs:
                    match(first, second, value, KINDS.index("pixels"))

    def item(position):
        side = int(position >= len(left))
        row = right[position - len(left)] if side else left[position]
        image = db.execute(IMAGE_SELECT + " AND i.key=?", (row["key"],)).fetchone()
        width, height = original_size(source(side, row))
        return to_image(image) | dict(
            match=KINDS[kind[position]],
            score=float(score[position]),
            originalWidth=width,
            originalHeight=height,
            hash=row["hash"],
            size=row["size"],
            copies=copies[position],
        )

    groups = {}
    for position in np.flatnonzero(score >= 0).tolist():
        groups.setdefault(links.find(position), []).append(position)
    ranked = sorted(
        groups.values(),
        key=lambda members: (
            -max(kind[member] for member in members),
            -max(score[member] for member in members),
            members[0],
        ),
    )
    places = {row["id"]: place for place, row in enumerate(left)}
    for members in ranked:
        check_running()
        # Real copies come first, and each right copy follows its partner's order.
        # Within one folder, copies of the same picture sit next to each other.
        lefts = sorted(
            (member for member in members if member < len(left)),
            key=lambda member: (
                -kind[member],
                min([member, *(places[copy] for copy in copies[member])])
                if within
                else member,
                member,
            ),
        )
        order = {left[member]["id"]: rank for rank, member in enumerate(lefts)}
        rights = sorted(
            (member for member in members if member >= len(left)),
            key=lambda member: (
                min((order[copy] for copy in copies[member]), default=len(order)),
                member,
            ),
        )
        result["groups"].append(
            dict(
                # The first image names the group, so it stays put between renders.
                id=left[members[0]]["id"],
                left=[item(member) for member in lefts],
                right=[item(member) for member in rights],
            )
        )
    return result


def current_file(db, roots, reference):
    """Return an indexed file and its stat, verified to be what was compared.

    IDs name paths, so the hash shows whether a rescan found other content there.
    """
    row = db.execute(
        "SELECT key,gallery_id,path,size,mtime,hash,group_id FROM images WHERE id=? AND status='ready'",
        (reference["id"],),
    ).fetchone()
    if not row or row["gallery_id"] not in roots:
        raise ValueError("Image not found; compare again")
    if row["hash"] != reference["hash"]:
        raise ValueError("File changed since it was compared; compare again")
    root = roots[row["gallery_id"]]
    file = root / row["path"]
    if file.is_symlink() or file.resolve() != file or not file.is_relative_to(root):
        raise ValueError("File is outside its gallery; rescan")
    try:
        stat = file.lstat()
    except FileNotFoundError:
        raise ValueError("File no longer exists; rescan") from None
    if (stat.st_size, str(stat.st_mtime_ns)) != (row["size"], row["mtime"]):
        raise ValueError("File changed since it was indexed; rescan")
    return row, file, stat


def trash(db, vectors, roots, items, check_running, send=send2trash):
    """Trash each item whose surviving copy, if one was promised, still exists."""
    trashed, failed = [], []
    # A file about to be trashed can never vouch for another one.
    leaving = {item["id"] for item in items}
    for item in items:
        check_running()
        path = ""
        try:
            row, file, stat = current_file(db, roots, item)
            path = row["path"]

            def survives(other):
                try:
                    kept = current_file(db, roots, other)[2]
                except (ValueError, OSError):
                    return False
                # The same folder mounted twice shows one file under two paths.
                return (kept.st_dev, kept.st_ino) != (
                    stat.st_dev,
                    stat.st_ino,
                ) or stat.st_nlink > 1

            keep = [other for other in item["keep"] if other["id"] not in leaving]
            if item["keep"] and not any(survives(other) for other in keep):
                raise ValueError("The copy to keep is missing or changed; not deleted")
            send(os.fspath(file))
            if os.path.lexists(file):
                raise OSError("The system Trash did not take the file")
        except Exception as error:
            failed.append(
                dict(id=item["id"], path=path, message=str(error) or repr(error))
            )
            continue
        db.execute("DELETE FROM images WHERE key=?", (row["key"],))
        db.execute(
            "UPDATE groups SET count=count-1 WHERE gallery_id=? AND id=?",
            (row["gallery_id"], row["group_id"]),
        )
        db.execute("DELETE FROM groups WHERE count<1")
        vectors.remove(row["gallery_id"], row["key"])
        trashed.append(item["id"])
    return dict(trashed=trashed, failed=failed)

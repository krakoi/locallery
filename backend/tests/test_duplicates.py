"""Several galleries in one index, duplicate matching, Trash, and index cleanup."""

import json
import os
import shutil
import subprocess
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from locallery import duplicates, server
from locallery.config import Config, Gallery, read_config
from locallery.db import folder_id, open_database
from locallery.embedding import normalize
from locallery.images import read_picture
from locallery.server import create_app
from locallery.service import Service
from PIL import Image, ImageCms, PngImagePlugin


class FakeEmbedder:
    """Place images by average colour, so close shades are close embeddings."""

    def __init__(self, config=None):
        self.count = 0

    def load(self):
        pass

    def prepare_image(self, bitmap):
        return bitmap

    def embed_images(self, bitmaps):
        self.count += len(bitmaps)
        return np.stack([self.embed(image=bitmap) for bitmap in bitmaps])

    def embed(self, query=None, image=None):
        vector = np.zeros(768, dtype=np.float32)
        if image:
            vector[:3] = np.asarray(image).mean(axis=(0, 1)) / 255
        else:
            vector[{"red": 0, "green": 1, "blue": 2}[query]] = 1
        return normalize(vector)


def picture(seed, color=(200, 60, 40), size=(40, 30)):
    noise = np.random.default_rng(seed).integers(-20, 20, (size[1], size[0], 3))
    return Image.fromarray(np.clip(np.array(color) + noise, 0, 255).astype(np.uint8))


def save(image, file, **options):
    file.parent.mkdir(parents=True, exist_ok=True)
    image.save(file, **options)
    return file


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Two galleries and a fake Trash that records and really moves files."""
    bin_folder = tmp_path / "bin"
    bin_folder.mkdir()

    def send(path):
        shutil.move(path, bin_folder / f"{len(os.listdir(bin_folder))}")

    monkeypatch.setattr(duplicates.trash, "__defaults__", (send,))
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    config = Config((Gallery(left, "Left"), Gallery(right, "Right")), tmp_path / "data")
    services = []

    def start(config=config):
        service = Service(config, lambda progress: None, FakeEmbedder)
        services.append(service)
        service.rescan()
        assert service.progress["stage"] == "ready", service.progress
        return service

    yield left, right, config, start
    for service in services:
        service.close()


def compare(service, threshold=0.98, left=None, right=None):
    first, second = service.config.galleries[0], service.config.galleries[-1]
    return service.find_duplicates(
        dict(
            leftFolderId=left or first.id,
            rightFolderId=right or second.id,
            threshold=threshold,
        )
    )


def reference(item):
    return {name: item[name] for name in ("id", "hash")}


def paths(service, gallery, **options):
    return [
        i["path"] for i in service.get_images(gallery.id, 1, 200, **options)["items"]
    ]


# Galleries


def test_galleries_are_separate_but_share_embeddings(world):
    left, right, config, start = world
    save(picture(1), left / "same/a.png")
    save(picture(2, (40, 60, 200)), right / "same/a.png")
    shutil.copy(left / "same/a.png", right / "copy.png")
    service = start()
    one, two = config.galleries
    assert service.embedder.count == 2
    assert paths(service, one) == ["same/a.png"]
    assert sorted(paths(service, two)) == ["copy.png", "same/a.png"]
    # The same relative path in both galleries has distinct records.
    assert folder_id(one.id, "same") != folder_id(two.id, "same")
    assert [f["name"] for f in service.get_folders(one.id)] == ["Left", "same"]
    found = service.search({"galleryId": one.id, "query": "blue"})["items"]
    assert [item["galleryId"] for item in found] == [one.id]
    inside = service.search({"folderId": folder_id(two.id, "same"), "query": "red"})
    assert [item["path"] for item in inside["items"]] == ["same/a.png"]
    assert sum(g["count"] for g in service.get_groups(one.id)) == 1
    assert sum(g["count"] for g in service.get_groups(two.id)) == 2
    with pytest.raises(ValueError, match="Folder not found"):
        service.get_images(one.id, 1, 10, folder_id(two.id, "same"))
    with pytest.raises(ValueError, match="Gallery not found"):
        service.get_folders("elsewhere")


def test_rescan_covers_only_the_chosen_gallery(world):
    left, right, config, start = world
    service = start()
    save(picture(1), left / "a.png")
    save(picture(2), right / "b.png")
    service.rescan(config.galleries[1].id)
    assert paths(service, config.galleries[0]) == []
    assert paths(service, config.galleries[1]) == ["b.png"]


def test_rescan_after_a_failure_covers_every_gallery(world, monkeypatch):
    left, right, config, start = world
    save(picture(1), left / "a.png")
    shutil.copy(left / "a.png", right / "a.png")
    start().close()
    service = Service(config, lambda progress: None, FakeEmbedder)

    def broken():
        raise RuntimeError("no model")

    monkeypatch.setattr(service.embedder, "load", broken)
    service.rescan()
    assert service.progress["stage"] == "error"
    monkeypatch.undo()
    (right / "a.png").rename(tmp := right.parent / "away.png")
    service.rescan(config.galleries[0].id, confirm_empty=True)
    # Confirming one gallery never drops the records of another.
    assert [g["status"] for g in service.get_galleries()] == ["ready", "empty"]
    tmp.rename(right / "a.png")
    service.rescan(config.galleries[1].id)
    group = compare(service)["groups"][0]
    target = reference(group["right"][0]) | {"keep": [reference(group["left"][0])]}
    monkeypatch.setattr(duplicates.trash, "__defaults__", (os.unlink,))
    assert service.trash([target])["trashed"] == [target["id"]]
    service.close()


def test_errors_of_every_gallery_are_reported(world):
    left, right, _, start = world
    (left / "bad.png").write_text("no image")
    (right / "bad.png").write_text("no image")
    progress = start().progress
    assert progress["failed"] == 2
    assert [e["path"] for e in progress["errors"]] == [
        "Left · bad.png",
        "Right · bad.png",
    ]


@pytest.mark.parametrize("unmounted", ["missing", "empty"])
def test_unavailable_gallery_keeps_records_and_is_closed(world, tmp_path, unmounted):
    left, right, config, start = world
    save(picture(1), left / "a.png")
    save(picture(1), right / "a.png")
    service = start()
    item = service.get_images(config.galleries[1].id, 1, 1)["items"][0]
    right.rename(tmp_path / "drive")
    if unmounted == "empty":
        right.mkdir()
    service.rescan()
    assert [g["status"] for g in service.get_galleries()] == ["ready", unmounted]
    assert service.get_galleries()[1]["count"] == 1
    assert paths(service, config.galleries[0]) == ["a.png"]
    for blocked in (
        lambda: paths(service, config.galleries[1]),
        lambda: service.search({"galleryId": config.galleries[1].id, "query": "red"}),
        lambda: compare(service),
        lambda: service.get_image(item["id"]),
    ):
        with pytest.raises(ValueError, match="unavailable|not found"):
            blocked()
    assert (
        service.trash([{"id": item["id"], "hash": "any", "keep": []}])["trashed"] == []
    )
    if unmounted == "empty":
        right.rmdir()
    (tmp_path / "drive").rename(right)
    service.rescan()
    assert service.embedder.count == 1
    assert paths(service, config.galleries[1]) == ["a.png"]


def test_confirmed_empty_gallery_drops_its_records(world):
    left, right, config, start = world
    file = save(picture(1), left / "a.png")
    service = start()
    file.unlink()
    service.rescan(config.galleries[0].id)
    assert service.get_galleries()[0]["status"] == "empty"
    service.rescan(config.galleries[0].id, confirm_empty=True)
    assert (
        service.get_galleries()[0] | {"status": "ready", "count": 0}
        == (service.get_galleries()[0])
    )


def test_trash_folders_are_not_indexed(world):
    left, _, config, start = world
    save(picture(1), left / ".Trash-1000/files/a.png")
    save(picture(1), left / "Trash/b.png")
    assert paths(start(), config.galleries[0]) == ["Trash/b.png"]


# Configuration


def configure(tmp_path, text):
    (tmp_path / ".locallery").mkdir(exist_ok=True)
    (tmp_path / ".locallery/config.yaml").write_text(text)
    return read_config(tmp_path, tmp_path / "global").galleries


def test_commits_do_not_wait_for_the_disk(tmp_path):
    db = open_database(Config((Gallery(tmp_path, "Photos"),), tmp_path / "data"))
    try:
        # Losing the last commits in a power cut is only safe in WAL mode.
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 1
    finally:
        db.close()


def test_gallery_configuration(tmp_path, monkeypatch):
    galleries = configure(
        tmp_path,
        "library:\n  galleries:\n    - path: a/photos\n      name: Family\n    - b/photos\n    - c/photos\n",
    )
    assert [g.path for g in galleries] == [tmp_path / f"{x}/photos" for x in "abc"]
    assert [g.name for g in galleries] == [
        "Family",
        f"photos ({tmp_path / 'b'})",
        f"photos ({tmp_path / 'c'})",
    ]
    # Added folders join the configured ones; one already configured stays single.
    added = json.dumps([str(tmp_path / "extra"), str(tmp_path / "a/photos")])
    monkeypatch.setenv("LOCALLERY_ADDED_LIBRARIES", added)
    galleries = read_config(tmp_path, tmp_path / "global").galleries
    assert [g.name for g in galleries][0::3] == ["Family", "extra"]
    assert len(galleries) == 4
    monkeypatch.setenv("LOCALLERY_LIBRARIES", json.dumps([str(tmp_path / "only")]))
    galleries = read_config(tmp_path, tmp_path / "global").galleries
    assert [g.path.name for g in galleries] == ["only", "extra", "photos"]


@pytest.mark.parametrize(
    "library, message",
    [
        ("galleries: [photos, photos/2023]", "must not overlap"),
        ("galleries: []", "nonempty list"),
        ("galleries: [{name: Family}]", "nonempty string"),
        ("galleries: [{path: a, title: b}]", "needs a path"),
        ("galleries: [{path: a, name: 3}]", "Gallery name"),
        ("path: a\n  galleries: [b]", "not both"),
        ("folder: a", "Unknown library"),
    ],
)
def test_invalid_gallery_configuration(tmp_path, library, message):
    with pytest.raises(ValueError, match=message):
        configure(tmp_path, f"library:\n  {library}\n")


def test_configuration_errors_end_without_a_traceback(tmp_path, monkeypatch, capsys):
    (tmp_path / "inner").mkdir()
    monkeypatch.chdir(tmp_path)
    for name in ("LOCALLERY_LIBRARIES", "LOCALLERY_ADDED_LIBRARIES"):
        monkeypatch.setenv(name, "[]")
    arguments = "--library . --add-library inner"
    monkeypatch.setattr("sys.argv", ["locallery", *arguments.split()])
    with pytest.raises(SystemExit):
        server.main()
    assert "Galleries must not overlap" in capsys.readouterr().err


def test_repeated_launch_flags(tmp_path, monkeypatch, capsys):
    for name in "abc":
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path)
    for name in ("LOCALLERY_LIBRARIES", "LOCALLERY_ADDED_LIBRARIES"):
        monkeypatch.setenv(name, "[]")
    arguments = (
        "--print-config --select-library --library a --library b --add-library c"
    )
    monkeypatch.setattr("sys.argv", ["locallery", *arguments.split()])
    server.main()
    libraries = json.loads(capsys.readouterr().out.splitlines()[-1])["libraries"]
    assert libraries == [str(tmp_path / name) for name in "abc"]
    assert not (tmp_path / ".locallery/config.yaml").exists()


# Matching


def test_kinds_grouping_and_order(world):
    left, right, _, start = world
    file = save(picture(1), left / "file.png")
    shutil.copy(file, right / "renamed.png")
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "edited")
    save(picture(2, (40, 200, 60)), left / "pixels.png")
    save(picture(2, (40, 200, 60)), right / "pixels.png", pnginfo=info)
    for number in (3, 4):
        save(picture(number, (40, 60, 200)), left / f"burst{number}.png")
    save(picture(5, (40, 60, 200)), right / "burst.png")
    save(picture(6, (200, 200, 20)), left / "alone.png")
    result = compare(start())
    assert (result["leftCount"], result["rightCount"]) == (5, 3)
    assert [
        (
            [(i["path"], i["match"]) for i in group["left"]],
            [(i["path"], i["match"]) for i in group["right"]],
        )
        for group in result["groups"]
    ] == [
        ([("file.png", "file")], [("renamed.png", "file")]),
        ([("pixels.png", "pixels")], [("pixels.png", "pixels")]),
        (
            [("burst3.png", "similar"), ("burst4.png", "similar")],
            [("burst.png", "similar")],
        ),
    ]
    first = result["groups"][0]
    assert first["left"][0]["copies"] == [first["right"][0]["id"]]
    assert first["left"][0]["size"] == file.stat().st_size
    assert first["left"][0]["width"] == 40
    assert result["groups"][2]["left"][0]["copies"] == []


def test_copies_in_one_group_line_up(world):
    left, right, _, start = world
    for number, (name, other) in enumerate((("a", "z"), ("b", "y"), ("c", None))):
        file = save(picture(number), left / f"{name}.png")
        if other:
            shutil.copy(file, right / f"{other}.png")
    save(picture(9), right / "extra.png")
    (group,) = compare(start())["groups"]
    assert [i["path"] for i in group["left"]] == ["a.png", "b.png", "c.png"]
    assert [i["path"] for i in group["right"]] == ["z.png", "y.png", "extra.png"]


def test_repeats_within_one_folder(world):
    left, _, config, start = world
    first = save(picture(1), left / "a.png")
    second = save(picture(2), left / "b.png")
    (left / "sub").mkdir()
    shutil.copy(second, left / "sub/y.png")
    shutil.copy(first, left / "sub/z.png")
    save(picture(3), left / "burst.png")
    save(picture(4, (40, 60, 200)), left / "alone.png")
    save(picture(5, (40, 200, 60)), left / "pixels.png")
    save(picture(5, (40, 200, 60)), left / "sub/pixels.tif")
    service = start()
    gallery = config.galleries[0].id
    result = compare(service, 0.98, gallery, gallery)
    assert [[i["path"] for i in group["left"]] for group in result["groups"]] == [
        ["a.png", "sub/z.png", "b.png", "sub/y.png", "burst.png"],
        ["pixels.png", "sub/pixels.tif"],
    ]
    assert all(group["right"] == [] for group in result["groups"])
    items = result["groups"][0]["left"]
    # An image never counts as its own copy.
    assert items[0]["copies"] == [items[1]["id"]]
    assert items[1]["copies"] == [items[0]["id"]]
    assert items[4]["match"] == "similar" and items[4]["copies"] == []
    assert [i["match"] for i in result["groups"][1]["left"]] == ["pixels"] * 2
    request = [reference(items[1]) | {"keep": [reference(items[0])]}]
    assert service.trash(request)["trashed"] == [items[1]["id"]]
    assert first.exists() and not (left / "sub/z.png").exists()


def test_repeats_across_blocks(world, monkeypatch):
    left, _, config, start = world
    monkeypatch.setattr(duplicates, "BLOCK", 2)
    first = save(picture(1), left / "0.png")
    for index in range(1, 5):
        shutil.copy(first, left / f"{index}.png")
    gallery = config.galleries[0].id
    (group,) = compare(start(), 0.98, gallery, gallery)["groups"]
    assert [len(set(item["copies"])) for item in group["left"]] == [4] * 5
    assert [len(item["copies"]) for item in group["left"]] == [4] * 5


def srgb_profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def test_only_different_profiles_need_the_originals(world, monkeypatch):
    left, right, _, start = world
    save(picture(1), left / "a.png")
    save(picture(1), right / "same.png", compress_level=1)
    save(picture(1), right / "tagged.png", icc_profile=srgb_profile())
    service = start()
    compared, original = [], duplicates.same_pixels

    def record(first, second, check):
        compared.append(second.name)
        return original(first, second, check)

    monkeypatch.setattr(duplicates, "same_pixels", record)
    (group,) = compare(service)["groups"]
    assert [i["match"] for i in group["right"]] == ["pixels", "pixels"]
    assert compared == ["tagged.png"]


def test_equal_pixels_match_whatever_their_embeddings(world):
    left, right, _, start = world
    save(picture(1), left / "a.png")
    save(picture(1), right / "a.tif")
    service = start()
    vector = normalize(np.eye(768)[5]).astype("<f4").tobytes()
    key = "(SELECT content_id FROM images WHERE path='a.tif')"
    service.db.execute(f"UPDATE contents SET vector=? WHERE id={key}", (vector,))
    (group,) = compare(service)["groups"]
    assert group["left"][0]["match"] == "pixels" and group["left"][0]["score"] == 0


def test_undecodable_candidate_does_not_end_the_comparison(world, monkeypatch):
    left, right, _, start = world
    save(picture(1), left / "a.png")
    save(picture(1), right / "a.png", icc_profile=srgb_profile())
    service = start()

    def broken(*args):
        raise EOFError("truncated")

    monkeypatch.setattr(duplicates, "same_pixels", broken)
    assert compare(service)["groups"][0]["left"][0]["match"] == "similar"


def test_threshold_and_folder_choice(world):
    left, right, config, start = world
    save(picture(1, (200, 60, 40)), left / "trip/a.png")
    save(picture(2, (200, 110, 40)), left / "trip2/b.png")
    save(picture(1, (200, 60, 40)), right / "a.png")
    service = start()
    one, _ = config.galleries
    trip, trip2 = folder_id(one.id, "trip"), folder_id(one.id, "trip2")
    assert compare(service, 1.0, trip, trip2)["groups"] == []
    assert len(compare(service, 0.9, trip, trip2)["groups"]) == 1
    assert compare(service, 1.0)["groups"][0]["left"][0]["match"] == "file"
    for pair in ((one.id, trip), (trip, one.id)):
        with pytest.raises(ValueError, match="contain each other"):
            compare(service, 0.98, *pair)
    for threshold in (0.5, 1.1, True, None, "0.98", float("nan")):
        with pytest.raises(ValueError, match="Threshold"):
            compare(service, threshold)
    with pytest.raises(ValueError, match="Folder not found"):
        compare(service, 0.98, "missing", one.id)


def same_pixels(first, second):
    """Compare two files both ways: by stored hashes, and by their originals."""
    one, two = read_picture(first), read_picture(second)
    result = duplicates.same_pixels(first, second)
    if one.profile_hash == two.profile_hash:
        assert result == (
            one.pixel_hash is not None and one.pixel_hash == two.pixel_hash
        )
    return result


def test_pixel_equality_means_equal_drawings(tmp_path):
    base = picture(1)
    png = save(base, tmp_path / "a.png")

    def same(image, name, **options):
        return same_pixels(png, save(image, tmp_path / name, **options))

    assert same(base, "lossless.webp", lossless=True)
    assert same(base, "b.tif")
    assert same(base.convert("RGBA"), "alpha.png")
    exif = Image.Exif()
    exif[274] = 6
    turned = base.transpose(Image.Transpose.ROTATE_90)
    assert same(turned, "turned.png", exif=exif)
    assert not same(turned, "sideways.png")
    changed = base.copy()
    changed.putpixel((0, 0), (0, 0, 0))
    assert not same(changed, "one-pixel.png")
    assert not same(base, "lossy.jpg", quality=95)
    assert not same(base.resize((80, 60)), "large.png")
    assert not same(base, "frames.gif", save_all=True, append_images=[picture(2)])
    assert same(base, "srgb.png", icc_profile=srgb_profile())


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_clipped_modes_are_never_identical(tmp_path, dtype):
    values = (np.arange(1200).reshape(30, 40) + 300).astype(dtype)
    first = save(Image.fromarray(values), tmp_path / "a.tif")
    second = save(Image.fromarray(values + 50), tmp_path / "b.tif")
    assert not same_pixels(first, second)


def test_phone_pictures_compare_their_main_image(tmp_path):
    first = save(
        picture(1),
        tmp_path / "phone.jpg",
        format="MPO",
        save_all=True,
        append_images=[picture(2)],
    )
    with Image.open(first) as image:
        assert image.format == "MPO" and image.n_frames == 2
        plain = save(image.convert("RGB"), tmp_path / "plain.png")
    assert same_pixels(first, plain)
    assert not same_pixels(first, save(picture(2), tmp_path / "other.png"))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")
def test_high_bit_depth_avif_is_never_identical(tmp_path):
    source = save(picture(1, size=(64, 64)), tmp_path / "a.png")
    files = {}
    for name in ("yuv420p", "yuv420p10le"):
        files[name] = tmp_path / f"{name}.avif"
        command = f"ffmpeg -v error -i {source} -c:v libaom-av1 -still-picture 1"
        subprocess.run(
            [*command.split(), "-pix_fmt", name, str(files[name])], check=True
        )
    assert same_pixels(files["yuv420p"], files["yuv420p"])
    assert not same_pixels(files["yuv420p10le"], files["yuv420p10le"])


def test_deep_and_transparent_pixels(tmp_path):
    values = np.arange(40 * 30, dtype=np.uint16).reshape(30, 40) * 50
    deep = save(Image.fromarray(values), tmp_path / "deep.png")
    copy = save(Image.fromarray(values), tmp_path / "copy.tif")
    shallow = save(
        Image.fromarray((values >> 8).astype(np.uint8)), tmp_path / "shallow.png"
    )
    low = save(Image.fromarray(values ^ 1), tmp_path / "low-bits.png")
    assert same_pixels(deep, copy)
    assert not same_pixels(deep, shallow)
    assert not same_pixels(deep, low)
    clear = np.zeros((30, 40, 4), dtype=np.uint8)
    hidden = clear.copy()
    hidden[..., :3] = 90
    visible = hidden.copy()
    visible[0, 0, 3] = 255
    files = [
        save(Image.fromarray(data), tmp_path / f"clear{n}.png")
        for n, data in enumerate((clear, hidden, visible))
    ]
    assert same_pixels(files[0], files[1])
    assert not same_pixels(files[0], files[2])


# Trash


@pytest.fixture
def pair(world):
    left, right, config, start = world
    file = save(picture(1), left / "a.png")
    shutil.copy(file, right / "a.png")
    service = start()
    group = compare(service)["groups"][0]
    first, second = (reference(group[side][0]) for side in ("left", "right"))
    return service, left / "a.png", right / "a.png", first, second


def test_trash_removes_file_and_records_without_rescan(pair, tmp_path):
    service, kept, removed, first, second = pair
    result = service.trash([second | {"keep": [first]}])
    assert result == {"trashed": [second["id"]], "failed": []}
    assert kept.exists() and not removed.exists()
    assert len(list((tmp_path / "bin").iterdir())) == 1
    gallery = service.config.galleries[1].id
    assert service.get_images(gallery, 1, 10)["total"] == 0
    assert service.get_groups(gallery) == []
    assert service.search({"galleryId": gallery, "query": "red"})["total"] == 0
    assert compare(service)["groups"] == []


def test_trash_refuses_when_the_kept_copy_is_gone_changed_or_leaving(pair):
    service, kept, removed, first, second = pair
    request = [second | {"keep": [first]}]
    both = [first | {"keep": [second]}, second | {"keep": [first]}]
    assert service.trash(both)["trashed"] == []
    data = kept.read_bytes()
    kept.write_bytes(data + b"0")
    assert "copy to keep" in service.trash(request)["failed"][0]["message"]
    kept.unlink()
    assert "copy to keep" in service.trash(request)["failed"][0]["message"]
    assert removed.exists()
    # An empty list states that no copy needs to remain.
    assert service.trash([second | {"keep": []}])["trashed"] == [second["id"]]


def test_trash_refuses_changed_files_and_symlinks(pair, tmp_path):
    service, kept, removed, first, second = pair
    os.utime(removed, ns=(1, 1))
    result = service.trash(
        [second | {"keep": [first]}, {"id": "x", "hash": "x", "keep": []}]
    )
    assert [f["message"] for f in result["failed"]] == [
        "File changed since it was indexed; rescan",
        "Image not found; compare again",
    ]
    removed.unlink()
    removed.symlink_to(kept)
    assert service.trash([second | {"keep": [first]}])["trashed"] == []
    assert kept.exists() and removed.is_symlink()


def test_failed_trash_keeps_file_and_record(pair, monkeypatch):
    service, _, removed, first, second = pair

    def broken(path):
        raise PermissionError("no trash on this drive")

    monkeypatch.setattr(duplicates.trash, "__defaults__", (broken,))
    result = service.trash([second | {"keep": [first]}])
    assert result["failed"][0]["message"] == "no trash on this drive"
    assert removed.exists() and service.get_image(second["id"])


def test_hard_linked_copies_can_be_trashed(pair):
    service, kept, removed, first, second = pair
    removed.unlink()
    os.link(kept, removed)
    service.rescan()
    # Hard links are two names, so removing one leaves the other.
    assert service.trash([second | {"keep": [first]}])["trashed"] == [second["id"]]
    assert kept.exists()


@pytest.mark.parametrize("replaced", ["kept", "removed"])
def test_trash_refuses_results_from_before_a_rescan(pair, replaced):
    service, kept, removed, first, second = pair
    save(picture(8, (20, 200, 20)), kept if replaced == "kept" else removed)
    service.rescan()
    # Both files match the current index, but are no longer copies.
    result = service.trash([second | {"keep": [first]}])
    assert result["trashed"] == [] and removed.exists()
    message = "copy to keep" if replaced == "kept" else "since it was compared"
    assert message in result["failed"][0]["message"]


# Index cleanup


def test_cleanup_forgets_closed_galleries_and_unused_data(world, tmp_path):
    left, right, config, start = world
    save(picture(1), left / "a.png")
    shutil.copy(left / "a.png", right / "shared.png")
    save(picture(2), right / "own.png")
    save(picture(3), left / "gone.png")
    start().close()
    (left / "gone.png").unlink()
    alone = Config(config.galleries[:1], config.storage)
    service = start(alone)
    # Opening fewer galleries hides the others without losing their records.
    with pytest.raises(ValueError, match="not found"):
        service.get_folders(config.galleries[1].id)
    leftover = config.storage / "videos/prepare-interrupted"
    leftover.mkdir(parents=True)
    (leftover / "000.jpg").write_bytes(b"x" * 1000)

    def thumbnails():
        return service.db.execute("SELECT count(*) FROM thumbnails").fetchone()[0]

    summary = service.index_summary()
    assert [(g["name"], g["count"]) for g in summary["galleries"]] == [("Right", 2)]
    assert 0 < summary["galleries"][0]["bytes"] < summary["unusedBytes"] + 10000
    assert summary["unusedBytes"] > 1000
    with pytest.raises(ValueError, match="open gallery"):
        service.clean_up([config.galleries[0].id])
    assert service.clean_up([])["galleries"] == summary["galleries"]
    assert thumbnails() == 2 and not leftover.exists()
    after = service.clean_up([config.galleries[1].id])
    assert after == {"galleries": [], "shared": [], "unusedBytes": 0}
    assert thumbnails() == 1
    assert (right / "own.png").exists() and (right / "shared.png").exists()
    item = service.get_images(config.galleries[0].id, 1, 1)["items"][0]
    assert service.thumbnail(item["id"])


def test_cleanup_reports_data_shared_by_closed_galleries(world, tmp_path):
    left, right, config, start = world
    save(picture(1), left / "a.png")
    shutil.copy(left / "a.png", right / "a.png")
    start().close()
    other = tmp_path / "other"
    other.mkdir()
    service = start(Config((Gallery(other, "Other"),), config.storage))
    summary = service.index_summary()
    assert [g["bytes"] for g in summary["galleries"]] == [0, 0]
    ids = [gallery.id for gallery in config.galleries]
    (shared,) = summary["shared"]
    assert shared["galleryIds"] == sorted(ids) and shared["bytes"] > 0
    one = service.clean_up(ids[:1])
    assert [g["bytes"] for g in one["galleries"]] == [shared["bytes"]]
    assert one["shared"] == []


# HTTP


def test_duplicate_endpoints(world):
    left, right, config, _ = world
    save(picture(1), left / "a.png")
    shutil.copy(left / "a.png", right / "a.png")
    app = create_app(config, FakeEmbedder)
    with TestClient(app, base_url="http://localhost:3000") as client:

        def wait():
            deadline = time.monotonic() + 10
            while client.get("/api/status").json()["busy"]:
                assert time.monotonic() < deadline
                time.sleep(0.02)

        wait()
        one, two = client.get("/api/galleries").json()
        assert (one["name"], one["count"], one["status"]) == ("Left", 1, "ready")
        body = dict(leftFolderId=one["id"], rightFolderId=two["id"], threshold=0.98)
        group = client.post("/api/duplicates", json=body).json()["groups"][0]
        target, keep = (reference(group[side][0]) for side in ("right", "left"))
        for bad in ({}, body | {"leftFolderId": {}}):
            assert client.post("/api/duplicates", json=bad).status_code == 400
        for items in (None, [], ["x"], [target], [target | {"keep": [keep["id"]]}]):
            assert client.post("/api/trash", json={"items": items}).status_code == 400
        request = {"items": [target | {"keep": [keep]}]}
        foreign = client.post(
            "/api/trash", json=request, headers={"origin": "http://evil.example"}
        )
        assert foreign.status_code == 403 and (right / "a.png").exists()
        assert client.post("/api/trash", json=request).json()["trashed"] == [
            target["id"]
        ]
        assert client.get("/api/index").json()["galleries"] == []
        assert client.post("/api/index/cleanup", json={}).status_code == 400
        cleaned = client.post("/api/index/cleanup", json={"galleryIds": []})
        assert cleaned.json()["unusedBytes"] == 0
        for bad in ({"galleryId": "x"}, {"confirmEmpty": True}):
            assert client.post("/api/rescan", json=bad).status_code in (400, 404)
        rescan = client.post("/api/rescan", json={"galleryId": two["id"]})
        assert rescan.status_code == 202
        wait()


def test_reopening_the_database_keeps_unopened_galleries(world):
    left, _, config, start = world
    save(picture(1), left / "a.png")
    start().close()
    db = open_database(Config(config.galleries[1:], config.storage))
    try:
        assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 1
    finally:
        db.close()

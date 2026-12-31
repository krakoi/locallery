# Index photos

Status: approved. Decision record: [ADR 0001](../docs/adr/0001-streaming-index-pipeline.md).

**Trigger:** the app starts, or the user requests a scan.
**Checkpoints:** the re-index notice (below) and the existing confirmations for empty and removed galleries. A normal scan has none.

As today, browsing and search become available when the scan finishes.

## Steps

![Indexing workflow in four phases: before the scan, photos, videos, finish](index-photos.svg)

Bounded in-memory queues (standard `queue.Queue`) connect the steps. A full queue makes the step before it wait.

1. **Reader (1 thread).** Hashes new or changed files. The folders are walked just before, because progress and the check for empty galleries need the complete list. The reader starts with an in-memory copy of the known paths, sizes, modification times and content hashes, so it never queries the database while running. One reader, because parallel reads are slower on a hard disk.
2. **Preparation (`preparation_workers` threads).** Decodes the original into an uncompressed bitmap, at most 1,280 px on the long side: oriented, sRGB, on white, resized as today. From it come the model's inputs and the thumbnail. The full-resolution pixels are hashed before resizing (see Duplicates). Only the inputs, thumbnail and pixel hash travel on, not the bitmap. If the file's size or modification time changed since the reader hashed it, it is recorded as an error for the next scan to redo.
3. **Embedding (1 thread, GPU).** Embeds photos in batches. A batch that runs out of GPU memory is split, as today.
4. **Saver (1 thread).** The only writer during a scan. Stores record, embedding and thumbnail in one transaction every 32 photos, and whatever is left at the end.

Queue limits: 64 files before preparation, 32 photos before embedding (about 250 MB, at 7.8 MB per prepared photo), 256 photos before saving (about 6 MB). They absorb uneven moments, such as a slow disk write or a run of large photos.

**Copies:** the reader sends each content hash through the pipeline once. For further copies it sends the saver a note. The saver holds the note until that content is saved, or records the same error if it failed.

**Errors:** a file that cannot be read or decoded is recorded with its error, and the scan continues. An unexpected error in any thread stops all of them and is shown as today.

**Stopping (Ctrl+C):** every wait checks the stop flag at least every 0.1 s. Photos that already have embeddings are saved; the rest are redone by the next scan. A power cut can lose the last few transactions but not damage the index.

**After the scan:** the vector index and discovery groups are rebuilt as today, then the database is compacted if needed.

**Videos** are a separate phase after all photos, using the same reader, embedding and saver threads. Each video is embedded on its own, but the steps overlap: while the GPU works on one video, one thread already extracts the frames of the next. Up to 4 prepared videos wait; their frames are on disk, about 4 MB per video. Sampled frames remain JPEG files made by cjpegli; only the poster becomes a thumbnail in SQLite. cjpegli becomes optional, needed only for videos, like FFmpeg.

**Extracting frames:** today FFmpeg starts once per frame, which takes about ten times longer than embedding the video. For videos up to 2 minutes, one FFmpeg pass extracts all frames instead. Longer videos keep the jumps to each frame, because a full pass would decode and read the whole file, but with 4 frames at once. Check the 2-minute limit on real videos from the hard disk. The frames need not be the same ones as today, but the times given to the model must be those of the frames actually extracted.

## Model

- `google/embeddinggemma-2` at revision `914f7f89142e33e77833254d9c9b90c3cef7303b`, fixed in the code.
- It sees uncompressed pixels, never a compressed preview. Search with a photo plus text prepares the original again, and shows a clear error when the original cannot be reached.
- Precision is chosen automatically: bfloat16 on compatible NVIDIA cards, otherwise float32.
- The vision layers are compiled where possible; otherwise the normal model is used.
- Remove the settings `embedding.model`, `embedding.revision` and `embedding.dtype`. Existing config files contain them, so ignore them with a log message instead of failing. `embedding.device`, `cache_dir` and `batch_size` stay.

## Thumbnails

- AVIF, at most 640 px on the long side, never enlarged. A bitmap whose long side is 1,280 px is halved with a 2×2 average; others are resized with bicubic.
- Encoder: SVT-AV1-HDR through a small C bridge, in memory: tune 3, CRF 40, preset 10, one thread. Fallback: Pillow, quality 45, speed 10. Pillow also encodes images with a side under 16 px, because SVT-AV1-HDR corrupts memory on tiny ones.
- `install.sh` checks for Git, a C compiler, CMake and NASM. When all are present, it checks out the submodule at its recorded commit and builds the library and the bridge with native processor settings. If something is missing or the build fails, it says so and continues.
- At startup the app tries one tiny encode in a separate process, because a native build copied to an older processor would crash the app. It logs which encoder is in use. Changing the encoder never causes a re-index.

## Database

- `contents`: integer id, unique file hash, pixel hash and colour profile hash (both may be empty), original width and height, embedding, media type, and for videos duration, frame manifest and sampling settings. Replaces `assets`.
- `thumbnails`: content id and AVIF bytes. A separate table with an integer key, so photos indexed together sit together on disk.
- `images` points to a content id. Galleries, folders and groups stay as they are.
- One **index version** (`FORMAT` in `db.py`), raised by developers when the stored format, model, image preparation or embedding calculation changes. It replaces the computed fingerprint. Graphics card, PyTorch version, compilation, GPU or CPU, and precision are ignored.
- Video sampling settings belong to the user, so they stay outside the index version: changing them redoes only the videos, as today.
- Compact after a cleanup or scan when at least 25% of the file and 100 MB are unused. Skip it, with a log message, when the disk lacks room for a second copy.

## Re-index notice

- Shown when an existing index has another version, before the model loads or a scan starts. A new library never sees it.
- It says that everything must be indexed again, that the old index will be deleted, and that the user's photos are not touched. It names galleries that cannot be reached: their records are deleted too, and they are indexed when a later scan finds them again.
- One button: "OK, I understand". Nothing is deleted before the click; a user who does not want it leaves the page. The terminal also says that the app is waiting.
- After the click, delete `library.sqlite` with its `-wal` and `-shm` files, `previews/` and `videos/`, then start fresh. Leftovers from an interrupted deletion are removed when a new database is created. There is no partial re-index.

## App changes

- The large view shows the thumbnail until the original has loaded, and keeps it when the original cannot be reached. It shows the original's dimensions instead of the preview's.
- The server converts originals that browsers cannot show (TIFF) to JPEG for the large view. "Open original" still sends the file itself.
- The Duplicates page opens originals in the same large view.
- Thumbnails and originals are sent with `Cache-Control: no-store`, so browsers do not write them to disk.

## Duplicates

The three levels stay:

1. **Identical file:** same file hash.
2. **Identical pixels:** same pixel hash and same colour profile. No originals are read, and the embedding score does not matter.
3. **Similar:** embedding score at or above the threshold.

Both hashes are 128-bit XXH3, from the `xxhash` package (a new dependency). They only need to tell different content apart, not resist deliberate collisions.

The pixel hash covers the picture at full resolution as displayed, together with its size and bit depth: rotated, converted to RGB, or RGBA when any pixel is not opaque. Pixels that are fully transparent count as equal whatever colour they hide. 16-bit grayscale is hashed in 16 bits. Pictures that Pillow cannot decode without losing precision, and animations, get no pixel hash and are never called identical, as today.

Two pictures with different colour profiles can still look the same. For those pairs only, with the same dimensions and an embedding score of at least 0.999, compare the converted originals as today.

A decoder update can change pixel hashes slightly. Then an identical pair may appear as similar until it is indexed again, but different pictures are never called identical. The checks before moving a file to the Trash stay.

The file hash stays in the reader: it finds copies before they are decoded, and keeps a hard disk reading one file at a time.

## Embedding check (development only)

- A command embeds about 8 images from `test/media` and a few texts with the normal model in float32, and compares them with embeddings saved in the repository. It fails when any match is below 0.999. Then find out why; if the change is intended, raise the index version and save new reference embeddings.
- A GitHub Action runs it on the CPU, only for pull requests that touch the embedding or image preparation code, `pyproject.toml`, `uv.lock` or the reference embeddings. It caches the model (1.5 GB, public, no account needed).

## Documentation

- `AGENTS.md`: replace the rules on one service thread for all database and inference work, the shared 1,280 px preview cache, cjpegli and fingerprints. Add the embedding check.
- `README.md`: requirements, settings, storage, the check command and what was verified.

## Done when

- The existing tests pass, with new ones for: copies whose first file fails, stopping at each step, errors in each thread, both encoders and the fallback, equal pixels in different file formats, rotations, transparency and colour profiles, the notice with an unreachable gallery, old settings in a config file, and compaction.
- Embeddings match the current uncompressed reference at 0.999 or better.
- Indexing photos with the index on the same hard disk is at least as fast as before (10.5–10.8 photos/s).
- The interface is checked in a real browser, including video seeking and moving back and forth in the grid with `no-store`.

## Measured

10,000 files of 17 KB on the photo hard disk, cold file data:

| Loading 60 thumbnails      | Files  | SQLite |
| -------------------------- | ------ | ------ |
| Folder page                | 304 ms | 19 ms  |
| Search results (scattered) | 454 ms | 411 ms |

Writing: files 21 s; SQLite 19 s in batches of 4, 14 s in batches of 32.

Extracting 32 frames from a 40-second test video (videos in memory, without disk reads or JPEG encoding):

|                                | One FFmpeg per frame | 4 frames at once | Single pass |
| ------------------------------ | -------------------- | ---------------- | ----------- |
| 1080p, one keyframe per second | 9.9 s                | 2.7 s            | 0.7 s       |
| 1080p, few keyframes           | 14.3 s               | 4.3 s            | 1.7 s       |
| 4K, one keyframe per second    | 15.6 s               | 4.7 s            | 2.1 s       |

Embedding the 32 frames took 1.6 s.

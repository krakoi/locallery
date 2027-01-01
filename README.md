<h1 align="center">
  <img src="src/frontend/assets/locallery.svg" alt="" width="64" height="64" />
  <br />
  Locallery
</h1>

<p align="center">
  <strong>Find the moments you remember, in the photos and videos you already have.</strong>
  <br />
  Search your local library with a few words, find similar images, and rediscover old favorites.
  <br />
  Your media stays on your machine, and your original files stay untouched unless you move duplicates to the Trash.
</p>

<p align="center">
  <a href="#getting-started">Get started</a> ·
  <a href="#features">Features</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#development">Development</a>
</p>

![Locallery showing cat search results in the gallery](docs/screenshots/search-cat.png)

<p align="center"><sub>A search for “cat” in a sample library, with search strictness set to Strict.</sub></p>

## Features

- **Search in your own words.** Describe what you’re looking for and adjust the strictness to narrow the results.
- **Find more like a favorite.** Choose **Find similar** on an image, then refine your search with text.
- **Rediscover your library.** Explore automatically grouped photos and videos in **Discover**.
- **Keep your folders.** Browse everything together or search a folder and its subfolders.
- **Open several galleries.** Keep separate folders apart, each with its own search, Discover, and history.
- **Find duplicates.** Look within one folder or compare two side by side, and move the copies you don’t need to the Trash.
- **Enjoy photos and videos together.** View images, play videos, and open the original files.
- **Pick up where you left off.** Revisit your latest 50 searches, saved in your browser.
- **Keep it local.** Search runs on your machine using [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2). Your index and thumbnails stay local too.

Locallery scans on startup or when you request a scan, reusing unchanged files and duplicate content. Searches return up to 500 ranked matches; the strictness slider filters those results.

## Getting started

### 1. Install the essentials

Have these tools installed and available on your `PATH`:

| Tool                                                          | What it’s for                                         |
| ------------------------------------------------------------- | ----------------------------------------------------- |
| [Bun](https://bun.sh/docs/installation)                       | Runs the app’s launch scripts and builds the gallery. |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Sets up Python and backend dependencies.              |

For video indexing, also install [FFmpeg](https://ffmpeg.org/download.html) (both `ffmpeg` and `ffprobe`, version 5.1 or later) and [cjpegli](https://github.com/google/jpegli).

For faster and slightly better thumbnails, have Git, a C compiler, [CMake](https://cmake.org/download/) and [NASM](https://www.nasm.us/) installed: the installer then builds [SVT-AV1-HDR](https://github.com/juliobbv-p/SVT-AV1-HDR) for your processor. Without them, Pillow creates the thumbnails. The terminal shows which one is in use.

Development and testing use Linux. uv selects Python 3.12.

### 2. Install and launch

From the repository:

```sh
./install.sh
bun run start
```

The installer sets up the dependencies and builds the gallery. It selects a suggested PyTorch build for your machine: CUDA for a detected NVIDIA GPU, or CPU otherwise.

### 3. Choose your library

On first launch, enter your album folder or press Enter to use the current directory. Open [localhost:3000](http://127.0.0.1:3000) to see your library.

The first run downloads the search model if needed. Indexing progress appears in the browser and terminal; browsing and search become available when indexing finishes.

To choose a folder directly:

```sh
bun run start --library /path/to/photos
```

To open several folders as separate galleries, repeat `--library`. To open one _alongside_ your configured galleries for a single run, use `--add-library`:

```sh
bun run start --add-library /mnt/usb/photos
```

> Locallery is intended for one person on localhost. It has no built-in authentication, so if you set `server.host` to make it reachable from your network, anyone there can browse your media and move files to the Trash. Requests from other websites are rejected; open it by IP address, `localhost`, or the exact name set as `server.host`.

<details>
<summary><strong>CPU and GPU installation options</strong></summary>

The installer prompts for a PyTorch build, defaulting to CUDA when an NVIDIA GPU is detected and CPU otherwise. Without an interactive terminal it uses the detected default. Use `./install.sh --cpu` or `./install.sh --cuda` to choose explicitly or switch an existing installation.

CUDA installs use the CUDA 12.8 PyTorch wheels and need a working NVIDIA driver. The installed environment is reused by start, dev, and benchmark commands; `device: auto` chooses the runtime device.

</details>

<details>
<summary><strong>How your library folder is remembered</strong></summary>

Choosing another folder saves its absolute path in `.locallery/config.yaml`; accepting the current directory does not create a config file. If the working directory already contains `.locallery`, or `library.path` is set in the global config, the prompt is skipped: the app uses the local setting, then the global one, then the current directory. Without an interactive terminal, it defaults to the current directory.

</details>

<details>
<summary><strong>Launch from another directory</strong></summary>

After installing dependencies:

```sh
cd /path/to/photos
/absolute/path/to/locallery/run.sh
```

`run.sh` rebuilds the frontend and starts the backend. To use an existing build:

```sh
/absolute/path/to/locallery/.venv/bin/python -m locallery
```

</details>

## Configuration

Global defaults are created at `~/.locallery/config.yml` on first start. Optional overrides go in `<working-directory>/.locallery/config.yaml`; `config.yml` also works, but `config.yaml` takes precedence. The folder prompt saves only the selected library path; other overrides can be added manually. Restart after changing settings.

For example, to keep using another album folder and skip video indexing:

```yaml
library:
  path: /path/to/photos
video:
  enabled: false
```

To open several galleries, list them instead of `path`. A name is optional:

```yaml
library:
  galleries:
    - path: /photos/family
      name: Family
    - path: /mnt/backup
```

A local `library` section replaces the global one. One gallery cannot be inside another. `--library` overrides the configured galleries for that run and `--add-library` adds to them; neither changes the config. Relative library paths resolve against the working directory. Data always goes in `<working-directory>/.locallery/data`, even when the album is elsewhere. `LOCALLERY_HOME` overrides the global config directory.

<details>
<summary><strong>Default settings</strong></summary>

```yaml
server:
  host: 127.0.0.1
  port: 3000
embedding:
  device: auto
  cache_dir: null
  batch_size: auto
indexing:
  preparation_workers: 2
video:
  enabled: true
  fps: 1
  max_frames: 32
  overflow_strategy: uniform
  add_timestamps: true
```

</details>

<details>
<summary><strong>Advanced model and indexing settings</strong></summary>

| Setting                        | Behavior                                                                                                                                                                                             |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `embedding.device`             | `auto` uses CUDA when available, otherwise CPU. Also accepts `cpu`, `cuda`, `cuda:N`, or `mps`.                                                                                                      |
| `embedding.cache_dir`          | `null` uses Hugging Face's default cache and its environment overrides. Relative paths resolve against the **source repository**: `./models` means `<repo>/models`. Absolute paths and `~` work too. |
| `embedding.batch_size`         | `auto` uses 4 images on CUDA and 1 on CPU/MPS. Accepts an integer from 1–64.                                                                                                                         |
| `indexing.preparation_workers` | Number of threads that decode photos and prepare thumbnails and model inputs, from 1–16.                                                                                                             |

The model and its version are fixed, and precision is chosen automatically: bfloat16 on compatible NVIDIA cards, otherwise float32. The former settings `embedding.model`, `embedding.revision` and `embedding.dtype` are ignored with a message. A complete cached model loads without contacting Hugging Face; missing files are downloaded. Changing `cache_dir` does not move existing downloads.

Larger batches and more workers use more memory and are not always faster. Failed batches are split to isolate bad files; device out-of-memory errors reduce the batch size for the rest of the scan. None of these settings affects stored embeddings. On CUDA, the model's vision layers are compiled when first used. That takes some seconds, mostly the first time on a machine.

</details>

## Finding duplicates

Open **Duplicates** and choose where to look. **One folder** finds images repeated within a folder. **Two folders** compares folders from the same or different galleries, with one column for each. Subfolders are included; videos are not compared. Matching images appear in groups:

| Label                | Meaning                                                                                      |
| -------------------- | -------------------------------------------------------------------------------------------- |
| **Identical file**   | Every byte is the same, including metadata.                                                  |
| **Identical pixels** | The full-resolution pictures are the same as drawn. Metadata such as date or GPS may differ. |
| **Very similar**     | The search embeddings are close. It may be an edited copy, or just the next shot of a burst. |

Within a group, the parts of the paths that all images share are faded, so the differences stand out. Click a path to copy the full path of its folder.

The similarity slider only affects **Very similar** matches; identical ones always appear. The default of 0.98 finds light recompression. Lower values find more resized or heavily compressed copies, but also more look-alikes.

With two folders, each column’s button steps through **Select identical**, **Select all**, and **Select none**. With one folder, the first step is **Select extra copies**, which leaves the first listed image of each identical set unselected. **Move to Trash** asks for confirmation and warns you when no copy would remain. Just before moving a file, Locallery checks that it hasn’t changed since the comparison, and that the copy you kept still exists unchanged. Files are never deleted permanently: if the system Trash can’t take one, it stays where it is.

## Media and storage

**Images:** JPEG, PNG, WebP, AVIF, first-frame GIF, and first-page TIFF.

**Videos:** MP4, M4V, MOV, MKV, WebM, AVI, MPEG/MPG, MTS/M2TS, and 3GP. Indexing depends on FFmpeg codec support; playback depends on the browser. Originals are not transcoded.

<details>
<summary><strong>How indexing and storage work</strong></summary>

![Indexing workflow in four phases: before the scan, photos, videos, finish](workflows/index-photos.svg)

SQLite stores metadata, embeddings and thumbnails; only sampled video frames are separate files. The model sees each photo uncompressed, at up to 1,280 pixels. Thumbnails are AVIF images of at most 640 pixels, never enlarged. The large view shows the thumbnail until the original has loaded, and keeps it if the original cannot be reached. TIFF originals are converted to JPEG for viewing. Browsers are told not to write thumbnails or originals to disk.

Symlinks and `.locallery` directories are skipped. Files and folders whose names are not valid UTF-8 are listed as scan errors and left out until renamed. Unreadable color profiles are ignored, and 16-bit grayscale is scaled to 8 bits.

Scans detect changes by path, size, and modification time, then hash new or changed files to reuse duplicate content. Results are saved in groups of 32 as scanning proceeds, and when you stop with Ctrl+C. Removed files are reconciled after a complete traversal; interrupted scans retry remaining work on the next launch. There is no file watcher or periodic scan.

All galleries share one index in `.locallery/data`, so identical files are embedded once. Galleries you don’t open in a run keep their records. If a gallery’s folder can’t be read, or suddenly has no media (such as an unmounted drive), its records are kept and it is marked unavailable until the folder returns or you confirm it is empty. Trash folders are not indexed.

Rescanning covers the current gallery. It removes records of deleted files but keeps their thumbnails and embeddings for reuse. **Clean up index** in the sidebar removes this unused data, and lets you forget galleries that are not open. It never touches your media. The index file is compacted once at least a quarter of it and 100 MB are unused.

When a new version of Locallery needs a different index, it tells you so and waits. After you confirm, it deletes the old index and indexes everything again. Galleries that are offline at that moment are indexed when a later scan finds them. Reasons and alternatives are recorded in [ADR 0001](docs/adr/0001-streaming-index-pipeline.md), details in the [workflow description](workflows/index-photos.md).

</details>

<details>
<summary><strong>How video search works</strong></summary>

Each video gets one embedding from sampled visual frames; audio is not indexed. The default samples at 1 FPS, keeping at most 32 frames spread across the clip. `overflow_strategy: truncate` keeps the opening frames instead. Timestamps are passed to the official processor.

`video.fps` accepts values greater than 0 and up to 60; `max_frames` accepts 1–48. A short event may fall between samples, and search returns whole videos, not matching timestamps. The model is told when each frame was really shown, to within half a frame. Variable-frame-rate files and samples past the end can give fewer frames. Where a keyframe lies close to a wanted time, that keyframe is used, because it can be decoded alone. Other frames are decoded exactly.

Video indexing can be slow. With `video.enabled: false`, existing indexed videos remain available, but new or changed videos wait until scanning is enabled again.

</details>

## Development

```sh
bun run dev       # Backend reload and Vite frontend
bun run lint      # ESLint and Ruff
bun run check     # Svelte and TypeScript
bun run test      # Backend, search-history, and UI component tests
bun run build
bun run format    # Prettier and Ruff
bun run check:embeddings   # Compare the real model with saved embeddings
```

The backend is Python/FastAPI with SQLite and USearch. The frontend is Svelte/TypeScript. Shared API types are in `src/shared/types.ts`. Backend tests use injected embedders and do not download model weights; video tests require FFmpeg and cjpegli. Startup tests verify that prompted folder selections survive a restart and that defaults and CLI overrides do not create a local config.

The photo-album and magnifying-glass icon is shared by the sidebar and browser favicon in `src/frontend/assets/locallery.svg`. Icon integration passed `bun run check` and `bun run build`; browser appearance was visually checked in 1200 × 900 search screenshots, including the cat-search preview above.

`test/media` is a small CC0 photo and video library for manual checks; sources are in `test/media/CREDITS.md`.

For a check with the actual model and a small library:

```sh
.venv/bin/python scripts/smoke-model.py /path/to/photos
```

This scans the library, tries sample queries, and checks an unchanged rescan. Derived data goes in `.test-artifacts/python-real-model` under the working directory.

Run `bun run check:embeddings` after changing the model, image preparation, or their dependencies; a GitHub Action also runs it for such pull requests. It embeds eight images and three texts on the CPU and compares them with `test/reference-embeddings.npz`. A match below 0.999 means that existing indexes no longer fit new searches. Find out why; if the change is intended, raise `FORMAT` in `backend/locallery/db.py` and save new references with `--save`.

To rebuild only the thumbnail encoder, run `scripts/build-encoder.sh`.

<details>
<summary><strong>Run indexing and search benchmarks</strong></summary>

```sh
bun run benchmark 500000
bun run benchmark:indexing /path/to/photos --limit 64 --verify
```

The first measures synthetic vector indexing and search. The second compares preparation workers 1/2/4 and image batches 1/2/4/8 using separate caches, excluding model loading and warmup from indexing time. `--verify` compares batched and individual embeddings of the first 32 photos. Run it from outside the source collection; reports and trial caches go in `.benchmark-results`.

For CUDA:

```sh
.venv/bin/python -m locallery.benchmark_indexing /path/to/photos --device cuda --verify
```

</details>

<details>
<summary><strong>Verification and known limitations</strong></summary>

Gallery and duplicate tests cover separate and unavailable galleries, matching, pixel comparison, Trash safeguards, and index cleanup, using fake embedders and a fake Trash. The Duplicates page (one and two folders), gallery switching, an empty gallery, index cleanup, and moving files to the real Trash on Linux were also checked in a browser with the actual model on CUDA (bfloat16), using about 20 small files. Large comparisons and other operating systems have not been checked. Animations, high-bit-depth AVIF, and images with 16 or more bits per colour channel are never labelled **Identical pixels**, because they cannot be compared in full (16-bit grayscale can).

For the ten sample photos, similarity to a copy was 0.991–0.999 at JPEG quality 90, 0.949–0.994 at quality 80, and 0.973–0.998 at half size. In an earlier test, different frames of one video scored 0.970–0.996, so similarity alone cannot tell copies from bursts.

Backend tests use fake embedders. They cover copies and their failures, errors and stopping at each indexing step, both thumbnail encoders and the fallback, equal pixels across formats, rotations, transparency and color profiles, the re-index notice, compaction, settings of older versions, non-UTF-8 names, 16-bit grayscale, unusual videos, request origins, and Ctrl+C.

With the actual model, embeddings from the compiled bfloat16 model on an RTX 5060 Ti matched float32 at 0.9998 or better for the sample images, and float32 on the CPU matched float32 on the GPU at 1.000000. The re-index notice, large view (TIFF, transparent and missing originals), video seeking, refining a search by photo, and the Duplicates page were checked in Chromium. Firefox and Safari, MPS inference and other operating systems have not been checked. Installer checks use fake dependency commands; the encoder build itself was run on Linux with GCC.

With an RTX 5060 Ti, a Ryzen 9 5950X and 8 workers, 140 real photos (mostly 13 MP) indexed at 15.9 images/s from a cold 5,400 rpm hard drive that also held the index. The previous version reached 10.5–10.8. Reading from the drive is now the limit. Using keyframes cut the time to sample a 40-second 4K, 60 fps HEVC clip from 59 to 4 seconds, measured while another scan was running. For 11 real 1080p videos, embeddings from keyframes matched those from exact frames at 0.976 or better. Search uses approximate ranking above 10,000 eligible files; retrieval quality on very large real libraries remains unverified.

</details>

## License and model attribution

Locallery is licensed under [MIT](LICENSE).

[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) is developed by Google DeepMind and released under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Model weights are downloaded separately and are not included in this repository.

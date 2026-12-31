---
status: accepted
---

# Index photos through a staged pipeline that stores everything once, at the end

Indexing was slow on hard disks, kept large JPEG previews as separate files, and embedded those compressed previews instead of the photos. We now stream files through four steps joined by bounded in-memory queues (reader, preparation, embedding, saver). The model sees uncompressed pixels, and the last step stores the record, embedding and a small AVIF thumbnail together in SQLite. The details are in the [workflow spec](../../workflows/index-photos.md).

![Indexing workflow](../../workflows/index-photos.svg)

## Considered options

- **Embed the preview, as before.** JPEG at quality 90 moved embeddings by 0.016 on average, more than any other factor we measured. Separating the two also lets the preview be small.
- **Several file readers.** Slower than one on a hard disk, which seeks between files.
- **Thumbnails as files.** Loading a folder page of 60 took 304 ms as files and 19 ms from SQLite on a hard disk. At about 17 KB each they suit a database; the former 220 KB previews did not.
- **Pillow as the only AVIF encoder.** Simpler, and nearly as good. We prefer SVT-AV1-HDR for its speed and cleaner edges, and fall back to Pillow where it was not built.
- **A fingerprint computed from the environment.** It forced a full re-index after every Transformers update. Graphics cards, PyTorch versions, compilation and precision change embeddings by about 0.0001, which does not affect results.
- **SHA-256 for file and pixel hashes.** XXH3 is ten times faster, and these hashes need no protection against deliberate collisions.

## Consequences

- One index version number, raised by developers, decides when an index is out of date. A pull request that touches the model or its dependencies must pass the embedding check, or raise that number.
- An outdated index is deleted and rebuilt completely, after the user acknowledges it. There are no migrations.
- Re-embedding always reads the originals again, about 45 minutes for 38,600 photos on a hard disk.
- SQLite now has one writer thread during a scan, and inference runs on its own thread. This replaces the rule that one thread owns both.
- Identical pictures are found by a stored hash of their full-resolution pixels, without opening the originals.
- The large view needs the original; when it cannot be reached, only the thumbnail remains.

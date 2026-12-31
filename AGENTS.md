# Locallery

Read README.md before changing configuration, indexing, model loading, or launch behavior.

- Keep source media read-only, with one exception: a confirmed selection on the Duplicates page may move files to the system Trash. Never delete permanently, and recheck the file and its surviving copy first. Bootstrap global defaults in ~/.locallery/config.yml, optional overrides in <cwd>/.locallery/config.yml, and data in <cwd>/.locallery/data. Skip symlinks and every .locallery directory.
- Python owns the API, SQLite, USearch, and direct Transformers inference. Serialize database and inference work on the service worker. Preserve the wire contracts in src/shared/types.ts. All galleries share one index: every folder, image, and group record names its gallery, and paths are relative to the gallery root. Bump `FORMAT` in db.py when records change; they are rebuilt from content-addressed assets.
- Use the official EmbeddingGemma 2 processor and projected, mask-aware mean pooling in float32. Allow float32/bfloat16 inference; reject float16. Fingerprint checkpoint, implementation, and preprocessing changes.
- Use installed cjpegli for oriented, sRGB, white-backed JPEG previews capped at 1,280 pixels; image previews and inference share the cache. Video samples use the same JPEG pipeline; choose indices through the official video processor, retain timing metadata, and disable repeated sampling during inference. Keep original playback read-only with byte-range support.
- Preserve descendant search scope and exclude similar-image references. Keep search and discovery per gallery and scans limited to startup/manual requests; indexing may block gallery functions.
- Keep records of galleries that are closed, unreadable, or suddenly empty until the user confirms their removal. Reject overlapping galleries.
- Embeddings only propose duplicates; label a match identical only after comparing hashes or full-resolution pixels.
- Svelte uses modern runes and keyed lists. ESLint/Prettier cover TypeScript; Ruff covers Python.
- Validate backend changes with the injected-embedder Python tests; validate frontend/tooling with type checks and a production build. For UI changes, also follow `.agents/skills/verify-ui/SKILL.md` to check the running app in a real browser. Real semantic relevance requires the actual checkpoint. Record actual verification and limitations in README.md.

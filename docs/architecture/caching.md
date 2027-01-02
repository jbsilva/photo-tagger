---
icon: lucide/database
---

# Caching and locking

Two optional artifacts make repeated runs faster and safer: a SQLite cache that skips redundant
model calls, and a cross-platform lock that stops two runs from racing on the same folder. Both are
opt-in and controlled by a single flag each. A third one, the [scan cache](#the-scan-cache), is
always on and remembers which metadata your photos carry.

## Caching

[`cache.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cache.py) provides
`InferenceCache`, a SQLite database opened in WAL (write-ahead logging) mode. Enable it with
`--cache-file PATH`. If the file does not exist, photo-tagger creates it. A cache hit skips the
model call, so reruns on an unchanged folder are fast and free. The one exception is
`--repair-language` (see [below](#what-the-key-leaves-out)).

This page is the full description of the cache. Other pages give a short summary and link here.

### Cache key

Each entry is keyed by two parts:

| Part             | What it is                                                                                     |
| ---------------- | ---------------------------------------------------------------------------------------------- |
| Image-data hash  | ExifTool's `ImageDataHash` over the image stream only, or a hash of the whole file as fallback |
| Namespace digest | The model name, plus a digest of the user prompt, the output language, and the image settings  |

The image-data hash deliberately ignores metadata. ExifTool hashes only the image stream, not the
EXIF/XMP/IPTC blocks around it. So writing keywords, a title, or a description into a photo does not
change the key. That is what makes the cache survive `--embed-in-photo`. The first run tags the file
and stores the result. A later run over the same folder still hits the cache, even though the bytes
of the file changed. It is read in the same ExifTool call that already collects existing metadata,
so a hit costs no extra subprocess. For a format that ExifTool cannot hash that way, photo-tagger
uses a BLAKE2b digest of the whole file. For those files, embedding metadata does change the key. If
the file cannot be read for the hash, the photo runs without the cache.

`build_cache_namespace()` makes the namespace from these inputs:

- The model name.
- The user prompt. This includes `--prompt-file`, `--hint`, and the term list of `--vocabulary`,
    because all three go into the prompt.
- `--output-language`.
- `--temperature` and `--frequency-penalty`.
- `--no-thinking`, when it is on.
- `--jpeg-dimensions` and `--jpeg-quality`.

When the photo and all of these inputs stay the same, the run reuses the cached result. Change any
of them, and the run writes fresh entries. The old ones are never looked up again.

### Videos

A video's answer is keyed by the hash of what the model sees: `video-sheet:` and a BLAKE2b digest of
the sheet's JPEG. With `--video-layout frames`, the digest covers the word `frames` and each frame's
length and JPEG bytes instead, so the two layouts of one clip never share an answer. The images hold
every sheet setting (`--video-frames`, `--video-sheet-size`, `--video-layout`, `--jpeg-quality`), so
a change to one of them changes the key. Videos use a namespace of their own, built by
`build_video_cache_namespace()`. It holds the same inputs as the photo namespace, but not
`--jpeg-dimensions` or `--jpeg-quality`. The first does not shape a sheet, so a change to it keeps
every video answer. The second changes the sheet's bytes, so it changes the key through the sheet
and not through the namespace.

The sheet's hash needs the sheet, and the sheet needs about 27 decoded frames. That is slow for
hundreds of 4K clips on a NAS. So the cache has a second table, `video_sheet`, that maps a
fingerprint of the video file to its sheet key, the frame times, and the clip length. The
fingerprint hashes the file size, the first and last 64 KB, the header (codec, length, size,
rotation, mirror), the sheet settings, and `SHEET_VERSION`. A rerun that finds the fingerprint, and
an answer under its sheet key, replays with no decode. A miss decodes, looks up the sheet key, and
records the fingerprint. A tool that rewrites the index of the file misses the fingerprint but still
hits the sheet key, so it costs a decode, not a model call. The table holds no answer, so it has no
namespace, and its rows age out with the cache's retention.

### What the key leaves out

- `--max-tokens`, on purpose. The cap can only stop an answer: an answer that reaches it fails
    validation and never goes into the cache. So you can raise or lower the cap (for example, to get
    out of a model that repeats itself) and keep your cache.
- The system prompt. It ships with the code and changes only with a photo-tagger upgrade.
- The context of each photo: its existing keywords, location, GPS, and camera EXIF. The prompt gets
    them after the namespace is made. So a photo whose keywords changed, but whose pixels did not,
    still replays the old answer.
- The repair setting. A cached answer that mixes writing systems is checked again on each replay.
    With `--repair-language`, photo-tagger sends it to the model again, and a fixed answer replaces
    it in the cache. A repair that comes back mixed again sets the row's `repair_tried` column, so
    later replays do not pay for it again. A new answer for the row clears the column. See
    [mixed-language output](../usage/cli-reference.md#mixed-language-output).

### Lookup flow

```mermaid
flowchart TD
    A[Read metadata + ImageDataHash via ExifTool] --> B{Hash available?}
    B -->|Yes| C[Use ImageDataHash]
    B -->|No, unsupported format| D[BLAKE2b of whole file]
    C --> E[Combine with namespace digest]
    D --> E
    E --> F{Key in cache?}
    F -->|Hit| G[Reuse stored metadata, skip model call]
    F -->|Miss| H[Run AI call, then store result]
```

### Managing the cache

When the cache opens, photo-tagger deletes the entries that were written more than 180 days ago.
Every change of settings starts a new namespace, so without this the file would only grow.

The cache file is safe to delete at any time. The next run repopulates it. Deleting it costs you
only the model calls it skips, and never touches any metadata already written to your photos. When
you switch models, you do not need to clear the cache, because changing the model or the prompt
already produces a different namespace digest. Stale entries are never looked up again.

!!! tip "Combine `--cache-file` across reruns"

    Point every run at the same `--cache-file` to get the most out of it. A first pass tags the folder
    and fills the cache. A later rerun, for example after adding a few new photos or bumping up
    `--workers`, reuses the stored results for every unchanged image. It only calls the model for new or
    changed photos.

## The scan cache

Two features ask what every photo of a library carries: the **Tagged** column of the desktop app,
and the vocabulary build, in the app and on the command line. ExifTool needs minutes to answer for a
large library. So
[`metadata/scan_cache.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/metadata/scan_cache.py)
keeps each answer in `$XDG_STATE_HOME/photo-tagger/scan-cache.sqlite`, or in
`~/.local/state/photo-tagger/scan-cache.sqlite`. Each feature reuses what the other one read.

An entry holds the path of the photo, its keywords, and which of the four fields it has (title,
description, keywords, and copyright). It is valid while the size, the modification time, and the
change time of the photo and of its sidecar stay the same. A sidecar that appears or goes makes it
invalid too. A file that changed less than three seconds ago, or that ExifTool could not read in
full, is not stored.

Windows gives no change time. So if a tool on Windows edits the metadata and keeps both the size and
the modification time of the file, the entry stays valid. Delete the cache file in that case.

Nothing that writes to a photo uses this cache. A save, `--skip-tagged`, and the prompt always read
the file itself.

photo-tagger deletes the entry of a photo that no scan has met for 180 days. The file stays on your
computer, and you can delete it at any time: the next scan reads the photos again.

## Locking

[`locking.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/locking.py)
provides `FileLock`, a thin wrapper over the `filelock` library that works on Linux, macOS, and
Windows. Enable it with `--lock-file PATH`, for `tag` and for `watch`. `tag` holds the lock for the
whole run, and `watch` holds it for as long as it watches.

The lock is exclusive and non-blocking. photo-tagger calls `acquire(timeout=0)`. If another
photo-tagger process already holds the lock, the call raises `LockHeldError` and refuses to start
instead of waiting. This guarantees that two runs cannot race on the same folder and write
conflicting metadata at the same time.

```bash
# Point both runs at the same lock file; the second one refuses to start.
photo-tagger -i ~/Photos --lock-file ~/Photos/.photo-tagger.lock
```

!!! warning "Use one lock file per folder"

    The lock guards whatever you choose to protect, not the input path automatically. Always use the
    same `--lock-file` for runs that touch the same folder. Otherwise, two runs with different lock
    files will not see each other and can still overlap.

## Related pages

- [Processing pipeline](pipeline.md) shows where the cache lookup sits in `_process_photo()`. The
    lock is taken before that, when the command starts.
- [CLI reference](../usage/cli-reference.md) lists `--cache-file` and `--lock-file` with their
    defaults.

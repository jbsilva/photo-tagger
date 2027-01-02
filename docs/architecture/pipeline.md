---
icon: lucide/workflow
---

# Processing pipeline

The pipeline turns a list of input paths into written metadata. It runs in two stages. First,
[`discovery.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/discovery.py)
resolves and filters the batch. Then
[`pipeline/`](https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/pipeline) processes
each surviving photo through the model and on to ExifTool.

## Input resolution and filtering

Before any photo touches the model, the batch is built up and then narrowed by a chain of filters.
Each step preserves input order and removes work, so the model only ever sees files that passed
every gate.

```mermaid
flowchart LR
    A[--input paths] --> B[resolve_image_batch]
    B --> C[apply_skip_file<br>--skip-from]
    C --> D[apply_date_filter<br>--newer-than / --older-than]
    D --> E[apply_skip_tagged<br>--skip-tagged]
    E --> F[final image batch]
```

`resolve_image_batch()` expands the `-i/--input` paths into a flat list of files. Directories are
walked and matched against `--ext/--extensions` (case-insensitive, so `--ext cr3` also matches
`IMG.CR3`). `-r/--recursive` controls whether subdirectories are included. Explicit files are kept
as is. The extension filter does not apply to them. Duplicates are removed. If the extension list is
empty, no inputs were given, or nothing matched, the function raises a `DiscoveryError` and the CLI
exits with code 1.

The resolved list then passes through three optional filters, in this order:

| Step                | Flag                            | What it removes                          |
| ------------------- | ------------------------------- | ---------------------------------------- |
| `apply_skip_file`   | `--skip-from PATH`              | Files whose name or full path is listed. |
| `apply_date_filter` | `--newer-than` / `--older-than` | Files whose mtime is outside the window. |
| `apply_skip_tagged` | `--skip-tagged`                 | Files that already have keywords/title.  |

The skip list is newline-delimited. Blank lines and lines starting with `#` are ignored. The date
filter compares each file's modification time, not EXIF capture time, because reading EXIF off every
file costs an extra ExifTool pass. Bounds are exclusive: `--newer-than` drops files on or before the
instant, and `--older-than` drops files on or after it. `--skip-tagged` reads all the files (and
their sidecars) in one batched ExifTool call via `find_tagged_images()`. See
[Metadata and keywords](metadata.md) for what counts as "tagged".

!!! tip

    Pair `--append-to-skip-file run.txt` on one run with `--skip-from run.txt` on the next. The appender
    records the full path of every successfully tagged photo as work progresses, so a re-run after a
    crash skips finished photos without redoing them.

## Per-photo steps

`run_batch()` orchestrates the run, and `_process_photo()` does the work for a single image. Every
photo goes through the same ordered steps inside a managed ExifTool helper.

```mermaid
flowchart TD
    A[read_image_context] --> B[build_contextual_prompt]
    B --> C{cache lookup}
    C -->|hit| G[merge_keywords]
    C -->|miss| D[prepare_image_for_agent]
    D --> E[analyze_image_with_ai]
    E --> F[cache store]
    F --> G
    G --> H[write_metadata]
```

1. `read_image_context` does a single ExifTool read of the photo's existing keywords, location, GPS,
    and camera EXIF. It returns an `ImageContext`.
2. `build_contextual_prompt` appends that context, such as existing keywords, location tags, GPS,
    and camera info, to the user prompt. The model can then reuse and extend what is already there.
3. If `--cache-file` is set, cache lookup runs. The key is a hash of the image data (ExifTool's
    `ImageDataHash`, which ignores metadata) plus a namespace: the model name and a digest of the
    user prompt, the output language, and the sampling and image settings. The context from step 2
    is not in the key. A hit replays the stored result and skips the model call. Cache I/O failures
    are logged at warning level and treated as a miss, never raised. A corrupt SQLite file degrades
    to "no cache" instead of aborting the photo. See [Caching and locking](caching.md).
4. `prepare_image_for_agent` loads the image on a miss (rawpy for RAW, Pillow otherwise) and applies
    EXIF orientation. It flattens alpha to white, resizes to `--jpeg-dimensions`, and JPEG-encodes
    the bytes at `--jpeg-quality`.
5. `analyze_image_with_ai` sends those bytes to the model with the sampling settings and returns a
    validated `InferenceResult` (title, description, keywords, token usage, seconds). On a miss the
    result is written back to the cache. See [AI providers](ai-providers.md).
6. The vocabulary snap (only with `--vocabulary`) rewrites each generated keyword to the catalog's
    own spelling and hierarchy. A keyword that the catalog lacks goes under its nearest parent
    there, or is dropped under `--vocabulary-strict`. The snap runs before the cap, so the cap
    counts keywords that will actually be written. See
    [`vocabulary.py`](../usage/cli-reference.md#controlled-vocabulary).
7. `merge_keywords` merges the model's keywords with the existing ones. With `--preserve-keywords`
    (the default), the existing keywords form the base. With `--overwrite-keywords`, the base is
    empty. `--max-keywords` caps how many AI keywords are kept before merging.
8. `write_metadata` writes the merged keywords, title, and description through ExifTool. By default
    it writes an XMP sidecar. `--embed-in-photo` writes into the file instead. `--sidecar-mode raw`
    writes one of each per file type (`use_sidecar_for` decides per photo). `--sidecar-override`
    wins over the mode for one extension (`plan_writes` checks it first). `--no-write-title` and
    `--no-write-description` suppress those fields. See [Metadata and keywords](metadata.md). The
    write is recorded in the run's undo journal, which is what `photo-tagger undo` reads back.

With `--dry-run`, steps 1 through 7 still run: the model is queried and the cache is consulted. Step
8 is replaced by a log line that previews the proposed metadata. Nothing is written.

## Videos

A video goes through the same steps as a photo. Only what the model sees differs, behind the
`PixelSource` seam (in `pipeline/types.py`). `VideoPixels` in `pipeline/pixels.py` builds the
contact sheet with `prepare_video_for_agent()` (in `video/prepare.py`):

1. `video/decode.py` reads the header and decodes single frames by time: a keyframe seek first, and
    an exact seek to the frame on screen when the keyframes are too far apart. HLG and PQ frames
    are tone-mapped to BT.709 (`video/tonemap.py`).
2. `video/sampling.py` splits the clip into equal parts and keeps the sharpest exposed frame of each
    part. It drops a frame that looks almost the same as the one before (`video/quality.py`).
3. `video/sheet.py` lays the frames out in a grid with gray gutters and encodes one JPEG. With
    `--video-layout frames`, each frame is a JPEG of its own instead.

The prompt opens with a line that gives the frame count, the clip length, and the order of the
frames. A video has its own system prompt, on a second agent that the `Analyzer` builds only when a
batch holds a video. The metadata read uses the QuickTime tags (camera, dates, GPS, and keywords).
The write never goes into the video. A new sidecar is `NAME.EXT.xmp`. An existing `NAME.xmp` that no
other media file shares is updated where it is. `discovery.py` leaves out the MOV clip of an iPhone
Live Photo (`find_live_photo_videos` in `metadata/scan.py`). In session mode,
`metadata/capture_times.py` puts a clip's QuickTime time on the clock of the photos.

## RAW+JPEG pairs

A camera set to RAW+JPEG saves each frame twice, for example as `IMG_0001.NEF` and `IMG_0001.JPG`.
Before the first pass, `raw_jpeg_pairs` (in `pipeline/pairs.py`) finds the RAW and the JPEG in one
folder with the same name, compared without case. It keeps a pair only when both files have the same
capture time: a camera's `IMG_1234.CR3` and a phone's `IMG_1234.JPG` can share a folder. The
`Analyzer` then analyzes the RAW from the JPEG's pixels, under the JPEG's cache key. The metadata
read, the prompt's context, and the write stay the RAW's own. The second file of the pair replays
the first file's answer from the cache, or waits for it in flight. It waits for a replay too: with
`--repair-language`, the pair pays for one repair of a cached answer. A run without `--cache-file`
opens an in-memory cache for this, as it does for copies. `--no-pair-raw-jpeg` turns the pairing
off.

`watch` often sees the JPEG settle a poll before its RAW. It keeps one cache for all its batches,
and one `EarlierPhotos`, which `run_batch` gets as `earlier`. When a photo has its answer, the
`Analyzer` adds the file whose pixels the answer is cached under: the photo, or the file it was
analyzed from. A later photo of the shot pairs with that file, RAW or JPEG, and replays the answer.
It can be the other file of the pair, a file that failed and comes again, or a second RAW (a DNG
made from the first). While a shot has no answer, its files pair as in any other batch.
`EarlierPhotos` keeps the latest file of each name, since a camera that starts its numbers again
gives a name to a second shot. It forgets the oldest file past 10,000.

The GUI's Generate pairs files the same way. It analyzes one photo at a time, so it puts each RAW
right after its JPEG (`jpegs_first`). On a refresh, the RAW then replays the answer its JPEG just
got instead of asking again. The GUI's watch lends each batch its `EarlierPhotos` and its in-memory
cache (`WatchMemory` in `gui_state/runs.py`), as the CLI's watch does. A new model, prompt, or
vocabulary starts a new cache.

## Session mode

With `--session-gap MINUTES`, the batch is grouped into shoots by capture time, and the write is
deferred. As a result, a whole session can agree on its keywords before any of it lands on disk.

```mermaid
flowchart TD
    A[plan_sessions] --> B{Per session}
    B --> C[Analyze every photo]
    C --> D[build_session_vocabulary]
    D --> E[Snap each photo onto it]
    E --> F[Write the session]
    F --> B
```

Steps 1 to 6 above run as usual. Then, instead of the merge and the write (steps 7 and 8), each
photo's analysis is held in a `PendingWrite`. Once the session's last photo is analyzed, its own
output becomes a `Vocabulary` (majority spelling, majority hierarchy). Every held analysis is then
snapped onto it (except the terms of a `--vocabulary` file, which step 6 has placed), merged with
the existing keywords, and the session is written in one burst. The signals that must follow a real
write (the `--append-to-skip-file` callback and the per-photo `ImageOutcome`) fire from that burst
rather than from the analysis.

Sessions run in sequence. The photos inside a session still use the thread pool. A write that fails
in the burst is final rather than retried, because the model work is already done and harmonized: an
ExifTool failure there is a filesystem problem, not one a second inference clears. Analysis failures
are retried as usual. The retry pass applies the session's vocabulary, so a recovered photo lands on
the same terms as the rest of its shoot. A session that failed whole has no vocabulary yet, so the
retry pass analyzes, harmonizes, and writes it as a session again.

## Retry pass

`run_batch()` runs two passes. Photos that fail the first pass are collected and retried once in a
second pass. The second pass waits 5 seconds before it starts, because a busy or restarting server
often recovers in that time. A photo that failed with HTTP 401, 403, or 422 (a wrong credential, or
a request the server refuses as malformed) is not retried, because waiting cannot fix it. A 400 or
404 is retried, because a local server sends them while a model loads. If `write_metadata` returns
false, or if any step raises, the photo "fails". First-pass failures are logged as
`file_queued_for_retry`. If the retry also fails, the photo is logged as `file_failed_after_retry`
and listed in the final summary. When a photo is truly done, whether by first-pass success or any
retry-pass outcome, the progress bar advances. This stops a flaky file that recovers on retry from
making the bar overshoot. `on_image_result` waits in the same way, so a photo that recovers has one
report, not a failed one and a good one. If the run stops before the retry pass gets to a photo, its
first failure is reported at the end.

The two-pass structure is separate from the model's own `--retries`. When the model output fails
schema validation, those retries happen inside a single `analyze_image_with_ai` call. The pipeline's
retry pass re-runs the whole photo once more after the first pass finishes.

## Callbacks

`run_batch()` does not write any artifacts itself. It streams per-image outcomes and final totals
through optional callbacks that the CLI wires up. Each callback is invoked defensively: a callback
that raises is logged and swallowed so it cannot abort the batch.

| Callback          | Wired to                                                   | Fires                                          |
| ----------------- | ---------------------------------------------------------- | ---------------------------------------------- |
| `on_image_result` | NDJSON emitter (`--json`) and/or CSV writer (`--csv-file`) | Once per photo, with the `ImageOutcome`.       |
| `on_success`      | skip-list appender (`--append-to-skip-file`)               | Once per successful photo, never on a dry run. |
| `on_complete`     | summary writer (`--summary-file`)                          | Once at the end, with the `BatchTotals`.       |

The NDJSON emitter writes one JSON line per photo to stdout (file, status, `from_cache`, `retry`,
title, description, keywords, token counts, seconds, `foreign_terms`). Logs and the progress bar
stay on stderr, so stdout pipes cleanly into `jq`. The CSV writer
([`csv_report.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/csv_report.py))
streams the same per-photo `ImageOutcome` into a spreadsheet-friendly row. It adds the read EXIF and
the keywords already on the file. Each row is flushed right away, so an interrupted run still leaves
a valid file. When both `--json` and `--csv-file` are set, the CLI fans the single `on_image_result`
hook out to both. The skip-list appender is built by `make_skip_list_appender()` and appends each
success to the skip file. It deduplicates under a lock, so concurrent workers never produce
interleaved or duplicate lines. The summary writer serializes the run totals (success and failure
counts, failed files, token usage, wall time) to the `--summary-file` as JSON.

## Graceful interruption

A `KeyboardInterrupt` (Ctrl-C) is handled rather than crashing the run. The current pass stops,
every photo that was still pending is marked failed, and the retry pass is skipped. `run_batch()`
still builds the `BatchTotals` and fires `on_complete`, so the summary file reflects what actually
finished. `failed_files` lists the photos left undone, for a resume, and `not_reached` says how many
of them did not fail. The log and telemetry count only the others as failed. Then it raises
`BatchError`, even if every photo was done. In serial mode the interrupt lands cleanly between
photos. In concurrent mode it cancels queued futures and stops accepting new work. Workers already
in flight cannot be interrupted from outside, so this is a best-effort quick stop rather than an
instant abort. A second Ctrl-C during that wait changes nothing: the photos in flight are still
finished and counted. The terminal sends the Ctrl-C to ExifTool too, and ExifTool exits. So a photo
that was in the middle of an ExifTool read or write fails, and the run counts it as failed.

A reader of `--json` that goes away ends the run the same way, with `output_closed` set in the
totals. `emit_outcome()` meets the closed pipe, notes it on the `BatchContext`, and the pass stops
before the next photo. The photos in flight are finished and counted, and so is the shoot in flight
with `--session-gap`. The CLI then exits with status 0, as `show --json | head` does.

## Concurrency

`-w/--workers` controls how many photos run at once, and it changes how ExifTool is driven.

=== "workers=1 (default)"

    The batch runs serially in the calling thread. It reuses a single long-lived `ExifToolHelper`. Every
    metadata read and write goes through one long-running `exiftool` subprocess (`-stay_open`), which
    avoids the cost of spawning a process per photo.

=== "workers>1"

    The batch runs on one `ThreadPoolExecutor`, which serves every pass: the first pass, each session of
    `--session-gap`, and the retry pass. Each thread has an `ExifToolHelper` of its own. The thread
    opens it on first use and keeps it from photo to photo, and the batch closes them all when it ends.
    When the calling thread writes a session or runs a pass of one photo, it takes a helper from the
    same place.

The reason for the split is that pyexiftool's `-stay_open` pipe is a single stdin/stdout channel per
helper and is not safe to share across threads. A batch therefore runs at most one ExifTool process
per worker, plus one for the calling thread.

!!! note

    More workers does not always mean a faster run. The model server is usually the real bottleneck, so
    concurrency mostly helps overlap ExifTool and image-decoding work with inference. Raising
    `--workers` past what your model server can serve in parallel just queues requests.

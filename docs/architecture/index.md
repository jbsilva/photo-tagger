---
icon: lucide/network
---

# Architecture

photo-tagger turns a set of input paths into Lightroom-compatible metadata. It sends each photo to a
vision-language model: a local one, a self-hosted one, or any OpenAI-compatible service. Then it
writes the result back as an XMP sidecar (the default) or embeds it in the image file.

We split the work into small, focused modules. As a result, you can test and understand each part on
its own: discovery, prompting, inference, caching, keyword merging, and metadata writing. This
section explains how those pieces fit together. The pages below go module by module. This overview
shows the high-level flow and a map of every module under `src/photo_tagger/`.

## High-level flow

The orchestrator resolves a batch of images. Then it sends each photo through the same sequence of
steps. A cache hit skips the model call, which is the slowest step.

```mermaid
flowchart TD
    A[Input paths] --> B[Discovery and filters]
    B --> C{Per photo}
    C --> D[Read existing metadata]
    D --> E[Build prompt]
    E --> F{Cache lookup}
    F -->|hit| K[Merge keywords]
    F -->|miss| G[Prepare JPEG]
    G --> H[Model inference]
    H --> K
    K --> L[Write XMP sidecar or embed]
    L --> M[Run summary]
```

The per-photo steps run inside `run_batch()`. `run_batch()` retries each failed photo once, in a
second pass. The final run summary reports the success and failure counts, the token usage, and the
wall time.

## Modules

Each module under `src/photo_tagger/` owns one part of the flow. The module names link to the source
on `main`. Table cells cannot hard-wrap, so the link targets live in the reference block below.

| Module                                  | Responsibility                                                                                                                                                                                                                                                                                                                                         |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`cli/`][cli]                           | The cyclopts CLI frontend (`app.py`, `options.py`, `run.py`, `reports.py`, `telemetry.py`, and one module per command: `tag`, `watch`, `fields`, `vocabulary`, `undo`).                                                                                                                                                                                |
| [`main.py`][main]                       | The old entry point `photo_tagger.main:main`, a shim over `cli` that keeps existing launchers (such as the conda-forge recipe) working.                                                                                                                                                                                                                |
| [`settings.py`][settings]               | The cyclopts-free settings schema shared by the CLI and the GUI: the option dataclasses, `load_defaults`, and mappers into pipeline, pacing, copyright, and vocabulary types.                                                                                                                                                                          |
| [`gui/`][gui]                           | The optional PySide6 desktop frontend (`photo-tagger gui`), a review-before-write window. Its workers reuse the core `analyze_photo()` and `build_vocabulary()` pipelines, while batch saves reuse one ExifTool process. The CLI imports the package lazily. We exclude it from coverage and from the static analyzers.                                |
| [`gui_state/`][gui_state]               | The GUI's Qt-free logic, one module per part of the window: per-photo state (`items`), saving, selection and filters, the folder tree, keyword views, the settings file, and telemetry usage tracking (`usage.py`). Its unit tests run without a display or PySide6.                                                                                   |
| [`config.py`][config]                   | Defaults, provider base URLs and keys, tag names, and the system and user prompts.                                                                                                                                                                                                                                                                     |
| [`config_file.py`][config_file]         | The TOML loader: `find_config_file`, `load_config`, `apply_overrides`.                                                                                                                                                                                                                                                                                 |
| [`i18n.py`][i18n]                       | The translations of the window and the language it starts in (`PHOTO_TAGGER_LANG`, then the locale).                                                                                                                                                                                                                                                   |
| [`programs.py`][programs]               | Finds every helper program (ExifTool too) by absolute path, never in the current folder.                                                                                                                                                                                                                                                               |
| [`providers.py`][providers]             | The backend registry. A `ProviderBackend` (Strategy) for each backend bundles its listing URL, listing parser, and provider factory. Every backend reuses one copy of the shared HTTP plumbing. The module also hosts the `openai` backend.                                                                                                            |
| [`discovery.py`][discovery]             | `resolve_image_batch()` expands the inputs and filters them by extension. `apply_skip_file`, `apply_date_filter`, and `apply_skip_tagged` narrow the batch.                                                                                                                                                                                            |
| [`image_io.py`][image_io]               | `prepare_image_for_agent()` loads the image (rawpy for RAW, Pillow otherwise) and fixes its orientation. Then it flattens alpha to white, resizes the image, and JPEG-encodes the bytes that go to the model.                                                                                                                                          |
| [`deflate_dng.py`][deflate_dng]         | `open_deflate_dng()` decodes the DNG files that LibRaw rejects: integer samples under Deflate compression, as the Insta360 X6 writes them. `image_io.py` calls it when rawpy fails on a DNG. It bins the Bayer data and applies the levels, the white balance, the color matrix, and the baseline exposure. Remove it when LibRaw decodes these files. |
| [`ai.py`][ai]                           | `create_agent()` builds a pydantic-ai Agent over an OpenAI-compatible model and makes sure that the model exists. `analyze_image_with_ai()` runs the agent and returns an `InferenceResult`.                                                                                                                                                           |
| [`models.py`][models]                   | `GeneratedMetadata` (it caps the title length, the description length, and the keyword count), `InferenceResult`, and `KeywordSet` (the typed keyword value object).                                                                                                                                                                                   |
| [`prompt_context.py`][prompt_context]   | The prompt's metadata section: what the photo already carries (location, camera, capture date, keywords), as text for the model. Pure.                                                                                                                                                                                                                 |
| [`script_guard.py`][script_guard]       | Flags generated text that mixes writing systems. Pure: it reads the main script from the text itself.                                                                                                                                                                                                                                                  |
| [`language_repair.py`][language_repair] | `--repair-language`: asks the model again when an answer mixes writing systems, once for both frontends, and returns a `RepairStatus`.                                                                                                                                                                                                                 |
| [`keywords.py`][keywords]               | `parse_hierarchical_keyword()` converts the leaf-first form to the root-to-leaf pipe form that Lightroom uses. `merge_keywords()` merges keywords, removes duplicates (the comparison is case-insensitive), and keeps the hierarchy.                                                                                                                   |
| [`diagnostics.py`][diagnostics]         | The checks behind `photo-tagger doctor`: ExifTool on PATH and provider/model reachability. Each check returns a `CheckResult`.                                                                                                                                                                                                                         |
| [`metadata/`][metadata]                 | ExifTool reads, scans, diff-aware writes, pure payload/IPTC codec (`codec.py`), write target planning (`write_plan.py`), capture times of photos and videos on one clock (`capture_times.py`), and the per-run undo journal (`undo.py`).                                                                                                               |
| [`fields.py`][fields]                   | The copyright and credit fields a run writes (`ExtraFields`), and `--set`.                                                                                                                                                                                                                                                                             |
| [`templates.py`][templates]             | The template language of a notice: chains of tags with quoted fallbacks. Pure.                                                                                                                                                                                                                                                                         |
| [`cache.py`][cache]                     | `InferenceCache`, a SQLite database (WAL mode). Its key is the image content hash plus a namespace digest. A cache hit skips the model call.                                                                                                                                                                                                           |
| [`locking.py`][locking]                 | `FileLock` wraps the filelock library for a cross-platform, non-blocking exclusive lock.                                                                                                                                                                                                                                                               |
| [`atomic.py`][atomic]                   | `write_text_atomic()` writes a report, state, or config file through a temp file and a rename, so a reader never sees half a file.                                                                                                                                                                                                                     |
| [`pipeline/`][pipeline]                 | `analyze_photo()` (shared by CLI and GUI, in `analysis.py`) and `run_batch()` (in `batch.py`): serial or concurrent processing, retries, and streaming callbacks.                                                                                                                                                                                      |
| [`failures.py`][failures]               | Why a photo failed: a coarse bucket and the exception name, for the CLI, the GUI, and telemetry alike.                                                                                                                                                                                                                                                 |
| [`pacing.py`][pacing]                   | The pacer that rests a run between work windows (`--duty`, `--battery-floor`), and the battery reading it uses.                                                                                                                                                                                                                                        |
| [`notify.py`][notify]                   | The desktop notification and sound when a batch ends (`--notify`), through what the OS already ships.                                                                                                                                                                                                                                                  |
| [`observability.py`][observability]     | Opt-in OpenTelemetry tracing of the model calls (`--otel`).                                                                                                                                                                                                                                                                                            |
| [`csv_report.py`][csv_report]           | `ReportRow` plus the streaming `CsvReportWriter` (CLI `--csv-file`) and the batch `write_report` (GUI export). Both write one spreadsheet row per photo, and both frontends share the column schema.                                                                                                                                                   |
| [`progress.py`][progress]               | It shows a rich progress bar on stderr. If stderr is not a TTY, it does nothing.                                                                                                                                                                                                                                                                       |
| [`logging_setup.py`][logging_setup]     | The loguru configuration: a console sink to stderr (so that the NDJSON on stdout stays clean) and a rotating, compressed file sink.                                                                                                                                                                                                                    |
| [`vocabulary/`][vocabulary]             | Controlled vocabulary matching (`matcher.py`, with the match keys in `keys.py` and the file reader in `keyword_file.py`), library census and trimming (`build.py`), optional model organization (`organize.py`), and shoot harmonization (`sessions.py`).                                                                                              |
| [`video/`][video]                       | Optional video tagging (the `video` extra): turns a video into one contact sheet of frames for the model, tone-mapping HDR frames (`tonemap.py`). `fingerprint.py` lets a rerun find a video's answer with no decode. Only this package imports PyAV, lazily. `support.py` says whether PyAV loads and what its FFmpeg decodes.                        |
| [`watch.py`][watch]                     | The polling folder watcher behind `photo-tagger watch`. It yields each batch of new photos after they stop changing.                                                                                                                                                                                                                                   |
| [`errors.py`][errors]                   | `PhotoTaggerError` (base), `ProviderError`, `DiscoveryError`, `BatchError`, `ObservabilityError`, `FieldError`, `ConfigFileError`, `VideoSupportError`. `VocabularyError` and `UndoError` share the base in `vocabulary/keyword_file.py` and `metadata/undo.py`.                                                                                       |
| [`telemetry/`][telemetry]               | Anonymous usage beacons (`__init__.py`), pure event dataclasses (`events.py`), consent logic (`consent.py`), install state (`state.py`), privacy reducers (`facts.py`), and cached hardware probing (`hardware.py`).                                                                                                                                   |

!!! note

    Serial runs (`--workers 1`) reuse one long-lived ExifTool process (`-stay_open`). In a concurrent
    run, each worker thread keeps one of its own for the whole batch, because pyexiftool's pipe is not
    thread-safe.

## Frontends

The CLI and the GUI are two frontends over the same building blocks. But they use these blocks at
different levels, because they have different goals.

The CLI ([`cli/run.py`][cli_run]) drives the batch through `run_batch()`. This function is the
boundary between the pipeline and a UI, and it does not depend on any UI. `run_batch()` takes a
`ProcessingOptions` bundle and reports back only through callbacks:

- `on_image_result` streams one `ImageOutcome` for each photo, as the photo finishes. A photo that
    fails is finished after its retry.
- `progress` ticks once for each completed file.
- `on_complete` delivers the final `BatchTotals`.

The `--json` mode of the CLI turns each `ImageOutcome` into one NDJSON line on stdout. No pipeline
code knows what is on the other end of those callbacks. As a result, a TUI or a web service can
drive a batch the same way.

The GUI ([`gui/`][gui]) is a review-before-write app. For this reason, it does not use
`run_batch()`, which generates and writes in a single pass. Instead, it reuses the lower-level
building blocks directly. A background `QThread` worker calls `analyze_photo()` once per photo, the
same function that `run_batch()` calls, and emits a `Proposal`. The user reviews and edits each
proposal.

The window saves only after that review, unless the user turned on **Save After Generating** or a
watch that saves. The UI thread first resolves what to write (a `SaveJob` per photo), and merges the
keywords there. A worker thread then writes each job through `write_photo()`, the same call that
`run_batch()` and `photo-tagger set` make. A batch save reuses one ExifTool process for all its
photos.

Both workers reach the UI thread only through Qt signals. As a result, the pipeline and the building
blocks stay free of any Qt dependency. The Qt-free parts of the GUI live in the
[`gui_state`][gui_state] package, so this logic stays testable without a display.

## Detail pages

- [Processing pipeline](pipeline.md): how `run_batch()` orders the per-photo steps, handles serial
    versus concurrent execution, retries failures, and streams outcomes.
- [AI providers](ai-providers.md): the backend registry (Ollama, LM Studio, llama.cpp, OpenAI),
    agent construction, the model check, and schema-validation retries.
- [Metadata and keywords](metadata.md): how photo-tagger reads the existing context, which exact
    tags it writes, and how it parses and merges hierarchical keywords.
- [Caching and locking](caching.md): the SQLite inference cache, its namespace digest, and the
    cross-platform file lock.

[ai]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/ai.py
[atomic]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/atomic.py
[cache]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cache.py
[cli]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/cli
[cli_run]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli/run.py
[config]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/config.py
[config_file]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/config_file.py
[csv_report]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/csv_report.py
[deflate_dng]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/deflate_dng.py
[diagnostics]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/diagnostics.py
[discovery]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/discovery.py
[errors]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/errors.py
[failures]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/failures.py
[fields]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/fields.py
[gui]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/gui
[gui_state]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/gui_state
[i18n]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/i18n.py
[image_io]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/image_io.py
[keywords]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/keywords.py
[language_repair]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/language_repair.py
[locking]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/locking.py
[logging_setup]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/logging_setup.py
[main]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/main.py
[metadata]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/metadata
[models]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/models.py
[notify]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/notify.py
[observability]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/observability.py
[pacing]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/pacing.py
[pipeline]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/pipeline
[programs]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/programs.py
[progress]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/progress.py
[prompt_context]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/prompt_context.py
[providers]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/providers.py
[script_guard]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/script_guard.py
[settings]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/settings.py
[telemetry]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/telemetry
[templates]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/templates.py
[video]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/video
[vocabulary]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/vocabulary
[watch]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/watch.py

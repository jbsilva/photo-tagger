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

| Module                                  | Responsibility                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`main.py`][main]                       | The cyclopts entry point: it builds the app, registers the commands, and holds `doctor`, `gui`, and `main()`, which reports the invocation through `CommandReporter`.                                                                                                                                                                                                                                                                                                                                                                                                  |
| [`cli_tag.py`][cli_tag]                 | The default `tag` command: resolve the batch, take the lock, and run one batch.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| [`cli_watch.py`][cli_watch]             | The `watch` command: poll folders and run each settled batch until Ctrl-C.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| [`cli_run.py`][cli_run]                 | What `tag` and `watch` share: `RunSetup` (the agent, cache, report sinks, pacer, and undo journal a run builds once) and `process_batch`.                                                                                                                                                                                                                                                                                                                                                                                                                              |
| [`cli_fields.py`][cli_fields]           | The `show` and `set` commands: report the fields a photo carries, and write the copyright and credit fields without the model.                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| [`cli_vocabulary.py`][cli_vocabulary]   | The `vocabulary` command: count the keywords photos carry and write a trimmed vocabulary.                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| [`cli_undo.py`][cli_undo]               | The `undo` command: list the journals, and put back what a run wrote.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| [`cli_options.py`][cli_options]         | The CLI schema: the twelve `@dataclass` flag groups, their defaults from the configuration file (`load_defaults`), and the `ProcessingOptions` mapping.                                                                                                                                                                                                                                                                                                                                                                                                                |
| [`cli_telemetry.py`][cli_telemetry]     | The telemetry of a CLI run: the beacons of a `tag` or `watch`, built from the option groups and the batch totals.                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| [`cli_reports.py`][cli_reports]         | The report sinks of a CLI run: NDJSON on stdout (`--json`), the CSV report, the summary file, and the line of the desktop alert.                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| [`gui/`][gui]                           | The optional PySide6 desktop frontend (`photo-tagger gui`), a review-before-write window. A background `QThread` generates proposals with `create_agent`/`analyze_image_with_ai`, not with `run_batch`. The window writes on demand, and batch saves run on a second `QThread`. `main_window.py` holds the window and `workers.py` holds the background jobs. `scan_controller.py` and `watch_controller.py` run the metadata scan and the folder watch for the window. The CLI imports the package lazily. We exclude it from coverage and from the static analyzers. |
| [`gui_state/`][gui_state]               | The GUI's Qt-free logic, one module per part of the window: per-photo state (`items`), saving, selection and filters, the folder tree, keyword views, usage telemetry (`usage`), and the settings file. Its unit tests run without a display or PySide6.                                                                                                                                                                                                                                                                                                               |
| [`config.py`][config]                   | Defaults, provider base URLs and keys, tag names, and the system and user prompts.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| [`config_file.py`][config_file]         | The TOML loader: `find_config_file`, `load_config`, `apply_overrides`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| [`i18n.py`][i18n]                       | The translations of the window and the language it starts in (`PHOTO_TAGGER_LANG`, then the locale).                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| [`programs.py`][programs]               | Finds every helper program (ExifTool too) by absolute path, never in the current folder.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| [`providers.py`][providers]             | The backend registry. A `ProviderBackend` (Strategy) for each backend bundles its listing URL, listing parser, and provider factory. Every backend reuses one copy of the shared HTTP plumbing. The module also hosts the `openai` backend.                                                                                                                                                                                                                                                                                                                            |
| [`discovery.py`][discovery]             | `resolve_image_batch()` expands the inputs and filters them by extension. `apply_skip_file`, `apply_date_filter`, and `apply_skip_tagged` narrow the batch.                                                                                                                                                                                                                                                                                                                                                                                                            |
| [`image_io.py`][image_io]               | `prepare_image_for_agent()` loads the image (rawpy for RAW, Pillow otherwise) and fixes its orientation. Then it flattens alpha to white, resizes the image, and JPEG-encodes the bytes that go to the model.                                                                                                                                                                                                                                                                                                                                                          |
| [`deflate_dng.py`][deflate_dng]         | `open_deflate_dng()` decodes the DNG files that LibRaw rejects: integer samples under Deflate compression, as the Insta360 X6 writes them. `image_io.py` calls it when rawpy fails on a DNG. It bins the Bayer data and applies the levels, the white balance, the color matrix, and the baseline exposure. Remove it when LibRaw decodes these files.                                                                                                                                                                                                                 |
| [`ai.py`][ai]                           | `create_agent()` builds a pydantic-ai Agent over an OpenAI-compatible model and makes sure that the model exists. `analyze_image_with_ai()` runs the agent and returns an `InferenceResult`.                                                                                                                                                                                                                                                                                                                                                                           |
| [`models.py`][models]                   | `GeneratedMetadata` (it caps the title length, the description length, and the keyword count), `InferenceResult`, and `KeywordSet` (the typed keyword value object).                                                                                                                                                                                                                                                                                                                                                                                                   |
| [`prompt_context.py`][prompt_context]   | The prompt's metadata section: what the photo already carries (location, camera, capture date, keywords), as text for the model. Pure.                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| [`script_guard.py`][script_guard]       | Flags generated text that mixes writing systems. Pure: it reads the main script from the text itself.                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| [`language_repair.py`][language_repair] | `--repair-language`: asks the model again when an answer mixes writing systems, once for both frontends, and returns a `RepairStatus`.                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| [`keywords.py`][keywords]               | `parse_hierarchical_keyword()` converts the leaf-first form to the root-to-leaf pipe form that Lightroom uses. `merge_keywords()` merges keywords, removes duplicates (the comparison is case-insensitive), and keeps the hierarchy.                                                                                                                                                                                                                                                                                                                                   |
| [`diagnostics.py`][diagnostics]         | The checks behind `photo-tagger doctor`: ExifTool on PATH and provider/model reachability. Each check returns a `CheckResult`.                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| [`metadata/`][metadata]                 | ExifTool reads and writes (`read.py`, `write.py`, `scan.py`, `exiftool_io.py`), pure tag codec (`codec.py`, `tags.py`), write target planning (`write_plan.py`), and the per-run undo journal (`undo.py`).                                                                                                                                                                                                                                                                                                                                                             |
| [`fields.py`][fields]                   | The copyright and credit fields a run writes (`ExtraFields`), and `--set`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| [`templates.py`][templates]             | The template language of a notice: chains of tags with quoted fallbacks. Pure.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| [`cache.py`][cache]                     | `InferenceCache`, a SQLite database (WAL mode). Its key is the image content hash plus a namespace digest. A cache hit skips the model call.                                                                                                                                                                                                                                                                                                                                                                                                                           |
| [`locking.py`][locking]                 | `FileLock` wraps the filelock library for a cross-platform, non-blocking exclusive lock.                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| [`pipeline.py`][pipeline]               | `run_batch()` orchestrates everything: serial or concurrent processing, the per-photo steps, retries, and the callbacks that stream the outcomes.                                                                                                                                                                                                                                                                                                                                                                                                                      |
| [`failures.py`][failures]               | Why a photo failed: a coarse bucket and the exception name, for the CLI, the GUI, and telemetry alike.                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| [`pacing.py`][pacing]                   | The pacer that rests a run between work windows (`--duty`, `--battery-floor`), and the battery reading it uses.                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| [`notify.py`][notify]                   | The desktop notification and sound when a batch ends (`--notify`), through what the OS already ships.                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| [`observability.py`][observability]     | Opt-in OpenTelemetry tracing of the model calls (`--otel`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| [`csv_report.py`][csv_report]           | `ReportRow` plus the streaming `CsvReportWriter` (CLI `--csv-file`) and the batch `write_report` (GUI export). Both write one spreadsheet row per photo, and both frontends share the column schema.                                                                                                                                                                                                                                                                                                                                                                   |
| [`progress.py`][progress]               | It shows a rich progress bar on stderr. If stderr is not a TTY, it does nothing.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| [`logging_setup.py`][logging_setup]     | The loguru configuration: a console sink to stderr (so that the NDJSON on stdout stays clean) and a rotating, compressed file sink.                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| [`vocabulary/`][vocabulary]             | Controlled vocabulary matching (`matcher.py`), census and trimming (`build.py`), model-assisted organization (`organize.py`), and shoot harmonization (`sessions.py`).                                                                                                                                                                                                                                                                                                                                                                                                 |
| [`watch.py`][watch]                     | The polling folder watcher behind `photo-tagger watch`. It yields each batch of new photos after they stop changing.                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| [`errors.py`][errors]                   | `PhotoTaggerError` (base), `ProviderError`, `DiscoveryError`, `BatchError`, `ObservabilityError`, `FieldError`, `ConfigFileError`. `VocabularyError` and `UndoError` share the base but live in `vocabulary.py` and `undo.py`.                                                                                                                                                                                                                                                                                                                                         |
| [`telemetry/`][telemetry]               | Anonymous usage beacons: payload building and sending (`__init__.py`), pure event dataclasses (`events.py`), consent (`consent.py`), persistent state (`state.py`), coarse environment facts (`facts.py`), and cached hardware probing (`hardware.py`).                                                                                                                                                                                                                                                                                                                |

!!! note

    Serial runs (`--workers 1`) reuse one long-lived ExifTool process (`-stay_open`). Concurrent runs
    give each worker its own short-lived helper because pyexiftool's pipe is not thread-safe.

## Frontends

The CLI and the GUI are two frontends over the same building blocks. But they use these blocks at
different levels, because they have different goals.

The CLI ([`cli_run.py`][cli_run]) drives the batch through `run_batch()`. This function is the
boundary between the pipeline and a UI, and it does not depend on any UI. `run_batch()` takes a
`ProcessingOptions` bundle and reports back only through callbacks:

- `on_image_result` streams one `ImageOutcome` for each photo, as the photo finishes.
- `progress` ticks once for each completed file.
- `on_complete` delivers the final `BatchTotals`.

The `--json` mode of the CLI turns each `ImageOutcome` into one NDJSON line on stdout. No pipeline
code knows what is on the other end of those callbacks. As a result, a TUI or a web service can
drive a batch the same way.

The GUI ([`gui/`][gui]) is a review-before-write app. For this reason, it does not use
`run_batch()`, which generates and writes in a single pass. Instead, it reuses the lower-level
building blocks directly. A background `QThread` worker calls `create_agent()` and
`analyze_image_with_ai()` once per photo and emits a `Proposal`. The user reviews and edits each
proposal.

The window saves only after that review. To save, it calls `merge_keywords()` and
`write_metadata()`. A batch save also runs on its own worker thread. The UI thread first resolves
what to write (a `SaveJob` per photo). The worker then reuses one ExifTool process for the whole
batch.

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
[cache]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cache.py
[cli_fields]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_fields.py
[cli_options]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_options.py
[cli_reports]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_reports.py
[cli_run]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_run.py
[cli_tag]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_tag.py
[cli_telemetry]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_telemetry.py
[cli_undo]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_undo.py
[cli_vocabulary]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_vocabulary.py
[cli_watch]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/cli_watch.py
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
[pipeline]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/pipeline.py
[programs]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/programs.py
[progress]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/progress.py
[prompt_context]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/prompt_context.py
[providers]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/providers.py
[script_guard]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/script_guard.py
[telemetry]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/telemetry
[templates]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/templates.py
[vocabulary]: https://github.com/jbsilva/photo-tagger/tree/main/src/photo_tagger/vocabulary
[watch]: https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/watch.py

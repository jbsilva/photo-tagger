---
icon: lucide/settings
---

# Configuration

photo-tagger reads its configuration from three places, plus its built-in defaults. If a value does
not take effect the way you expect, this order explains why.

## Precedence

When the same setting comes from more than one source, the one higher in this list wins:

1. **CLI flag** (for example `--temperature 0.3`)
2. **Environment variable** (for example `PHOTO_TAGGER_TEMPERATURE`)
3. **Configuration file** (a `[section]` key in TOML)
4. **Built-in default** (the value baked into the code)

So a CLI flag always beats an environment variable, an environment variable beats the configuration
file, and the configuration file beats the built-in default. This lets you keep a stable baseline in
your configuration file and override individual values per shell session or per run.

This order is for the CLI. The desktop app reads its settings from the configuration file and the
built-in defaults only, so a setting variable such as `PHOTO_TAGGER_MODEL` or
`PHOTO_TAGGER_TEMPERATURE` does not change it. The app still reads the variables that are not
settings: `PHOTO_TAGGER_CONFIG`, `PHOTO_TAGGER_EXIFTOOL`, `PHOTO_TAGGER_LANG`, the
`OTEL_EXPORTER_OTLP_*` endpoint, the telemetry opt-out below, and a provider's own variables when
their fields are blank: its API key (such as `OPENAI_API_KEY`) and its base URL (such as
`OPENAI_BASE_URL` or `OLLAMA_BASE_URL`). It never writes a variable into the configuration file.

One switch is stricter: a telemetry opt-out in the environment (`PHOTO_TAGGER_TELEMETRY=0` or
`PHOTO_TAGGER_NO_TELEMETRY=1`) beats both `[telemetry] enabled = true` and the `--telemetry` flag.
See [telemetry](../telemetry.md).

## Environment variables

These variables set defaults. Any matching CLI flag still overrides them. See
[CLI reference](../usage/cli-reference.md) for the flags they pair with.

| Variable                         | Default                     | Purpose                                                                                            |
| -------------------------------- | --------------------------- | -------------------------------------------------------------------------------------------------- |
| `PHOTO_TAGGER_CONFIG`            | none                        | Explicit path to a configuration file (the highest-priority configuration source).                 |
| `PHOTO_TAGGER_MODEL`             | `qwen/qwen3-vl-30b`         | Vision-language model identifier.                                                                  |
| `OLLAMA_BASE_URL`                | `http://localhost:11434/v1` | Ollama API base URL.                                                                               |
| `OLLAMA_API_KEY`                 | none                        | API key for Ollama.                                                                                |
| `LM_STUDIO_BASE_URL`             | `http://localhost:1234/v1`  | LM Studio API base URL.                                                                            |
| `LM_STUDIO_API_KEY`              | none                        | API key for LM Studio.                                                                             |
| `LLAMA_CPP_BASE_URL`             | `http://localhost:8080/v1`  | llama.cpp `llama-server` API base URL.                                                             |
| `LLAMA_CPP_API_KEY`              | none                        | API key for llama.cpp. If `llama-server` runs with `--api-key`, set this key.                      |
| `OPENAI_BASE_URL`                | `https://api.openai.com/v1` | Base URL for the `openai` provider (the real OpenAI API or a drop-in gateway).                     |
| `OPENAI_API_KEY`                 | none                        | Required API key for the `openai` provider. LM Studio never reads it.                              |
| `PHOTO_TAGGER_TEMPERATURE`       | `0.2`                       | Sampling temperature.                                                                              |
| `PHOTO_TAGGER_MAX_TOKENS`        | `1200`                      | Maximum tokens to generate.                                                                        |
| `PHOTO_TAGGER_TIMEOUT_SECONDS`   | `60.0`                      | Timeout of one model request, in seconds.                                                          |
| `PHOTO_TAGGER_FREQUENCY_PENALTY` | `0.5`                       | Penalty on repeated tokens.                                                                        |
| `PHOTO_TAGGER_JPEG_DIMENSIONS`   | `640`                       | Longest edge (px) of the JPEG sent to the model.                                                   |
| `PHOTO_TAGGER_JPEG_QUALITY`      | `80`                        | JPEG quality (1-100) of the image sent to the model.                                               |
| `PHOTO_TAGGER_RETRIES`           | `5`                         | Number of retries after the model output fails schema validation.                                  |
| `PHOTO_TAGGER_DUTY_PERCENT`      | `100`                       | Default of `--duty` (1-100).                                                                       |
| `PHOTO_TAGGER_BATTERY_FLOOR`     | `0`                         | Default of `--battery-floor` (0-99).                                                               |
| `PHOTO_TAGGER_BATTERY_RESUME`    | `0`                         | Default of `--battery-resume` (0-100).                                                             |
| `PHOTO_TAGGER_WORK_MINUTES`      | `10`                        | Default of `--work-minutes`.                                                                       |
| `PHOTO_TAGGER_MAX_PAUSE_MINUTES` | `15`                        | Default of `--max-pause-minutes`.                                                                  |
| `PHOTO_TAGGER_VIDEO_FRAMES`      | `9`                         | Default of `--video-frames` (1-16).                                                                |
| `PHOTO_TAGGER_VIDEO_SHEET_SIZE`  | `1536`                      | Default of `--video-sheet-size` (256-4096).                                                        |
| `PHOTO_TAGGER_EXIFTOOL`          | none                        | Path to the ExifTool program. Beats the `exiftool_path` key.                                       |
| `PHOTO_TAGGER_LANG`              | none                        | Language of the desktop window (`en` or `pt_BR`). Beats `interface_language`.                      |
| `PHOTO_TAGGER_TELEMETRY`         | none                        | `0` turns telemetry off. `1` sends even when `DO_NOT_TRACK` is set.                                |
| `PHOTO_TAGGER_NO_TELEMETRY`      | none                        | `1` turns telemetry off (the older switch).                                                        |
| `DO_NOT_TRACK`                   | none                        | `1` turns telemetry off, unless `PHOTO_TAGGER_TELEMETRY=1`.                                        |
| `XDG_CONFIG_HOME`                | `~/.config`                 | Parent folder of the user configuration file (`photo-tagger/config.toml`).                         |
| `XDG_STATE_HOME`                 | `~/.local/state`            | Parent folder of the state of photo-tagger: the install id, the undo journals, and the scan cache. |

A numeric variable that is not a number or lies outside its valid range is ignored with a warning,
and the configuration file or built-in default applies.

If you turn on `--otel`, photo-tagger also honors the standard OpenTelemetry variables:
`OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS`,
and `OTEL_SERVICE_NAME`. See [tracing model calls](../usage/cli-reference.md#tracing-model-calls)
for more.

!!! tip

    Prefer the API-key variables over the `-k/--api-key` flag. A key that you pass on the command line
    can leak into your shell history and process listings.

## Config file

A TOML configuration file is the best place for values that you reuse across runs. photo-tagger
looks for one in this order and uses the **first match**:

1. The path that `--config PATH` or `$PHOTO_TAGGER_CONFIG` names
2. `$XDG_CONFIG_HOME/photo-tagger/config.toml` (defaults to `~/.config/photo-tagger/config.toml`)

photo-tagger never auto-loads a configuration file from the current working directory. To use a
project-specific file, pass it explicitly with `--config /path/to/config.toml`.

To see the value each setting has and where it came from, run `photo-tagger config`.

If `$PHOTO_TAGGER_CONFIG` names a file that does not exist, or if the file is not valid TOML, the
CLI stops with exit status 2. It does not fall back to the user configuration file.
`photo-tagger doctor` still runs and reports the problem. The desktop app also opens, with the
built-in settings, and shows a warning that names the problem.

A value that its key cannot take, such as `temperature = 5` or a table in its place, stops a run
with exit status 2 too. `photo-tagger config` and `photo-tagger doctor` name the key, and the
desktop app uses the built-in value instead. A number or a boolean in quotes (`workers = "4"`) means
the same as without them. The two commands also name a `vocabulary` or a `prompt_file` that is not
there, a folder where a file goes (or a file as the `log_folder`), and a `newer_than` that is not
before `older_than`: no run starts with them.

If neither file exists, photo-tagger runs with the environment variables and the built-in defaults
only.

## Paths in the configuration file

A file or folder in the configuration file follows two rules:

- `~` at the start means your home folder, for example `vocabulary = "~/keywords.txt"`.
- A relative path counts from the folder of the configuration file, not from the folder where you
    run the command. With the file at `~/.config/photo-tagger/config.toml`,
    `cache_file = "cache.sqlite"` means `~/.config/photo-tagger/cache.sqlite`.

A path that you type on the command line (`--cache-file cache.sqlite`) counts from the current
folder, as usual. Run `photo-tagger doctor` to see every path from the configuration file as
photo-tagger reads it. The rules apply to `vocabulary`, `log_folder`, `skip_from`,
`append_to_skip_file`, `prompt_file`, `summary_file`, `csv_file`, `cache_file`, `lock_file`, and
`exiftool_path`. A bare `exiftool_path = "exiftool"` is a program name, and photo-tagger looks for
it on `PATH`.

## Example

The sections below mirror the internal option groups. The example shows every section. Most keys
show their default value. A key in a comment has no fixed default, or shows an example value.

Copy only the keys that you change. Any matching environment variable or CLI flag still overrides
values in the file (see [precedence](#precedence)).

```toml
# ~/.config/photo-tagger/config.toml
# A relative path in this file counts from this file's folder, and ~ is your home folder.

# Top-level keys (these have no section header).
extensions = "cr3,jpg"   # Comma-separated extensions used when scanning directories.
recursive = false        # Recurse into subdirectories while scanning input directories.
workers = 1              # Process N photos concurrently with a thread pool.
interface_language = "auto"  # Desktop window language: "auto" (OS default), "en", or "pt_BR".
# exiftool_path = "/opt/homebrew/bin/exiftool"  # ExifTool program. Default: found on PATH.

[provider]
model_name = "qwen/qwen3-vl-30b"          # Vision-language model identifier.
provider_name = "lmstudio"                # Backend: "ollama", "lmstudio", "llamacpp", or "openai".
# api_base_url = "http://localhost:1234/v1" # Default: the URL of the provider (see above).
# api_key = "..."                         # Prefer the API-key env vars instead.
retries = 5                               # Retries when output fails schema validation.

[inference]
output_language = "English"  # Language of generated titles, descriptions, and keywords.
temperature = 0.2        # Sampling temperature.
max_tokens = 1200        # Maximum tokens to generate.
timeout_seconds = 60.0   # Timeout of one model request, in seconds.
frequency_penalty = 0.5  # Penalty on repeated tokens; discourages output loops.
jpeg_dimensions = 640    # Longest edge (px) sent to the model; 896 or 1024 to read text.
jpeg_quality = 80        # JPEG quality (1-100) of the image sent to the model.
repair_language = false  # Re-ask the model when its answer mixes writing systems.
thinking = true          # false asks a reasoning model not to think before it answers.
# hint = "All taken in Peru"  # A note about every photo, which the model trusts.

[output]
preserve_keywords = true  # Merge with existing keywords (false replaces them).
preserve_title = false    # true keeps the title a photo already has.
preserve_description = false  # true keeps the description a photo already has.
write_title = true        # Generate and write a title.
write_description = true  # Generate and write a description.
write_keywords = true     # Write keywords (false leaves existing keywords untouched).
write_copyright = true    # Write the [copyright] block below (false skips it).
backup_xmp = true         # Keep a *_original copy before the first write.
sidecar_mode = "all"      # "none" embeds; "raw" is a sidecar for RAW only; "both" writes each.
# sidecar_overrides = ["dng=photo"]  # Per file type, wins over sidecar_mode (Lightroom: DNG).
pair_raw_jpeg = true      # A RAW and its JPEG (same name and time) get one model call.
dry_run = false           # Run the model and log results, but write nothing.
# max_keywords = 10       # Cap AI keywords kept per photo (omit to keep all).
# max_keyword_depth = 2   # Most hierarchy levels a new keyword keeps; 1 is flat.
# vocabulary = "~/keywords.txt"  # Restrict keywords to the terms in this file.
# vocabulary_strict = false      # Drop keywords the vocabulary does not cover.
# session_gap_minutes = 60       # Group photos into shoots and harmonize each shoot.

[copyright]
# artist = "Ada Lovelace"  # EXIF:Artist, XMP-dc:Creator, IPTC:By-line.
# copyright_notice = "Copyright (c) {year} {artist}, All rights reserved"
# rights = "© {year} {artist}, All rights reserved"  # XMP-dc:Rights only.
# marked = true            # XMP-xmpRights:Marked; false declares public domain.
# preserve_copyright = true  # Keep the name and notice a photo already has.
# preserve_copyright_from_photo = true  # Also keep an embedded photo notice when writing a sidecar.
# set_tags = ["XMP-xmpRights:WebStatement=https://example.com/terms"]

[log]
file_log_level = "DEBUG"     # DEBUG/INFO/WARNING/ERROR/CRITICAL/OFF.
console_log_level = "INFO"   # Same levels; OFF disables.
# log_folder = "logs"        # Log folder, next to this file. Default: ~/.local/state/photo-tagger/logs.
otel = false                 # Export an OpenTelemetry trace of every model call.
# otel_endpoint = "http://localhost:4318/v1/traces"  # Where to send them.
# otel needs otel_endpoint, or an OTEL_EXPORTER_OTLP_* variable from the list above.
otel_content = false         # Also export prompts and generated text. Photos never go either way.

[display]
progress_bar = true   # Live progress bar; auto-disabled when stderr is not a TTY.
json_output = false   # Emit one NDJSON line per processed photo to stdout.
# notify = true       # Desktop notification when the batch ends. Unset: on with notify_sound.
notify_sound = false  # Play a sound with it (implies notify).

[filter]
skip_tagged = false   # Skip files that already have keywords, a title, or a description.
# newer_than = "2024-01-01"        # Drop files whose mtime is on/before this timestamp.
# older_than = "2024-01-01T14:30"  # Drop files whose mtime is on/after this timestamp.

[telemetry]
enabled = true         # Anonymous usage stats. false turns them off.

[video]
videos = true          # A folder scan also takes videos (needs the video extra to tag them).
video_ext = "mp4,mov,m4v,3gp,avi,mkv,mts,m2ts,webm"  # The video types a scan takes.
video_live_photos = false  # Also take the MOV of an iPhone Live Photo.
video_frames = 9       # Most frames on a video's contact sheet, 1 to 16.
video_sheet_size = 1536  # Long side of the sheet in pixels.
video_layout = "sheet"   # "frames" sends each frame as its own image instead.

[pacing]
duty = 100             # Percent of the time the run may work; it rests for the remainder.
battery_floor = 0      # Rest below this charge, while plugged in; 0 never watches the battery.
battery_resume = 0     # Charge that ends the rest, above the floor; 0 means floor plus 15.
work_minutes = 10.0    # Work this long between rests.
max_pause_minutes = 15.0  # Longest a single rest may last.

[artifacts]
# prompt_file = "prompt.txt"   # Replace the default user prompt with this file's contents.
# summary_file = "summary.json" # Write a JSON run summary on completion.
# csv_file = "report.csv"      # Write a per-photo CSV report (one row per photo) as the run streams.
# cache_file = "cache.sqlite"   # SQLite cache of model outputs; reruns skip unchanged calls.
# lock_file = "photo-tagger.lock" # Exclusive lock; refuse to start if another run holds it.
undo_log = true               # Record what the run writes so `photo-tagger undo` can revert it.

[gui]
save_after_generating = false # Desktop window only: write each run's photos when it finishes.
```

!!! note

    An unknown key does not stop a run. When photo-tagger adds new configuration keys, older
    configuration files keep working. The CLI logs a warning for each key that it does not read, and for
    a renamed key the warning names the new key. `photo-tagger doctor` lists these keys too.

Some flags have no configuration-file or environment equivalent, for example `-i/--input`. See the
[CLI reference](../usage/cli-reference.md) for the full detail on every flag.

A key applies to every command that shares its meaning, without cross-command surprises. For
example, `[output] backup_xmp` and `[output] sidecar_mode` apply to `tag`, `watch`, and `set`, while
`[output] dry_run` and `[display] json_output` apply only to `tag` and `watch` so they never
silently turn `undo` or `set` into a no-op or hijack `show`.

---
icon: lucide/wrench
---

# Troubleshooting

The first three failures below are the cause of almost every run that will not start. The others are
about Lightroom Classic and videos. Each entry shows the symptom first, then the fix. If you are not
sure of the cause, run the built-in pre-flight check. It tests the two external parts (ExifTool and
the model server) that cause these failures. It also reports whether video tagging is available:

```bash
photo-tagger doctor
```

## "exiftool not found"

Symptom: a run stops before its first photo with the message
`exiftool is not on PATH: install it, or set exiftool_path in the config file`. Or `doctor` reports
`'exiftool' not found`.

photo-tagger runs the [ExifTool](https://exiftool.org/) binary for all metadata reads and writes.
photo-tagger does not include ExifTool. Install it with your system package manager:

```bash
brew install exiftool                  # macOS (Homebrew)
apt install libimage-exiftool-perl    # Debian / Ubuntu
```

As an alternative, download a build for your platform from [exiftool.org](https://exiftool.org/).
For more package managers, see [Installation](getting-started/installation.md#system-requirements).

After the installation, photo-tagger must find the binary. The binary must be on your `PATH`, or you
must give its full path. To make sure that it is on your `PATH`, run `exiftool -ver`.

If the binary is in an unusual location, set the `exiftool_path` key in your
[configuration file](getting-started/configuration.md#config-file) to its full path. You can also
set the `PHOTO_TAGGER_EXIFTOOL` environment variable to that path. If you set both, the environment
variable wins.

If the message is `ExifTool does not run`, photo-tagger found the binary, but it stops as soon as it
starts. The usual cause is a damaged Perl or ExifTool installation. The message usually repeats what
ExifTool said. If it does not, run the command that it names. Then install ExifTool again.

!!! note

    Finder on macOS gives apps a minimal `PATH`. If you start the desktop GUI from Finder, the GUI
    automatically uses the same `PATH` as your login shell. As a result, it finds an ExifTool from
    Homebrew or MacPorts.

## A write fails with "Temporary file already exists"

Symptom: every write into one photo or sidecar fails. The log shows `xmp_write_failed` with
`Temporary file already exists` and a file name that ends in `_exiftool_tmp`.

ExifTool writes to this temporary file first. If ExifTool stops during a write (a crash, a power
cut), the file stays, and ExifTool refuses to write that photo again. Make sure that no photo-tagger
run is active and that the photo still opens. Then delete the `_exiftool_tmp` file and run
photo-tagger again.

For any other refused write, the `error` in the same log line is what ExifTool said. For example,
`looks more like a PNG` means that the extension of the file is wrong: rename the file.

## Connection refused / could not list models

Symptom: the run fails with a connection error, or `doctor` reports that it was unable to reach the
provider or list its models.

photo-tagger needs a model server that is running. Answer these questions in order:

1. Is the server actually running? Start Ollama, LM Studio's server, or `llama-server` first. The
    `openai` provider talks to a hosted API. For that provider, make sure that your network and
    your API key work instead.

2. Is it on the port that photo-tagger expects? Each provider has a default base URL:

    | Provider  | Default base URL            |
    | --------- | --------------------------- |
    | Ollama    | `http://localhost:11434/v1` |
    | LM Studio | `http://localhost:1234/v1`  |
    | llama.cpp | `http://localhost:8080/v1`  |
    | OpenAI    | `https://api.openai.com/v1` |

3. Do you need a different URL? If your server listens somewhere else (a different port, a remote
    host), pass `-u/--url`. You can also set the environment variable of the provider instead:
    `OLLAMA_BASE_URL`, `LM_STUDIO_BASE_URL`, `LLAMA_CPP_BASE_URL`, or `OPENAI_BASE_URL`.

Then run `photo-tagger doctor --provider <name>` to make sure that the fix works.

## "Model 'X' not available"

Symptom: the provider is reachable, but the run stops with a message that the requested model is not
available on it.

Before photo-tagger processes any photo, it compares the `-m/--model` identifier with the models
that the server actually serves. As a result, a typo or a model that you never pulled makes the run
fail at the start. To fix it:

- List what the server serves. If the check fails, the error message of the run lists the available
    models. `photo-tagger doctor` reports only that the model is not served. In the GUI, press the
    **Refresh** button next to the model dropdown.
- Pull or load the model first. For Ollama, run `ollama pull <model>`. For LM Studio, download the
    model in its UI. Then load it into the server. For llama.cpp, start `llama-server` with the
    model file.
- Match the identifier exactly. The identifier must match the spelling on the server. This includes
    any namespace or tag (for example `qwen/qwen3-vl-30b` or `llava:34b`).

## Lightroom Classic does not show the keywords of a DNG

Symptom: photo-tagger wrote a `.xmp` beside each DNG, but Lightroom Classic does not show the new
keywords, or they are gone after you edit the photo.

Lightroom Classic keeps the metadata of a DNG inside the DNG. It reads a sidecar beside a DNG only
when the sidecar is newer than the DNG. To fix it, write into the DNG with
`--sidecar-override dng=photo`, then choose _Metadata > Read Metadata from Files_ in Lightroom. See
[Tag DNG files for Lightroom Classic](usage/recipes.md#tag-dng-files-for-lightroom-classic), which
also shows how to move old sidecars into their DNG files.

## "Video tagging needs the video extra"

Symptom: `tag` or `watch` says "Skipping the videos" and names the video extra, or a run on a video
that you named with `--input` stops before the first model call.

PyAV is not installed. Install the `video` extra, as
[Installation](getting-started/installation.md#optional-video-tagging) shows, then run
`photo-tagger doctor` to make sure that PyAV loads. The standalone macOS app cannot tag videos: run
`photo-tagger gui` from an install with the `gui` and `video` extras instead. `show`, `set`, and
`vocabulary` do not need the extra.

## A video fails with "not a video photo-tagger can read"

Symptom: one video fails, and the log shows `not a video photo-tagger can read`. `--json`,
`--csv-file`, and the window show it too. `--summary-file` counts it under `video-read`.

The FFmpeg in PyAV cannot decode the file. Either the file is cut short, or its codec is missing.
Run `photo-tagger doctor`: it names the usual codecs (H.264, HEVC, AV1, ProRes, VP9) that this
FFmpeg lacks. A damaged stretch in the middle does not fail a video: photo-tagger uses the frames
around it. If no frame decodes, the message is `no frame of the video could be decoded`. A file cut
short by a failed copy has no index: copy it again. Under `watch`, a video that is still being
copied waits until it opens. After 10 minutes, the watcher hands it to a batch all the same, and the
batch reports it as failed.

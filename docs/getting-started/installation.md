---
icon: lucide/download
---

# Installation

photo-tagger is a Python 3.15+ command-line tool. Install it once with the tool manager that you
prefer. Then make sure that ExifTool is on your `PATH`. After that, you can start to tag photos.

## End-user install

Install photo-tagger with the tool manager that you prefer. [uv](https://docs.astral.sh/uv/) and
[pixi](https://pixi.sh/) are the recommended options. Each one puts the `photo-tagger` command on
your `PATH` in its own isolated environment.

!!! note

    New releases land on PyPI (uv, pipx) first. The conda-forge packages (conda, pixi) usually follow
    within a day. If a new version is not on conda-forge yet, that lag is the reason.

The conda-forge packages (conda, pixi) also install ExifTool for you, so you can skip the
[manual ExifTool install](#system-requirements). The PyPI installs (uv, pipx) cannot do this,
because pip has no way to ship the non-Python `exiftool` binary. If you use uv or pipx, install
ExifTool separately.

=== "uv"

    ```bash
    uv tool install photo-tagger
    ```

    Upgrade to the latest release the same way:

    ```bash
    uv tool upgrade photo-tagger
    ```

    If you installed photo-tagger under Python 3.14, uv keeps that Python and the last release that
    supports it. Move the tool to Python 3.15 once:

    ```bash
    uv tool upgrade --python 3.15 photo-tagger
    ```

=== "pixi"

    pixi installs the conda-forge package as a global tool:

    ```bash
    pixi global install photo-tagger
    ```

    Upgrade to the latest release with:

    ```bash
    pixi global update photo-tagger
    ```

=== "conda"

    The package is on conda-forge, so you can also install it with conda (or mamba):

    ```bash
    conda install -c conda-forge photo-tagger
    ```

=== "pipx"

    If you already use [pipx](https://pipx.pypa.io/), install from PyPI with:

    ```bash
    pipx install photo-tagger
    ```

### Optional desktop GUI

photo-tagger ships an optional [desktop GUI](../usage/gui.md) behind the `gui` extra. The project
keeps it out of the base install, so the plain CLI stays lightweight (no Qt dependency). On PyPI,
the extra pulls in PySide6. On conda-forge, the GUI is a separate package, `photo-tagger-gui`, that
installs PySide6 for you, and PyAV for [video tagging](#optional-video-tagging).

=== "uv"

    ```bash
    uv tool install 'photo-tagger[gui]'
    ```

=== "pixi"

    ```bash
    pixi global install photo-tagger --with photo-tagger-gui
    ```

=== "conda"

    ```bash
    conda install -c conda-forge photo-tagger-gui
    ```

=== "pipx"

    ```bash
    pipx install 'photo-tagger[gui]'
    ```

Then launch it with `photo-tagger gui`. Everything else on this page applies without change. The GUI
uses the same ExifTool, model server, and configuration as the CLI.

### Optional video tagging

Video tagging needs [PyAV](https://pyav.basswood-io.com/), the `video` extra. It decodes the frames
that the model sees. The base install leaves it out, because PyAV needs a full FFmpeg, which is a
large download. On conda-forge, `photo-tagger-gui` already installs PyAV. For the CLI alone, install
the `av` package next to `photo-tagger`. The FFmpeg that PyAV uses is a GPL build, both in the PyPI
wheels and, by default, on conda-forge.

=== "uv"

    ```bash
    uv tool install 'photo-tagger[video]'          # or 'photo-tagger[gui,video]'
    ```

=== "pixi"

    ```bash
    pixi global install photo-tagger --with av     # photo-tagger-gui already has it
    ```

=== "conda"

    ```bash
    conda install -c conda-forge photo-tagger av   # photo-tagger-gui already has it
    ```

=== "pipx"

    ```bash
    pipx install 'photo-tagger[video]'             # or 'photo-tagger[gui,video]'
    ```

Run `photo-tagger doctor` to check that PyAV loads and that its FFmpeg reads the usual codecs. The
standalone macOS app does not tag videos: the FFmpeg in the PyAV wheels is a GPL build, and the app
does not ship it. In the app, the Include videos box is gray.

## From source

To work on photo-tagger itself, clone the repository and let uv create the development environment.
The `dev` and `test` dependency groups pull in the linters, type checker, and test runner.

```bash
git clone https://github.com/jbsilva/photo-tagger.git
cd photo-tagger
uv sync --group dev --group test
```

See the [Development](../development/index.md) section for the full workflow, including the local
checks to run before committing.

!!! tip

    The repository ships a dev container (`.devcontainer/devcontainer.json`) for a zero-setup
    environment: open the project in a container and it installs uv, ExifTool, the dependency groups,
    and the git hooks for you. See [Development](../development/index.md) for details.

## System requirements

photo-tagger needs Python 3.15 plus two external libraries that are not Python packages. uv, pixi,
and conda install Python 3.15 for you if you do not have it.

[ExifTool](https://exiftool.org/) does the actual metadata reading and writing. photo-tagger drives
the `exiftool` binary through pyexiftool, and needs ExifTool 13.00 or later. The conda-forge
packages (conda, pixi) already pull it in as a dependency, so this step is only needed for the PyPI
installs (uv, pipx). Install it with your system package manager. Some distributions ship an older
version: run `photo-tagger doctor` to check, and if it is too old, install the current release from
the ExifTool website.

=== "Debian / Ubuntu"

    ```bash
    apt install libimage-exiftool-perl
    ```

=== "Fedora"

    ```bash
    dnf install perl-Image-ExifTool
    ```

=== "Arch"

    ```bash
    pacman -S perl-image-exiftool
    ```

=== "Nix"

    ```bash
    nix profile install nixpkgs#exiftool
    ```

=== "macOS"

    ```bash
    brew install exiftool
    ```

=== "Other"

    Download a build for your platform from [exiftool.org](https://exiftool.org/).

photo-tagger decodes RAW files with rawpy, which uses libraw. The rawpy wheels for Linux, Windows,
and Macs with Apple silicon include libraw, so no extra step is needed there. An Intel Mac may have
no rawpy wheel for your Python version. Then rawpy builds from source and needs libraw from
Homebrew:

```bash
brew install libraw
```

!!! warning

    photo-tagger must find the `exiftool` binary. It runs it for every photo. Put it on your `PATH`, or
    set its full path in the `exiftool_path` key of the [configuration file](configuration.md) or in the
    `PHOTO_TAGGER_EXIFTOOL` environment variable. If it is not found, the run will fail. After you
    install it, make sure that it is visible with `exiftool -ver`. See [Verify](#verify) below.

## Verify

Make sure that the command and its ExifTool dependency are both reachable:

```bash
photo-tagger --help
exiftool -ver
```

The first command prints the CLI options. The second prints the installed ExifTool version. Once
both work, head to [Configuration](configuration.md) to point photo-tagger at your model server. If
either command fails, or your first run does not start, see [Troubleshooting](../troubleshooting.md)
for the most common causes and fixes.

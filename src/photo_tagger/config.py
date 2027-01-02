"""Static configuration: defaults, prompts, and shared constants."""

import math
import os
import urllib.parse
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
lazy from collections.abc import Callable, Iterable, Mapping


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", "OFF"]

MIN_HIERARCHICAL_DEPTH = 2

# Said with every "could not read that file" error, since a path from the config file may not be
# where the user thinks: it counts from the config file's folder, not from the current one.
CONFIG_PATH_HINT = (
    "A relative path in the configuration file counts from that file's folder; run "
    "`photo-tagger doctor` to see where each one points"
)

# The names of a HEIF photo, AVIF included (the same container). Canon, Sony, Fujifilm, and Nikon
# cameras write .HIF, and a name with an "s" holds a sequence, such as a burst.
HEIF_EXTENSIONS = frozenset(
    {".heic", ".heif", ".hif", ".heics", ".heifs", ".hifs", ".avif", ".avifs"},
)

# Photo formats that ExifTool writes metadata into. Everything else counts as a camera RAW, for two
# callers: the "raw" sidecar mode embeds in these files and leaves the others untouched, and the
# image loader tries rawpy first on what neither this list nor Pillow knows (see image_io.py). An
# extension nobody here knows is therefore treated as RAW, which is the cautious answer both times.
# A format that Pillow reads and ExifTool cannot write stays out: .bmp, .ico, .ppm, .tga, .j2k.
NON_RAW_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".gif",
        ".jpe",
        ".jfif",
        ".jp2",
        ".jpf",
        ".jpx",
        ".tif",
        ".tiff",
        *HEIF_EXTENSIONS,
        # Pillow cannot decode JPEG XL, so the model never sees one. It is listed for the "raw"
        # sidecar mode, where `set` and `show` treat it as the photo format it is, not a RAW.
        ".jxl",
        ".psd",
    },
)

# The camera RAW formats known by name, for a look through a folder: there, "everything else" would
# take in a .txt or a .jpg_original.
RAW_EXTENSIONS = frozenset(
    {
        ".3fr",
        ".arw",
        ".cap",
        ".cr2",
        ".cr3",
        ".crw",
        ".dcr",
        ".dng",
        ".eip",
        ".erf",
        ".fff",
        ".gpr",
        ".iiq",
        ".k25",
        ".kdc",
        ".mef",
        ".mos",
        ".mrw",
        ".nef",
        ".nrw",
        ".orf",
        ".ori",
        ".pef",
        ".ptx",
        ".raf",
        ".raw",
        ".rw2",
        ".rwl",
        ".sr2",
        ".srf",
        ".srw",
        ".x3f",
    },
)

# Video containers. A video is never a RAW: as an unknown suffix it went to rawpy, and an
# IMG_1234.MOV beside IMG_1234.JPG paired with the JPEG as if the camera had shot both. Wider than
# the formats a folder scan takes for videos, so that no video file anywhere counts as a RAW.
VIDEO_EXTENSIONS = frozenset(
    {
        ".3g2",
        ".3gp",
        ".avi",
        ".flv",
        ".insv",
        # The low-resolution proxies DJI (.lrf) and GoPro (.lrv) cameras record beside a clip.
        ".lrf",
        ".lrv",
        ".m2ts",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp4",
        ".mpeg",
        ".mpg",
        ".mts",
        ".mxf",
        ".ogv",
        ".webm",
        ".wmv",
    },
)


def media_kind(path: Path) -> MediaKind:
    """Say whether *path* is a photo or a video, by its extension, for the reports."""
    return "video" if is_video(path) else "photo"


def is_video(path: Path) -> bool:
    """
    Say whether *path* is a video, by its extension in any case.

    Examples:
        >>> is_video(Path("IMG_1234.MOV")), is_video(Path("IMG_1234.CR3"))
        (True, False)
    """
    return path.suffix.lower() in VIDEO_EXTENSIONS


# Where a run puts the metadata it writes: "all" into XMP sidecars, "none" into the image files
# themselves, "raw" into a sidecar for RAW files and into the image for everything else, "both"
# into each photo and a sidecar beside it. "raw" is the mixed-folder answer: a RAW keeps its bytes
# untouched while the JPEG beside it carries its own metadata.
SidecarMode = Literal["all", "none", "raw", "both"]
DEFAULT_SIDECAR_MODE: SidecarMode = "all"

# Where one file type goes, whatever the mode says (--sidecar-override). Named by the file, not by
# the mode's "all"/"none", because "dng=photo" reads as what it does and "dng=none" does not. The
# case in point is Lightroom Classic: it keeps a DNG's metadata inside the DNG, not in a sidecar.
FileTypeTarget = Literal["sidecar", "photo", "both"]
# Keyed by the lowercase suffix with its dot (".dng"), the form Path.suffix gives.
type SidecarOverrides = Mapping[str, FileTypeTarget]


# Where a warning about the environment points: the first caller outside this package, as for any
# library warning, rather than at a line of photo-tagger that only passed the variable along.
_PACKAGE_DIR = str(Path(__file__).parent)


@dataclass(frozen=True, slots=True)
class Bounds:
    """
    The range a numeric setting accepts.

    One value serves both the flag's validator (and so the config file, which goes through it) and
    the environment variable, so the three ways to set a number can never disagree on what is valid.
    """

    low: float
    high: float
    # True when *low* itself is refused: a timeout or a work window of zero never ends or never
    # starts, while any value above it is a real choice.
    above_low: bool = False

    def __contains__(self, value: float) -> bool:
        """Say whether *value* lies in the range."""
        above = value > self.low if self.above_low else value >= self.low
        return above and value <= self.high

    def describe(self) -> str:
        """Name the range in words, for a warning."""
        if self.high == math.inf:
            return f"above {self.low:g}" if self.above_low else f"{self.low:g} or more"
        if self.above_low:
            return f"above {self.low:g} and at most {self.high:g}"
        return f"from {self.low:g} to {self.high:g}"

    def validator_kwargs(self) -> dict[str, float]:
        """Return the range as keyword arguments for ``cyclopts.validators.Number``."""
        kwargs = {"gt" if self.above_low else "gte": self.low}
        if self.high != math.inf:
            kwargs["lte"] = self.high
        return kwargs


RETRIES_BOUNDS = Bounds(0, 20)
MAX_TOKENS_BOUNDS = Bounds(1, 1_000_000)
JPEG_DIMENSIONS_BOUNDS = Bounds(64, 16384)
JPEG_QUALITY_BOUNDS = Bounds(1, 100)
TEMPERATURE_BOUNDS = Bounds(0.0, 2.0)
TIMEOUT_SECONDS_BOUNDS = Bounds(0.0, 3600.0, above_low=True)
FREQUENCY_PENALTY_BOUNDS = Bounds(-2.0, 2.0)
DUTY_PERCENT_BOUNDS = Bounds(1, 100)
# Above 90 the pacer warns and carries on (see photo_tagger.pacing.MAX_BATTERY_FLOOR).
BATTERY_FLOOR_BOUNDS = Bounds(0, 99)
BATTERY_RESUME_BOUNDS = Bounds(0, 100)
# Up to a day: a longer window, rest, or wait is a typo, not a plan.
WORK_MINUTES_BOUNDS = Bounds(0.0, 24 * 60.0, above_low=True)
MAX_PAUSE_MINUTES_BOUNDS = Bounds(0.0, 24 * 60.0, above_low=True)
INTERVAL_BOUNDS = Bounds(0.0, 24 * 3600.0, above_low=True)
SETTLE_BOUNDS = Bounds(0.0, 24 * 3600.0)
# Settings with a floor and no ceiling.
MAX_KEYWORDS_BOUNDS = Bounds(1, math.inf)
MAX_KEYWORD_DEPTH_BOUNDS = Bounds(1, math.inf)
SESSION_GAP_BOUNDS = Bounds(0.0, math.inf)
WORKERS_BOUNDS = Bounds(1, math.inf)
MIN_USES_BOUNDS = Bounds(1, math.inf)
MAX_TERMS_BOUNDS = Bounds(0, math.inf)


def _env_override[N: (int, float)](
    name: str,
    parse: Callable[[str], N],
    kind: str,
    bounds: Bounds,
) -> N | None:
    """
    Read *name* with *parse* when it is set and within *bounds*; otherwise warn and return None.

    None means "no override", so the config file or the built-in default applies instead, and the
    warning says exactly that.
    """
    raw = os.getenv(name)
    if raw is None or raw == "":
        return None
    try:
        value = parse(raw)
    except ValueError:
        problem = f"is not a valid {kind}"
    else:
        if value in bounds:
            return value
        problem = f"is out of range (it must be {bounds.describe()})"
    warnings.warn(
        f"{name}={raw!r} {problem}; ignoring it and using the config file or built-in value",
        RuntimeWarning,
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    return None


# Built-in defaults for provider URLs, model, inference, and pacing. They are the built-in values
# only, never the environment: the settings dataclasses take their defaults from here, and the GUI
# saves those as config.toml, so an exported PHOTO_TAGGER_MODEL would otherwise end up in the file.
# The environment applies through env_config_overrides() alone, which only the CLI's config hook
# calls.
# Every supported backend name. Kept as a Literal so cyclopts can validate the ``--provider`` flag
# and static analysis can check exhaustiveness; a test asserts it stays in lockstep with the backend
# registry in providers.py. It lives here, not there, so the settings and the CLI flags can name it
# without loading the HTTP client.
ProviderName = Literal["ollama", "lmstudio", "llamacpp", "openai"]

BUILTIN_OLLAMA_BASE_URL = "http://localhost:11434/v1"
BUILTIN_LMSTUDIO_BASE_URL = "http://localhost:1234/v1"
# llama.cpp's llama-server speaks the OpenAI API on port 8080 by default; a key is optional
# (only checked when the server was started with --api-key).
BUILTIN_LLAMACPP_BASE_URL = "http://localhost:8080/v1"
# Hosted, OpenAI-compatible endpoints (the real OpenAI API or any drop-in gateway). Unlike the
# local providers this one needs a key, so there is no usable local default.
BUILTIN_OPENAI_BASE_URL = "https://api.openai.com/v1"

PROVIDER_BASE_URL_ENV: frozendict[str, str] = frozendict(
    {
        "ollama": "OLLAMA_BASE_URL",
        "lmstudio": "LM_STUDIO_BASE_URL",
        "llamacpp": "LLAMA_CPP_BASE_URL",
        "openai": "OPENAI_BASE_URL",
    },
)
# Each backend reads only its own key. LM Studio deliberately does not fall back to OPENAI_API_KEY:
# it is the default provider, and a real OpenAI key sitting in the environment for unrelated
# tooling must never be sent, as a Bearer token, to whatever host --url happens to point at.
PROVIDER_API_KEY_ENV: frozendict[str, str] = frozendict(
    {
        "ollama": "OLLAMA_API_KEY",
        "lmstudio": "LM_STUDIO_API_KEY",
        "llamacpp": "LLAMA_CPP_API_KEY",
        "openai": "OPENAI_API_KEY",
    },
)

DEFAULT_MODEL_NAME = "qwen/qwen3-vl-30b"
DEFAULT_JPEG_QUALITY = 80
# The longest edge of the JPEG the model is shown. Prefill time scales with the pixel count, and
# it is the largest single lever on how long a photo takes: measured against a local
# Qwen3-VL-30B, one photo costs 0.49s of prefill at 640, 0.83s at 896, 1.11s at 1024 and 1.80s at
# 1280, while the rest of the call (about 1.9s to write 200 tokens) does not move. What the extra
# pixels buy is text inside the frame: 640 is faster, 768 sees more detail, 896 reads large text,
# 1024 reads fine text. Multiples of 128 line up with the vision tower's patch grid.
DEFAULT_DIMENSIONS = 640
# A video becomes one contact sheet: up to this many frames in a grid (9 is 3x3), with this long
# side. A 1536 px sheet gives each of 9 tiles 512 px, close to a photo's 640, so one sheet costs
# about as much prefill as two or three photos.
DEFAULT_VIDEO_FRAMES = 9
MAX_VIDEO_FRAMES = 16
DEFAULT_VIDEO_SHEET_SIZE = 1536
VIDEO_FRAMES_BOUNDS = Bounds(1, MAX_VIDEO_FRAMES)
# How a video's frames reach the model: one contact sheet, which every backend takes, or the frames
# as separate images in one request, for more input tokens.
VideoLayout = Literal["sheet", "frames"]
DEFAULT_VIDEO_LAYOUT: VideoLayout = "sheet"
VIDEO_SHEET_SIZE_BOUNDS = Bounds(256, 4096)
# A folder scan takes videos unless --no-videos: a card or a phone export mixes them with the
# photos. Without the video extra, tag and watch skip them with a note (cli.run.video_support_for).
DEFAULT_VIDEOS = True
# The video containers a folder scan takes with --videos: what phones, cameras, and editors write.
# VIDEO_EXTENSIONS is wider: it only keeps any video from counting as a RAW.
DEFAULT_VIDEO_EXTENSIONS = "mp4,mov,m4v,3gp,avi,mkv,mts,m2ts,webm"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 1200
DEFAULT_RETRIES = 5
# Hard cap on a single inference HTTP call. A healthy run is a few seconds; this exists
# only to abort pathological cases (token-repetition loops, model hangs) so the retry
# path can step in instead of the call burning ten minutes against the OpenAI client
# default.
DEFAULT_TIMEOUT_SECONDS = 60.0
# The same cap for a request of `vocabulary --organize`, which sorts 60 keywords at once. At 180 s a
# slow GPU lost every one of them.
DEFAULT_ORGANIZE_TIMEOUT_SECONDS = 600.0
# Discourage the model from chanting the same token over and over. At temperature 0.2 with no
# penalty Qwen3-VL has been observed to repeat a single keyword (e.g. "Human Adult Female") until
# the token budget is exhausted. 0.5 is mild enough to leave legitimate wording intact while
# strongly suppressing pathological loops.
DEFAULT_FREQUENCY_PENALTY = 0.5

# Pacing (see photo_tagger.pacing). Nothing here rests a run on its own: a full duty cycle with no
# battery floor builds no pacer at all, so an ordinary run works flat out exactly as it did before
# any of this existed. The two windows below are the shape a rest takes once --duty or
# --battery-floor asks for one, and change nothing until then.
DEFAULT_DUTY_PERCENT = 100
DEFAULT_BATTERY_FLOOR = 0
DEFAULT_BATTERY_RESUME = 0
# How long a paced run works between rests. Long enough that a rest is worth taking (a few seconds
# of idling recharges nothing and only gives a model server time to unload), short enough that the
# battery is looked at often.
DEFAULT_WORK_MINUTES = 10.0
# The ceiling on one rest in a paced run. LM Studio unloads a JIT-loaded model after an hour idle,
# and a run that sits still any longer looks hung to whoever is watching it.
DEFAULT_MAX_PAUSE_MINUTES = 15.0

# The environment variables for settings carry the PHOTO_TAGGER_ prefix: bare names such as
# TEMPERATURE or RETRIES are read by other tools too, and one exported for them would silently
# change a run here. The provider URL and key variables keep their common names (OPENAI_API_KEY),
# because sharing those with other tools is the point.
MODEL_NAME_ENV = "PHOTO_TAGGER_MODEL"
# Numeric environment variables mapped to their (env_name, table, field, bounds).
_INT_ENV_SPECS: tuple[tuple[str, str, str, Bounds], ...] = (
    ("PHOTO_TAGGER_RETRIES", "provider", "retries", RETRIES_BOUNDS),
    ("PHOTO_TAGGER_MAX_TOKENS", "inference", "max_tokens", MAX_TOKENS_BOUNDS),
    ("PHOTO_TAGGER_JPEG_DIMENSIONS", "inference", "jpeg_dimensions", JPEG_DIMENSIONS_BOUNDS),
    ("PHOTO_TAGGER_JPEG_QUALITY", "inference", "jpeg_quality", JPEG_QUALITY_BOUNDS),
    ("PHOTO_TAGGER_DUTY_PERCENT", "pacing", "duty", DUTY_PERCENT_BOUNDS),
    ("PHOTO_TAGGER_BATTERY_FLOOR", "pacing", "battery_floor", BATTERY_FLOOR_BOUNDS),
    ("PHOTO_TAGGER_BATTERY_RESUME", "pacing", "battery_resume", BATTERY_RESUME_BOUNDS),
    ("PHOTO_TAGGER_VIDEO_FRAMES", "video", "video_frames", VIDEO_FRAMES_BOUNDS),
    ("PHOTO_TAGGER_VIDEO_SHEET_SIZE", "video", "video_sheet_size", VIDEO_SHEET_SIZE_BOUNDS),
)
_FLOAT_ENV_SPECS: tuple[tuple[str, str, str, Bounds], ...] = (
    ("PHOTO_TAGGER_TEMPERATURE", "inference", "temperature", TEMPERATURE_BOUNDS),
    ("PHOTO_TAGGER_TIMEOUT_SECONDS", "inference", "timeout_seconds", TIMEOUT_SECONDS_BOUNDS),
    ("PHOTO_TAGGER_FREQUENCY_PENALTY", "inference", "frequency_penalty", FREQUENCY_PENALTY_BOUNDS),
    ("PHOTO_TAGGER_WORK_MINUTES", "pacing", "work_minutes", WORK_MINUTES_BOUNDS),
    ("PHOTO_TAGGER_MAX_PAUSE_MINUTES", "pacing", "max_pause_minutes", MAX_PAUSE_MINUTES_BOUNDS),
)


# Every settings variable above, by name: telemetry reports which are set, and the test suite
# clears them all.
SETTING_ENV_VARS: tuple[str, ...] = (
    MODEL_NAME_ENV,
    *(spec[0] for spec in _INT_ENV_SPECS),
    *(spec[0] for spec in _FLOAT_ENV_SPECS),
)


# The names the settings variables had before the PHOTO_TAGGER_ prefix (0.11), mapped to the new
# ones. Never read: `doctor` names the ones still set, since a run silently ignores them. A fixed
# list: a variable added later never had a bare name, and VIDEO_FRAMES set for another tool is no
# leftover of ours.
LEGACY_SETTING_ENV_VARS: frozendict[str, str] = frozendict(
    {
        "MODEL_NAME": MODEL_NAME_ENV,
        **{
            name: f"PHOTO_TAGGER_{name}"
            for name in (
                "RETRIES",
                "MAX_TOKENS",
                "JPEG_DIMENSIONS",
                "JPEG_QUALITY",
                "DUTY_PERCENT",
                "BATTERY_FLOOR",
                "BATTERY_RESUME",
                "TEMPERATURE",
                "TIMEOUT_SECONDS",
                "FREQUENCY_PENALTY",
                "WORK_MINUTES",
                "MAX_PAUSE_MINUTES",
            )
        },
    },
)


def legacy_env_vars_set() -> list[tuple[str, str]]:
    """Return each old settings variable that is set, with its new name, for `doctor`'s hint."""
    return [(old, new) for old, new in LEGACY_SETTING_ENV_VARS.items() if os.getenv(old)]


# OpenTelemetry's own variables, in the precedence its spec gives them: the traces-specific one is a
# complete URL, the general one is a base that the signal path hangs off.
OTEL_TRACES_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
OTEL_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"


def otel_env_endpoint() -> str | None:
    """Return the traces endpoint the OTLP environment variables name, or None if neither is set."""
    # A value of only spaces is no endpoint, the same as an empty one.
    if traces := (os.getenv(OTEL_TRACES_ENDPOINT_ENV) or "").strip():
        return traces
    if base := (os.getenv(OTEL_ENDPOINT_ENV) or "").strip():
        # The signal path joins the base URL's path, not the end of its query string.
        try:
            parts = urllib.parse.urlsplit(base)
        except ValueError:
            # Every command reads this, even without --otel. A URL too broken to split goes on as
            # it is, and --otel refuses it with a clear message.
            return base
        return urllib.parse.urlunsplit(parts._replace(path=parts.path.rstrip("/") + "/v1/traces"))
    return None


def provider_env_base_url(provider_name: str) -> str | None:
    """Return the exported base-URL env var for *provider_name*, or None when unset."""
    env_name = PROVIDER_BASE_URL_ENV.get(provider_name)
    return os.getenv(env_name) or None if env_name else None


def provider_env_api_key(provider_name: str) -> str | None:
    """Return the exported API-key env var for *provider_name*, or None when unset."""
    env_name = PROVIDER_API_KEY_ENV.get(provider_name)
    return os.getenv(env_name) or None if env_name else None


def env_config_overrides(*, provider_name: str | None = None) -> dict[str, dict[str, object]]:
    """
    Collect active, valid environment variable overrides grouped by config table.

    Read at call time, so CLI parsing enforces ``CLI > env > config`` without a module reload.
    """
    tables: dict[str, dict[str, object]] = {}
    if model_name := os.getenv(MODEL_NAME_ENV):
        tables.setdefault("provider", {})["model_name"] = model_name
    # Here rather than only in observability, so the OTLP variables beat `[log] otel_endpoint` in
    # the config file like every other variable does, and --otel-endpoint still beats them.
    if otel_endpoint := otel_env_endpoint():
        tables.setdefault("log", {})["otel_endpoint"] = otel_endpoint
    if provider_name:
        if env_url := provider_env_base_url(provider_name):
            tables.setdefault("provider", {})["api_base_url"] = env_url
        if env_key := provider_env_api_key(provider_name):
            tables.setdefault("provider", {})["api_key"] = env_key
    for env_name, table, field_name, bounds in _INT_ENV_SPECS:
        int_val = _env_override(env_name, int, "integer", bounds)
        if int_val is not None:
            tables.setdefault(table, {})[field_name] = int_val
    for env_name, table, field_name, bounds in _FLOAT_ENV_SPECS:
        float_val = _env_override(env_name, float, "number", bounds)
        if float_val is not None:
            tables.setdefault(table, {})[field_name] = float_val
    return tables


def state_dir() -> Path:
    """
    Return the directory for photo-tagger's own state, honoring ``XDG_STATE_HOME``.

    Falls back to ``~/.local/state/photo-tagger``. This is state the app maintains (the install id,
    the undo journals), not configuration the user edits, so it lives apart from the TOML file. A
    relative ``XDG_STATE_HOME`` is ignored, as the XDG spec says: it would scatter undo journals
    into whatever folder a run starts in.
    """
    base = os.getenv("XDG_STATE_HOME")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".local" / "state"
    return root / "photo-tagger"


def default_log_folder() -> Path:
    """
    Return where the CLI writes its logs when ``--log-folder`` is not given.

    Under the state folder, not the current one: a run started from a photo folder must not leave a
    ``logs/`` folder in the photo library.
    """
    return state_dir() / "logs"


def expand_tilde(value: str | os.PathLike[str]) -> Path:
    """
    Return *value* as a Path with a leading ``~`` expanded, or as typed when it cannot be.

    ``~nosuchuser/x`` names a user the system does not know, and Path.expanduser raises RuntimeError
    for it: a traceback for a typo. Kept as typed, the path names no file, and the caller reports
    that as it reports any missing file.
    """
    path = Path(value)
    try:
        return path.expanduser()
    except RuntimeError:
        return path


def exiftool_executable() -> str | None:
    """
    Return an explicit ExifTool binary path, or None to find ``exiftool`` on PATH.

    Lets users on non-standard installs point at their exact binary. A relative path with a folder
    counts from the current folder. Read at call time (not import) so a config-file
    ``exiftool_path`` bridged into ``PHOTO_TAGGER_EXIFTOOL`` at startup is honored; a variable that
    the user exported always wins over the config file.
    """
    value = os.getenv("PHOTO_TAGGER_EXIFTOOL")
    if not value:
        return None
    # "~/bin/exiftool", quoted in a shell profile, reaches us with its "~" unexpanded.
    path = expand_tilde(value)
    # The raw text, not the Path: Path drops the dot of "./exiftool" and leaves a bare name.
    if Path(value).name != value and not path.is_absolute():
        # "tools/exiftool" is the user's own choice of a file under the current folder, as it was
        # before. Made absolute here, so the lookup runs that file and never searches for it.
        path = path.absolute()
    return str(path)


# XMP-photoshop and IPTC each define their own place fields, so every reader takes both and uses
# the first one that answers.
# Read spelling: ExifTool reports the family-0 group ("XMP:City") even when asked for the
# namespace ("XMP-photoshop:City"), so a lookup by the namespace name never finds the value.
COUNTRY_TAGS = ("XMP:Country", "IPTC:Country-PrimaryLocationName")
CITY_TAGS = ("XMP:City", "IPTC:City")
LOCATION_TAGS = (*COUNTRY_TAGS, *CITY_TAGS)

# When the shutter fired. Read as prompt context, and on its own when grouping a batch into shoots.
TAG_EXIF_DATE_TIME_ORIGINAL = "EXIF:DateTimeOriginal"
TAG_EXIF_MODEL = "EXIF:Model"
TAG_EXIF_LENS_MODEL = "EXIF:LensModel"
# ExifTool computes it from the GPS latitude and longitude tags, so it is read and never written.
TAG_GPS_POSITION = "Composite:GPSPosition"

# A video's camera and capture date. ExifTool's -G names a tag by its family-0 group, so the Keys,
# ItemList, and UserData atoms all come back as QuickTime:X (one value, by ExifTool's priority).
# CreationDate carries the local offset; CreateDate is UTC by the spec, so it is the fallback.
TAG_QUICKTIME_MODEL = "QuickTime:Model"
TAG_QUICKTIME_CREATION_DATE = "QuickTime:CreationDate"
TAG_QUICKTIME_CREATE_DATE = "QuickTime:CreateDate"
# Keywords a phone or an editor wrote into the video. Read only: a write goes to the sidecar's XMP.
TAG_QUICKTIME_KEYWORDS = "QuickTime:Keywords"
# Apple writes it into the MOV of a Live Photo only; it links the clip to its still.
TAG_QUICKTIME_CONTENT_IDENTIFIER = "QuickTime:ContentIdentifier"
VIDEO_CAMERA_TAGS = (TAG_QUICKTIME_MODEL, TAG_QUICKTIME_CREATION_DATE, TAG_QUICKTIME_CREATE_DATE)

# Camera/capture tags surfaced to the model as corroborative evidence. The prompt instructs the
# model to use them only to specify or disambiguate what is visible in the image, never to assert
# content the image doesn't show.
CAMERA_TAGS = (
    TAG_EXIF_MODEL,
    TAG_EXIF_LENS_MODEL,
    TAG_EXIF_DATE_TIME_ORIGINAL,
    *VIDEO_CAMERA_TAGS,
)

# ExifTool tag names referenced from multiple modules. Keeping them centralized avoids the
# typo class of bugs that hits when a literal is duplicated across read/write call sites.
TAG_IPTC_KEYWORDS = "IPTC:Keywords"
TAG_XMP_SUBJECT = "XMP:Subject"
TAG_XMP_HIERARCHICAL_SUBJECT = "XMP:HierarchicalSubject"
TAG_XMP_WEIGHTED_FLAT_SUBJECT = "XMP:WeightedFlatSubject"
# The language suffix of a lang-alt XMP write (dc:title, dc:description, dc:rights). A write without
# it replaces every language the tag holds; with it, only the default one, so a German caption
# survives an English save. A read of the same tag reports it without the suffix.
LANG_DEFAULT = "-x-default"

# Title and description tags. Reads use the generic family-group tag (e.g. "XMP:Title"); writes
# target the specific namespace tag (e.g. "XMP-dc:Title"). IPTC:ObjectName is shared by both.
TAG_IPTC_OBJECT_NAME = "IPTC:ObjectName"
# The IPTC caption. Read and write spelling are the same; IPTC has one group.
TAG_IPTC_CAPTION = "IPTC:Caption-Abstract"
TAG_XMP_TITLE = "XMP:Title"
TAG_XMP_DESCRIPTION = "XMP:Description"
TAG_EXIF_IMAGE_DESCRIPTION = "EXIF:ImageDescription"
# The family-0 spelling of XMP-tiff:ImageDescription, the mirror our own writes produce.
TAG_XMP_IMAGE_DESCRIPTION = "XMP:ImageDescription"

# The language the model writes titles, descriptions, and keywords in. Any language name the
# model understands works ("German", "Brazilian Portuguese", ...); it is spliced into the system
# prompt as-is.
DEFAULT_OUTPUT_LANGUAGE = "English"

# Plain text only. The OpenAI-compatible chat completion endpoint wraps this in the
# model's chat template (e.g. <|im_start|>system ... <|im_end|> for Qwen), so embedding
# template tokens here would cause them to be applied twice and corrupt the prompt.
_SYSTEM_PROMPT_TEMPLATE = (
    "{opening} Output must conform to the schema "
    "provided by the user.\n"
    "\n"
    "**Fields**:\n"
    "- Title: under 10 words, descriptive, Title Case, {language}.\n"
    "- Description: one sentence, 15-25 words, present tense, {language}.\n"
    "- Keywords: up to 15 flat keywords, Title Case, {language}. Cover subject, setting, action, "
    "mood, and style. Every keyword must be supported by something visible in the image.\n"
    "- Hierarchies: a SEPARATE list (the 'hierarchies' field, not 'keywords'). For each keyword "
    "that has a natural taxonomy, add one chain written specific-to-general with '<' as the "
    "separator, max 5 levels, {chain_example}. "
    "At most ONE chain per keyword: pick its single most natural taxonomy, never several "
    "alternative parents for the same keyword. Never repeat a chain, never write a term as its "
    "own parent{own_parent_example}, and end each chain at a broad category{category_rule} "
    "Populate this field whenever a subject, place, or object has an obvious parent category; "
    "leave it empty only when nothing in the image has one.\n"
    "- Language: {language} only, in every field, including every hierarchy segment. Never mix "
    "languages or scripts within a keyword or append a translation to one (write 'Bird Perching', "
    "never 'Bird栖息'). When a subject has a common {language} name, use it, even if the name it "
    "carries in its own culture is more precise (write 'Ocarina', never '陶笛'). Keep a foreign "
    "term only when the photo shows that text, or when {language} genuinely has no word for it.\n"
    "\n"
    "**Ground truth is the image.** The 'Existing Metadata' block, when present in the user "
    "message, is corroborative evidence only. Use it to disambiguate or specify what you already "
    "see (e.g. GPS in Italy plus a visible cathedral facade allows 'Italian Architecture'). Reuse "
    "the vocabulary of any Existing Keywords for style consistency.\n"
    "\n"
    "Do NOT use the metadata block to write keywords for things you cannot see in the image. A "
    "macro lens in EXIF does not mean the photo is a close-up. A December capture date does not "
    "mean winter. A country tag does not mean its landmarks are present. Do not output the camera "
    "body, lens model, or capture timestamp as keywords; they describe equipment, not subject "
    "content. Do not copy existing keywords as filler if the concept isn't in this image. If the "
    "image and the metadata disagree, trust the image.\n"
    "\n"
    "**When uncertain**: prefer a broader category over guessing a specific name. Write 'Bird' "
    "rather than 'Golden Eagle' if you cannot tell. Do not invent species, person names, or place "
    "names.\n"
)


# The parts of the hierarchy rule that name a category. Models copy those words as they stand: a
# French run filed photos under "Object" and "Place". Even "the French word for object"
# gave "Object", so another language sees none of them.
_ENGLISH_CHAINS: frozendict[str, str] = frozendict(
    {
        "chain_example": "e.g. 'Golden Eagle<Bird of Prey<Animal' or 'Oak<Tree<Plant'",
        "own_parent_example": " ('Animal<Animal')",
        "category_rule": (
            " such as 'Animal', 'Plant', 'Object', or 'Place' instead of climbing further."
        ),
    },
)
_OTHER_CHAINS: frozendict[str, str] = frozendict(
    {
        "chain_example": "as in 'specific term<broader term<category'",
        "own_parent_example": "",
        "category_rule": " instead of climbing further. Name every category in {language} too.",
    },
)


# What the model looks at. A video reaches it as one contact sheet, and a model told it sees "a
# single photograph" describes the grid ("a collage of nine shots"): a video gets its own opening.
type MediaKind = Literal["photo", "video"]
_OPENINGS: frozendict[MediaKind, str] = frozendict(
    {
        "photo": "You generate structured metadata for a single photograph.",
        "video": (
            "You generate structured metadata for a single video. You see frames sampled from it "
            "in time order, as one contact sheet (a grid) or as separate images. Describe the "
            "video as a whole: what happens, where, and who or what appears. Never describe how "
            "the frames are shown: no field may mention a grid, collage, contact sheet, split "
            "screen, panels, or frames."
        ),
    },
)


def is_english(output_language: str) -> bool:
    """
    Say whether *output_language* is English, which is free text ("British English", "en-US").

    Examples:
        >>> is_english("English"), is_english("en"), is_english("German")
        (True, True, False)
    """
    normalized = output_language.strip().casefold()
    return (
        "english" in normalized
        or normalized in ("en", "eng")
        or normalized.startswith(("en-", "en_"))
    )


def build_system_prompt(
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    media: MediaKind = "photo",
) -> str:
    """
    Render the system prompt for *output_language* and the kind of *media* the model sees.

    The language name lands in the prompt verbatim, so any name the model understands works. Only an
    English run sees category names, since models copy them (see :data:`_OTHER_CHAINS`). The other
    examples stay in English. The photo prompt never changes with the video work: a reworded prompt
    would shift every photo's answers.
    """
    chains = _ENGLISH_CHAINS if is_english(output_language) else _OTHER_CHAINS
    return _SYSTEM_PROMPT_TEMPLATE.format(
        language=output_language,
        opening=_OPENINGS[media],
        **{name: text.format(language=output_language) for name, text in chains.items()},
    )


# How often to list the watched folders, and how long a file must be unchanged before it counts as
# finished. Two polls plus the age check is a cheap, portable stand-in for "the writer closed it".
DEFAULT_INTERVAL_SECONDS = 5.0
DEFAULT_SETTLE_SECONDS = 2.0


DEFAULT_USER_PROMPT = (
    "Execute your mission: analyze this image and generate the structured metadata."
)

# Sent back to the same agent, with the same image, when script_guard finds that an answer mixed
# writing systems. The previous answer is quoted so the model edits it rather than starting over,
# and the offending words are named so it does not have to find them again. The image goes along
# because the one question that decides the right fix ("is that text in the photo?") needs it.
_REPAIR_PROMPT_TEMPLATE = (
    "Your previous answer for this {media} mixes writing systems. Every field must be written in "
    "{language}.\n"
    "\n"
    "Previous answer:\n"
    "- Title: {title}\n"
    "- Description: {description}\n"
    "- Keywords: {keywords}\n"
    "\n"
    "Not in {language}: {terms}\n"
    "\n"
    "Return the same metadata with each of those replaced by its ordinary {language} name (write "
    "'Ocarina' for '陶笛'). Leave everything else exactly as it was. If the {media} actually shows "
    "that text (a sign, a book cover, a printed character), write how it sounds in {language} "
    "letters, with its meaning, instead of copying the original characters. Never leave one word "
    "written half in one script and half in another."
)


def one_line(text: str) -> str:
    """
    Flatten line breaks and runs of whitespace, so text from a photo stays on its prompt line.

    A keyword or a caption with a line break in it could start a line of its own in the prompt and
    pass for one of its sections or instructions.
    """
    return " ".join(text.split())


def build_repair_prompt(  # noqa: PLR0913 - the answer's three fields and three settings.
    *,
    title: str,
    description: str,
    keywords: Iterable[str],
    terms: Iterable[str],
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    media: MediaKind = "photo",
) -> str:
    """Render the follow-up prompt that asks the model to redo an answer in *output_language*."""
    return _REPAIR_PROMPT_TEMPLATE.format(
        language=output_language,
        media=media,
        title=one_line(title),
        description=one_line(description),
        keywords=", ".join(map(one_line, keywords)),
        terms=", ".join(map(one_line, terms)),
    )

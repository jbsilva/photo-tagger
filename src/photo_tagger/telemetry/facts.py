"""
Privacy-safe facts for telemetry, derived from the machine and a run's settings.

Each helper reduces something that could identify a user (a server URL, an install path, the
environment) to a coarse category, and only the category leaves the machine. They are pure or read
only local state, so :mod:`photo_tagger.telemetry` stays the one place that decides what is sent.
"""

import importlib.metadata
import ipaddress
import json
import locale
import os
import re
import site
import sys
import sysconfig
import traceback
import urllib.parse
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
lazy from collections.abc import Iterable, Mapping, Sequence
lazy from types import TracebackType

lazy from _typeshed import DataclassInstance

from photo_tagger.config import VIDEO_EXTENSIONS


# Where a model server runs, when it is not a known public service.
ENDPOINT_LOCALHOST = "localhost"
ENDPOINT_LAN = "lan"
ENDPOINT_TAILNET = "tailnet"
ENDPOINT_PUBLIC = "public"
ENDPOINT_INVALID = "invalid"

# Public services an OpenAI-compatible URL may point at. Their hostnames name a company, not a
# user, so they are reported as they are; any other public host becomes "public".
# cspell:disable - company hostnames, not words.
KNOWN_ENDPOINT_HOSTS = frozenset(
    {
        "api.anthropic.com",
        "api.cerebras.ai",
        "api.deepinfra.com",
        "api.deepseek.com",
        "api.fireworks.ai",
        "api.groq.com",
        "api.hyperbolic.xyz",
        "api.mistral.ai",
        "api.moonshot.ai",
        "api.novita.ai",
        "api.openai.com",
        "api.perplexity.ai",
        "api.sambanova.ai",
        "api.together.xyz",
        "api.x.ai",
        "dashscope-intl.aliyuncs.com",
        "dashscope.aliyuncs.com",
        "generativelanguage.googleapis.com",
        "integrate.api.nvidia.com",
        "models.github.ai",
        "open.bigmodel.cn",
        "openrouter.ai",
        "router.huggingface.co",
    },
)
# Services whose hostname starts with the customer's own resource name: only the suffix is kept.
_KNOWN_ENDPOINT_SUFFIXES = (
    ".openai.azure.com",
    ".services.ai.azure.com",
    ".cognitiveservices.azure.com",
)
# cspell:enable - back to checking.
_LAN_SUFFIXES = (".local", ".lan", ".home", ".internal", ".home.arpa", ".localdomain", ".corp")
# Tailscale and friends hand out addresses from the carrier-grade NAT range.
_CGNAT = ipaddress.ip_network("100.64.0.0/10")  # NOSONAR S1313 - a range to classify, never dialed

# Installers named in a distribution's INSTALLER file that are worth telling apart.
_KNOWN_INSTALLERS = frozenset(
    {"conda", "hatch", "mamba", "micromamba", "pdm", "pip", "pipx", "pixi", "poetry", "rye", "uv"},
)

# CI systems set one of these; a run under one is automation, not a person at a keyboard.
_CI_VARIABLES = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "BUILDKITE",
    "CIRCLECI",
    "JENKINS_URL",
    "TEAMCITY_VERSION",
    "TF_BUILD",
    "TRAVIS",
)

# The environment variables photo-tagger reads. Only their names are reported, never a value: an
# API key variable says "a key is configured", nothing more.
KNOWN_ENV_VARS = (
    "LLAMA_CPP_API_KEY",
    "LLAMA_CPP_BASE_URL",
    "LM_STUDIO_API_KEY",
    "LM_STUDIO_BASE_URL",
    "OLLAMA_API_KEY",
    "OLLAMA_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "PHOTO_TAGGER_BATTERY_FLOOR",
    "PHOTO_TAGGER_BATTERY_RESUME",
    "PHOTO_TAGGER_CONFIG",
    "PHOTO_TAGGER_DUTY_PERCENT",
    "PHOTO_TAGGER_EXIFTOOL",
    "PHOTO_TAGGER_FREQUENCY_PENALTY",
    "PHOTO_TAGGER_JPEG_DIMENSIONS",
    "PHOTO_TAGGER_JPEG_QUALITY",
    "PHOTO_TAGGER_LANG",
    "PHOTO_TAGGER_MAX_PAUSE_MINUTES",
    "PHOTO_TAGGER_MAX_TOKENS",
    "PHOTO_TAGGER_MODEL",
    "PHOTO_TAGGER_RETRIES",
    "PHOTO_TAGGER_TEMPERATURE",
    "PHOTO_TAGGER_TIMEOUT_SECONDS",
    "PHOTO_TAGGER_VIDEO_FRAMES",
    "PHOTO_TAGGER_VIDEO_SHEET_SIZE",
    "PHOTO_TAGGER_WORK_MINUTES",
)

# Image and video formats worth naming. Any other extension a batch or an --ext value holds is only
# counted.
KNOWN_IMAGE_EXTENSIONS = frozenset(
    {
        "3fr",
        "arw",
        "avif",
        "bmp",
        "cap",
        "cr2",
        "cr3",
        "crw",
        "dcr",
        "dng",
        "eip",
        "erf",
        "fff",
        "gif",
        "gpr",
        "heic",
        "heif",
        "hif",
        "iiq",
        "jfif",
        "jpe",
        "jpeg",
        "jpg",
        "jxl",
        "k25",
        "kdc",
        "mef",
        "mos",
        "mrw",
        "nef",
        "nrw",
        "orf",
        "ori",
        "pef",
        "png",
        "ptx",
        "raf",
        "raw",
        "rw2",
        "rwl",
        "sr2",
        "srf",
        "srw",
        "tif",
        "tiff",
        "webp",
        "x3f",
        # Video containers (VIDEO_EXTENSIONS in config.py, without the dot).
        *(extension.removeprefix(".") for extension in VIDEO_EXTENSIONS),
    },
)
OTHER_EXTENSION = "other"

# Output languages a beacon may name. The option is free text and can hold anything, so a language
# outside this list is sent as OTHER_LANGUAGE. These are English names, matched without regard to
# case, because that is how the option is spelled (the GUI offers the same names).
KNOWN_OUTPUT_LANGUAGES = (
    "Arabic",
    "Brazilian Portuguese",
    "Catalan",
    "Chinese",
    "Czech",
    "Danish",
    "Dutch",
    "English",
    "European Portuguese",
    "Finnish",
    "French",
    "German",
    "Greek",
    "Hebrew",
    "Hindi",
    "Hungarian",
    "Indonesian",
    "Italian",
    "Japanese",
    "Korean",
    "Norwegian",
    "Polish",
    "Portuguese",
    "Romanian",
    "Russian",
    "Simplified Chinese",
    "Spanish",
    "Swedish",
    "Thai",
    "Traditional Chinese",
    "Turkish",
    "Ukrainian",
    "Vietnamese",
)
_LANGUAGE_BY_KEY: frozendict[str, str] = frozendict(
    {name.casefold(): name for name in KNOWN_OUTPUT_LANGUAGES},
)
OTHER_LANGUAGE = "other"

# A model id is a name the server chose, but some servers choose a file path (llama-server reports
# its -m path unless --alias is set). Only the file name of such an id is sent.
_MODEL_FILE_SUFFIXES = (
    ".gguf",
    ".ggml",
    ".bin",
    ".safetensors",
    ".pt",
    ".pth",
    ".onnx",
    ".mlx",
    ".llamafile",
)
_WINDOWS_DRIVE = re.compile(r"^[a-z]:[\\/]", re.IGNORECASE)
MAX_MODEL_CHARS = 100
# The slashes in a model hub id such as "qwen/qwen3-vl-30b".
_HUB_ID_SLASHES = 1
# The collector's clamp for a string inside a beacon (MAX_JSON_STR in telemetry/worker.js).
MAX_JOINED_CHARS = 1000
# A stack frame with no safe name: outside every import root, or under a folder whose name is not a
# Python identifier (a folder of photos, a user name with a space in it).
UNKNOWN_MODULE = "?"
# Generated code (a dataclass __init__, a template) runs from a pseudo-file such as "<string>".
_PSEUDO_FILE = re.compile(r"<[a-z_]+>")
# The deepest frames a crash beacon keeps from the whole stack.
MAX_STACK_FRAMES = 40
# The exceptions a crash beacon names from the chain behind the one that escaped.
MAX_CHAINED_EXCEPTIONS = 5
# The libraries a crash most often comes from. A crash beacon reports the versions installed.
CRASH_LIBRARIES = (
    "av",
    "cyclopts",
    "httpx",
    "httpx2",
    "openai",
    "pillow",
    "pydantic",
    "pydantic-ai-slim",
    "pyexiftool",
    "pyside6",
    "rawpy",
)

# Language, an optional script (zh_Hans_CN), and an optional region. What follows must be the end,
# an encoding, or a modifier (see _locale_match). Not \b: "_" is a word character, so with \b
# zh_Hans_CN matched nothing.
_LOCALE_PATTERN = re.compile(
    r"^([a-z]{2,3})(?:[_-][a-z]{4})?(?:[_-]([a-z]{2}|\d{3}))?",
    re.IGNORECASE,
)


def _locale_match(text: str) -> re.Match[str] | None:
    """Match *text* as a locale name, followed by nothing, an encoding, or a modifier."""
    match = _LOCALE_PATTERN.match(text)
    if match is None or text[match.end() : match.end() + 1] not in {"", ".", "@"}:
        return None
    return match


def language_label(language: str) -> str:
    """Return *language* as one of the known language names, or ``other``; never what was typed."""
    return _LANGUAGE_BY_KEY.get(language.strip().casefold(), OTHER_LANGUAGE)


# What a model name is replaced with when it looks like a key or an address in the wrong flag.
REDACTED_MODEL = "redacted"
# How provider keys and tokens start. No model id starts this way, but xAI's own models are in the
# hub organization "xai-org".
_SECRET_START = re.compile(
    r"sk-|rk-|aiza|hf_|gsk_|xai-(?!org(?:/|$))|ghp_|github_pat_|bearer ",
    re.IGNORECASE,
)
# A key is a long run of letters and digits in both cases with no separator, which no model id has:
# ids break their words with "-", "_", ".", ":", or "/".
_TOKEN_RUN = re.compile(r"[A-Za-z0-9]{24,}")
# Some providers' keys are all hexadecimal digits, in one case. So is a digest, which says so. Not
# \b: "_" is a word character, so with \b "key_" hid the key after it.
_HEX_KEY = re.compile(
    r"(?<!sha256[:_-])(?<![0-9a-z])[0-9a-f]{32,}(?![0-9a-z])",
    re.IGNORECASE,
)
# Where a server is. A port has two digits or more, and a host name must end in letters:
# qwen2.5vl:7b and phi3:3.8b are tags, not ports.
_ADDRESS = re.compile(
    r"^(?:(?:\d{1,3}\.){3}\d{1,3}\.?|\[[\da-f:.]+(?:%[\w.-]+)?\])(?::\d+)?$"
    # IPv6 without brackets: two colons or more, and nothing but hexadecimal digits around them.
    r"|^(?=[^:]*:[^:]*:)[\da-f:.]+(?:%[\w.-]+)?$"
    r"|^(?:localhost|[\w.-]+\.[a-z]{2,})\.?:\d{2,5}$"
    # A host of one word has the shape of a tag, so the number decides. A dated tag (2024, 2407,
    # 0711, 1106) is no port that a model server listens on; 1234 is LM Studio's.
    r"|^[\w-]+\.?:(?:1234|[3-9]\d{3}|[1-6]\d{4})$",
    re.IGNORECASE,
)
# A host name with no port, such as gpu.example.com. A model file (gemma3.gguf) has the same shape.
_HOST_NAME = re.compile(r"^[\w.-]+\.[a-z]{2,}\.?$", re.IGNORECASE)
# ".pt" names a model file and Portugal's hosts: losing the name of a model beats naming a host.
# ".vl" (vision language) ends an alias such as Qwen3.VL, and is no domain.
_ENDINGS_OF_NO_HOST = (*(suffix for suffix in _MODEL_FILE_SUFFIXES if suffix != ".pt"), ".vl")
# What follows the "@" of a model, where a login has its host: a digest, a quant (LM Studio adds
# ":2" for a second copy), or what Vertex AI writes. Anything else can be a host.
_DIGEST = r"sha256:[0-9a-f]+"
_QUANT = r"(?:\d+bit|(?:i?q|b?f|fp|int)\d+(?:_[0-9a-z]{1,3})*)(?::\d)?"
_MODEL_VERSION = re.compile(rf"{_DIGEST}|{_QUANT}|latest|default|\d{{3}}|\d{{8}}", re.IGNORECASE)
# A colon before an "@" can end a user name, and then a password follows, which can hold any
# character. Only a digest at the end is sure to be none, and the colon of a URL or a drive is
# skipped (the "?+" never gives it back). A tag with a quant (llava:7b@q4) has the same shape.
_LOGIN = re.compile(
    rf"^(?:https?://|[a-z]:[\\/])?+[^:]*:.*@(?!{_DIGEST}\Z)",
    re.IGNORECASE | re.DOTALL,
)
# No model id has one of these. A query does, and it can carry a key ("llava%3Fkey=...").
_QUERY = re.compile(r"[?#&=]")
# A query, looked for before a folder is cut off: a "/" in its value (a base64 key) would take the
# "?" along, and leave the end of the key as the model. A folder can end in one of these, and one
# that holds it elsewhere costs the name of the model, which beats sending a key.
_QUERY_IN_PATH = re.compile(r"[?#&][^/\\]|=")
# Where a fine-tuned id starts, also behind a host, a folder, or a provider ("openai/ft:...").
_FINE_TUNED = re.compile(r"(?:^|[/\\:])ft:(.*)", re.IGNORECASE | re.DOTALL)


def _unescaped(text: str) -> str:
    """Return *text* with no %-escape left: one escaped twice hides a login or a folder too."""
    while (plain := urllib.parse.unquote(text)) != text:
        text = plain
    return text.strip()


def _looks_like_secret(name: str) -> bool:
    """
    Say whether *name* holds a key, which a beacon must never carry.

    A mistyped flag puts one there: ``--model sk-proj-...``.
    """
    if _SECRET_START.match(name):
        return True
    return any(
        not run.isalpha() and not run.isdigit() and not run.islower() and not run.isupper()
        for run in _TOKEN_RUN.findall(name)
    )


def _is_login(label: str) -> bool:
    """Say whether *label* is a login with no password (``user@host``) and not a model."""
    org, _, model = label.rpartition("/")
    _, at, version = model.partition("@")
    return "@" in org or (bool(at) and _MODEL_VERSION.fullmatch(version) is None)


def _names_a_key_or_server(part: str, *, in_folder: bool = False) -> bool:
    """
    Say whether *part*, one side of the slash in a model id, is a key or a host.

    With *in_folder*, a path led to it, so "llava.pt" is a file there. "gpu.example.pt" is a host in
    Portugal all the same.
    """
    if any(
        (
            _SECRET_START.match(part),
            _HEX_KEY.search(part),
            _ADDRESS.search(part),
        ),
    ):
        return True
    if in_folder and part.lower().endswith(".pt"):
        part = part[: -len(".pt")]
    return bool(_HOST_NAME.match(part)) and not part.lower().endswith(_ENDINGS_OF_NO_HOST)


def model_label(model: str) -> str:
    """
    Return the model name a beacon may carry.

    The name identifies the model, which is the point, but some ids carry more. A path keeps only
    its file name, since a folder can name the person. A fine-tuned OpenAI id
    (``ft:base:org:suffix:id``) keeps only its base model, since the rest names the organization.
    What can be a login with a password is redacted whole: losing the odd model name beats sending
    a part of a password.
    """
    name = _unescaped(model)
    # On the whole id, before anything is cut off: what is left of a password looks like a model.
    # Of a URL, only the scheme is searched for a query here, and the rest below.
    if (
        _looks_like_secret(name)
        or _LOGIN.match(name)
        or _QUERY_IN_PATH.search(name.partition("://")[0])
    ):
        return REDACTED_MODEL
    is_url = "://" in name
    if is_url:
        # Only the path can hold a model name: the host names a server, and the query can carry a
        # key. Cut as typed, since an escaped "?" is part of a folder.
        address = re.split(r"[?#]", model, maxsplit=1)[0].partition("://")[2]
        if _QUERY_IN_PATH.search(_unescaped(address)):
            return REDACTED_MODEL
        name = _unescaped(address.partition("/")[2])
    prefix = ""
    if fine_tuned := _FINE_TUNED.search(name):
        prefix, name = "ft:", fine_tuned[1].rstrip("/\\")
        if "/" in name or "\\" in name:
            # It names a folder, or its organization is in what follows the slash.
            return REDACTED_MODEL
        name = name.partition(":")[0]
    elif is_url:
        name = name.rstrip("/").rpartition("/")[2]
    in_folder = _looks_like_path(name)
    if in_folder:
        name = re.split(r"[\\/]", name.rstrip("/\\"))[-1]
    elif "/" in name and any(mark in name.split("/", 1)[0] for mark in ".:"):
        # registry.corp:5000/llava:latest: the first part is a host, not a hub organization.
        name = name.split("/", 1)[1]
    # Only now: a host or a folder in front of a model is gone, so what is left is all of the label.
    if (
        _QUERY.search(name)
        or _is_login(name)
        or any(_names_a_key_or_server(part, in_folder=in_folder) for part in name.split("/"))
    ):
        return REDACTED_MODEL
    return (prefix + name)[:MAX_MODEL_CHARS]


def _looks_like_path(name: str) -> bool:
    """Say whether a model id is a file path rather than a name like ``qwen/qwen3-vl-30b``."""
    if name.startswith(("/", "~", ".", "\\")) or "\\" in name or _WINDOWS_DRIVE.match(name):
        return True
    # A hub id has one slash (org/model); a deeper relative path is a folder of the user's.
    return name.count("/") > _HUB_ID_SLASHES or (
        "/" in name and name.lower().endswith(_MODEL_FILE_SUFFIXES)
    )


def endpoint_kind(url: str | None) -> str:
    """
    Classify where a model server runs, from its URL, without revealing the URL.

    Returns a known public service's hostname, or one of ``localhost``, ``lan``, ``tailnet``,
    ``public``, and ``invalid``. A private hostname or address never leaves the machine.
    """
    try:
        host = (urlsplit(url or "").hostname or "").lower().rstrip(".")
    except ValueError:
        # urlsplit raises on a malformed bracket ("http://[abc/v1"). The run reports that URL as
        # it would any other it cannot use, instead of crashing on the way to a beacon.
        return ENDPOINT_INVALID
    if not host:
        return ENDPOINT_INVALID
    if (service := _known_service(host)) is not None:
        return service
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return _hostname_kind(host)
    return _address_kind(address)


def _known_service(host: str) -> str | None:
    """Name the public service *host* belongs to, or None when it is none of them."""
    if host in KNOWN_ENDPOINT_HOSTS:
        return host
    return next(
        (suffix.removeprefix(".") for suffix in _KNOWN_ENDPOINT_SUFFIXES if host.endswith(suffix)),
        None,
    )


def _address_kind(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    """Classify an IP address: loopback, a tailnet, a private network, or the internet."""
    if address.is_loopback:
        return ENDPOINT_LOCALHOST
    if address in _CGNAT:
        return ENDPOINT_TAILNET
    if address.is_private or address.is_link_local:
        return ENDPOINT_LAN
    return ENDPOINT_PUBLIC


def _hostname_kind(host: str) -> str:
    """Classify a hostname that is not an IP address."""
    if host == "localhost" or host.endswith(".localhost"):
        return ENDPOINT_LOCALHOST
    if host.endswith(".ts.net"):
        return ENDPOINT_TAILNET
    if "." not in host or host.endswith(_LAN_SUFFIXES):
        return ENDPOINT_LAN
    return ENDPOINT_PUBLIC


def _distribution() -> importlib.metadata.Distribution | None:
    try:
        return importlib.metadata.distribution("photo-tagger")
    except importlib.metadata.PackageNotFoundError:
        return None


def install_method() -> str:
    """
    Name how photo-tagger was installed: app, editable, git, conda, uv-tool, pipx, venv, or system.

    ``app`` is the bundled desktop app and ``editable`` a development checkout; ``source`` means it
    runs without being installed at all. The install location itself is never reported.
    """
    if getattr(sys, "frozen", False):
        return "app"
    dist = _distribution()
    if dist is None:
        return "source"
    return _direct_url_method(dist) or _prefix_method()


def _direct_url_method(dist: importlib.metadata.Distribution) -> str | None:
    """Recognize a development checkout or a git install from the install record."""
    try:
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except ValueError:
        return None
    if not isinstance(direct, dict):
        return None
    dir_info = direct.get("dir_info")
    if isinstance(dir_info, dict) and dir_info.get("editable"):
        return "editable"
    return "git" if "vcs_info" in direct else None


def _prefix_method() -> str:
    """Recognize the environment kind from where the interpreter lives, never reporting where."""
    prefix = Path(sys.prefix)
    posix = prefix.as_posix().lower()
    if (prefix / "conda-meta").is_dir():
        return "conda"
    if "/uv/tools/" in posix:
        return "uv-tool"
    if "/pipx/venvs/" in posix:
        return "pipx"
    return "venv" if sys.prefix != sys.base_prefix else "system"


def installer() -> str:
    """Name the tool that installed photo-tagger (uv, pip, conda, ...), "other", or ""."""
    dist = _distribution()
    name = ((dist.read_text("INSTALLER") if dist else None) or "").strip().lower()
    if not name:
        return ""
    return name if name in _KNOWN_INSTALLERS else "other"


def system_locale(hint: str | None = None) -> str:
    """
    Return the OS locale as a language tag such as ``de_DE``, or "" when there is none.

    *hint* is a locale name from elsewhere (the GUI passes Qt's), used before the environment. Only
    the language and region survive: an encoding or a modifier is dropped.
    """
    candidates = [
        hint,
        os.environ.get("LC_ALL"),
        os.environ.get("LC_MESSAGES"),
        os.environ.get("LANG"),
        locale.getlocale()[0],
    ]
    for candidate in candidates:
        if candidate and (match := _locale_match(candidate)):
            language, region = match.groups()
            return f"{language.lower()}_{region.upper()}" if region else language.lower()
    return ""


def extension_list(extensions: Iterable[str]) -> str:
    """
    Name the known image formats among *extensions*, sorted and comma-joined.

    Case and dots do not matter. Anything else becomes a single "other", so an unusual suffix a user
    typed never leaves the machine.
    """
    cleaned = {ext.strip().lstrip(".").lower() for ext in extensions}
    cleaned.discard("")
    known = sorted(cleaned & KNOWN_IMAGE_EXTENSIONS)
    return ",".join([*known, OTHER_EXTENSION] if cleaned - KNOWN_IMAGE_EXTENSIONS else known)


def local_clock(now: datetime | None = None) -> tuple[int, int, int]:
    """Return ``(utc_offset_minutes, local_hour, local_weekday)``, Monday being weekday 0."""
    local = (now or datetime.now(tz=UTC)).astimezone()
    offset = local.utcoffset()
    minutes = int(offset.total_seconds() // 60) if offset is not None else 0
    return minutes, local.hour, local.weekday()


def running_in_ci() -> bool:
    """Return True when a CI system's marker variable is set."""
    return any(
        (value := os.environ.get(name)) and value.strip().lower() not in {"0", "false", "no"}
        for name in _CI_VARIABLES
    )


def attached_terminal() -> bool:
    """Return True when a person could be watching: stdin and stderr are both terminals."""
    try:
        return sys.stdin.isatty() and sys.stderr.isatty()
    except AttributeError, ValueError:
        # A missing or closed stream (a GUI app launched from Finder) is no terminal.
        return False


def env_var_names(environ: Mapping[str, str] | None = None) -> str:
    """Name the photo-tagger variables that are set, sorted and comma-joined, never their values."""
    source = os.environ if environ is None else environ
    return ",".join(sorted(name for name in KNOWN_ENV_VARS if source.get(name)))


def joined(names: Iterable[str]) -> str:
    """
    Sort and comma-join *names*, dropping duplicates and blanks.

    The collector clamps a string at MAX_JOINED_CHARS, which would cut a name in half, so a longer
    list stops at the last whole name that fits.
    """
    kept: list[str] = []
    length = -1
    for name in sorted({name for name in names if name}):
        if length + len(name) + 1 > MAX_JOINED_CHARS:
            continue  # a later, shorter name may still fit
        length += len(name) + 1
        kept.append(name)
    return ",".join(kept)


def changed_settings(current: DataclassInstance, baseline: DataclassInstance) -> str:
    """Name the dataclass fields where *current* differs from *baseline*, sorted and joined."""
    return joined(
        field.name
        for field in fields(current)
        if getattr(current, field.name) != getattr(baseline, field.name)
    )


def config_key_names(
    config: Mapping[str, object],
    known: Mapping[str, frozenset[str]],
) -> tuple[str, int]:
    """
    Name the keys a config file sets, as ``table.key``, and count the ones photo-tagger ignores.

    *known* maps each table to its keys, with ``""`` for the top level. An unknown key is counted,
    never named: it is text a user typed, and it could say anything.
    """
    found: list[str] = []
    unknown = 0
    for key, value in config.items():
        if isinstance(value, dict):
            table_keys = known.get(key)
            for inner in value:
                if table_keys is not None and inner in table_keys:
                    found.append(f"{key}.{inner}")
                else:
                    unknown += 1
        elif key in known.get("", frozenset()):
            found.append(key)
        else:
            unknown += 1
    return joined(found), unknown


def quantile(values: Sequence[float], q: float) -> float:
    """Return the *q* quantile of *values* by linear interpolation, or 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


# Upper bounds (exclusive, in seconds) and the label of each bucket; past the last, the top label.
_CLIP_LENGTHS = ((10.0, "<10s"), (60.0, "10s-1m"), (300.0, "1-5m"), (1800.0, "5-30m"))
_DECODE_TIMES = ((1.0, "<1s"), (5.0, "1-5s"), (20.0, "5-20s"))


def clip_length_bucket(seconds: Sequence[float]) -> str:
    """
    Bucket the median length of a run's videos, or "" for a run without one.

    Coarse on purpose: an exact length, next to a model and a time of day, could single out a clip.

    Examples:
        >>> clip_length_bucket([4.0, 30.0, 45.0])
        '10s-1m'
        >>> clip_length_bucket([3600.0])
        '30m+'
    """
    return _bucket(seconds, _CLIP_LENGTHS, "30m+")


def decode_time_bucket(seconds: Sequence[float]) -> str:
    """
    Bucket the median time a run took to build a video's contact sheet, or "".

    Examples:
        >>> decode_time_bucket([0.4, 2.5])
        '1-5s'
    """
    return _bucket(seconds, _DECODE_TIMES, "20s+")


def _bucket(values: Sequence[float], bounds: tuple[tuple[float, str], ...], top: str) -> str:
    """Return the label of the bucket the median of *values* falls in; "" without values."""
    if not values:
        return ""
    middle = quantile(values, 0.5)
    return next((label for bound, label in bounds if middle < bound), top)


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of *values*, or 0.0 when empty."""
    return sum(values) / len(values) if values else 0.0


# photo-tagger's own package folder, for telling its modules from a user's folder of that name.
_PACKAGE_DIR = Path(__file__).resolve().parent.parent


def _own_module(parts: tuple[str, ...]) -> str | None:
    """
    Name photo-tagger's own module in a frame's path parts, or None.

    The last ``photo_tagger`` folder in the path counts only when what follows it is a module this
    package really has. A user's script under a folder of that name (``~/photo_tagger/client/x.py``)
    would otherwise be reported with its folder, file, and function names, and a virtualenv inside
    such a folder lost every library frame to it.
    """
    if "photo_tagger" not in parts:
        return None
    anchor = len(parts) - 1 - parts[::-1].index("photo_tagger")
    below = parts[anchor + 1 :]
    if not below:
        # A file named photo_tagger.py is a user's script, not this package.
        return None
    dotted = _dotted(parts[anchor:])
    if getattr(sys, "frozen", False):
        # The bundled app keeps its modules in an archive, with no .py file on disk to look for.
        return dotted if dotted in sys.modules else None
    module = _PACKAGE_DIR.joinpath(*below)
    if not module.with_suffix(".py").is_file() and not (module / "__init__.py").is_file():
        return None
    return dotted


def frame_module(filename: str, roots: Sequence[str] | None = None) -> str:
    """
    Name the module a stack frame ran in, or :data:`UNKNOWN_MODULE`.

    A frame's file path can hold the user's name and folders, so only the part below an import root
    (a ``sys.path`` entry) is kept, and only when every part is a Python identifier: a package path
    such as ``pydantic_ai.agent``, never a folder of photos. photo-tagger's own modules are found by
    the package name, so a checkout and the bundled app name them too.
    """
    if _PSEUDO_FILE.fullmatch(filename):
        return filename
    if filename.startswith("<frozen ") and filename.endswith(">"):
        return _dotted(filename.removeprefix("<frozen ").removesuffix(">").split("."))
    path = Path(filename)
    # A path with no name ("" from code compiled without a file name, or "/") has no suffix to
    # drop, and with_suffix would raise: that error would cost the whole crash beacon.
    parts = path.with_suffix("").parts if path.name else ()
    if (own := _own_module(parts)) is not None:
        return own
    if not path.is_absolute():
        # A script run by a relative path is the user's own file, in a folder of theirs.
        return UNKNOWN_MODULE
    roots = _import_roots() if roots is None else roots
    # A file reached through a symlink lies below its root only by its real path.
    for candidate in dict.fromkeys([path, Path(os.path.realpath(path))]):
        if (below := _below_root(candidate, roots)) is not None:
            # The root itself is "." below the root, which has no name either.
            return _dotted(below.with_suffix("").parts) if below.name else UNKNOWN_MODULE
    return UNKNOWN_MODULE


def _below_root(path: Path, roots: Sequence[str]) -> Path | None:
    """Return *path* relative to the longest root that holds it, or None."""
    # The longest root first, so site-packages wins over the Python directory that holds it.
    for root in sorted(roots, key=len, reverse=True):
        if path.is_relative_to(root):
            return path.relative_to(root)
    return None


def _dotted(parts: Sequence[str]) -> str:
    """Join module path parts with dots, or name no module if a part is not an identifier."""
    names = list(parts)
    if names and names[-1] == "__init__":
        names.pop()
    if names and all(name.isidentifier() for name in names):
        return ".".join(names)
    return UNKNOWN_MODULE


def _import_roots() -> list[str]:
    """
    Return the folders library code is imported from: the standard library and site-packages.

    Any other ``sys.path`` entry (the working directory, a folder a user put on ``PYTHONPATH``) can
    sit in their home folder and name it, so a frame there names no module.
    """
    paths = sysconfig.get_paths()
    roots = [paths[key] for key in ("stdlib", "platstdlib", "purelib", "platlib") if key in paths]
    if site.ENABLE_USER_SITE and (user_site := site.getusersitepackages()):
        roots.append(user_site)
    if bundle := getattr(sys, "_MEIPASS", None):
        roots.append(str(bundle))  # the PyInstaller app, whose modules live under its own folder
    absolute = [root for root in dict.fromkeys(roots) if Path(root).is_absolute()]
    # A root can be a symlink (the macOS runner's tool cache is one), and a module's file then names
    # the real folder: list both, or the standard library itself reads as the user's own code.
    return list(dict.fromkeys([*absolute, *(os.path.realpath(root) for root in absolute)]))


def stack_frames(tb: TracebackType | None) -> list[tuple[str, str, int]]:
    """
    Return each frame of *tb*, outermost first, as ``(module, function, line)``.

    No file path, source line, or local value is kept. Frames from outside recognized library roots
    (``UNKNOWN_MODULE``) also redact their function name to ``?`` so user script identifiers never
    leave the machine.
    """
    roots = _import_roots()
    out: list[tuple[str, str, int]] = []
    for frame in traceback.extract_tb(tb):
        module = frame_module(frame.filename, roots)
        function = UNKNOWN_MODULE if module == UNKNOWN_MODULE else frame.name
        out.append((module, function, frame.lineno or 0))
    return out


def _known_module(name: str, roots: Sequence[str]) -> bool:
    """
    Say whether module *name* is photo-tagger's, the standard library's, or a library's.

    A class defined in a user's own script or plugin would name it, as a stack frame there would. So
    the module counts only when its file lies under an import root, the rule of
    :func:`frame_module`.
    """
    if name == "builtins" or name in sys.builtin_module_names:
        return True
    file = getattr(sys.modules.get(name), "__file__", None)
    return isinstance(file, str) and frame_module(file, roots) != UNKNOWN_MODULE


def exception_name(cls: type[BaseException], roots: Sequence[str] | None = None) -> str:
    """Name the class *cls*, or :data:`UNKNOWN_MODULE` when it comes from a user's own code."""
    known = _known_module(cls.__module__, _import_roots() if roots is None else roots)
    return cls.__name__ if known else UNKNOWN_MODULE


def exception_module(cls: type[BaseException], roots: Sequence[str] | None = None) -> str:
    """Name the module that defines *cls*, by the rule of :func:`exception_name`."""
    known = _known_module(cls.__module__, _import_roots() if roots is None else roots)
    return cls.__module__ if known else UNKNOWN_MODULE


def exception_chain(exc: BaseException) -> str:
    """
    Name *exc* and the exceptions behind it, outermost first: ``"FieldError<KeyError"``.

    It follows ``raise ... from`` and the implicit context the way a traceback prints them, and
    stops at :data:`MAX_CHAINED_EXCEPTIONS` names or at a loop. A user's own class is ``?``.
    """
    roots = _import_roots()
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(names) < MAX_CHAINED_EXCEPTIONS:
        seen.add(id(current))
        names.append(exception_name(type(current), roots))
        implicit = None if current.__suppress_context__ else current.__context__
        current = current.__cause__ or implicit
    return "<".join(names)


def library_versions(names: Iterable[str] = CRASH_LIBRARIES) -> str:
    """Return ``name=version`` for each library in *names* that is installed, comma-joined."""
    found: list[str] = []
    for name in names:
        try:
            found.append(f"{name}={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    return ",".join(found)


def marked_label(marked: bool | None) -> str:  # noqa: FBT001 - names the value not a switch.
    """Name the XMP Marked choice the way telemetry reports it."""
    if marked is None:
        return "unset"
    return "copyrighted" if marked else "public-domain"

"""
Property-based tests for the privacy promise of the telemetry reducers.

Each reducer turns something of the user's (a URL, a model path, a stack frame) into a coarse label.
The example tests list known shapes. These generate the shapes nobody listed, and check that the
label still comes from the closed set, or keeps none of the user's folder names.
"""

import ipaddress
import urllib.parse

from hypothesis import (
    given,
    strategies as st,
)

from photo_tagger.telemetry.facts import (
    _KNOWN_ENDPOINT_SUFFIXES,
    _LANGUAGE_BY_KEY,
    _PSEUDO_FILE,
    ENDPOINT_INVALID,
    ENDPOINT_LAN,
    ENDPOINT_LOCALHOST,
    ENDPOINT_PUBLIC,
    ENDPOINT_TAILNET,
    KNOWN_ENDPOINT_HOSTS,
    MAX_JOINED_CHARS,
    MAX_MODEL_CHARS,
    OTHER_LANGUAGE,
    REDACTED_MODEL,
    UNKNOWN_MODULE,
    endpoint_kind,
    frame_module,
    joined,
    language_label,
    mean,
    model_label,
    quantile,
)


_KINDS = {ENDPOINT_INVALID, ENDPOINT_LAN, ENDPOINT_LOCALHOST, ENDPOINT_PUBLIC, ENDPOINT_TAILNET}
_SERVICES = KNOWN_ENDPOINT_HOSTS | {suffix.removeprefix(".") for suffix in _KNOWN_ENDPOINT_SUFFIXES}

# A hostname label of a user's own network.
_LABEL = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=10)
# A URL as a user types it: a scheme, a host or an address, maybe a port, maybe a path.
urls = st.tuples(
    st.sampled_from(["http://", "https://", "", "ftp://"]),
    st.one_of(
        st.lists(_LABEL, min_size=1, max_size=4).map(".".join),
        st.ip_addresses(v=4).map(str),
        st.ip_addresses(v=6).map(lambda address: f"[{address}]"),
    ),
    st.sampled_from(["", ":8080", ":1234"]),
    st.sampled_from(["", "/v1", "/api/chat"]),
).map("".join)
# Folder names in upper case and file names in lower case, so a leaked folder is easy to spot.
_FOLDER = st.text(alphabet="ABCDEFGHIJKLMNOP", min_size=3, max_size=8)
_FILE = st.text(alphabet="abcdefghij-_.", min_size=1, max_size=12)
# What a model id can stand behind.
_BEFORE_MODEL = st.sampled_from(
    [
        "/models/",
        "~/",
        "C:\\",
        "\\\\server\\",
        "https://api.example.com/v1/",
        "registry.corp:5000/",
        "openai/",
        "ft:",
    ],
)
# A login: a user, a password with any character in it, and a host, also one like a quant.
_LOGIN = st.builds(
    "{}:{}@{}".format,
    st.text(alphabet="abcdefghij-_.", min_size=2, max_size=8),
    st.text(alphabet="XYZ:/\\@%0125", min_size=1, max_size=12),
    st.sampled_from(["host", "gpu.example.com", "10.0.0.5:11434", "q4_k_m", "latest", "001"]),
)
_ROOT = "/usr/lib/python3.14"
# A path at the import root or below it, the root itself and "." and ".." included.
_UNDER_ROOT = st.lists(_FILE | st.sampled_from([".", "..", "__init__.py"]), max_size=3).map(
    lambda parts: "/".join([_ROOT, *parts]),
)


@given(st.text() | urls)
def test_an_endpoint_is_always_a_coarse_kind(url: str) -> None:
    """Any text, URL-shaped or not, gives one of the fixed kinds or a known public service."""
    assert endpoint_kind(url) in _KINDS | _SERVICES


@given(st.ip_addresses(), st.sampled_from(["http://", "https://"]))
def test_an_address_is_classified_by_its_range(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
    scheme: str,
) -> None:
    """The kind of an address follows the standard library's view of its range."""
    host = f"[{address}]" if address.version == 6 else str(address)  # noqa: PLR2004 - IPv6.

    kind = endpoint_kind(f"{scheme}{host}:8080/v1")

    if address.is_loopback:
        assert kind == ENDPOINT_LOCALHOST
    elif address.is_private or address.is_link_local:
        assert kind in {ENDPOINT_LAN, ENDPOINT_TAILNET}
    else:
        assert kind in {ENDPOINT_PUBLIC, ENDPOINT_TAILNET}


@given(st.text())
def test_a_language_label_is_a_known_name_or_other(language: str) -> None:
    """The output language is free text, so only a known name may leave the machine."""
    assert language_label(language) in {*_LANGUAGE_BY_KEY.values(), OTHER_LANGUAGE}


@given(st.text())
def test_a_model_label_has_a_bounded_length(model: str) -> None:
    """The collector clamps strings, so a long id is cut here, not in the middle of the beacon."""
    assert len(model_label(model)) <= MAX_MODEL_CHARS


@given(
    st.sampled_from(["/", "~/", "./", "C:\\", "\\\\server\\"]),
    st.lists(_FOLDER, min_size=1, max_size=4),
    _FILE,
    st.sampled_from([".gguf", ".safetensors", ".bin"]),
)
def test_a_model_path_keeps_none_of_its_folders(
    root: str,
    folders: list[str],
    name: str,
    suffix: str,
) -> None:
    """A model served from a file names the file only: a folder can name the person."""
    separator = "\\" if "\\" in root else "/"
    label = model_label(root + separator.join([*folders, name + suffix]))

    assert not any(folder in label for folder in folders)


def _escaped(text: str, times: int) -> str:
    """Return *text* with its special characters %-escaped, *times* over."""
    for _ in range(times):
        text = urllib.parse.quote(text, safe="")
    return text


@given(
    st.just("") | _BEFORE_MODEL,
    _LOGIN,
    st.sampled_from(["", "/llava", "/org/llava:7b", "\\llava"]),
    st.integers(min_value=0, max_value=2),
)
def test_a_login_with_a_password_is_redacted(
    before: str,
    login: str,
    after: str,
    times: int,
) -> None:
    """No part of a password goes out, whatever is in it, around it, or escaped."""
    assert model_label(before + _escaped(login, times) + after) == REDACTED_MODEL


@given(
    _BEFORE_MODEL,
    st.lists(
        st.tuples(st.sampled_from(["", "ft:", "a@", "a:", "?", "#"]), _FOLDER).map("".join),
        min_size=2,
        max_size=4,
    ),
    st.sampled_from(["llava", "llava:7b", "llava@q4", "llava.gguf"]),
    st.integers(min_value=1, max_value=2),
)
def test_an_escaped_folder_is_not_in_the_label(
    before: str,
    folders: list[str],
    name: str,
    times: int,
) -> None:
    """A folder is dropped, or takes the name with it, also with its separators escaped."""
    separator = "\\" if "\\" in before else "/"
    label = model_label(before + _escaped(separator.join([*folders, name]), times))

    assert not any(folder[-3:] in label for folder in folders)


@given(st.lists(_FOLDER, min_size=1, max_size=4), _FILE)
def test_a_frame_outside_the_import_roots_names_no_module(folders: list[str], name: str) -> None:
    """A script in the user's own folder names no module, so the beacon holds no folder."""
    path = "/" + "/".join([*folders, f"{name}.py"])

    module = frame_module(path, roots=[_ROOT])

    assert module == UNKNOWN_MODULE


@given(st.text() | _UNDER_ROOT)
def test_a_frame_module_is_dotted_identifiers_or_unknown(filename: str) -> None:
    """Whatever a frame's file name is, the beacon gets a module path or the unknown marker."""
    module = frame_module(filename, roots=[_ROOT])

    assert (
        module == UNKNOWN_MODULE
        or _PSEUDO_FILE.fullmatch(module)
        or all(part.isidentifier() for part in module.split("."))
    )


# The callers join extensions, variable names, and known configuration keys: none holds a comma.
@given(st.lists(st.text(alphabet=st.characters(exclude_characters=","), max_size=60)))
def test_a_joined_list_fits_the_collector_and_cuts_no_name(names: list[str]) -> None:
    """The joined list stays under the clamp, and each name in it is one of the input names."""
    out = joined(names)

    assert len(out) <= MAX_JOINED_CHARS
    if out:
        assert set(out.split(",")) <= set(names)


@given(
    st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=1),
    st.floats(0, 1),
    st.floats(0, 1),
)
def test_a_quantile_lies_in_the_range_and_grows_with_q(
    values: list[float],
    low: float,
    high: float,
) -> None:
    """A quantile is between the smallest and the largest value, and a higher q never lowers it."""
    low, high = sorted((low, high))
    tolerance = 1e-6 * max(1.0, *map(abs, values))

    assert min(values) - tolerance <= quantile(values, low) <= max(values) + tolerance
    assert quantile(values, low) <= quantile(values, high) + tolerance
    assert min(values) - tolerance <= mean(values) <= max(values) + tolerance

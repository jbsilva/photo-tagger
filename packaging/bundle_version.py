"""
Turn the package version into the version string that a macOS app bundle accepts.

photo-tagger.spec imports this at build time. It is a module of its own so that the tests can check
it without PyInstaller.
"""

import re


# PEP 440: an optional epoch ("1!"), then the release ("1.2.3"), then pre, post, dev, and local
# parts. Only the release part means something to macOS.
_RELEASE = re.compile(r"^v?(?:\d+!)?(\d+(?:\.\d+)*)", re.IGNORECASE)


def macos_bundle_version(version: str) -> str:
    """
    Return the release part of a PEP 440 *version* as 1 to 3 integers joined by dots.

    CFBundleVersion and CFBundleShortVersionString accept only that form, so "1.2.0rc1" and
    "1.2.0.dev3+g1a2b" both become "1.2.0".
    """
    match = _RELEASE.match(version.strip())
    if match is None:
        msg = f"not a PEP 440 version: {version!r}"
        raise ValueError(msg)
    return ".".join(str(int(part)) for part in match.group(1).split(".")[:3])

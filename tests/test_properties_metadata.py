"""
Property-based tests for the metadata codec: a write, and the read that follows it.

``test_metadata_codec.py`` pins known shapes, and ``test_metadata_exiftool.py`` runs the real
program on a few. These stand a dict in for the file and check what a rerun relies on for any
keyword and caption: what was written reads back, a second write finds nothing to change, and a
value reaches ExifTool as it was given.
"""

import html
import unicodedata

from hypothesis import (
    given,
    strategies as st,
)

from photo_tagger.keywords import fold_key
from photo_tagger.metadata.codec import (
    accumulate_keyword_blocks,
    build_write_payload,
    changed_payload,
    dedup_keyword_set,
    escaped_for_arguments,
    fit_iptc,
)
from photo_tagger.models import KeywordSet


# Words that share a long start, in one to four bytes per letter: the IPTC cut at 64 bytes then
# falls in the middle of a letter, or leaves two keywords alike.
_TERM = st.builds(
    lambda start, end: (start + end).strip(),
    st.sampled_from(["", "a" * 62, "é" * 31, "鳥" * 21, "🦆" * 15]),
    st.text(alphabet="abé鳥🦆 ", min_size=1, max_size=8),
).filter(bool)


def _cut(term: str) -> str:
    """Return what two terms share when one is the IPTC cut of the other, whatever the case."""
    return fold_key(term.encode()[:64].decode(errors="ignore"))


# No two alike once cut: the reader takes the shorter for the IPTC copy of the longer, on purpose
# (see ``_drop_iptc_cuts``). It cuts each accent also as a mark of its own, which takes more bytes.
_terms = st.lists(
    _TERM,
    max_size=6,
    unique_by=(str.casefold, _cut, lambda term: _cut(unicodedata.normalize("NFD", term))),
)
keyword_sets = st.builds(KeywordSet, subject=_terms, hierarchical=_terms, weighted=_terms)
_caption = st.none() | st.text(alphabet="abé鳥 ", max_size=80).map(str.strip)


def _as_read(payload: dict[str, str | list[str]]) -> dict[str, object]:
    """Return what a read of a file holding *payload* reports: the family in place of the group."""
    block: dict[str, object] = {}
    for tag, value in payload.items():
        group, _, name = tag.removesuffix("-x-default").partition(":")
        if value not in ("", []):  # a blank write deletes the tag
            block[f"{group.partition('-')[0]}:{name}"] = value
    return block


@given(keyword_sets)
def test_the_keywords_written_are_the_keywords_read(keywords: KeywordSet) -> None:
    """The cut copies in IPTC never come back as keywords of their own."""
    payload = fit_iptc(build_write_payload(keywords, None, None, use_sidecar=False))

    found = KeywordSet()
    accumulate_keyword_blocks([_as_read(payload)], found)
    dedup_keyword_set(found)

    assert found == keywords


@given(keyword_sets, _caption, _caption, st.booleans())
def test_a_second_write_changes_nothing(
    keywords: KeywordSet,
    title: str | None,
    description: str | None,
    use_sidecar: bool,  # noqa: FBT001 - hypothesis passes it by position.
) -> None:
    """A rerun leaves a file that already holds every value untouched."""
    payload = build_write_payload(keywords, description, title, use_sidecar=use_sidecar)
    if not use_sidecar:
        payload = fit_iptc(payload)

    assert changed_payload(payload, _as_read(payload), use_sidecar=use_sidecar) == {}


@given(st.dictionaries(st.sampled_from(["XMP:A", "XMP:B"]), st.text() | st.lists(st.text())))
def test_a_value_reaches_exiftool_as_it_was_given(tags: dict[str, str | list[str]]) -> None:
    """No value ends its argument line early, and none loses its first space."""
    sent = escaped_for_arguments({"tags": tags, "params": []})
    is_html = "-E" in sent["params"]

    for tag, value in tags.items():
        given_items = value if isinstance(value, list) else [value]
        sent_items = sent["tags"][tag] if isinstance(value, list) else [sent["tags"][tag]]
        assert not any("\n" in item or "\r" in item or item[:1] == " " for item in sent_items)
        decoded = [html.unescape(item) for item in sent_items] if is_html else sent_items
        assert decoded == given_items

"""
Read a keyword file: a Lightroom export (``.txt`` or ``.csv``), or a list of terms and paths.

This module turns the file into entries, one per line: a chain from root to leaf, and the synonyms
of the leaf. What the entries match is the business of :mod:`photo_tagger.vocabulary.matcher`.
"""

import csv
import io
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from loguru import logger

from photo_tagger.config import CONFIG_PATH_HINT
from photo_tagger.errors import PhotoTaggerError
from photo_tagger.keywords import parse_hierarchical_keyword


if TYPE_CHECKING:
    from pathlib import Path


class VocabularyError(PhotoTaggerError):
    """The vocabulary file is missing, unreadable, or contains no usable terms."""


# Past this size the file is the wrong file rather than a big catalog. It is generous on purpose:
# a Lightroom catalog that has been tagged by a tool rather than by hand runs to six figures of
# keywords, and refusing one of those would be refusing the very catalog a vocabulary is for.
# Whatever the limit, checking it early beats reading a gigabyte of something else into memory.
_MAX_FILE_CHARS = 5_000_000

# What the on-disk size has to be divided by before it can be compared with a character count.
_UTF8_MAX_BYTES_PER_CHAR = 4

# A comment needs a space after the hash. Lightroom catalogs are full of hashtag-shaped keywords
# ("#Diversity", "#1"), and dropping those as comments loses real terms; nobody writes a comment
# without the space.
COMMENT_RE = re.compile(r"^#(\s|$)")
_SYNONYM_RE = re.compile(r"\{([^{}]*)\}")

# How far a tab indents a vocabulary line (see _indent_width).
_TAB_WIDTH = 4


def _clean_segment(segment: str) -> str:
    """
    Strip whitespace and Lightroom's "do not export" brackets from one chain segment.

    Examples:
        >>> _clean_segment("  [Private]  ")
        'Private'
    """
    stripped = segment.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1].strip()
    return stripped


@dataclass(slots=True)
class KeywordEntry:
    """One parsed vocabulary line: its root-to-leaf chain and any synonyms of the leaf."""

    chain: list[str]
    synonyms: list[str] = field(default_factory=list)


def _split_synonyms(line: str) -> tuple[str, list[str]]:
    """
    Pull ``{synonym}`` groups off *line*, returning the bare name and the synonyms.

    Examples:
        >>> _split_synonyms("Osprey {Sea Hawk} {Fish Hawk}")
        ('Osprey', ['Sea Hawk', 'Fish Hawk'])
    """
    synonyms = [syn.strip() for syn in _SYNONYM_RE.findall(line) if syn.strip()]
    return _SYNONYM_RE.sub("", line).strip(), synonyms


def _explicit_chain(name: str) -> list[str] | None:
    """
    Read a one-line hierarchy path, or None when *name* is a plain term.

    Accepts Lightroom's ``Animal|Bird|Osprey`` and the model's leaf-first ``Osprey<Bird<Animal``.

    Examples:
        >>> _explicit_chain("Animal|Bird|Osprey")
        ['Animal', 'Bird', 'Osprey']
        >>> _explicit_chain("Osprey<Bird<Animal")
        ['Animal', 'Bird', 'Osprey']
        >>> _explicit_chain("Osprey") is None
        True
    """
    if "<" in name or ">" in name:
        _, parts = parse_hierarchical_keyword(name)
        return [seg for seg in (_clean_segment(p) for p in parts) if seg] or None
    if "|" in name:
        return [seg for seg in (_clean_segment(p) for p in name.split("|")) if seg] or None
    return None


def _indent_width(line: str) -> int:
    """
    Return the width of *line*'s indentation, a tab counting as the run up to the next 4 columns.

    Counted as one character each, a tab and a space were the same depth, so a file indented with
    tabs in one place and spaces in another put children under the wrong parent.
    """
    expanded = line.expandtabs(_TAB_WIDTH)
    return len(expanded) - len(expanded.lstrip())


def _flag_prefix_len(row: list[str]) -> int:
    """
    Count the leading single-letter option columns of a CSV row.

    The last field is never counted, so a row whose keyword is itself one letter still has a
    keyword.
    """
    length = 0
    while length < len(row) - 1 and len(row[length].strip()) <= 1:
        length += 1
    return length


def extract_lightroom_csv_keywords(text: str) -> str | None:
    """
    Lift the keyword column out of a Lightroom CSV keyword export, or return None.

    Lightroom's *Metadata > Export Keywords* offers two shapes of the same list. The ``.txt`` is the
    indented list :func:`parse_keyword_lines` reads as-is; the ``.csv`` wraps it in four option
    columns ("Include On Export" and friends) and hides the indentation inside the last field. So
    without this, the CSV parses into terms like ``Y,Y,Y,N,Osprey`` that match nothing, and the
    whole hierarchy is lost: a vocabulary that silently snaps no keyword at all, which strict mode
    turns into a run that drops every one.

    Detection reads the shape rather than the header text, which Lightroom translates: every data
    row must open with the same run of single-letter flags. Column *count* is no help, because
    Lightroom does not quote a keyword that contains a comma ("Gdansk, Poland" arrives as two
    fields), so everything from the flags to the end of the row is joined back together.
    """
    if "," not in text.lstrip().partition("\n")[0]:
        return None
    try:
        rows = [row for row in csv.reader(io.StringIO(text)) if any(f.strip() for f in row)]
    except csv.Error:
        return None
    if len(rows) < 2:  # noqa: PLR2004 - a header and one keyword is the smallest real export
        return None

    prefixes = [_flag_prefix_len(row) for row in rows]
    # The header names its columns, so it has no flag prefix. Drop it only when it looks like one.
    if prefixes[0] == 0 and all(length > 0 for length in prefixes[1:]):
        rows, prefixes = rows[1:], prefixes[1:]
    if (columns := min(prefixes)) == 0:
        return None

    # A quoted field can hold a line break, which would otherwise split one keyword into two.
    keywords = [",".join(row[columns:]).replace("\r", " ").replace("\n", " ") for row in rows]
    return "\n".join(keywords) if any(keyword.strip() for keyword in keywords) else None


def read_vocabulary_text(path: Path) -> str:
    """Read a UTF-8 vocabulary or keyword-export file while enforcing :data:`_MAX_FILE_CHARS`."""
    try:
        # Size before contents: len(text) can only be measured once the whole file is in memory,
        # and pointing --vocabulary at a disk image should not cost a gigabyte of it. UTF-8 never
        # spends more than four bytes on a character, so a file this big is over the limit too.
        if path.stat().st_size > _MAX_FILE_CHARS * _UTF8_MAX_BYTES_PER_CHAR:
            logger.error("vocabulary_file_too_large", file=str(path), bytes=path.stat().st_size)
            msg = f"Vocabulary file {path} is larger than {_MAX_FILE_CHARS} characters"
            raise VocabularyError(msg)
        # utf-8-sig, not utf-8: Notepad and Excel write a BOM, and read as plain UTF-8 it becomes
        # part of the first keyword, which then goes back onto photos as a near-duplicate.
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.error("vocabulary_read_failed", file=str(path), error=str(exc))
        msg = f"Could not read vocabulary file {path}: {exc}. {CONFIG_PATH_HINT}."
        raise VocabularyError(msg) from exc
    except UnicodeDecodeError as exc:
        logger.error("vocabulary_decode_failed", file=str(path), error=str(exc))
        msg = f"Vocabulary file {path} is not valid UTF-8 text"
        raise VocabularyError(msg) from exc

    if len(text) > _MAX_FILE_CHARS:
        logger.error("vocabulary_file_too_large", file=str(path), chars=len(text))
        msg = f"Vocabulary file {path} is larger than {_MAX_FILE_CHARS} characters"
        raise VocabularyError(msg)
    return text


def _unwind_stack(stack: list[tuple[int, str]], indent: int) -> None:
    """Drop ancestors at or deeper than *indent* so sibling or shallower lines attach cleanly."""
    while stack and stack[-1][0] >= indent:
        stack.pop()


def parse_keyword_lines(text: str) -> list[KeywordEntry]:
    """
    Parse a vocabulary file into entries.

    Handles both shapes a photographer is likely to have: Lightroom's indented keyword export (one
    keyword per line, children indented under their parent, ``{braces}`` for synonyms and
    ``[brackets]`` for keywords marked "do not export") and a plain list where each line is a term
    or a full path. Blank lines are ignored, and so is a ``#`` comment: a hash *followed by a
    space*, which leaves hashtag-style keywords like ``#Diversity`` as the keywords they are.

    Indentation is compared by raw width rather than counted in levels, so tabs and any consistent
    number of spaces both describe the same tree.
    """
    entries: list[KeywordEntry] = []
    stack: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.lstrip()
        if not stripped or COMMENT_RE.match(stripped):
            continue
        indent = _indent_width(raw_line)
        name, synonyms = _split_synonyms(raw_line)
        if path := _explicit_chain(name):
            # A full path on one line stands alone; unwind any stale parent at or deeper than
            # this indent so a subsequent line does not inherit an unrelated ancestor.
            _unwind_stack(stack, indent)
            entries.append(KeywordEntry(path, synonyms))
            continue
        term = _clean_segment(name)
        if not term:
            # A line holding nothing but synonyms belongs to the keyword above it.
            if synonyms and entries:
                entries[-1].synonyms.extend(synonyms)
            continue
        _unwind_stack(stack, indent)
        chain = [parent for _, parent in stack] + [term]
        stack.append((indent, term))
        entries.append(KeywordEntry(chain, synonyms))
    return entries


def entry_from_string(raw: str) -> KeywordEntry | None:
    """Parse one ``A|B|C``, ``C<B<A``, or plain-term string into an entry."""
    name, synonyms = _split_synonyms(raw)
    if chain := _explicit_chain(name):
        return KeywordEntry(chain, synonyms)
    term = _clean_segment(name)
    return KeywordEntry([term], synonyms) if term else None

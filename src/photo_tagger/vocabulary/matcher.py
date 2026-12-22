"""
Controlled vocabulary: the fixed term list generated keywords are snapped onto.

A photographer who already curates a Lightroom keyword hierarchy does not want an AI seeding it with
near-duplicates ("Osprey" next to "Sea Hawk", "Bird of Prey" next to "Raptor"). A vocabulary names
the terms that are allowed: every generated keyword is matched against it and either rewritten to
the catalog's own spelling or, in strict mode, dropped.

Two things build a :class:`Vocabulary`: :func:`load_vocabulary` reads the user's keyword file, and
:mod:`photo_tagger.vocabulary.sessions` derives one from a shoot's own output so photos of the same
subject agree with each other. Both then run through the same matcher.

Matching is deliberately layered, cheapest first: exact (case-insensitive), then a loose key that
ignores punctuation and spacing. A model's keyword is never matched by edit distance: no such rule
tells a typo from another real word ("Bride" is not "Bridge"). Session clustering still uses the
bounded fuzzy ratio below, among a shoot's own words. Only the loose key is language-specific, and
only in one place: folding an English plural onto its singular. That folding is applied for English
output and skipped for every other language, because its rules are wrong elsewhere (German "Alles"
would collapse onto "Alle") and useless in a script they cannot even see (Russian "птицы").
Everything else here is language-neutral: case folding, punctuation, and the fuzzy ratio work the
same on any script.

Languages that inflect more than English get less unification for free, so the vocabulary file's
``{synonym}`` syntax is the reliable way to declare that "птицы" is "Птица".
"""

import csv
import difflib
import io
import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

from loguru import logger

from photo_tagger.config import CONFIG_PATH_HINT, DEFAULT_OUTPUT_LANGUAGE
from photo_tagger.errors import PhotoTaggerError
from photo_tagger.keywords import fold_key, parse_hierarchical_keyword


if TYPE_CHECKING:
    from collections.abc import Iterable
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

# Similarity a fuzzy candidate must reach to count as the same term, and the rule that it must
# start with the same letter. Session clustering uses them to fold one word's variants among a
# shoot's own keywords, without folding genuinely different concepts together. The ratio is
# length-aware by construction: one wrong letter in "Osprey" scores 0.83 and passes, while the
# same edit in "Duck" scores 0.75 and does not, which is the behavior we want on short words. The
# first-letter rule covers what the ratio alone misses, where an extra leading letter makes
# another real word ("Eagle" and "Beagle" score 0.91).
_FUZZY_CUTOFF = 0.82

# Shortest the longer of two keys must be before the fuzzy pass will compare them at all. A short
# word has too few characters for the ratio to mean much: German "Alles" and "Alle" score 0.89, as
# would any short word next to itself plus a letter. Long words are where the ratio earns its keep,
# and that holds in any language ("Landschaften" and "Landschaft" score 0.91, "Закаты" and "Закат"
# 0.91). The measure is the pair, not the query: which of the two is being looked up says nothing
# about how much signal they carry between them.
_FUZZY_MIN_CHARS = 6

# How many times the prompt's listing a catalog must be before loading it warns that the model sees
# only a small part of it.
_LARGE_FACTOR = 40

# How many entries the prompt block lists before it truncates. The block is sent with every photo,
# so it is capped to keep the token cost bounded on a large catalog.
_PROMPT_MAX_ENTRIES = 120

# Shortest last word the plural rules touch. "s" and "as" are a letter and a word, not plurals, and
# stripping the "s" of "Bird's" (key "bird s") left a key that ends in a space: a second pass over
# that key gave another key, so the same term could index and look up under two keys.
_MIN_PLURAL_CHARS = 3

# A comment needs a space after the hash. Lightroom catalogs are full of hashtag-shaped keywords
# ("#Diversity", "#1"), and dropping those as comments loses real terms; nobody writes a comment
# without the space.
_COMMENT_RE = re.compile(r"^#(\s|$)")

_SYNONYM_RE = re.compile(r"\{([^{}]*)\}")
# Python's "\w" leaves out the combining marks (Unicode Mn and Mc): the vowel signs and the vowel
# killer of Devanagari, the tone marks of Thai, the points of Arabic and Hebrew. They are part of
# the word, so a key may not turn them into spaces (see _blank_symbols).
_NON_ALPHANUMERIC_RE = re.compile(r"[^\w\s]+|_+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


def fuzzy_key_match(key: str, candidates: Iterable[str]) -> str | None:
    """
    Return the candidate closest to *key*, or None when none is close enough to trust.

    Both inputs are loose keys (see :func:`loose_key`). Used by session clustering, to fold the
    inflected forms of one word among a shoot's own keywords.
    """
    pool = [
        other
        for other in candidates
        if other[:1] == key[:1] and max(len(key), len(other)) >= _FUZZY_MIN_CHARS
    ]
    close = difflib.get_close_matches(key, pool, n=1, cutoff=_FUZZY_CUTOFF)
    return close[0] if close else None


# How alike an unmatched keyword and a term must be for the run to name the pair. Loose on
# purpose: it only feeds a report that a person reads, and a typo of a short word (Ospray, 0.83)
# scores lower than many pairs of real words.
_NEAR_MATCH_CUTOFF = 0.8

# How alike a word and its two-letter-longer form must be to count as one word. "Landschaft" and
# "Landschaften" (0.91) are; "Architekt" and "Architektur" (0.90), and "Fotograf" and "Fotografie"
# (0.89), are two words that happen to share a stem.
_TWO_LETTER_ENDING_SIMILARITY = 0.9


def is_inflection(word: str, other: str) -> bool:
    """
    Say whether one of *word* and *other* is the other with an inflectional ending added.

    One letter always may be (a plural, a case). Two may only on a long stem, since that is where a
    derivation (Fotograf, Fotografie) looks most like an inflection. Three or more never are.
    """
    shorter, longer = sorted((word, other), key=len)
    if not longer.startswith(shorter):
        return False
    added = len(longer) - len(shorter)
    if added <= 1:
        return True
    similarity = 2 * len(shorter) / (len(shorter) + len(longer))
    return added == 2 and similarity > _TWO_LETTER_ENDING_SIMILARITY  # noqa: PLR2004 - two letters


def _distinct_levels(chain: list[str], *, fold_plurals: bool) -> list[str]:
    """
    Drop the levels of *chain* that repeat another, compared as the matcher compares.

    "ospreys|Osprey|ospreys" names one word three times: kept, a keyword snapped onto it came out as
    "ospreys<Osprey<ospreys", which snapped again to something else. The last of the repeats stays,
    so the leaf is still the line's leaf: kept first, "Osprey|Bird|Ospreys {Sea Hawk}" ended on
    "Bird", and the synonym went to "Bird".
    """
    seen: set[str] = set()
    kept: list[str] = []
    for level in reversed(chain):
        key = loose_key(level, fold_plurals=fold_plurals) or fold_key(level)
        if key not in seen:
            seen.add(key)
            kept.append(level)
    return kept[::-1]


def folds_plurals(output_language: str) -> bool:
    """
    Report whether *output_language* is one this module knows how to singularize.

    English only, and deliberately so: :func:`_singularize` encodes English morphology, which is
    wrong for other languages rather than merely unhelpful. The name is matched loosely because
    ``--output-language`` is free text ("English", "british english", "en", "en-US").

    Examples:
        >>> folds_plurals("English"), folds_plurals("en")
        (True, True)
        >>> folds_plurals("German"), folds_plurals("Русский")
        (False, False)
    """
    normalized = output_language.strip().casefold()
    return (
        "english" in normalized
        or normalized in ("en", "eng")
        or normalized.startswith(("en-", "en_"))
    )


def _is_selector(char: str) -> bool:
    """Say whether *char* is a variation selector, which only picks how the one before is drawn."""
    return "\ufe00" <= char <= "\ufe0f" or "\U000e0100" <= char <= "\U000e01ef"


def is_word_mark(char: str) -> bool:
    """
    Say whether *char* is a combining mark that is part of a word: a vowel sign, a tone, a point.

    A variation selector is a mark too, but no part of the word. Kept, the one in most emoji was all
    that was left of "❤️" and of "☀️", and the two were one keyword.
    """
    return unicodedata.category(char) in {"Mn", "Mc"} and not _is_selector(char)


def _blank_symbols(text: str) -> str:
    """
    Replace each symbol or punctuation character of *text* with a space, and keep the word marks.

    Examples:
        >>> _blank_symbols("bird-of-prey")
        'bird of prey'
        >>> _blank_symbols("ป่า")
        'ป่า'
    """
    if text.isascii():
        return _NON_ALPHANUMERIC_RE.sub(" ", text)
    return "".join(
        char if char.isalnum() or char.isspace() or is_word_mark(char) else " "
        for char in text
        if not _is_selector(char)
    )


def _is_accent(char: str) -> bool:
    """
    Say whether *char* is a mark that a missing accent may leave out.

    Only the marks of the scripts that are written with and without them (Latin, Greek, Cyrillic,
    Arabic, Hebrew), and the dot under some Hindi letters, which many leave out. A Thai tone
    mark or a Devanagari vowel killer changes the word: "ป่า" (forest) and "ปา" (to throw) are two
    words.
    """
    return unicodedata.combining(char) > 0 and (
        char < "\u0370"
        or "\u0483" <= char <= "\u0487"
        or "\u0591" <= char <= "\u05c7"
        or "\u064b" <= char <= "\u065f"
        or char in "\u0670\u093c"
        or "\u1ab0" <= char <= "\u1dff"
        or "\u20d0" <= char <= "\u20ff"
        or "\ufe20" <= char <= "\ufe2f"
    )


def strip_accents(text: str) -> str:
    """
    Drop the accents of *text*, for a match that a model's missing accent must not break.

    Only the marks that Unicode splits off a letter go: "ß" and "ø" are letters of their own.

    Examples:
        >>> strip_accents("são paulo")
        'sao paulo'
        >>> strip_accents("straße")
        'straße'
    """
    split = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in split if not _is_accent(c)))


def loose_key(term: str, *, fold_plurals: bool = True) -> str:
    """
    Return a comparison key that ignores case, punctuation, and spacing.

    With *fold_plurals* (English output) a trailing plural is folded too. Case folding is Unicode
    aware, so this is as useful for "ПТИЦА" or "STRASSE" as for "Osprey".

    Examples:
        >>> loose_key("Bird-of-Prey")
        'bird of prey'
        >>> loose_key("Ospreys")
        'osprey'
        >>> loose_key("Alles", fold_plurals=False)
        'alles'
    """
    # NFC first: an accent typed as its own mark (e + U+0301) is the same letter as é.
    cleaned = _blank_symbols(unicodedata.normalize("NFC", term).casefold())
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return _singularize(cleaned) if fold_plurals else cleaned


# Words the plural rules below get wrong, with the answer for each. "Glasses" (spectacles) is not
# more than one glass and "news" is not more than one new, so they stay as they are.
_FIXED_SINGULAR = {
    **{word: word for word in ("glasses", "news", "series", "species", "means", "physics")},
    "buses": "bus",
    "cookies": "cookie",
    "gases": "gas",
    "hoodies": "hoodie",
    "lenses": "lens",
    "movies": "movie",
    "selfies": "selfie",
    "smoothies": "smoothie",
    "zombies": "zombie",
    # Irregular plurals that photo keywords use: the rules made "leaves" into "leave".
    "calves": "calf",
    "elves": "elf",
    "halves": "half",
    "knives": "knife",
    "leaves": "leaf",
    "lives": "life",
    "loaves": "loaf",
    "scarves": "scarf",
    "shelves": "shelf",
    "wives": "wife",
    "wolves": "wolf",
    "children": "child",
    "feet": "foot",
    "geese": "goose",
    "mice": "mouse",
    "oxen": "ox",
    "teeth": "tooth",
    "cacti": "cactus",
    "fungi": "fungus",
    "echoes": "echo",
    "heroes": "hero",
    "mangoes": "mango",
    "potatoes": "potato",
    "tomatoes": "tomato",
    "volcanoes": "volcano",
}
# Each answer is its own singular too: the rules read "lens" as a plural and made it "len", so
# "Lens" and "Lenses" got different keys and never matched.
_FIXED_SINGULAR |= {singular: singular for singular in _FIXED_SINGULAR.values()}
# How far a tab indents a vocabulary line (see _indent_width).
_TAB_WIDTH = 4


def _singularize(text: str) -> str:
    """
    Strip a naive English plural ending from the last word of *text*.

    Only ever used to build comparison keys, never to produce output. Callers must gate it on
    :func:`folds_plurals`: applied to German these rules turn "Alles" into "Alle" and "Gras" into
    "Gra", which merges words that are not the same word.

    Examples:
        >>> _singularize("berries")
        'berry'
        >>> _singularize("churches")
        'church'
        >>> _singularize("bird s")
        'bird s'
    """
    head, _, last_word = text.rpartition(" ")
    if (singular := _FIXED_SINGULAR.get(last_word)) is not None:
        return f"{head} {singular}" if head else singular
    if len(last_word) < _MIN_PLURAL_CHARS:
        return text
    if text.endswith("ies") and len(last_word) > 4:  # noqa: PLR2004 - "ies" plus a stem character
        return text[:-3] + "y"
    if text.endswith("es") and text[:-2].endswith(("ch", "sh", "ss", "x", "z")):
        return text[:-2]
    if text.endswith("s") and not text.endswith(("ss", "us", "is")):
        return text[:-1]
    return text


def _singular_alternatives(text: str) -> list[str]:
    """
    Return the other singulars that the plural *text* may have, which :func:`_singularize` misses.

    The rules in :func:`_singularize` pick one singular per ending, so "brownies" became "browny"
    and "axes" became "ax", and neither found the term "Brownie" or "Axe". Each of these is tried
    only after the first singular found nothing, and only against terms the vocabulary has. Thus
    it can add a match but never take one away.

    Examples:
        >>> _singular_alternatives("brownies")
        ['brownie']
        >>> _singular_alternatives("axes")
        ['axe', 'ax']
        >>> _singular_alternatives("bird")
        []
        >>> _singular_alternatives("glasses")
        []
    """
    head, _, last_word = text.rpartition(" ")
    if (
        len(last_word) <= _MIN_PLURAL_CHARS
        or not last_word.endswith("es")
        or last_word in _FIXED_SINGULAR
    ):
        return []
    stem = last_word[:-2]
    # "axes" is "axe" (drop the s), "irises" is "iris", "quizzes" is "quiz" (drop "es" and a
    # doubled z). "brownies" is "brownie" by the first of these.
    options = [last_word[:-1]]
    if stem.endswith(("s", "x", "z", "ch", "sh")):
        options.append(stem)
    if stem.endswith("zz"):
        options.append(stem[:-1])
    prefix = f"{head} " if head else ""
    return [prefix + option for option in options]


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
class _Entry:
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


def parse_keyword_lines(text: str) -> list[_Entry]:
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
    entries: list[_Entry] = []
    stack: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.lstrip()
        if not stripped or _COMMENT_RE.match(stripped):
            continue
        indent = _indent_width(raw_line)
        name, synonyms = _split_synonyms(raw_line)
        if path := _explicit_chain(name):
            # A full path on one line stands alone; unwind any stale parent at or deeper than
            # this indent so a subsequent line does not inherit an unrelated ancestor.
            _unwind_stack(stack, indent)
            entries.append(_Entry(path, synonyms))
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
        entries.append(_Entry(chain, synonyms))
    return entries


@dataclass(slots=True, frozen=True)
class SnapResult:
    """
    What :meth:`Vocabulary.snap` made of one photo's keywords.

    ``keywords`` is the list to feed the merge step, in the same flat-or-``Leaf<Parent`` language
    the model emits. ``mapped`` records the rewrites (original to canonical) and ``dropped`` the
    terms strict mode discarded, so the run can report both instead of silently changing the output.
    ``unmatched`` names every keyword whose leaf the vocabulary has no term for, kept or dropped,
    for the run's report of near matches (see :meth:`Vocabulary.near_match`).
    """

    keywords: list[str] = field(default_factory=list)
    mapped: dict[str, str] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)


def _add_placement(found: list[list[str]], chain: list[str]) -> None:
    """
    Add *chain* to the chains *found* for one leaf, unless it is the same placement.

    ``Bird|Crane`` and ``Animal|Bird|Crane`` are one placement, the longer one kept; only chains
    that are no tail of each other make a homonym.
    """
    for index, known in enumerate(found):
        if known[-len(chain) :] == chain:
            return
        if chain[-len(known) :] == known:
            found[index] = chain
            return
    found.append(chain)


def _register_synonyms(
    deferred: Iterable[tuple[list[str], str]],
    exact: dict[str, str],
    loose: dict[str, str],
    *,
    fold_plurals: bool,
) -> None:
    """Attach synonyms via setdefault so real canonical terms always win on collision."""
    for synonyms, canonical_leaf in deferred:
        for synonym in synonyms:
            # A synonym only aliases an existing term and is not a term itself, so a generated
            # "Sea Hawk" comes back as the catalog's "Osprey".
            exact.setdefault(fold_key(synonym), canonical_leaf)
            if loose_syn := loose_key(synonym, fold_plurals=fold_plurals):
                loose.setdefault(loose_syn, canonical_leaf)


def _record_chain(
    canonical_chain: list[str],
    chains: dict[str, list[str]],
    placements: dict[str, list[list[str]]],
) -> None:
    """Note *canonical_chain* under its leaf, and under each parent that has no chain yet."""
    leaf_key = fold_key(canonical_chain[-1])
    _add_placement(placements.setdefault(leaf_key, []), canonical_chain)
    current = chains.get(leaf_key)
    if current is None or len(canonical_chain) > len(current):
        chains[leaf_key] = canonical_chain
    # A one-line path names its parents too: Bird in Animal|Bird|Osprey is Animal|Bird, as
    # it would be on an indented line. Only where the parent has no chain of its own.
    for depth in range(2, len(canonical_chain)):
        chains.setdefault(fold_key(canonical_chain[depth - 1]), canonical_chain[:depth])


def _derived_indexes(
    loose: dict[str, str],
) -> tuple[dict[str, str], dict[str, str | None]]:
    """Build the compact and unaccented indexes from the loose one."""
    compact: dict[str, str] = {}
    unaccented: dict[str, str | None] = {}
    for key, term in loose.items():
        compact.setdefault(key.replace(" ", ""), term)
        bare = strip_accents(key)
        unaccented[bare] = term if unaccented.get(bare, term) == term else None
    return compact, unaccented


@dataclass(slots=True, frozen=True)
class Vocabulary:
    """
    An ordered set of allowed terms, their hierarchies, and their lookup aliases.

    Build it with :meth:`from_entries` (or :func:`load_vocabulary`); the fields are derived indexes
    and are not meant to be assembled by hand.

    ``fold_plurals`` is fixed at build time because it shapes the loose index, so a lookup has to
    use the same setting the index was built with. See :func:`folds_plurals`.
    """

    terms: tuple[str, ...] = ()
    # Canonical (folded, see fold_key) leaf to its full root-to-leaf chain, longest chain per leaf.
    chains: dict[str, list[str]] = field(default_factory=dict)
    # Exact folded term or synonym to the canonical term.
    exact: dict[str, str] = field(default_factory=dict)
    # Punctuation-insensitive (and, for English, plural-insensitive) key to the canonical term.
    loose: dict[str, str] = field(default_factory=dict)
    fold_plurals: bool = True
    # The loose key with its spaces removed, so "Wild Life" finds "Wildlife". Kept apart from the
    # loose key, which session clustering and the organizer also use with its spaces.
    compact: dict[str, str] = field(default_factory=dict)
    # A leaf that sits in two unrelated trees (Animal|Bird|Crane, Machine|Construction|Crane): every
    # chain it has, the one in ``chains`` first. Only such leaves are here.
    homonyms: dict[str, list[list[str]]] = field(default_factory=dict)
    # The loose key without its accents, so "Sao Paulo" finds "São Paulo". None where two terms
    # share it: "ano" and "año" are different words, and neither may stand for the other.
    unaccented: dict[str, str | None] = field(default_factory=dict)

    @classmethod
    def from_entries(
        cls,
        entries: Iterable[str | _Entry],
        *,
        fold_plurals: bool = True,
    ) -> Self:
        """
        Build a vocabulary from paths, plain terms, or already-parsed entries.

        Strings may be ``Animal|Bird|Osprey``, ``Osprey<Bird<Animal``, or a bare ``Osprey``. Every
        segment of a path becomes a term of its own, because Lightroom stores each level as a
        keyword. The first spelling seen for a term wins, so callers control canonical casing by
        ordering their input.

        Pass ``fold_plurals=False`` for any language other than English (see :func:`folds_plurals`).
        """
        terms: list[str] = []
        chains: dict[str, list[str]] = {}
        exact: dict[str, str] = {}
        loose: dict[str, str] = {}

        def register(term: str) -> str:
            key = fold_key(term)
            if (canonical := exact.get(key)) is not None:
                return canonical
            exact[key] = term
            if loose_term := loose_key(term, fold_plurals=fold_plurals):
                loose.setdefault(loose_term, term)
            terms.append(term)
            return term

        # Pass 1: register all real terms and chains so a synonym declared early in the file can
        # never shadow a real canonical term declared on a later line.
        deferred_synonyms: list[tuple[list[str], str]] = []
        placements: dict[str, list[list[str]]] = {}
        for entry in entries:
            parsed = entry if isinstance(entry, _Entry) else _entry_from_string(entry)
            if parsed is None:
                continue
            canonical_chain = _distinct_levels(
                [register(segment) for segment in parsed.chain],
                fold_plurals=fold_plurals,
            )
            _record_chain(canonical_chain, chains, placements)
            if parsed.synonyms:
                deferred_synonyms.append((parsed.synonyms, canonical_chain[-1]))

        _register_synonyms(deferred_synonyms, exact, loose, fold_plurals=fold_plurals)

        compact, unaccented = _derived_indexes(loose)
        return cls(
            terms=tuple(terms),
            chains=chains,
            exact=exact,
            loose=loose,
            fold_plurals=fold_plurals,
            compact=compact,
            unaccented=unaccented,
            homonyms={
                key: [chains[key], *(chain for chain in found if chain != chains[key])]
                for key, found in placements.items()
                if len(found) > 1
            },
        )

    def __bool__(self) -> bool:
        """Report whether the vocabulary holds any term."""
        return bool(self.terms)

    def match(self, term: str) -> str | None:
        """
        Return the canonical spelling of *term*, or None when the vocabulary has no such concept.

        Examples:
            >>> vocab = Vocabulary.from_entries(["Animal|Bird|Osprey"])
            >>> vocab.match("ospreys")
            'Osprey'
            >>> vocab.match("Tractor") is None
            True
        """
        stripped = term.strip()
        if not stripped:
            return None
        if (hit := self.exact.get(fold_key(stripped))) is not None:
            return hit
        key = loose_key(stripped, fold_plurals=self.fold_plurals)
        if not key:
            return None
        # Exact and loose only: no edit distance. A model rarely misspells, and no distance rule
        # tells "Ospray" (a typo of Osprey) from "Bride" (not a typo of Bridge), so a fuzzy pass
        # rewrote real words into other real words.
        # Each tier is looser than the one before; a term is never empty, so "or" moves on only
        # when a tier finds nothing.
        return (
            self.loose.get(key)
            or self.compact.get(key.replace(" ", ""))
            or self.unaccented.get(strip_accents(key))
            or self._inflected(key)
            or self._other_singular(stripped)
        )

    def _other_singular(self, term: str) -> str | None:
        """Find *term* under a singular that the plural rules do not pick first (English only)."""
        if not self.fold_plurals:
            return None
        plain = loose_key(term, fold_plurals=False)
        for option in _singular_alternatives(plain):
            # Through the key again, as the terms went in: "Canvas" is indexed without its "s".
            if (hit := self.loose.get(loose_key(option))) is not None:
                return hit
        return None

    def _inflected(self, key: str) -> str | None:
        """
        Find the term *key* inflects, in a language whose plurals the loose key does not fold.

        Only an added ending, and only as session clustering accepts one (see :func:`is_inflection`
        and :func:`fuzzy_key_match`): "Landschaften" finds "Landschaft", while "Fotografie" does not
        find "Fotograf". English needs none of it: its plurals are already in the loose key.
        """
        if self.fold_plurals:
            return None
        stems = [
            other
            for other in self.loose
            if abs(len(other) - len(key)) <= 2 and is_inflection(key, other)  # noqa: PLR2004
        ]
        target = fuzzy_key_match(key, stems)
        return None if target is None else self.loose[target]

    def chain_for(self, term: str) -> list[str] | None:
        """Return the canonical root-to-leaf chain whose leaf is *term*, if it has one."""
        chain = self.chains.get(fold_key(term))
        return list(chain) if chain and len(chain) > 1 else None

    def _snap_one(self, keyword: str) -> str | None:
        """
        Map one generated keyword (flat or a ``Leaf<Parent`` chain) onto the vocabulary.

        Only the leaf is matched: the model's own parents are discarded in favour of the catalog's
        hierarchy, which is the point of having a vocabulary at all.
        """
        _, parts = parse_hierarchical_keyword(keyword)
        if not parts:
            return None
        canonical = self.match(parts[-1])
        if canonical is None:
            return None
        return self._placed(canonical, parts[:-1])

    def _placed(self, canonical: str, parents: list[str]) -> str:
        """
        Return *canonical* with its catalog chain, in the leaf-first form the merge step parses.

        A leaf in two trees takes the chain that shares the most levels with the model's own
        *parents*, so ``Bird|Crane`` lands under Animal and ``Machine|Crane`` under Machine. With no
        clue, it takes the chain a leaf without homonyms would get.
        """
        chain = self.chains.get(fold_key(canonical))
        if alternatives := self.homonyms.get(fold_key(canonical)):
            clues = {fold_key(self.match(parent) or parent) for parent in parents}
            chain = max(
                alternatives,
                key=lambda option: len(clues & {fold_key(level) for level in option[:-1]}),
            )
        if chain and len(chain) > 1:
            return "<".join(reversed(chain))
        return canonical

    def _snap_to_parent(self, keyword: str) -> str | None:
        """
        Snap a keyword whose leaf is unknown to its nearest parent the vocabulary has, or None.

        Under ``--vocabulary-strict`` a model's ``Animal|Bird|Bald Eagle`` was dropped whole when
        the catalog stops at ``Animal|Bird``; the parent keeps what the catalog can say about it.
        """
        _, parts = parse_hierarchical_keyword(keyword)
        for depth in range(len(parts) - 1, 0, -1):
            if (canonical := self.match(parts[depth - 1])) is not None:
                return self._placed(canonical, parts[: depth - 1])
        return None

    def snap(self, keywords: Iterable[str], *, strict: bool = False) -> SnapResult:
        """
        Rewrite *keywords* onto the vocabulary, dropping the unmatched ones when *strict*.

        Matched keywords come back carrying the vocabulary's hierarchy, so the merge step writes the
        catalog's chain rather than whatever parents the model invented. Unmatched keywords pass
        through untouched unless *strict* is set.
        """
        out: list[str] = []
        seen: set[str] = set()
        mapped: dict[str, str] = {}
        dropped: list[str] = []
        unmatched: list[str] = []
        for keyword in keywords:
            original = keyword.strip()
            if not original:
                continue
            snapped = self._snap_or_keep(original, strict=strict, unmatched=unmatched)
            if snapped is None:
                dropped.append(original)
                continue
            if snapped != original:
                mapped[original] = snapped
            if (key := fold_key(snapped)) not in seen:
                seen.add(key)
                out.append(snapped)
        return SnapResult(keywords=out, mapped=mapped, dropped=dropped, unmatched=unmatched)

    def _snap_or_keep(
        self,
        original: str,
        *,
        strict: bool,
        unmatched: list[str],
    ) -> str | None:
        """
        Return the term for *original*, *original* itself, or None when strict drops it.

        A keyword with no match goes on *unmatched* first, then (when strict) is tried against the
        parents of a hierarchical keyword before it is dropped.
        """
        snapped = self._snap_one(original)
        if snapped is not None:
            return snapped
        unmatched.append(original)
        if not strict:
            return original
        return self._snap_to_parent(original)

    def near_match(self, keyword: str) -> str | None:
        """
        Return the term an unmatched *keyword* is close to, for a report only, or None.

        :meth:`match` never snaps by edit distance, because no cutoff tells a typo ("Ospray") from
        another word ("Bride" is not "Bridge"). A person can tell, so the run lists these pairs,
        and the user adds the ones that name the same thing as ``{synonyms}`` in the file.

        Examples:
            >>> vocab = Vocabulary.from_entries(["Animal|Bird|Osprey"])
            >>> vocab.near_match("Ospray<Bird")
            'Osprey'
            >>> vocab.near_match("Tractor") is None
            True
        """
        _, parts = parse_hierarchical_keyword(keyword)
        if not parts or self.match(parts[-1]) is not None:
            return None
        key = loose_key(parts[-1], fold_plurals=self.fold_plurals)
        close = difflib.get_close_matches(key, self.loose, n=1, cutoff=_NEAR_MATCH_CUTOFF)
        return self.loose[close[0]] if close else None

    def _chains_of(self, term: str) -> list[list[str]]:
        """Return every chain *term* is the leaf of: one, or more for a homonym."""
        key = fold_key(term)
        return self.homonyms.get(key) or [self.chains.get(key, [term])]

    def _display_paths(self) -> list[str]:
        """
        Render one ``Parent | Child`` line per term, dropping lines a longer one already shows.

        Without the prefix pass an indented catalog lists "Animal", then "Animal | Bird", then
        "Animal | Bird | Osprey": three lines to say what the last one says on its own.

        Using ``|`` (Lightroom's root-first separator) instead of ``>`` avoids inversion when a
        model echoes a vocabulary line verbatim, because ``parse_hierarchical_keyword`` reads ``>``
        leaf-first and ``|`` root-first.
        """
        paths = [chain for term in self.terms for chain in self._chains_of(term)]
        covered = {" | ".join(chain[:depth]) for chain in paths for depth in range(1, len(chain))}
        return [line for chain in paths if (line := " | ".join(chain)) not in covered]

    def cache_fingerprint(self) -> str:
        """
        Name this vocabulary's content for the cache key: every term's full chain, sorted.

        The key hashes this instead of :meth:`prompt_section`, so rewording the block's header or
        changing how its lines are drawn never empties a user's cache. Sorting keeps the key the
        same when the user reorders their file. A chain that a longer one already holds (``Animal``
        or ``Animal|Bird`` beside ``Animal|Bird|Osprey``) is left out, so the key does not depend on
        how the parents of a term were registered.
        """
        chains = {tuple(chain) for term in self.terms for chain in self._chains_of(term)}
        # A proper prefix of a longer chain says nothing new, and neither does a bare term that sits
        # inside one (how the parents of an indented entry are registered today). One pass, so a
        # catalog of thousands of terms costs milliseconds.
        covered = {chain[:depth] for chain in chains for depth in range(1, len(chain))}
        covered |= {(term,) for chain in chains if len(chain) > 1 for term in chain}
        return "\n".join(sorted("|".join(chain) for chain in chains if chain not in covered))

    def prompt_section(self, *, max_entries: int = _PROMPT_MAX_ENTRIES) -> str:
        """
        Render the vocabulary as a prompt block, or "" when it is empty.

        Hierarchies are shown parent-first because that is how a photographer reads their own
        keyword tree. The list is capped: the block ships with every photo, so a large catalog is
        truncated rather than allowed to dominate the context.
        """
        if not self.terms:
            return ""
        paths = self._display_paths()
        lines = paths[:max_entries]
        remaining = len(paths) - len(lines)
        if remaining > 0:
            lines.append(f"... and {remaining} more")
        listing = "\n".join(f"- {line}" for line in lines)
        return (
            "Controlled Vocabulary. These are the only keyword names this catalog uses. Whenever "
            "a term below fits what you see, write it exactly as spelled here instead of a "
            "synonym or a variant of it. Hierarchies are shown parent | child; output them the "
            "usual way, leaf-first with '<'.\n" + listing
        )


# How many distinct keywords a strict vocabulary run reports as dropped before it stops collecting
# new ones. Generous for the intended use (spotting gaps in a catalog) and bounded for the one that
# is not (pointing --vocabulary at an unrelated file).
MAX_TRACKED_DROPPED_TERMS = 200


def record_dropped_terms(tally: dict[str, int], dropped: Iterable[str]) -> None:
    """
    Fold one photo's rejected keywords into the run's tally, counting how often each came up.

    New terms stop being recorded past :data:`MAX_TRACKED_DROPPED_TERMS`, the same bound for the CLI
    and the window: a run against the wrong vocabulary rejects thousands of distinct keywords, and
    the summary only ever names the busiest few of them anyway.
    """
    for term in dropped:
        if term in tally:
            tally[term] += 1
        elif len(tally) < MAX_TRACKED_DROPPED_TERMS:
            tally[term] = 1


# How many near matches a run names: the busiest first, enough to act on in one edit of the file.
MAX_REPORTED_NEAR_MATCHES = 20


def near_matches(vocabulary: Vocabulary, unmatched: dict[str, int]) -> dict[str, str]:
    """
    Pair the run's most frequent unmatched keywords with the term each is close to.

    *unmatched* is the run's tally (keyword to how often it came up). One lookup per distinct
    keyword, at the end of the run, so a large catalog costs nothing per photo.
    """
    found: dict[str, str] = {}
    for keyword, _count in sorted(unmatched.items(), key=lambda item: (-item[1], item[0])):
        if (term := vocabulary.near_match(keyword)) is not None:
            found[keyword] = term
            if len(found) == MAX_REPORTED_NEAR_MATCHES:
                break
    return found


def prompt_with_vocabulary(base_prompt: str, vocabulary: Vocabulary | None) -> str:
    """
    Append the vocabulary block to *base_prompt*, or return it unchanged when there is none.

    The block rides in the user prompt rather than the system prompt, which puts it inside the cache
    namespace: swapping vocabulary files starts a fresh slice instead of replaying keywords chosen
    under the old one.
    """
    if not vocabulary:
        return base_prompt
    return f"{base_prompt.strip()}\n\n{vocabulary.prompt_section()}"


def _entry_from_string(raw: str) -> _Entry | None:
    """Parse one ``A|B|C``, ``C<B<A``, or plain-term string into an entry."""
    name, synonyms = _split_synonyms(raw)
    if chain := _explicit_chain(name):
        return _Entry(chain, synonyms)
    term = _clean_segment(name)
    return _Entry([term], synonyms) if term else None


def load_vocabulary(path: Path, *, output_language: str = DEFAULT_OUTPUT_LANGUAGE) -> Vocabulary:
    """
    Read a vocabulary file and index it for keywords written in *output_language*.

    Accepts either Lightroom keyword-list export, ``.txt`` or ``.csv`` (see
    :func:`extract_lightroom_csv_keywords`), or a plain list of terms and paths (see
    :func:`parse_keyword_lines`). Raises :class:`VocabularyError` when the file cannot be read or
    holds no usable term, because silently continuing with an empty vocabulary would drop every
    keyword in strict mode.

    The language decides one thing only: whether plurals are folded onto their singular (see
    :func:`folds_plurals`). Keep the file in the same language you generate in; a German run cannot
    match an English catalog whatever the matcher does.
    """
    text = read_vocabulary_text(path)

    if (keyword_column := extract_lightroom_csv_keywords(text)) is not None:
        logger.debug("vocabulary_csv_export_detected", file=str(path))
        text = keyword_column

    vocabulary = Vocabulary.from_entries(
        parse_keyword_lines(text),
        fold_plurals=folds_plurals(output_language),
    )
    if not vocabulary:
        logger.error("vocabulary_empty", file=str(path))
        msg = f"Vocabulary file {path} contains no keywords"
        raise VocabularyError(msg)

    logger.info(
        "vocabulary_loaded",
        file=str(path),
        terms=len(vocabulary.terms),
        hierarchies=len(vocabulary.chains),
        fold_plurals=vocabulary.fold_plurals,
    )
    if len(vocabulary.terms) > _PROMPT_MAX_ENTRIES * _LARGE_FACTOR:
        # The prompt lists only the first entries, which is fine at a few hundred terms and
        # misleading at fifty thousand: the model sees a sliver of the catalog.
        logger.warning(
            "vocabulary_very_large",
            file=str(path),
            terms=len(vocabulary.terms),
            terms_listed_in_prompt=_PROMPT_MAX_ENTRIES,
        )
    return vocabulary

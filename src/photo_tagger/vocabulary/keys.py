"""
The keys two keywords are compared by, and how alike two keys must be to name one thing.

:func:`loose_key` ignores case, punctuation, and spacing, and folds an English plural onto its
singular. The plural rules are the only language-specific part: they are wrong for other languages
(German "Alles" would collapse onto "Alle") and useless in a script they cannot read (Russian
"птицы"), so a caller turns them on for English output only (see :func:`folds_plurals`). Everything
else works the same on any script.
"""

import difflib
import re
import unicodedata
lazy from collections.abc import Iterable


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

# Shortest last word the plural rules touch. "s" and "as" are a letter and a word, not plurals, and
# stripping the "s" of "Bird's" (key "bird s") left a key that ends in a space: a second pass over
# that key gave another key, so the same term could index and look up under two keys.
_MIN_PLURAL_CHARS = 3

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
_SINGULARS: frozendict[str, str] = frozendict(
    {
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
    },
)

# Each answer is its own singular too: the rules read "lens" as a plural and made it "len", so
# "Lens" and "Lenses" got different keys and never matched.
_FIXED_SINGULAR = _SINGULARS | {singular: singular for singular in _SINGULARS.values()}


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


# What comes before "men" and "women" in the words photo keywords use. A rule for the ending would
# read "Omen" as more than one "Oman".
_MAN_COMPOUNDS = (
    "",
    "boat",
    "business",
    "camera",
    "cave",
    "clergy",
    "crafts",
    "door",
    "fire",
    "fisher",
    "frog",
    "gentle",
    "guards",
    "horse",
    "hunts",
    "milk",
    "noble",
    "oars",
    "police",
    "post",
    "sales",
    "sea",
    "service",
    "show",
    "snow",
    "space",
    "sports",
    "strong",
    "stunt",
    "swords",
    "watch",
    "work",
)

# Plurals whose real singular the rules never reach, listed because no ending tells them apart:
# "toes" is no "to" and "caves" no "cafe". They are not in _SINGULARS, which loose_key reads: a new
# loose key would change the fingerprint of a vocabulary, and so empty a user's cache.
_OTHER_SINGULARS: frozendict[str, str] = frozendict(
    {
        "avocadoes": "avocado",
        "buffaloes": "buffalo",
        "cargoes": "cargo",
        "dominoes": "domino",
        "flamingoes": "flamingo",
        "mosquitoes": "mosquito",
        "tornadoes": "tornado",
        "torpedoes": "torpedo",
        "dwarves": "dwarf",
        "hooves": "hoof",
        "thieves": "thief",
        "wharves": "wharf",
        **{f"{first}men": f"{first}man" for first in _MAN_COMPOUNDS},
        **{f"{first}women": f"{first}woman" for first in _MAN_COMPOUNDS},
    },
)

# Shortest singular in a lone "s" that a plural in "ses" is given. The short ones are listed above
# ("bus", "gas"); a rule for the rest read "uses" as more than one "US".
_MIN_S_SINGULAR_CHARS = 4

# How such a singular ends ("canvas", "iris", "rhinoceros", "octopus"). After a consonant the "s"
# is a plural's own: "corpses" is no "corps", and "tenses" no "tens".
_S_SINGULAR_ENDINGS = ("as", "is", "os", "us")


def singular_alternatives(text: str) -> list[str]:
    """
    Return the other singulars that the plural *text* may have, which :func:`_singularize` misses.

    The rules in :func:`_singularize` pick one singular per ending, so "brownies" became "browny"
    and "axes" became "ax", and neither found the term "Brownie" or "Axe". Each of these is tried
    only after the first singular found nothing, and only against terms the vocabulary has. Thus
    it can add a match but never take one away.

    Examples:
        >>> singular_alternatives("brownies")
        ['brownie']
        >>> singular_alternatives("axes")
        ['axe', 'ax']
        >>> singular_alternatives("hooves")
        ['hoof']
        >>> singular_alternatives("bird")
        []
        >>> singular_alternatives("glasses")
        []
    """
    head, _, last_word = text.rpartition(" ")
    prefix = f"{head} " if head else ""
    if (singular := _OTHER_SINGULARS.get(last_word)) is not None:
        return [prefix + singular]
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
    if stem.endswith(("ss", "x", "z", "ch", "sh")) or (
        stem.endswith(_S_SINGULAR_ENDINGS) and len(stem) >= _MIN_S_SINGULAR_CHARS
    ):
        options.append(stem)
    if stem.endswith("zz"):
        options.append(stem[:-1])
    return [prefix + option for option in options]


def concept_keys(spellings: Iterable[str], *, fold_plurals: bool = True) -> dict[str, str]:
    """
    Map each of *spellings* to the key of its concept, one key for a plural and its singular.

    The loose key gives "Magpies" and "Magpie" two keys, as it makes the plural end in "y". Here
    the plural takes the key of a singular that is among *spellings* (see
    :func:`singular_alternatives`), unless the singular that the rules pick first is there too: the
    matcher asks in that order, so both agree on what is one.

    Examples:
        >>> concept_keys(["Magpies", "Magpie", "Birds"])
        {'Magpies': 'magpie', 'Magpie': 'magpie', 'Birds': 'bird'}
    """
    plain = {spelling: loose_key(spelling, fold_plurals=False) for spelling in spellings}
    if not fold_plurals:
        return plain
    key_of = {form: _singularize(form) for form in plain.values()}
    # A singular is known by its key as well: "Mosquitos" stands for the "mosquito" of "Mosquitoes".
    known = {key: key for key in key_of.values()} | key_of
    joined: dict[str, str] = {}
    for form, key in key_of.items():
        if key != form and key in key_of:
            continue
        for option in singular_alternatives(form):
            if (target := known.get(option, key)) != key:
                joined[key] = target
                break
    return {spelling: joined.get(key_of[form], key_of[form]) for spelling, form in plain.items()}

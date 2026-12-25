"""
Trim a keyword census down to a vocabulary, by deterministic rules alone.

:func:`trim` decides how often a term must be used, how long it may be, whether it looks like a
measurement rather than a subject, and which of several spellings of one concept wins. Nothing here
reads a photo or asks a model, so both the build (``build.py``) and the model's organize pass
(``organize.py``) depend on this module and never on each other.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
lazy from collections.abc import Iterable, Sequence

from loguru import logger

from photo_tagger.vocabulary.keys import concept_keys
from photo_tagger.vocabulary.keyword_file import COMMENT_RE


# Terms that are measurements, model numbers, or timestamps rather than subjects. A keyword with a
# digit in it is almost always one of those ("19.5V", "0 Percent Battery", "1J04 0615"), and the few
# real ones ("35Mm") are easier to add back by hand than the hundreds of others are to remove.
_DIGIT_RE = re.compile(r"\d")

# Punctuation no subject keyword needs. '<', '|', braces, brackets, and control newlines are
# syntax in rendered vocabulary files, so a term carrying one would corrupt the file when re-read.
_ODD_PUNCTUATION_RE = re.compile(r"[%/<>@&*+=\\|{}\[\]\r\n]")

DROP_RARE = "rare"
DROP_DIGITS = "digits"
DROP_TOO_LONG = "too-long"
DROP_TOO_MANY_WORDS = "too-many-words"
DROP_PUNCTUATION = "punctuation"
DROP_VARIANT = "variant"
DROP_OVER_LIMIT = "over-limit"
# Not a rejection: the organize pass folded this keyword into another, which still writes it as a
# {synonym} of the keyword that kept it. Reported so the fold is visible rather than silent.
DROP_SYNONYM = "synonym"


@dataclass(slots=True)
class KeywordCensus:
    """
    How often each keyword is used, and the hierarchies it was seen in.

    ``uses`` counts photos (or tree occurrences, for an export). ``chains`` records every root-to-
    leaf chain a term appeared as the leaf of, with its own count, so the most-used one can win
    later; a term only ever seen flat has no entry.
    """

    uses: Counter[str] = field(default_factory=Counter)
    chains: dict[str, Counter[tuple[str, ...]]] = field(default_factory=dict)
    photos: int = 0
    # The {synonyms} a keyword export lists for a term. They stay with their term rather than count
    # as keywords: counted, each became a keyword of its own in the built file.
    synonyms: dict[str, list[str]] = field(default_factory=dict)

    def add(self, chain: Sequence[str], *, weight: int = 1, credit_ancestors: bool = True) -> None:
        """
        Record one use of *chain*.

        A photo tagged ``Animal|Bird|Osprey`` really does use all three keywords, so every level is
        credited. An export is different: each level already has its own line, and crediting
        ancestors again would count a root once per descendant. Hence *credit_ancestors*.
        """
        cleaned = [segment.strip() for segment in chain if segment.strip()]
        if not cleaned:
            return
        for depth, segment in enumerate(cleaned, start=1):
            if credit_ancestors or depth == len(cleaned):
                self.uses[segment] += weight
            # Every prefix is a placement of its own: seeing Animal|Bird|Osprey also says where
            # "Bird" belongs, and without this an intermediate term would render flat.
            if depth > 1:
                self.chains.setdefault(segment, Counter())[tuple(cleaned[:depth])] += weight

    def add_photo(self, chains: Iterable[Sequence[str]]) -> None:
        """
        Record one photo's keyword *chains*, giving each term and each placement one vote.

        ``Animal|Bird`` and ``Animal|Cat`` on one photo still mean one photo that uses "Animal", so
        the photo is counted on its own first and every count is then capped at one.
        """
        photo = KeywordCensus()
        for chain in chains:
            photo.add(chain)
        self.uses.update(photo.uses.keys())
        for term, placements in photo.chains.items():
            self.chains.setdefault(term, Counter()).update(placements.keys())
        self.photos += 1

    def best_chain(self, term: str) -> tuple[str, ...]:
        """Return the most-used chain ending in *term*, or an empty tuple when it is always flat."""
        seen = self.chains.get(term)
        if not seen:
            return ()
        # Ties break on the longer chain, then alphabetically, so the same census always renders
        # the same file.
        return max(seen, key=lambda chain: (seen[chain], len(chain), chain))

    def merge(self, other: KeywordCensus) -> None:
        """
        Fold *other*'s counts into this census.

        Lets one build read both a keyword export and the photos themselves: two censuses of the
        same library, counted differently, added up before the rules run.
        """
        for term, count in other.uses.items():
            self.uses[term] += count
        for term, chains in other.chains.items():
            self.chains.setdefault(term, Counter()).update(chains)
        for term, aliases in other.synonyms.items():
            self.add_synonyms(term, aliases)
        self.photos += other.photos

    def add_synonyms(self, term: str, aliases: Sequence[str]) -> None:
        """Record *aliases* as synonyms of *term*, each once, in the order first seen."""
        known = self.synonyms.setdefault(term, [])
        known.extend(alias for alias in dict.fromkeys(aliases) if alias not in known)


# How often a keyword of a library census must be used to be kept, when no one said.
DEFAULT_MIN_USES = 2


@dataclass(slots=True, frozen=True)
class TrimRules:
    """
    The deterministic filters that turn a census into a keyword list.

    Defaults aim at a file a run can still put to use, on a catalog of the size that makes this
    command worth running at all.
    """

    # None until the build resolves it: DEFAULT_MIN_USES for a library census, 1 for a catalog
    # export, which names each keyword once however many photos carry it.
    min_uses: int | None = None
    max_terms: int | None = 4800
    max_words: int = 3
    max_chars: int = 30
    allow_digits: bool = False
    collapse_variants: bool = True
    fold_plurals: bool = True


@dataclass(slots=True, frozen=True)
class Dropped:
    """One term the rules rejected, and why."""

    term: str
    uses: int
    reason: str
    detail: str = ""


@dataclass(slots=True, frozen=True)
class TrimResult:
    """
    The kept terms (most used first) and every rejection, for the report.

    ``chains`` and ``synonyms`` are empty after a plain trim: hierarchies then come from the census,
    which is what the library itself says. The optional organize pass fills them in to override that
    with a hierarchy and a set of synonym groups it worked out instead.
    """

    kept: list[str] = field(default_factory=list)
    dropped: list[Dropped] = field(default_factory=list)
    census: KeywordCensus = field(default_factory=KeywordCensus)
    chains: dict[str, tuple[str, ...]] = field(default_factory=dict)
    synonyms: dict[str, list[str]] = field(default_factory=dict)
    # The trim's TrimRules.fold_plurals, so the organize pass matches the model's reply the same
    # way: folded, "Alle" and "Alles" would be one keyword in German.
    fold_plurals: bool = True

    def chain_for(self, term: str) -> tuple[str, ...]:
        """Return *term*'s hierarchy: the organized one if there is one, else the census's."""
        if (chain := self.chains.get(term)) is not None:
            return chain
        return self.census.best_chain(term)


def _shape_reason(term: str, rules: TrimRules) -> str | None:
    """Return why *term* is not keyword-shaped, or None when it is."""
    if not rules.allow_digits and _DIGIT_RE.search(term):
        return DROP_DIGITS
    # The loader reads a file with splitlines() and the comment rule of the matcher: a term with
    # any kind of line break (a vertical tab, U+2028) would be two lines there, and "#" followed
    # by a tab is a comment. Either would vanish or split when the written file is loaded again.
    if _ODD_PUNCTUATION_RE.search(term) or COMMENT_RE.match(term) or len(term.splitlines()) > 1:
        return DROP_PUNCTUATION
    if len(term) > rules.max_chars:
        return DROP_TOO_LONG
    if len(term.split()) > rules.max_words:
        return DROP_TOO_MANY_WORDS
    return None


def _rank(census: KeywordCensus) -> list[tuple[str, int]]:
    """
    Order the census most-used first, breaking ties alphabetically for a stable output.

    The spelling itself is the last tie-break: "Bird" and "bird" fold alike, and which of them wins
    a collapse must not depend on the order the photos were read in, because a person edits the
    file by hand and sees it change from one run to the next.
    """
    return sorted(census.uses.items(), key=lambda item: (-item[1], item[0].casefold(), item[0]))


def _concepts(ranked: list[tuple[str, int]], rules: TrimRules) -> dict[str, str]:
    """
    Name the concept each keyword-shaped term spells, as the matcher compares terms.

    A term of symbols alone has no key at all, so it goes by its own spelling: otherwise every emoji
    would be one concept. With the collapse off, every term is a concept of its own.
    """
    terms = [term for term, _ in ranked if _shape_reason(term, rules) is None]
    if not rules.collapse_variants:
        return {term: term for term in terms}
    keys = concept_keys(terms, fold_plurals=rules.fold_plurals)
    return {term: key or term.casefold() for term, key in keys.items()}


def _collapse_variants(
    ranked: list[tuple[str, int]],
    concepts: dict[str, str],
) -> tuple[list[tuple[str, int]], list[Dropped]]:
    """
    Keep one spelling per concept: "Animals" and "Animal" are the same keyword twice.

    The most-used spelling wins, which is what the catalog itself votes for. The loser is not lost,
    only unlisted: vocabulary matching folds case, punctuation, and plurals, so a photo tagged
    "Animals" still snaps onto "Animal".
    """
    winners: dict[str, str] = {}
    kept: list[tuple[str, int]] = []
    dropped: list[Dropped] = []
    for term, uses in ranked:
        key = concepts[term]
        if (winner := winners.get(key)) is not None:
            dropped.append(Dropped(term, uses, DROP_VARIANT, f"kept {winner}"))
            continue
        winners[key] = term
        kept.append((term, uses))
    return kept, dropped


def trim(census: KeywordCensus, rules: TrimRules | None = None) -> TrimResult:
    """
    Apply the rules to *census* and report what was kept, what was dropped, and why.

    The order matters: shape first (a measurement is never a keyword however often it occurs), then
    rarity, then variants, then the cap. The cap is applied last so it removes the least-used terms
    that survived everything else, rather than terms a later rule would have removed anyway.
    """
    rules = rules or TrimRules()
    ranked = _rank(census)

    # Rarity is the concept's, not one spelling's: "Osprey" once and "Ospreys" once are one keyword
    # used twice, and judged apart, both fell below a minimum of two before they were joined.
    # Only a spelling that can be a keyword counts: "Bird!" used nine times says nothing about how
    # often "Bird" is used.
    concepts = _concepts(ranked, rules)
    concept_uses: Counter[str] = Counter()
    for term, uses in ranked:
        if term in concepts:
            concept_uses[concepts[term]] += uses
    min_uses = DEFAULT_MIN_USES if rules.min_uses is None else rules.min_uses
    survivors: list[tuple[str, int]] = []
    dropped: list[Dropped] = []
    for term, uses in ranked:
        if (reason := _shape_reason(term, rules)) is not None:
            dropped.append(Dropped(term, uses, reason))
        elif concept_uses[concepts[term]] < min_uses:
            dropped.append(Dropped(term, uses, DROP_RARE, f"used {uses}x"))
        else:
            survivors.append((term, uses))

    survivors, variant_drops = _collapse_variants(survivors, concepts)
    dropped.extend(variant_drops)

    if rules.max_terms is not None and len(survivors) > rules.max_terms:
        # The cap goes by what the concept is used in all, as the minimum does: a keyword whose
        # uses are spread over two spellings must not lose to one with fewer uses in total.
        survivors.sort(key=lambda item: -concept_uses[concepts[item[0]]])
        cut = survivors[rules.max_terms :]
        survivors = survivors[: rules.max_terms]
        dropped.extend(
            Dropped(term, uses, DROP_OVER_LIMIT, f"beyond {rules.max_terms}") for term, uses in cut
        )

    logger.info("vocabulary_trimmed", kept=len(survivors), dropped=len(dropped))
    return TrimResult(
        kept=[term for term, _ in survivors],
        dropped=dropped,
        census=census,
        fold_plurals=rules.fold_plurals,
    )

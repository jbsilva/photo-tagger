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
tells a typo from another real word ("Bride" is not "Bridge"). The keys, the English plural rules,
and the bounded fuzzy ratio that session clustering uses among a shoot's own words are in
:mod:`photo_tagger.vocabulary.keys`; :mod:`photo_tagger.vocabulary.keyword_file` reads the file.

Languages that inflect more than English get less unification for free, so the vocabulary file's
``{synonym}`` syntax is the reliable way to declare that "птицы" is "Птица".
"""

import difflib
from dataclasses import dataclass, field
from typing import Self
lazy from collections.abc import Iterable, Mapping
lazy from pathlib import Path

from loguru import logger

from photo_tagger.config import DEFAULT_OUTPUT_LANGUAGE, MIN_HIERARCHICAL_DEPTH
from photo_tagger.keywords import fold_key, parse_hierarchical_keyword
from photo_tagger.vocabulary.keys import (
    folds_plurals,
    fuzzy_key_match,
    is_inflection,
    loose_key,
    singular_alternatives,
    strip_accents,
)
from photo_tagger.vocabulary.keyword_file import (
    KeywordEntry,
    VocabularyError,
    entry_from_string,
    extract_lightroom_csv_keywords,
    parse_keyword_lines,
    read_vocabulary_text,
)


# How many times the prompt's listing a catalog must be before loading it warns that the model sees
# only a small part of it.
_LARGE_FACTOR = 40

# How many entries the prompt block lists before it truncates. The block is sent with every photo,
# so it is capped to keep the token cost bounded on a large catalog.
_PROMPT_MAX_ENTRIES = 120

# How alike an unmatched keyword and a term must be for the run to name the pair. Loose on
# purpose: it only feeds a report that a person reads, and a typo of a short word (Ospray, 0.83)
# scores lower than many pairs of real words.
_NEAR_MATCH_CUTOFF = 0.8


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


def _holds(chain: list[str], levels: list[str]) -> bool:
    """Say whether *levels* is *chain*, whole or without some levels between its root and leaf."""
    whole, cut = ([fold_key(level) for level in path] for path in (chain, levels))
    if (whole[0], whole[-1]) != (cut[0], cut[-1]):
        return False
    rest = iter(whole)
    # "in" reads the iterator on from the last hit, so the order counts too.
    return all(level in rest for level in cut)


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


def _runs_through(tree: list[str], named: Mapping[str, list[str]]) -> bool:
    """
    Say whether a parent in *tree* sits there where *named* (term to its tree) says it is.

    Compared from the parent up, as a path that lacks the top levels names the same place. A root
    has nothing above it to compare, so it says nothing.
    """
    return any(
        all(a == b for a, b in zip(reversed(tree[:depth]), reversed(named[parent]), strict=False))
        for depth, parent in enumerate(tree[1:-1], start=2)
        if parent in named
    )


def add_placement(found: list[list[str]], chain: list[str]) -> None:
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
    first_paths: dict[str, list[str]],
    own_lines: dict[str, list[list[str]]],
    paths_through: dict[str, list[list[str]]],
) -> None:
    """Note *canonical_chain* as a line of its leaf, and as a path to each of its parents."""
    leaf_key = fold_key(canonical_chain[-1])
    own_lines.setdefault(leaf_key, []).append(canonical_chain)
    current = first_paths.get(leaf_key)
    if current is None or len(canonical_chain) > len(current):
        first_paths[leaf_key] = canonical_chain
    # A one-line path names its parents too: Bird in Animal|Bird|Osprey is Animal|Bird, as
    # it would be on an indented line. Only where the parent has no chain of its own.
    for depth in range(2, len(canonical_chain)):
        parent_key, path = fold_key(canonical_chain[depth - 1]), canonical_chain[:depth]
        first_paths.setdefault(parent_key, path)
        paths_through.setdefault(parent_key, []).append(path)


def _placements(lines: list[list[str]]) -> list[list[str]]:
    """Return the different placements that the *lines* of one term name."""
    found: list[list[str]] = []
    for line in lines:
        add_placement(found, line)
    return found


def _own_places(lines: list[list[str]], paths: list[list[str]]) -> list[list[str]]:
    """
    Return the places that the *lines* of a term name, the deepest first.

    The *paths* through the term count only where one completes a line: with
    "Animal|Bird|Crane|White Crane" in the file, "Bird|Crane" is under Animal too. The first path
    that ends in the whole line does, also one that comes after the line: with the order to decide,
    a photo with both cranes got two trees.
    """
    places: list[list[str]] = []
    for line in _placements(sorted(lines, key=len, reverse=True)):
        place = line
        for path in paths:
            if path[-len(place) :] == place:
                place = path
        places.append(place)
    return sorted(places, key=len, reverse=True)


def _places(
    first_paths: dict[str, list[str]],
    own_lines: dict[str, list[list[str]]],
    paths_through: dict[str, list[list[str]]],
) -> dict[str, list[list[str]]]:
    """
    Return the chains of each term, one or more for a term in several trees, its main one first.

    The lines of a term's own (*own_lines*) say where it belongs. The paths through it count only
    for a term that has none: a shoot's vocabulary has a line for each keyword of the shoot, and a
    rare path through one would keep it in two trees.
    """
    places = {
        key: _own_places(lines, paths_through.get(key, [])) for key, lines in own_lines.items()
    }
    passed: dict[str, list[list[str]]] = {}
    for path in [*trees for trees in places.values()]:
        for depth in range(2, len(path)):
            if (key := fold_key(path[depth - 1])) not in places:
                add_placement(passed.setdefault(key, []), path[:depth])
    # The first path of the file may lack the levels that a later one to the same place has.
    for key, found in passed.items():
        first = first_paths[key]
        found.sort(key=lambda chain, first=first: chain[-len(first) :] != first)
    return places | passed


def _fingerprint_chains(
    first_paths: dict[str, list[str]],
    own_lines: dict[str, list[list[str]]],
) -> frozenset[tuple[str, ...]]:
    """
    Return the chains that the cache fingerprint is made of, by the rule it began with.

    There the first path to a term was its main place, before its own lines, and a line that lost to
    it counted only beside another. The rule for the places is better now (see :func:`_places`), but
    a new fingerprint would empty a user's cache, so this one must stay.
    """
    chains = [*first_paths.values()]
    for lines in own_lines.values():
        if len(found := _placements(lines)) > 1:
            chains += found
    return frozenset(tuple(chain) for chain in chains)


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


def _plural_index(exact: Mapping[str, str]) -> dict[str, str]:
    """
    Map each other singular of a plural term or synonym to its term ("magpie" to "Magpies").

    An index of its own, asked last: among the loose keys it could hide a match that works today.
    """
    index: dict[str, str] = {}
    for spelling, term in exact.items():
        for singular in singular_alternatives(loose_key(spelling, fold_plurals=False)):
            index.setdefault(singular, term)
    return index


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
    # Canonical (folded, see fold_key) term to its full root-to-leaf chain, its main place.
    chains: dict[str, list[str]] = field(default_factory=dict)
    # Exact folded term or synonym to the canonical term.
    exact: dict[str, str] = field(default_factory=dict)
    # Exact folded term to its spelling, without the synonyms: what the merge step may respell. A
    # field, as the merge asks for it once per photo and per edit in the GUI.
    spellings: dict[str, str] = field(default_factory=dict)
    # Punctuation-insensitive (and, for English, plural-insensitive) key to the canonical term.
    loose: dict[str, str] = field(default_factory=dict)
    fold_plurals: bool = True
    # The loose key with its spaces removed, so "Wild Life" finds "Wildlife". Kept apart from the
    # loose key, which session clustering and the organizer also use with its spaces.
    compact: dict[str, str] = field(default_factory=dict)
    # A leaf that sits in two unrelated trees (Animal|Bird|Crane, Machine|Construction|Crane): every
    # chain it has, the one in ``chains`` first. Only such terms are here.
    homonyms: dict[str, list[list[str]]] = field(default_factory=dict)
    # The loose key without its accents, so "Sao Paulo" finds "São Paulo". None where two terms
    # share it: "ano" and "año" are different words, and neither may stand for the other.
    unaccented: dict[str, str | None] = field(default_factory=dict)
    # The singulars of the plural terms that the loose key misses (see _plural_index).
    plurals: dict[str, str] = field(default_factory=dict)
    # Only for the cache fingerprint (see _fingerprint_chains).
    fingerprint_chains: frozenset[tuple[str, ...]] = frozenset()

    @classmethod
    def from_entries(
        cls,
        entries: Iterable[str | KeywordEntry],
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
        first_paths: dict[str, list[str]] = {}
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
        own_lines: dict[str, list[list[str]]] = {}
        paths_through: dict[str, list[list[str]]] = {}
        for entry in entries:
            parsed = entry if isinstance(entry, KeywordEntry) else entry_from_string(entry)
            if parsed is None:
                continue
            canonical_chain = _distinct_levels(
                [register(segment) for segment in parsed.chain],
                fold_plurals=fold_plurals,
            )
            _record_chain(canonical_chain, first_paths, own_lines, paths_through)
            if parsed.synonyms:
                deferred_synonyms.append((parsed.synonyms, canonical_chain[-1]))

        spellings = dict(exact)
        _register_synonyms(deferred_synonyms, exact, loose, fold_plurals=fold_plurals)

        compact, unaccented = _derived_indexes(loose)
        places = _places(first_paths, own_lines, paths_through)
        return cls(
            terms=tuple(terms),
            chains={key: found[0] for key, found in places.items()},
            exact=exact,
            spellings=spellings,
            loose=loose,
            fold_plurals=fold_plurals,
            compact=compact,
            unaccented=unaccented,
            plurals=_plural_index(exact) if fold_plurals else {},
            homonyms={key: found for key, found in places.items() if len(found) > 1},
            fingerprint_chains=_fingerprint_chains(first_paths, own_lines),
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
            or self._other_number(stripped)
        )

    def _other_number(self, term: str) -> str | None:
        """Find the singular or the plural of *term* that the loose key misses (English only)."""
        if not self.fold_plurals:
            return None
        plain = loose_key(term, fold_plurals=False)
        for option in singular_alternatives(plain):
            # Through the key again, as the terms went in: "Canvas" is indexed without its "s".
            if (hit := self.loose.get(loose_key(option))) is not None:
                return hit
        # As written first: the key of "Canvas" has lost its "s". By key, "Mosquitos" finds the
        # "Mosquitoes" of the file.
        return self.plurals.get(plain) or self.plurals.get(loose_key(term))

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

    def own_chains(
        self,
        keywords: Iterable[str],
        on_photo: Iterable[str] = (),
    ) -> frozenset[str]:
        """
        Pick the *keywords* that are chains of this vocabulary, whole or cut to fewer levels.

        The merge writes these also where the photo files the leaf elsewhere. The keyword is asked
        rather than :meth:`chain_for`: ``--max-keyword-depth`` cuts a chain after the snap, and
        writing the full one would undo the cut. A cut chain is left out when a path *on_photo* has
        all its levels: beside "Animal|Bird|Osprey", "Animal|Osprey" files one keyword twice.
        """
        paths = [path.split("|") for path in on_photo]
        return frozenset(keyword for keyword in keywords if self._is_own_chain(keyword, paths))

    def _is_own_chain(self, keyword: str, on_photo: list[list[str]]) -> bool:
        """Say whether *keyword* is a chain of its leaf, or a cut one that no path holds."""
        _, parts = parse_hierarchical_keyword(keyword)
        if len(parts) < MIN_HIERARCHICAL_DEPTH:
            return False
        own = [chain for chain in self._chains_of(parts[-1]) if _holds(chain, parts)]
        whole = any(len(chain) == len(parts) for chain in own)
        return whole or (bool(own) and not any(_holds(path, parts) for path in on_photo))

    def _nearest(self, keyword: str) -> tuple[str | None, list[str], list[str]]:
        """
        Find the lowest level of *keyword* (flat or a ``Leaf<Parent`` chain) that is a term here.

        Returns the term (None when no level is one), the levels above it, and the levels below it,
        both root first. A keyword whose leaf is a term has none below.
        """
        _, parts = parse_hierarchical_keyword(keyword)
        for depth in range(len(parts), 0, -1):
            if (term := self.match(parts[depth - 1])) is not None:
                return term, parts[: depth - 1], parts[depth:]
        return None, [], parts

    def _named_trees(self, keywords: list[str]) -> dict[str, list[str]]:
        """
        Map each term in two trees to the tree that one of *keywords* names.

        A model names a keyword twice, flat and as a chain, and only the chain says which tree it
        means. Placed on its own, the flat copy went to the file's first tree, and the photo there.
        Only what is sure counts: a term whose own tree is a guess says nothing about its parents.
        Where two keywords name different trees, the main one of the two counts, so the order of
        the keywords, which a model changes from run to run, does not.
        """
        named: dict[str, list[str]] = {}
        if not self.homonyms:
            return named
        own = [parse_hierarchical_keyword(keyword)[1] for keyword in keywords]
        # The file's chain of another keyword counts too: it may say that a "Tower Crane" is a
        # machine where the model did not.
        filed = [
            trees[0]
            for term, parents, _below in map(self._nearest, keywords)
            if term is not None and len(trees := self._trees_of(term, parents)) == 1
        ]
        passing, filed_passing = (
            [chain[:end] for chain in chains for end in range(2, len(chain))]
            for chains in (own, filed)
        )
        # A chain that ends on the term says more than one that only passes through it.
        for group in ([chain for chain in own if len(chain) > 1], passing, filed_passing):
            found: dict[str, list[list[str]]] = {}
            for *parents, leaf in group:
                term = self.match(leaf)
                if term is None or term in named or fold_key(term) not in self.homonyms:
                    continue
                if len(trees := self._trees_of(term, parents)) == 1:
                    found.setdefault(term, []).append(trees[0])
            named |= {
                term: min(trees, key=self._chains_of(term).index) for term, trees in found.items()
            }
        return named

    def _trees_of(self, term: str, parents: list[str]) -> list[list[str]]:
        """
        Return the chains of *term* that share the most levels with the model's own *parents*.

        More than one is a tie, which names no tree: ``Crane<Subjects`` where both trees of
        ``Crane`` are under ``Subjects``, or *parents* that no tree has. *parents* that are a whole
        tree name it, though another has them all too: a chain written by a snap stays as it is.
        """
        trees = self._chains_of(term)
        if len(trees) == 1:
            return trees
        clues = [fold_key(self.match(parent) or parent) for parent in parents]
        above = [[fold_key(level) for level in tree[:-1]] for tree in trees]
        if clues in above:
            return [trees[above.index(clues)]]
        shared = [len(set(clues) & set(levels)) for levels in above]
        most = max(shared)
        return [tree for tree, count in zip(trees, shared, strict=True) if count == most]

    def _placed(self, term: str, parents: list[str], named: Mapping[str, list[str]]) -> str:
        """
        Return *term* with its catalog chain, in the leaf-first form the merge step parses.

        A leaf in two trees takes the one that the model's own *parents* point to, so ``Bird|Crane``
        lands under Animal and ``Machine|Crane`` under Machine. Where they leave a tie, it goes
        where the rest of the photo's keywords say (*named*, see :meth:`_named_trees`), or with its
        parent (a "White Crane" is where the "Crane" is), or else to the first tree of the tie.
        """
        trees = self._trees_of(term, parents)
        tree = named.get(term)
        if tree is None or tree not in trees:
            below = [option for option in trees if _runs_through(option, named)]
            tree = below[0] if len(below) == 1 else trees[0]
        return "<".join(reversed(tree))

    def snap(self, keywords: Iterable[str], *, strict: bool = False) -> SnapResult:
        """
        Rewrite *keywords* onto the vocabulary, dropping the unmatched ones when *strict*.

        Matched keywords come back carrying the vocabulary's hierarchy, so the merge step writes the
        catalog's chain rather than whatever parents the model invented. An unmatched keyword is
        filed under its nearest parent the vocabulary has, or passes through untouched when it has
        none. *strict* keeps only that parent, or nothing.
        """
        out: list[str] = []
        seen: set[str] = set()
        mapped: dict[str, str] = {}
        dropped: list[str] = []
        unmatched: list[str] = []
        originals = [original for keyword in keywords if (original := keyword.strip())]
        named = self._named_trees(originals)
        for original in originals:
            term, parents, below = self._nearest(original)
            if term is None or below:
                unmatched.append(original)
            if term is not None:
                # The model's own parents give way to the catalog's hierarchy, which is the point
                # of having a vocabulary. Left alone, those above an unknown leaf started a second
                # tree beside the catalog's.
                kept = [] if strict else reversed(below)
                snapped = "<".join([*kept, self._placed(term, parents, named)])
            elif strict:
                dropped.append(original)
                continue
            else:
                snapped = original
            if snapped != original:
                mapped[original] = snapped
            if (key := fold_key(snapped)) not in seen:
                seen.add(key)
                out.append(snapped)
        return SnapResult(keywords=out, mapped=mapped, dropped=dropped, unmatched=unmatched)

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
        """Return every place of *term*: one, or more for a homonym."""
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
        paths = [*self._chains_of(term) for term in self.terms]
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
        chains = self.fingerprint_chains | {(term,) for term in self.terms}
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


# How many distinct keywords a run counts before it ignores new ones. Only a guard on memory, for a
# run of many thousands of photos against an unrelated file: a term first rejected late in the run
# must still be counted, as it may be the busiest one.
MAX_TRACKED_DROPPED_TERMS = 20_000

# How many of the counted keywords the end of a run looks at, the busiest first.
MAX_REPORTED_DROPPED_TERMS = 200


def record_dropped_terms(tally: dict[str, int], dropped: Iterable[str]) -> None:
    """
    Fold one photo's rejected keywords into the run's tally, counting how often each came up.

    New terms stop being recorded past :data:`MAX_TRACKED_DROPPED_TERMS`, the same bound for the CLI
    and the window.
    """
    for term in dropped:
        if term in tally:
            tally[term] += 1
        elif len(tally) < MAX_TRACKED_DROPPED_TERMS:
            tally[term] = 1


def busiest_terms(tally: Mapping[str, int]) -> dict[str, int]:
    """
    Return the :data:`MAX_REPORTED_DROPPED_TERMS` most frequent terms of *tally*, busiest first.

    Examples:
        >>> busiest_terms({"Barn": 1, "Tractor": 3, "Alley": 1})
        {'Tractor': 3, 'Alley': 1, 'Barn': 1}
    """
    ranked = sorted(tally.items(), key=lambda item: (-item[1], item[0]))
    return dict(ranked[:MAX_REPORTED_DROPPED_TERMS])


# How many near matches a run names: the busiest first, enough to act on in one edit of the file.
MAX_REPORTED_NEAR_MATCHES = 20


def near_matches(vocabulary: Vocabulary, unmatched: dict[str, int]) -> dict[str, str]:
    """
    Pair the run's most frequent unmatched keywords with the term each is close to.

    *unmatched* is the run's tally (keyword to how often it came up). One lookup per distinct
    keyword, at the end of the run, so a large catalog costs nothing per photo. A lookup reads the
    whole catalog, so only the busiest keywords get one.
    """
    found: dict[str, str] = {}
    for keyword in busiest_terms(unmatched):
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

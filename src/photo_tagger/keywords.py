"""
Hierarchical-keyword parsing and merging logic.

Lightroom expresses hierarchical keywords as pipe-separated paths ("Animal|Bird|Duck"). The model
emits the inverse, leaf-first form ("Duck<Bird<Animal"). This module converts between the two and
merges fresh AI keywords with whatever already lives on the photo.
"""

import unicodedata
from dataclasses import dataclass, field
lazy from collections.abc import Collection, Iterable, Mapping

from loguru import logger

from photo_tagger.config import MIN_HIERARCHICAL_DEPTH
from photo_tagger.models import KeywordSet


def parse_hierarchical_keyword(keyword: str) -> tuple[str, list[str]]:
    """
    Parse a hierarchical keyword in format 'Child<Parent<Grandparent' to Lightroom format.

    Args:
        keyword: Keyword string, either flat or hierarchical with '<' separators ('>' is read
                 as '<'). Example: "Duck<Bird<Animal" or just "Landscape". A '|' path is read
                 root first, as Lightroom writes it: "Animal|Bird|Duck".

    Returns:
        Tuple of (hierarchical_format, flat_list) where:
        - hierarchical_format: "Grandparent|Parent|Child" (Lightroom format)
        - flat_list: ["Grandparent", "Parent", "Child"] (all levels as separate keywords)

    Examples:
        >>> parse_hierarchical_keyword("Duck<Bird<Animal")
        ('Animal|Bird|Duck', ['Animal', 'Bird', 'Duck'])
        >>> parse_hierarchical_keyword("Landscape")
        ('Landscape', ['Landscape'])
        >>> parse_hierarchical_keyword("Duck<Animal|Bird")
        ('Animal|Bird|Duck', ['Animal', 'Bird', 'Duck'])
        >>> parse_hierarchical_keyword("Animal<Animal")
        ('Animal', ['Animal'])
    """
    keyword = keyword.strip()
    # The model occasionally flips the bracket and emits "Leaf>Parent" chains, or even mixes both
    # within one chain. Normalize every '>' to '<' unconditionally rather than only when '<' is
    # absent: treating a stray '>' as noise to strip (the previous behavior) silently fused the
    # segments on either side of it into one garbled keyword and dropped a hierarchy level.
    sanitized = keyword.replace(">", "<")
    if "<" not in sanitized and "|" not in sanitized:
        return (sanitized, [sanitized] if sanitized else [])

    # Reverse so we emit Lightroom's root-to-leaf order. A level may itself be a Lightroom path,
    # root first, so it expands in place. Kept whole, its '|' would turn up in the written path as
    # levels with no parent path of their own, and the next run would add that parent path.
    names = [
        name
        for part in reversed(sanitized.split("<"))
        for segment in part.split("|")
        if (name := segment.strip())
    ]
    # A level named twice ("Animal<Animal") is one level: a chain never holds its own parent, and
    # "Animal|Animal" would show as a child of itself in Lightroom. The last of the repeats stays,
    # so "Osprey<Bird<Osprey" still ends on its leaf, "Osprey", and not on "Bird".
    levels: list[str] = []
    seen: set[str] = set()
    for name in reversed(names):
        if (key := fold_key(name)) not in seen:
            seen.add(key)
            levels.append(name)
    levels.reverse()
    return ("|".join(levels), levels)


def limit_keyword_depth(keywords: Iterable[str], max_depth: int | None) -> list[str]:
    """
    Cut each hierarchy chain in *keywords* down to *max_depth* levels; None leaves them alone.

    A depth of 1 writes no hierarchy: each chain becomes its levels as flat keywords. A longer
    limit keeps the root, the levels right under it, and the leaf, and drops the middle. Keeping
    the leaf keeps the keyword the model chose in the tree; keeping the root keeps the tree's top
    level the same for every photo. A dropped middle level is not kept as a flat keyword, since
    Lightroom would then show it as a stray top-level keyword.

    Examples:
        >>> limit_keyword_depth(["Eagle<Raptor<Bird<Animal", "Sky"], 2)
        ['Eagle<Animal', 'Sky']
        >>> limit_keyword_depth(["Eagle<Raptor<Bird<Animal"], 3)
        ['Eagle<Bird<Animal']
        >>> limit_keyword_depth(["Duck<Bird<Animal", "Bird"], 1)
        ['Animal', 'Bird', 'Duck']
    """
    if max_depth is None:
        return list(keywords)
    limited: list[str] = []
    for keyword in keywords:
        _, levels = parse_hierarchical_keyword(keyword)
        if max_depth == 1:
            limited.extend(levels)
        elif len(levels) > max_depth:
            kept = [*levels[: max_depth - 1], levels[-1]]
            limited.append("<".join(reversed(kept)))
        elif levels:
            limited.append("<".join(reversed(levels)))
    return dedupe_keywords(limited)


def cap_keywords(keywords: list[str], cap: int | None) -> list[str]:
    """
    Keep the first *cap* keywords, a keyword and its hierarchy counted as one; None keeps all.

    An answer lists its chains after its flat keywords, so counted apart, the chains were cut
    first and no hierarchy was written. Each chain takes the place of the flat keyword it ends on,
    and one that has none stays where it is. A list within the cap keeps its order.

    Examples:
        >>> cap_keywords(["Duck", "Pond", "Reed", "Duck<Bird<Animal"], 2)
        ['Duck<Bird<Animal', 'Pond']
        >>> cap_keywords(["Duck", "Pond", "Duck<Bird"], 3)
        ['Duck', 'Pond', 'Duck<Bird']
    """
    if cap is None or len(keywords) <= cap:
        return list(keywords)
    chains: dict[str, str] = {}
    for keyword in keywords:
        _, levels = parse_hierarchical_keyword(keyword)
        if len(levels) > 1:
            chains.setdefault(fold_key(levels[-1]), keyword)
    return dedupe_keywords(chains.get(fold_key(keyword), keyword) for keyword in keywords)[:cap]


def dedupe_keywords(keywords: Iterable[str]) -> list[str]:
    """
    Drop blank entries and duplicates (see :func:`fold_key`), keeping first-occurrence order.

    Models sometimes repeat a keyword (or emit it both flat and as a hierarchy leaf); showing or
    counting the repeats is noise, so callers collapse them as early as possible.

    Examples:
        >>> dedupe_keywords(["Perch", "Bird", " perch "])
        ['Perch', 'Bird']
    """
    seen: set[str] = set()
    out: list[str] = []
    for keyword in keywords:
        stripped = keyword.strip()
        key = fold_key(stripped)
        if stripped and key not in seen:
            seen.add(key)
            out.append(stripped)
    return out


def fold_key(term: str) -> str:
    """
    Return the key under which two spellings of one term are the same term.

    Case folding alone leaves "Café" typed with a one-character é apart from one typed as e plus a
    combining accent, which a keyboard, a catalog, or a model may each produce. NFC first makes
    them one.

    Examples:
        >>> fold_key("Cafe" + chr(0x301)) == fold_key("CAFÉ")
        True
    """
    return unicodedata.normalize("NFC", term).casefold()


def _capitalize_segment(segment: str, verbatim: Mapping[str, str] | None = None) -> str:
    """
    Title-case *segment* only when it is fully lowercase and nobody has spelled it for us.

    Mixed or upper case is deliberate (``NYC``, ``iPhone``) and must survive untouched;
    ``str.title()`` would corrupt it (``Nyc``) and also capitalizes after apostrophes
    (``Bird'S Nest``), so lowercase segments capitalize per whitespace-separated word instead.

    *verbatim* maps terms folded by :func:`fold_key` to the exact spelling a controlled vocabulary
    declared for them. Those win outright: a catalog that writes its keywords in lower case
    ("gegenlicht", "птица") means it, and capitalizing them would seed the very near-duplicates the
    vocabulary exists to prevent.

    Examples:
        >>> _capitalize_segment("bird's nest")
        "Bird's Nest"
        >>> _capitalize_segment("NYC")
        'NYC'
        >>> _capitalize_segment("gegenlicht", {"gegenlicht": "gegenlicht"})
        'gegenlicht'
    """
    if verbatim is not None and (exact := verbatim.get(fold_key(segment))) is not None:
        return exact
    if segment != segment.lower():
        return segment
    return " ".join(word.capitalize() for word in segment.split())


def _normalize_chain_parts(
    parts: Iterable[str],
    verbatim: Mapping[str, str] | None = None,
) -> list[str]:
    """
    Return capitalized chain segments, skipping blanks.

    Examples:
        >>> _normalize_chain_parts([" duck ", "Bird", ""])
        ['Duck', 'Bird']
    """
    return [
        _capitalize_segment(segment.strip(), verbatim)
        for segment in parts
        if segment and segment.strip()
    ]


def _register_chain(registry: dict[str, list[str]], chain: list[str]) -> None:
    """
    Keep the longest chain for each leaf.

    Examples:
        >>> reg: dict[str, list[str]] = {}
        >>> _register_chain(reg, ["Animal", "Bird"])
        >>> reg["bird"]
        ['Animal', 'Bird']

    """
    if len(chain) < MIN_HIERARCHICAL_DEPTH:
        return
    leaf_key = fold_key(chain[-1])
    current = registry.get(leaf_key)
    if current is None or len(chain) > len(current):
        registry[leaf_key] = chain


def _seed_longest_from_existing(
    hierarchical_keywords: Iterable[str],
    *,
    verbatim: Mapping[str, str] | None = None,
) -> dict[str, list[str]]:
    """
    Prime the longest-chain registry with existing hierarchical entries.

    Examples:
        >>> _seed_longest_from_existing(["Animal|Bird", "Plant"])
        {'bird': ['Animal', 'Bird']}
    """
    registry: dict[str, list[str]] = {}
    for entry in hierarchical_keywords:
        normalized = _normalize_chain_parts(entry.split("|"), verbatim)
        _register_chain(registry, normalized)
    return registry


@dataclass(slots=True)
class _FlatKeywords:
    """
    The two flat keyword views a merge grows, each de-duplicated against its own contents.

    ``subject`` feeds the XMP-dc:Subject tag (mirrored to IPTC:Keywords) and ``weighted`` feeds the
    XMP-lr:WeightedFlatSubject tag. They usually hold the same terms, but they are read from
    different tags and a photo can carry a weighted entry that its Subject list does not, so each
    needs its own seen-set: de-duplicating both against ``subject`` alone let such a term be
    appended to ``weighted`` a second time and written back to the photo as a literal duplicate.
    """

    subject: list[str]
    weighted: list[str]
    _subject_seen: set[str] = field(init=False)
    _weighted_seen: set[str] = field(init=False)

    def __post_init__(self) -> None:
        """Index what the photo already carries, so an existing term is never re-appended."""
        self._subject_seen = {fold_key(keyword) for keyword in self.subject}
        self._weighted_seen = {fold_key(keyword) for keyword in self.weighted}

    def add(self, keyword: str) -> bool:
        """Append *keyword* to whichever view lacks it; report whether it is new to ``subject``."""
        key = fold_key(keyword)
        if key not in self._weighted_seen:
            self._weighted_seen.add(key)
            self.weighted.append(keyword)
        if key in self._subject_seen:
            return False
        self._subject_seen.add(key)
        self.subject.append(keyword)
        return True


def _process_new_keywords(
    new_keywords: list[str],
    flat: _FlatKeywords,
    chain_registry: dict[str, list[str]],
    *,
    verbatim: Mapping[str, str] | None = None,
    fixed: Collection[str] = (),
) -> list[str]:
    """
    Append new flat keywords and update the longest-chain registry.

    Mutates: flat, chain_registry.

    Args:
        new_keywords: Flat subjects (e.g., "bird") or chains (e.g., "Duck<Bird<Animal").
        flat: The subject/weighted accumulators, each de-duplicated against its own contents.
        chain_registry: Maps folded leaf to longest observed chain (root-to-leaf list).
            A *fixed* chain also gets an entry of its own, under its path.
        verbatim: Exact spellings a controlled vocabulary declared, keyed by folded term.
        fixed: The new keywords whose chain is written in any case (see merge_keywords).

    Returns:
        Subjects appended during this call, in append order.
    """
    added_subjects: list[str] = []
    fixed_chains: list[list[str]] = []
    for keyword in new_keywords:
        _, parts = parse_hierarchical_keyword(keyword)
        normalized = _normalize_chain_parts(parts, verbatim)
        if not normalized:
            continue
        added_subjects.extend(flat_kw for flat_kw in normalized if flat.add(flat_kw))
        if keyword in fixed and len(normalized) >= MIN_HIERARCHICAL_DEPTH:
            # No leaf holds a "|", so the path stands beside the longest chain of its leaf.
            chain_registry[fold_key("|".join(normalized))] = normalized
            fixed_chains.append(normalized)
        else:
            _register_chain(chain_registry, normalized)
    for chain in fixed_chains:
        # Last, so a shorter chain gives way to it wherever the two stand in the list.
        _register_chain(chain_registry, chain)
    return added_subjects


def _collect_cumulative_entries(
    chain_registry: dict[str, list[str]],
    hierarchical_seen: set[str],
) -> list[str]:
    """
    Generate Lightroom hierarchy paths from canonical chains.

    Lightroom writes hierarchical keywords as full pipe-separated paths in lr:HierarchicalSubject.
    You cannot add only "Animal|Bird|Duck"; you must also add "Animal|Bird".

    Mutates: hierarchical_seen.

    Args:
        chain_registry: Maps each leaf keyword (or fixed path) to its full root-to-leaf path.
        hierarchical_seen: Folded set for de-duplicating cumulative paths.

    Returns:
        New cumulative paths like "A|B", "A|B|C", starting at MIN_HIERARCHICAL_DEPTH.

    Examples:
        >>> _collect_cumulative_entries({"duck": ["Animal", "Bird", "Duck"]}, set())
        ['Animal|Bird', 'Animal|Bird|Duck']
    """
    additions: list[str] = []
    for canonical_chain in chain_registry.values():
        for depth in range(MIN_HIERARCHICAL_DEPTH, len(canonical_chain) + 1):
            cumulative = "|".join(canonical_chain[:depth])
            key = fold_key(cumulative)
            if key in hierarchical_seen:
                continue
            hierarchical_seen.add(key)
            additions.append(cumulative)
    return additions


def merge_keywords(
    existing_kw: KeywordSet,
    new_keywords: list[str],
    *,
    verbatim: Mapping[str, str] | None = None,
    fixed: Collection[str] = (),
) -> KeywordSet:
    """
    Merge new AI-generated keywords with existing keywords, preserving hierarchy.

    Args:
        existing_kw: Existing keywords read off the photo (via read_image_context).
        new_keywords: List of new keywords from AI (may include hierarchical format).
        verbatim: Exact spellings to keep as-is, keyed by folded term. A controlled
            vocabulary passes its terms here so the catalog's capitalization survives, but not its
            synonyms: they would turn a keyword of the photo into another one.
        fixed: The *new_keywords* whose chain is always written, beside whatever the photo has: a
            controlled vocabulary's own, or one a person typed. Any other chain is the model's
            guess, and only the longest one per leaf is written: its parents shift from run to
            run, and each run would add a path.

    Returns:
        A new :class:`KeywordSet` with merged views:
        - ``subject``: all flat keywords (existing + new flattened)
        - ``hierarchical``: hierarchical keywords (existing + new hierarchical)
        - ``weighted``: weighted flat keywords, de-duplicated on its own (usually the subject terms)

    Note:
        Duplicates are found by :func:`fold_key`: case and the way an accent is typed do not
        count, and the photo's own spelling stays. Hierarchical keywords are flattened for
        Subject/WeightedFlatSubject; original hierarchy is preserved in HierarchicalSubject. The
        *existing_kw* argument is never mutated.

    Examples:
        >>> merge_keywords(
        ...     KeywordSet(
        ...         subject=["Beach"],
        ...         hierarchical=["Animal|Bird"],
        ...         weighted=["Beach"],
        ...     ),
        ...     ["Seagull<Bird<Animal", "bird"],
        ... ).hierarchical
        ['Animal|Bird', 'Animal|Bird|Seagull']
    """
    # Copy caller-owned lists so this stays a pure function from the caller's perspective.
    flat = _FlatKeywords(subject=list(existing_kw.subject), weighted=list(existing_kw.weighted))
    # A root-level entry (no "|") is a top keyword Lightroom wrote, such as "Places": kept, not
    # dropped, or the next save would remove it from the photo.
    existing_hierarchical = list(existing_kw.hierarchical)
    hierarchical_seen = {fold_key(kw) for kw in existing_hierarchical}

    chain_registry = _seed_longest_from_existing(existing_hierarchical, verbatim=verbatim)
    new_subjects = _process_new_keywords(
        new_keywords,
        flat,
        chain_registry,
        verbatim=verbatim,
        fixed=fixed,
    )
    new_hierarchical = _collect_cumulative_entries(chain_registry, hierarchical_seen)

    merged = KeywordSet(
        subject=flat.subject,
        hierarchical=existing_hierarchical + new_hierarchical,
        weighted=flat.weighted,
    )

    logger.debug(
        "keywords_merged",
        new_flat_count=len(new_subjects),
        new_hierarchical_count=len(new_hierarchical),
        total_flat=len(merged.subject),
        total_hierarchical=len(merged.hierarchical),
    )

    return merged


def _with_missing(planned: list[str], current: Iterable[str]) -> list[str]:
    """Return *planned* and then what *current* has beyond it, by :func:`fold_key`."""
    merged = list(planned)
    seen = {fold_key(value) for value in planned}
    for value in current:
        key = fold_key(value)
        if key not in seen:
            seen.add(key)
            merged.append(value)
    return merged


def keep_current_keywords(planned: KeywordSet, current: KeywordSet) -> KeywordSet:
    """
    Add to *planned* the keywords *current* holds that it lacks.

    *planned* was merged from a read taken before the model ran. A RAW and a JPEG that share one
    sidecar are analyzed side by side, so the other photo may have written the sidecar since. The
    writer calls this with what the file holds now, so that write is kept and not replaced.
    *planned* comes first: when nothing changed, the result equals it and the file stays untouched.
    """
    return KeywordSet(
        subject=_with_missing(planned.subject, current.subject),
        hierarchical=_with_missing(planned.hierarchical, current.hierarchical),
        weighted=_with_missing(planned.weighted, current.weighted),
    )

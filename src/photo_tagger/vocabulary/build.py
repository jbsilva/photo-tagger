"""
Build a controlled vocabulary out of the keywords a library already uses.

``--vocabulary-strict`` is the flag that stops a catalog sprawling, and it is unusable without a
good keyword file to point it at. Hand-writing one is not realistic, and exporting the whole catalog
does not help either: a catalog that has been tagged by a tool rather than by hand runs to tens of
thousands of keywords, most of them used once, which locks the sprawl in place instead of ending it.

So the file is derived from the library itself, in two steps:

* :func:`census_from_photos` counts what the photos actually carry, read through exiftool. This is
  the source that works everywhere, because it asks the photos rather than the application: digiKam,
  darktable, Immich, PhotoPrism, Synology Photos and the rest all write XMP/IPTC keywords, and only
  Lightroom offers a keyword-list export at all. It is also the more truthful count, one per photo,
  and ``XMP-lr:HierarchicalSubject`` carries the hierarchy those photos really use.
* :func:`census_from_export` reads a Lightroom keyword export instead, for a catalog that is not on
  this machine. Its counts are occurrences in the keyword *tree*, not photos, so a term filed under
  forty parents scores forty. Treat it as the proxy it is.

:func:`trim` then applies deterministic rules only: how often a term is used, how long it is,
whether it looks like a measurement rather than a subject, and which of several spellings of one
concept wins. Nothing here asks a model. Judgment calls that rules genuinely cannot make (which
terms are synonyms of each other, what a sane hierarchy would be) are a separate, opt-in pass.

Nothing in this module writes to a photo or to a catalog. It reads, counts, and renders a file for
the user to review and edit.
"""

import csv
import io
from collections import Counter
from dataclasses import dataclass, field, replace
lazy from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
lazy from pathlib import Path

from loguru import logger

from photo_tagger import atomic
from photo_tagger.config import (
    DEFAULT_ORGANIZE_TIMEOUT_SECONDS,
    DEFAULT_OUTPUT_LANGUAGE,
    DEFAULT_RETRIES,
    ProviderName,
    is_video,
)
from photo_tagger.csv_report import neutralize_formula
from photo_tagger.errors import DiscoveryError, PhotoTaggerError, ProviderError
from photo_tagger.keywords import fold_key, parse_hierarchical_keyword
from photo_tagger.metadata import managed_helper, open_scan_cache, read_keyword_sets
from photo_tagger.metadata.exiftool_io import ExifToolLike, ExifToolTooOldError
from photo_tagger.vocabulary.keys import concept_keys
from photo_tagger.vocabulary.keyword_file import (
    KeywordEntry,
    extract_lightroom_csv_keywords,
    parse_keyword_lines,
    read_vocabulary_text,
)
from photo_tagger.vocabulary.matcher import Vocabulary, add_placement
from photo_tagger.vocabulary.trim import (
    DEFAULT_MIN_USES,
    DROP_OVER_LIMIT,
    DROP_PLACE,
    DROP_RARE,
    DROP_VARIANT,
    Dropped,
    KeywordCensus,
    TrimResult,
    TrimRules,
    trim,
)
lazy from photo_tagger.metadata import ScanCache
lazy from photo_tagger.models import KeywordSet
lazy from photo_tagger.vocabulary.organize import (
    OrganizeStats,
    organize as default_organize,
)


# A dataclass reads the types of its fields as it is built. Behind an alias, a lazy import stays
# lazy, so a build without --organize does not load the model SDKs.
type _OrganizeStats = OrganizeStats


# The most places an export's term is written at. A term means two or three things at most; one that
# sits under forty parents was filed by a tool, and its places would only make each match a guess.
_MAX_PLACES = 5

# Photos read per exiftool call. Large enough that the IPC cost disappears into the read, small
# enough that a command line stays well inside every platform's argument limit.
_PHOTO_BATCH = 200


def _split_chain(entry: str) -> list[str]:
    """
    Split one stored keyword into its root-to-leaf segments.

    ``XMP-lr:HierarchicalSubject`` writes ``Animal|Bird|Osprey``; the model's own leaf-first
    ``Osprey<Bird<Animal`` turns up in hand-edited files, so both are accepted.
    """
    if "<" in entry or ">" in entry:
        return parse_hierarchical_keyword(entry)[1]
    return [segment.strip() for segment in entry.split("|") if segment.strip()]


def _chains_of(keywords: KeywordSet) -> list[list[str]]:
    """
    Return one chain per distinct keyword on a photo, hierarchies preferred over flat spellings.

    A photo usually carries the same keyword twice, once as a flat ``XMP-dc:Subject`` entry and once
    inside a ``Animal|Bird|Osprey`` path. Counting both would double every term and lose the tie
    between them, so a flat keyword is dropped when some path already ends in it.
    """
    chains = [_split_chain(entry) for entry in keywords.hierarchical]
    covered = {fold_key(segment) for chain in chains for segment in chain}
    flat = dict.fromkeys(keywords.subject + keywords.weighted)
    chains.extend([term] for term in flat if term.strip() and fold_key(term) not in covered)
    return [chain for chain in chains if chain]


def _shot_of(path: Path) -> Path:
    """
    Return the key of the shot *path* belongs to: its folder and its name, without case.

    Wider than the pairs a run analyzes once. A RAW beside its HEIF, TIFF, or DNG is one press of
    the shutter too, and counted apart, its keywords passed the minimum of two uses by themselves. A
    video is a shot of its own.
    """
    return path if is_video(path) else path.with_name(path.stem.casefold())


def census_from_photos(
    image_paths: Iterable[Path],
    *,
    et: ExifToolLike | None = None,
    cache: ScanCache | None = None,
) -> KeywordCensus:
    """
    Count the keywords already written on *image_paths*, one vote per photo.

    Works with any application that writes XMP or IPTC, which is the point: only Lightroom exports a
    keyword list, while every DAM writes the keywords themselves. Photos are read in batches so the
    exiftool cost stays flat across a large library. The files of one shot (see :func:`_shot_of`)
    get one vote for the keywords of them all. With a *cache*, a photo that did not change since an
    earlier scan is not read again.

    Raises :class:`~photo_tagger.errors.DiscoveryError` when a batch cannot be read at all.
    ``read_keyword_sets`` maps every path it was given, so an empty result means exiftool never ran,
    not that the photos carry no keywords. Counting that as zero told a user whose library is full
    of keywords that they had none, with the real reason only in the log.
    """
    paths = list(dict.fromkeys(image_paths))  # a path listed twice is one file of its shot
    # How many files of each shot are still to be read, and the chains of the shots begun: a batch
    # boundary can fall inside a pair. A shot is counted, and its chains let go, with its last file,
    # so a large library does not sit in memory until the end.
    unread = Counter(map(_shot_of, paths))
    shots: dict[Path, list[list[str]]] = {}
    census = KeywordCensus()
    try:
        with managed_helper(et) as helper:
            for start in range(0, len(paths), _PHOTO_BATCH):
                batch = paths[start : start + _PHOTO_BATCH]
                read = read_keyword_sets(batch, et=helper, cache=cache)
                if batch and not read:
                    msg = (
                        f"could not read keywords from {len(batch)} photo(s); is exiftool working?"
                    )
                    raise DiscoveryError(msg)
                for path in batch:
                    shot = _shot_of(path)
                    shots.setdefault(shot, []).extend(_chains_of(read[path]))
                    unread[shot] -= 1
                    if not unread[shot]:
                        census.add_photo(shots.pop(shot))
                logger.debug("keyword_census_progress", read=start + len(batch), total=len(paths))
    except (OSError, ExifToolTooOldError) as exc:
        msg = f"could not read keywords from photos: {exc}"
        raise DiscoveryError(msg) from exc
    logger.info("keyword_census_done", photos=census.photos, terms=len(census.uses))
    return census


def census_from_export(text: str) -> KeywordCensus:
    """
    Count keywords from a Lightroom keyword export instead of from photos.

    The count is how often a term occurs in the keyword tree, not how many photos use it: an export
    carries no usage at all. It is a usable proxy (a term filed in many places is one the catalog
    leans on) but it is not the same measure, so a run should say which one it used.
    """
    if (keyword_column := extract_lightroom_csv_keywords(text)) is not None:
        text = keyword_column
    census = KeywordCensus()
    entries = parse_keyword_lines(text)
    for entry in entries:
        census.add(entry.chain, credit_ancestors=False)
        if entry.synonyms and entry.chain:
            census.add_synonyms(entry.chain[-1], entry.synonyms)
    # A list of one-line paths may name a parent only inside its children's paths. add() has noted
    # its places already, but no use, and the trim keeps only a term that has one.
    listed = {fold_key(term) for term in census.uses}
    unlisted = {
        tuple(entry.chain[:depth])
        for entry in entries
        for depth in range(1, len(entry.chain))
        if fold_key(entry.chain[depth - 1]) not in listed
    }
    census.uses.update(path[-1] for path in unlisted)
    logger.info("keyword_census_done", source="export", terms=len(census.uses))
    return census


def _spread(keys: dict[str, str], targets: dict[str, str]) -> dict[str, str]:
    """Give each spelling in *keys* the target that a spelling of its concept has in *targets*."""
    by_key: dict[str, str] = {}
    for spelling, target in targets.items():
        if key := keys[spelling]:
            by_key.setdefault(key, target)
    return {spelling: by_key[key] for spelling, key in keys.items() if key in by_key}


def _resolve_chain(segments: Sequence[str], names: dict[str, str]) -> list[str]:
    """Filter a hierarchy chain down to the levels that *names* gives a spelling in the file."""
    chain: list[str] = []
    for index, segment in enumerate(segments):
        resolved = names.get(segment)
        if not resolved:
            continue
        # Case-insensitively, so a parent spelled two ways is still one level.
        seen = [level.casefold() for level in chain]
        if (folded := resolved.casefold()) not in seen:
            chain.append(resolved)
        elif index == len(segments) - 1:
            # The leaf came up again as its own ancestor (Bird|Osprey|Bird). Dropping it here would
            # hand the line, and the synonyms on it, to the wrong keyword, so the chain is cut back
            # to the leaf's first appearance and ends on it.
            chain = [*chain[: seen.index(folded)], resolved]
    return chain


def _spellings(result: TrimResult) -> tuple[dict[str, str], dict[str, str]]:
    """
    Map each spelling of the census to the kept term of its concept, and to the one it folded into.

    By concept, not by spelling: a parent collapsed as a variant ("Animals" -> "Animal") resolves to
    the surviving spelling instead of being stripped from its children's chains, and a synonym may
    sit on "Raptors" when the organizer saw "Raptor". The dropped spellings that the trim compared
    are part of it: only with "Women" among them are "Woman" and "Womens" one concept, and only
    without a "Pixy" are "Pixie" and "Pixies".
    """
    folds = {alias: term for term, found in result.synonyms.items() for alias in found}
    parents = [*chain for chains in result.census.chains.values() for chain in chains]
    compared = [
        entry.term
        for entry in result.dropped
        if entry.reason in {DROP_VARIANT, DROP_RARE, DROP_OVER_LIMIT}
    ]
    keys = concept_keys(
        [*result.kept, *folds, *parents, *result.census.synonyms, *compared],
        fold_plurals=result.fold_plurals,
    )
    # The compared ones by themselves again: a parent that is no keyword ("Pixy*") must not part
    # what the trim joined. By term, as the census may know one of them ("magpies") in another case
    # ("Magpies|Bird") only as a parent.
    trimmed = concept_keys([*result.kept, *folds, *compared], fold_plurals=result.fold_plurals)
    by_term = {fold_key(spelling): key for spelling, key in trimmed.items()}
    keys = {spelling: by_term.get(fold_key(spelling), key) for spelling, key in keys.items()}
    return _spread(keys, {term: term for term in result.kept}), _spread(keys, folds)


def _most_used(
    seen: Counter[tuple[str, ...]],
    max_places: int,
) -> tuple[list[list[str]], list[Dropped]]:
    """Choose up to *max_places* of the chains *seen* for a term, and report the others."""
    # Ties break on the longer chain, then alphabetically, so a census always gives one file.
    ranked = sorted(seen, key=lambda chain: (-seen[chain], -len(chain), chain))
    written: list[list[str]] = []
    for chain in ranked:
        if len(written) < max_places:
            add_placement(written, [*chain])
    kept = ", ".join("|".join(chain) for chain in written)
    return written, [
        Dropped("|".join(chain), seen[chain], DROP_PLACE, f"kept {kept}")
        for chain in ranked
        if not any(tuple(known[-len(chain) :]) == chain for known in written)
    ]


def _path_to(term: str, parent_of: Mapping[str, str]) -> list[str]:
    """Return the levels from the root down to *term*."""
    path = [term]
    while (parent := parent_of.get(path[0])) is not None:
        path.insert(0, parent)
    return path


def _in_one_tree(
    places: Mapping[str, list[list[str]]],
    organized: Collection[str],
) -> dict[str, list[list[str]]]:
    """
    Join the trees of the organize pass and of the library, so a parent sits at one place.

    The pass leaves some terms where the library has them. Its "Animal|Bird" beside the library's
    "Bird|Osprey" put "Bird" in two trees.
    """
    parent_of: dict[str, str] = {}
    # The parents of the pass first, so a parent of the library that contradicts one is left out.
    for term in sorted(places, key=lambda term: term not in organized):
        main = places[term][0]
        if len(main) > 1 and term not in _path_to(main[-2], parent_of):
            parent_of[term] = main[-2]
    joined: dict[str, list[list[str]]] = {term: [] for term in places}
    for term, chains in places.items():
        for chain in chains:
            above = _path_to(chain[-2], parent_of) if len(chain) > 1 else []
            add_placement(joined[term], [term] if term in above else [*above, term])
    return joined


def _places(
    result: TrimResult,
    winners: dict[str, str],
    max_places: int,
) -> tuple[dict[str, list[list[str]]], list[Dropped]]:
    """
    Choose the chains each kept term is written with, and report the ones left out.

    A chain of the organize pass is the only one. Without it, up to *max_places* come from the
    census, the most used first, under the pass's parents (see :func:`_in_one_tree`). A chain that
    is the end of a written one is the same place (see
    :func:`~photo_tagger.vocabulary.matcher.add_placement`), so it is neither written nor reported.
    """
    # A category invented by the organize pass is a legitimate parent even though it is not itself a
    # kept keyword; a parent from the census is only allowed if it (or its variant winner) survived
    # the trim.
    organized = [*chain for chain in result.chains.values()]
    names = winners | {term: term for term in (*result.kept, *organized)}
    # A place counts for the kept spelling, whichever one is filed there ("Cranes" for "Crane"), and
    # once resolved: without the parents that nobody keeps, two chains can be one.
    uses: dict[str, Counter[tuple[str, ...]]] = {term: Counter() for term in result.kept}
    for spelling, chains in result.census.chains.items():
        if (term := names.get(spelling, "")) in uses:
            for chain, count in chains.items():
                # With no parent left, it says nothing about where the term belongs.
                if len(place := _resolve_chain(chain, names)) > 1:
                    uses[term][tuple(place)] += count
    places: dict[str, list[list[str]]] = {}
    unused: list[Dropped] = []
    for term, seen in uses.items():
        if (chain := result.chains.get(term)) is not None:
            places[term] = [_resolve_chain(chain, names)]
            continue
        written, left_out = _most_used(seen, max_places)
        places[term] = written or [[term]]
        unused += left_out
    return _in_one_tree(places, result.chains) if result.chains else places, unused


def _aliases_by_term(
    result: TrimResult,
    kept: set[str],
    winners: dict[str, str],
    folded: dict[str, str],
) -> dict[str, list[str]]:
    """
    Gather each kept term's synonyms: the organize pass's, then the export's.

    An export's synonym follows its term onto the spelling that won the trim (*winners*), or onto
    the keyword that the organize pass folded the term into (*folded*). One that is a kept keyword
    itself is left out (whatever its case): a word cannot be both a term and another term's synonym.
    """
    aliases: dict[str, list[str]] = {term: list(found) for term, found in result.synonyms.items()}
    kept_folded = {term.casefold() for term in kept}
    for term, found in result.census.synonyms.items():
        target = term if term in kept else folded.get(term) or winners.get(term)
        if not target:
            continue
        known = aliases.setdefault(target, [])
        taken = {alias.casefold() for alias in known}
        for alias in found:
            if alias.casefold() not in taken and alias.casefold() not in kept_folded:
                taken.add(alias.casefold())
                known.append(alias)
    return aliases


def _name_missed_variants(
    result: TrimResult,
    entries: list[KeywordEntry],
    targets: Mapping[str, str],
) -> None:
    """
    Add to *entries* the collapsed spellings that a match would not find, as synonyms.

    A match knows most of them by their key. It compares two spellings, though, while the trim joins
    a whole family: "Woman" and "Womens" are one keyword only through "Women", which is in no file.
    """
    missed = {
        entry.term: targets[entry.term]
        for entry in result.dropped
        if entry.reason == DROP_VARIANT and entry.term in targets
    }
    while missed:
        vocabulary = Vocabulary.from_entries(entries, fold_plurals=result.fold_plurals)
        missed = {
            variant: target
            for variant, target in missed.items()
            if vocabulary.match(variant) != vocabulary.match(target)
        }
        # One for each keyword at a time, as it may find the others too ("womens" by "Womens").
        added: dict[str, str] = {}
        for variant, target in missed.items():
            added.setdefault(target, variant)
        for entry in entries:
            if (name := added.get(entry.chain[-1])) is not None:
                entry.synonyms.append(name)
        for variant in added.values():
            del missed[variant]


def render_vocabulary(
    result: TrimResult,
    *,
    header: str = "",
    flat: bool = False,
    max_places: int = 1,
) -> str:
    """
    Render the kept terms as a vocabulary file, hierarchies included where they are known.

    A term the census saw inside a hierarchy is written as its ``Animal|Bird|Osprey`` path, which
    the vocabulary parser reads back as a path; a term only ever seen flat is written on its own.
    Chains are filtered down to segments that survived the trim, so a parent the rules rejected
    cannot re-enter through one of its children. Terms are sorted alphabetically, because the file
    is meant to be read and edited by hand.

    Synonyms, worked out by the organize pass or listed in a keyword export, are written as
    ``{braces}`` on the keyword that kept them, so a photo tagged with a folded spelling still
    matches.

    Pass *flat* to drop the hierarchies and write bare terms. Worth doing when the source hierarchy
    is not trustworthy: an export from a catalog a tool has been writing to can file "Beach" under
    "Sand", and a vocabulary imposes its hierarchy on every photo it matches.

    A term filed in several trees gets a line for each, up to *max_places*.
    """
    kept = set(result.kept)
    winners, folded = _spellings(result)
    aliases_of = _aliases_by_term(result, kept, winners, folded)
    places = {} if flat else _places(result, winners, max_places)[0]
    entries = [
        KeywordEntry(chain, [*aliases_of.get(term, ())])
        for term in result.kept
        for chain in places.get(term, [[term]])
    ]
    _name_missed_variants(result, entries, winners | folded)
    lines = [
        "|".join(entry.chain) + "".join(f" {{{alias}}}" for alias in entry.synonyms)
        for entry in entries
    ]
    # Sorted by the rendered line, not by the term, so a path files under its root and the tree
    # reads top-down.
    body = "\n".join(dict.fromkeys(sorted(lines, key=lambda line: (line.casefold(), line))))
    return f"{header}\n{body}\n" if header else f"{body}\n"


def vocabulary_header(
    source: str,
    kept: int,
    dropped: int,
    rules: TrimRules,
    stats: OrganizeStats | None = None,
) -> str:
    """
    Explain at the top of the generated file where it came from and how to change it.

    Rendered here rather than in the command, so a file built from the desktop GUI carries the same
    provenance as one built from the CLI.
    """
    cap = rules.max_terms if rules.max_terms is not None else "no cap"
    lines = [
        f"# photo-tagger vocabulary: {kept} keywords kept, {dropped} dropped.",
        f"# Source: {source}.",
        (
            f"# Rules: used at least {rules.min_uses}x, at most {cap} terms, "
            f"digits {'kept' if rules.allow_digits else 'dropped'}."
        ),
    ]
    if stats is not None:
        lines += [
            (
                f"# Organized by {stats.model_name}: {stats.grouped} keyword(s) folded into a "
                f"synonym, {stats.categorized} filed under a category."
            ),
            f"# Categories (written to your photos as parents): {', '.join(stats.categories)}.",
        ]
        if stats.failed_chunks:
            # Otherwise a run where the model went away mid-pass reads as a catalog that simply
            # had nothing to group, and the missing hierarchy looks like the tool's verdict.
            lines.append(
                f"# {stats.failed_chunks} chunk(s) failed: those keywords were left ungrouped. "
                f"Re-run --organize to fill them in.",
            )
    lines += [
        "#",
        "# Edit freely: one keyword per line, 'Parent|Child' for a hierarchy, indentation for a",
        "# tree, {braces} for a synonym. A line starting with '# ' is a comment.",
    ]
    return "\n".join(lines) + "\n"


def render_drop_report(result: TrimResult, *, flat: bool = False, max_places: int = 1) -> str:
    """
    Render every dropped term as CSV: what it was, how often it was used, and which rule cut it.

    This is the half that makes the thresholds tunable. A run that drops a term you care about says
    so here, with the count that would have kept it. So does a run that files a kept term in one
    tree of several: each place it left out has a row. Pass the *flat* and *max_places* that the
    file was rendered with.

    The keyword cell goes through :func:`~photo_tagger.csv_report.neutralize_formula` like every
    other CSV this project writes: a keyword arrives from whatever wrote it onto the photo, and a
    catalog can carry one starting with ``=`` or ``@``, which a spreadsheet would run as a formula
    instead of showing as text (CWE-1236). The other three cells are written here and always open
    with a digit or a fixed word.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["keyword", "uses", "reason", "detail"])
    unused = [] if flat else _places(result, _spellings(result)[0], max_places)[1]
    for entry in sorted(
        [*result.dropped, *unused],
        key=lambda item: (-item.uses, item.term.casefold()),
    ):
        writer.writerow([neutralize_formula(entry.term), entry.uses, entry.reason, entry.detail])
    return buffer.getvalue()


@dataclass(slots=True, frozen=True)
class VocabularyBuildRequest:
    """Inputs and options for :func:`build_vocabulary`, shared by CLI and GUI."""

    output: Path
    photo_paths: tuple[Path, ...] = ()
    export_file: Path | None = None
    rules: TrimRules = field(default_factory=TrimRules)
    flat: bool = False
    report_file: Path | None = None
    organize_workers: int = 1
    organize_timeout: float = DEFAULT_ORGANIZE_TIMEOUT_SECONDS
    provider_name: ProviderName | None = None
    model_name: str = ""
    api_base_url: str | None = None
    api_key: str | None = None
    retries: int = DEFAULT_RETRIES
    # The language the keywords are in, which the organize pass names its categories in.
    output_language: str = DEFAULT_OUTPUT_LANGUAGE


@dataclass(slots=True, frozen=True)
class VocabularyBuildOutcome:
    """Result of :func:`build_vocabulary` (empty when no keywords were found)."""

    census: KeywordCensus
    source: str
    result: TrimResult | None = None
    stats: _OrganizeStats | None = None

    @property
    def empty(self) -> bool:
        """True when the sources yielded zero keywords and no files were written."""
        return self.result is None


@dataclass(slots=True, frozen=True)
class BuildCallbacks:
    """Optional progress and telemetry hooks for :func:`build_vocabulary`."""

    on_export_read: Callable[[Path], None] | None = None
    on_photos_read: Callable[[int], None] | None = None
    on_trimmed: Callable[[KeywordCensus, TrimResult], None] | None = None
    on_organize: Callable[[int, str], None] | None = None


def _collect_census(
    request: VocabularyBuildRequest,
    callbacks: BuildCallbacks,
) -> tuple[KeywordCensus, str]:
    """Count keywords from the export file, the photos, or both, returning the census and label."""
    census = KeywordCensus()
    sources: list[str] = []
    if request.export_file is not None:
        if callbacks.on_export_read is not None:
            callbacks.on_export_read(request.export_file)
        census.merge(census_from_export(read_vocabulary_text(request.export_file)))
        sources.append(f"keyword export {request.export_file.name} (counts are tree occurrences)")
    if request.photo_paths:
        if callbacks.on_photos_read is not None:
            callbacks.on_photos_read(len(request.photo_paths))
        with open_scan_cache() as cache:
            photo_census = census_from_photos(request.photo_paths, cache=cache)
        census.merge(photo_census)
        sources.append(f"{photo_census.photos} photo(s)")
    return census, " and ".join(sources)


def _is_export_only(request: VocabularyBuildRequest) -> bool:
    """Say whether *request* reads a keyword export and no photos."""
    return request.export_file is not None and not request.photo_paths


def _rules_for(request: VocabularyBuildRequest) -> TrimRules:
    """
    Return the trim rules for *request*, with the minimum use count resolved.

    An export lists the catalog's tree: a term appears once whether it tags one photo or a thousand,
    so "used at least twice" dropped every term of it. Unset, the minimum is 1 for a build from an
    export alone, and :data:`DEFAULT_MIN_USES` otherwise. A minimum the user set is kept, but over 1
    it keeps nothing of an export, and a warning says so.
    """
    export_only = _is_export_only(request)
    rules = request.rules
    if rules.min_uses is None:
        # dataclasses.replace returns the class it is given.
        return replace(rules, min_uses=1 if export_only else DEFAULT_MIN_USES)  # NOSONAR
    if export_only and rules.min_uses > 1:
        logger.warning("min_uses_above_what_an_export_counts", min_uses=rules.min_uses)
    return rules


class SharedFileError(PhotoTaggerError):
    """Two of the files of a build are the same one, so a write would destroy the other."""


def _same_file(one: Path, other: Path) -> bool:
    """Say whether two paths name one file, also when neither is there yet."""
    try:
        return one.samefile(other)
    except OSError:
        # Without case: macOS and Windows make one file of two names that differ only in case.
        return str(one.resolve()).casefold() == str(other.resolve()).casefold()


def check_separate_files(
    output: Path,
    *,
    report_file: Path | None,
    export_file: Path | None,
) -> None:
    """
    Raise :class:`SharedFileError` when a build would write over its export or its own result.

    The export may be the only file that names the keywords the build drops.
    """
    if export_file is not None:
        for written in filter(None, (output, report_file)):
            if _same_file(written, export_file):
                msg = f"{written} is the keyword export to read. Choose another file to write."
                raise SharedFileError(msg)
    if report_file is not None and _same_file(output, report_file):
        msg = f"{report_file} is the vocabulary file too. Choose another file for the report."
        raise SharedFileError(msg)


def build_vocabulary(
    request: VocabularyBuildRequest,
    *,
    callbacks: BuildCallbacks | None = None,
    organize_fn: Callable[..., tuple[TrimResult, OrganizeStats]] | None = None,
) -> VocabularyBuildOutcome:
    """
    Build, trim, optionally organize, and atomically write a controlled vocabulary.

    Shared by both ``photo-tagger vocabulary`` and the desktop GUI's Build Vocabulary dialog so
    size-bounded export reading, retry forwarding, parent directory creation, and atomic file writes
    behave identically everywhere.
    """
    check_separate_files(
        request.output,
        report_file=request.report_file,
        export_file=request.export_file,
    )
    cb = callbacks or BuildCallbacks()
    census, source = _collect_census(request, cb)
    if not census.uses:
        return VocabularyBuildOutcome(census=census, source=source)

    rules = _rules_for(request)
    result = trim(census, rules)
    if cb.on_trimmed is not None:
        cb.on_trimmed(census, result)
    if not result.kept:
        # Every term fell to the rules. A file of comments alone is one --vocabulary refuses to
        # load, so none is written; the report still says what was dropped and why.
        if request.report_file is not None:
            atomic.write_text_atomic(request.report_file, render_drop_report(result))
        return VocabularyBuildOutcome(census=census, source=source, result=result)

    stats: OrganizeStats | None = None
    if request.provider_name is not None:
        if cb.on_organize is not None:
            cb.on_organize(len(result.kept), request.model_name)
        if organize_fn is None:
            organize_fn = default_organize
        try:
            result, stats = organize_fn(
                result,
                provider_name=request.provider_name,
                model_name=request.model_name,
                api_base_url=request.api_base_url,
                api_key=request.api_key,
                workers=request.organize_workers,
                timeout_seconds=request.organize_timeout,
                retries=request.retries,
                output_language=request.output_language,
            )
        except OSError as exc:
            # A socket error from the model call is an OSError too; left as is, the caller would
            # report it as a failed write of the vocabulary file.
            msg = f"Could not organize the vocabulary with the model: {exc}"
            raise ProviderError(msg) from exc

    # A person filed the terms of an export, so each place counts. Photos show the parents that a
    # model gave from run to run, so for them only the most used place does.
    max_places = _MAX_PLACES if _is_export_only(request) else 1
    header = vocabulary_header(source, len(result.kept), len(result.dropped), rules, stats)
    atomic.write_text_atomic(
        request.output,
        render_vocabulary(result, header=header, flat=request.flat, max_places=max_places),
    )
    if request.report_file is not None:
        report = render_drop_report(result, flat=request.flat, max_places=max_places)
        atomic.write_text_atomic(request.report_file, report)

    return VocabularyBuildOutcome(census=census, source=source, result=result, stats=stats)

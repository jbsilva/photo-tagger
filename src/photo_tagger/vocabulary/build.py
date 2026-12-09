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
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from loguru import logger

from photo_tagger import atomic
from photo_tagger.config import DEFAULT_OUTPUT_LANGUAGE, DEFAULT_RETRIES
from photo_tagger.csv_report import neutralize_formula
from photo_tagger.errors import DiscoveryError, ProviderError
from photo_tagger.keywords import parse_hierarchical_keyword
from photo_tagger.metadata import managed_helper, read_keyword_sets
from photo_tagger.vocabulary.matcher import (
    extract_lightroom_csv_keywords,
    loose_key,
    parse_keyword_lines,
    read_vocabulary_text,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from exiftool import ExifToolHelper  # type: ignore[attr-defined]

    from photo_tagger.models import KeywordSet
    from photo_tagger.providers import ProviderName

    # Annotation only: vocabulary_organize imports this module, so the runtime dependency has to
    # stay one-way. Python 3.14 evaluates annotations lazily, so the name is never needed at import.
    from photo_tagger.vocabulary.organize import OrganizeStats


# Photos read per exiftool call. Large enough that the IPC cost disappears into the read, small
# enough that a command line stays well inside every platform's argument limit.
_PHOTO_BATCH = 200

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
        self.photos += other.photos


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
    covered = {segment.casefold() for chain in chains for segment in chain}
    flat = dict.fromkeys(keywords.subject + keywords.weighted)
    chains.extend([term] for term in flat if term.strip() and term.casefold() not in covered)
    return [chain for chain in chains if chain]


def census_from_photos(
    image_paths: Iterable[Path],
    *,
    et: ExifToolHelper | None = None,
) -> KeywordCensus:
    """
    Count the keywords already written on *image_paths*, one vote per photo.

    Works with any application that writes XMP or IPTC, which is the point: only Lightroom exports a
    keyword list, while every DAM writes the keywords themselves. Photos are read in batches so the
    exiftool cost stays flat across a large library.

    Raises :class:`~photo_tagger.errors.DiscoveryError` when a batch cannot be read at all.
    ``read_keyword_sets`` maps every path it was given, so an empty result means exiftool never ran,
    not that the photos carry no keywords. Counting that as zero told a user whose library is full
    of keywords that they had none, with the real reason only in the log.
    """
    census = KeywordCensus()
    paths = list(image_paths)
    try:
        with managed_helper(et) as helper:
            for start in range(0, len(paths), _PHOTO_BATCH):
                batch = paths[start : start + _PHOTO_BATCH]
                read = read_keyword_sets(batch, et=helper)
                if batch and not read:
                    msg = (
                        f"could not read keywords from {len(batch)} photo(s); is exiftool working?"
                    )
                    raise DiscoveryError(msg)
                for keywords in read.values():
                    census.add_photo(_chains_of(keywords))
                logger.debug(
                    "keyword_census_progress",
                    photos=census.photos,
                    terms=len(census.uses),
                )
    except OSError as exc:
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
    for entry in parse_keyword_lines(text):
        census.add(entry.chain, credit_ancestors=False)
        for synonym in entry.synonyms:
            census.add([synonym])
    logger.info("keyword_census_done", source="export", terms=len(census.uses))
    return census


@dataclass(slots=True, frozen=True)
class TrimRules:
    """
    The deterministic filters that turn a census into a keyword list.

    Defaults aim at a file a run can still put to use, on a catalog of the size that makes this
    command worth running at all.
    """

    min_uses: int = 2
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
    if _ODD_PUNCTUATION_RE.search(term) or term.startswith("# ") or term == "#":
        return DROP_PUNCTUATION
    if len(term) > rules.max_chars:
        return DROP_TOO_LONG
    if len(term.split()) > rules.max_words:
        return DROP_TOO_MANY_WORDS
    return None


def _rank(census: KeywordCensus) -> list[tuple[str, int]]:
    """Order the census most-used first, breaking ties alphabetically for a stable output."""
    return sorted(census.uses.items(), key=lambda item: (-item[1], item[0].casefold()))


def _concept_key(term: str, rules: TrimRules) -> str:
    """
    Name the concept *term* spells, as the matcher compares terms.

    A term of symbols alone has no loose key at all, so it goes by its own spelling: otherwise every
    emoji would be one concept.
    """
    return loose_key(term, fold_plurals=rules.fold_plurals) or term.casefold()


def _collapse_variants(
    ranked: list[tuple[str, int]],
    rules: TrimRules,
) -> tuple[list[tuple[str, int]], list[Dropped]]:
    """
    Keep one spelling per concept: "Animals" and "Animal" are the same keyword twice.

    The most-used spelling wins, which is what the catalog itself votes for. The loser is not lost,
    only unlisted: vocabulary matching folds case, punctuation, and plurals, so a photo tagged
    "Animals" still snaps onto "Animal".
    """
    if not rules.collapse_variants:
        return ranked, []
    winners: dict[str, str] = {}
    kept: list[tuple[str, int]] = []
    dropped: list[Dropped] = []
    for term, uses in ranked:
        key = _concept_key(term, rules)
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
    concept_uses: Counter[str] = Counter()
    if rules.collapse_variants:
        for term, uses in ranked:
            concept_uses[_concept_key(term, rules)] += uses
    survivors: list[tuple[str, int]] = []
    dropped: list[Dropped] = []
    for term, uses in ranked:
        total = concept_uses[_concept_key(term, rules)] if rules.collapse_variants else uses
        if (reason := _shape_reason(term, rules)) is not None:
            dropped.append(Dropped(term, uses, reason))
        elif total < rules.min_uses:
            dropped.append(Dropped(term, uses, DROP_RARE, f"used {uses}x"))
        else:
            survivors.append((term, uses))

    survivors, variant_drops = _collapse_variants(survivors, rules)
    dropped.extend(variant_drops)

    if rules.max_terms is not None and len(survivors) > rules.max_terms:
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


def _resolve_chain(
    term: str,
    result: TrimResult,
    kept: set[str],
    organized: set[str],
    winner_by_key: dict[str, str],
) -> list[str]:
    """Filter *term*'s hierarchy chain down to surviving kept or organized terms."""
    chain: list[str] = []
    for segment in result.chain_for(term):
        if segment in kept or segment in organized:
            resolved = segment
        else:
            key = loose_key(segment, fold_plurals=result.fold_plurals)
            resolved = winner_by_key.get(key, "") if key else ""
        # Case-insensitively, so a parent spelled two ways is still one level.
        if resolved and resolved.casefold() not in {segment.casefold() for segment in chain}:
            chain.append(resolved)
    return chain


def render_vocabulary(result: TrimResult, *, header: str = "", flat: bool = False) -> str:
    """
    Render the kept terms as a vocabulary file, hierarchies included where they are known.

    A term the census saw inside a hierarchy is written as its ``Animal|Bird|Osprey`` path, which
    the vocabulary parser reads back as a path; a term only ever seen flat is written on its own.
    Chains are filtered down to segments that survived the trim, so a parent the rules rejected
    cannot re-enter through one of its children. Terms are sorted alphabetically, because the file
    is meant to be read and edited by hand.

    Synonyms worked out by the organize pass are written as ``{braces}`` on the keyword that kept
    them, so a photo tagged with a folded spelling still matches.

    Pass *flat* to drop the hierarchies and write bare terms. Worth doing when the source hierarchy
    is not trustworthy: an export from a catalog a tool has been writing to can file "Beach" under
    "Sand", and a vocabulary imposes its hierarchy on every photo it matches.
    """
    kept = set(result.kept)
    # Map loose keys of kept terms so a parent collapsed as a variant ("Animals" -> "Animal")
    # resolves to the surviving spelling instead of being stripped from its children's chains.
    winner_by_key: dict[str, str] = {}
    for term in result.kept:
        if key := loose_key(term, fold_plurals=result.fold_plurals):
            winner_by_key.setdefault(key, term)
    # A category invented by the organize pass is a legitimate parent even though it is not itself
    # a kept keyword; a parent from the census is only allowed if it (or its variant winner)
    # survived the trim.
    organized = {segment for chain in result.chains.values() for segment in chain}
    lines = []
    for term in kept:
        chain = [] if flat else _resolve_chain(term, result, kept, organized, winner_by_key)
        line = "|".join(chain) if len(chain) > 1 else term
        if aliases := result.synonyms.get(term):
            line += "".join(f" {{{alias}}}" for alias in aliases)
        lines.append(line)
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


def render_drop_report(result: TrimResult) -> str:
    """
    Render every dropped term as CSV: what it was, how often it was used, and which rule cut it.

    This is the half that makes the thresholds tunable. A run that drops a term you care about says
    so here, with the count that would have kept it.

    The keyword cell goes through :func:`~photo_tagger.csv_report.neutralize_formula` like every
    other CSV this project writes: a keyword arrives from whatever wrote it onto the photo, and a
    catalog can carry one starting with ``=`` or ``@``, which a spreadsheet would run as a formula
    instead of showing as text (CWE-1236). The other three cells are written here and always open
    with a digit or a fixed word.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["keyword", "uses", "reason", "detail"])
    for entry in sorted(result.dropped, key=lambda item: (-item.uses, item.term.casefold())):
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
    stats: OrganizeStats | None = None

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
        photo_census = census_from_photos(request.photo_paths)
        census.merge(photo_census)
        sources.append(f"{photo_census.photos} photo(s)")
    return census, " and ".join(sources)


def _rules_for(request: VocabularyBuildRequest) -> TrimRules:
    """
    Return the trim rules for *request*: a build from an export alone keeps every term it names.

    An export lists the catalog's tree: a term appears once whether it tags one photo or a thousand,
    so "used at least twice" dropped every term of it.
    """
    if request.export_file is not None and not request.photo_paths:
        return replace(request.rules, min_uses=1)
    return request.rules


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
            from photo_tagger.vocabulary.organize import organize as default_organize  # noqa: PLC0415

            organize_fn = default_organize
        try:
            result, stats = organize_fn(
                result,
                provider_name=request.provider_name,
                model_name=request.model_name,
                api_base_url=request.api_base_url,
                api_key=request.api_key,
                workers=request.organize_workers,
                retries=request.retries,
                output_language=request.output_language,
            )
        except OSError as exc:
            # A socket error from the model call is an OSError too; left as is, the caller would
            # report it as a failed write of the vocabulary file.
            msg = f"Could not organize the vocabulary with the model: {exc}"
            raise ProviderError(msg) from exc

    header = vocabulary_header(source, len(result.kept), len(result.dropped), rules, stats)
    atomic.write_text_atomic(
        request.output,
        render_vocabulary(result, header=header, flat=request.flat),
    )
    if request.report_file is not None:
        atomic.write_text_atomic(request.report_file, render_drop_report(result))

    return VocabularyBuildOutcome(census=census, source=source, result=result, stats=stats)

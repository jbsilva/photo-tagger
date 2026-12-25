"""
Group a batch into shoots and make each shoot's keywords agree with itself.

Every photo is analyzed on its own, so forty frames of the same bird can come back as "Osprey" here
and "Ospreys" there, under "Bird<Animal" on one frame and "Raptor<Wildlife" on the next. Lightroom
then shows four keywords where there is one subject.

The fix has two halves. :func:`plan_sessions` splits the batch where the capture time jumps by more
than the configured gap, which is what a "shoot" actually is. :func:`build_session_vocabulary` then
turns everything the model said about one session into a
:class:`~photo_tagger.vocabulary.Vocabulary`, letting the majority spelling and the majority
hierarchy win, and the pipeline snaps every photo in the session onto it before writing.

Deriving the vocabulary from the batch's own output (rather than nudging the model with a prompt) is
what makes this deterministic: the result does not depend on which photo happened to finish first.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
lazy from collections.abc import Iterable, Mapping
lazy from pathlib import Path

from loguru import logger

from photo_tagger.config import DEFAULT_OUTPUT_LANGUAGE, is_video
from photo_tagger.keywords import dedupe_keywords, fold_key, parse_hierarchical_keyword
from photo_tagger.metadata import read_capture_times
from photo_tagger.metadata.write_plan import pairs_by_name
from photo_tagger.vocabulary import Vocabulary, folds_plurals, fuzzy_key_match, loose_key
from photo_tagger.vocabulary.keys import concept_keys, is_inflection
from photo_tagger.vocabulary.keyword_file import KeywordEntry
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike


# Sorts before every real capture time, so photos with no readable timestamp land in one group of
# their own instead of silently joining whichever shoot they happen to sit next to. Naive, like
# every other timestamp here: these are camera clock readings, not instants on a timeline.
_UNKNOWN_TIME = datetime.min  # noqa: DTZ901


@dataclass(slots=True)
class SessionPlan:
    """
    The batch split into shoots, plus the vocabulary each shoot settled on.

    The pipeline fills in the vocabularies as it goes: a session's is only known once every photo in
    it has been analyzed. The retry pass reads them back, so a photo that needed a second attempt
    still lands on the same terms as the rest of its shoot.
    """

    sessions: list[list[Path]] = field(default_factory=list)
    index_of: dict[Path, int] = field(default_factory=dict)
    vocabularies: dict[int, Vocabulary] = field(default_factory=dict)

    def remember(self, index: int, vocabulary: Vocabulary) -> None:
        """Record the vocabulary session *index* settled on."""
        self.vocabularies[index] = vocabulary

    def vocabulary_for(self, path: Path) -> Vocabulary | None:
        """Return the vocabulary of *path*'s session, or None before it has been computed."""
        index = self.index_of.get(path)
        return None if index is None else self.vocabularies.get(index)


def _timestamps(paths: list[Path], *, et: ExifToolLike | None) -> dict[Path, datetime]:
    """
    Return a capture time for every path that has one, falling back to file mtime for a photo.

    EXIF DateTimeOriginal is the camera's own local time and mtime is converted to local time too,
    so the two are comparable: only the gaps between them matter here. A path we cannot stat at all
    gets :data:`_UNKNOWN_TIME`. A video with no time is left out: its mtime is when it was copied,
    which would pull it into the wrong shoot.
    """
    times = read_capture_times(paths, et=et)
    resolved: dict[Path, datetime] = {}
    for path in paths:
        if (captured := times.get(path)) is not None:
            resolved[path] = captured
            continue
        if is_video(path):
            continue
        try:
            # Naive local time on purpose, to stay comparable with EXIF's camera-local stamps.
            resolved[path] = datetime.fromtimestamp(path.stat().st_mtime)  # noqa: DTZ006
        except OSError as exc:
            logger.warning("session_timestamp_failed", file=str(path), error=str(exc))
            resolved[path] = _UNKNOWN_TIME
    return resolved


def _split_at_gaps(
    ordered: list[Path],
    times: dict[Path, datetime],
    gap_seconds: float,
) -> list[list[Path]]:
    """Cut *ordered* wherever the capture time jumps by more than *gap_seconds*."""
    sessions: list[list[Path]] = []
    current: list[Path] = []
    previous: datetime | None = None
    for path in ordered:
        captured = times[path]
        if previous is not None and (captured - previous).total_seconds() > gap_seconds:
            sessions.append(current)
            current = []
        current.append(path)
        previous = captured
    if current:
        sessions.append(current)
    return sessions


def plan_sessions(
    image_files: list[Path],
    *,
    gap_minutes: float,
    et: ExifToolLike | None = None,
) -> SessionPlan | None:
    """
    Split *image_files* into shoots separated by more than *gap_minutes* of idle time.

    Returns None when *gap_minutes* is zero or negative (the feature is off) or when there is
    nothing to group, so callers can treat "no plan" as "run the batch as usual". Photos are
    reordered into capture order, which is the order a session's vocabulary is built from. A video
    with no capture time gets a session of its own at the end: it is still tagged, alone.
    """
    if gap_minutes <= 0 or not image_files:
        return None

    times = _timestamps(image_files, et=et)
    ordered = sorted(times, key=lambda path: (times[path], str(path)))
    sessions = _split_at_gaps(ordered, times, gap_minutes * 60.0)
    sessions += [[path] for path in image_files if path not in times]

    plan = SessionPlan(
        sessions=sessions,
        index_of={path: index for index, session in enumerate(sessions) for path in session},
    )
    logger.info(
        "sessions_planned",
        sessions=len(sessions),
        photos=len(image_files),
        gap_minutes=gap_minutes,
        largest=max((len(s) for s in sessions), default=0),
    )
    return plan


def _is_term(word: str, vocabulary: Vocabulary | None) -> bool:
    """
    Say whether the user's *vocabulary* lists *word* itself: not a synonym, nor a word close to it.

    The user keeps such a word apart from every other, and the snap onto that vocabulary has filed
    it already, so a shoot has nothing to settle about it.
    """
    key = fold_key(word)
    return vocabulary is not None and fold_key(vocabulary.exact.get(key, "")) == key


def _count_keywords(
    keyword_lists: Iterable[Iterable[str]],
    *,
    fold_plurals: bool,
    user_vocabulary: Vocabulary | None,
) -> tuple[Counter[str], dict[str, Counter[str]], dict[str, Counter[tuple[str, ...]]]]:
    """
    Tally how a session used each concept.

    Returns per-concept totals (leaves only, which is what orders the output), the spellings seen
    for each concept, and the hierarchies seen for each leaf concept. A concept is a loose key
    (case- and punctuation-insensitive, plus plurals for English), so "Reflections" and "reflection"
    are counted as one thing with two spellings. A term of *user_vocabulary* is a concept of its
    own: its "Shorts" and "Short" are two.

    Hierarchies are counted as chains *of concepts*, not of spellings. Counting the spellings would
    split one shoot's vote between "Птица<Животное" and "птица<Животное" and let a third, genuinely
    rarer parent win on the tie-break.
    """
    totals: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}
    chains: dict[str, Counter[tuple[str, ...]]] = {}
    for keywords in keyword_lists:
        for keyword in keywords:
            _, parts = parse_hierarchical_keyword(keyword)
            concepts = [
                fold_key(part)
                if _is_term(part, user_vocabulary)
                else loose_key(part, fold_plurals=fold_plurals)
                for part in parts
            ]
            if not parts or not all(concepts):
                continue
            for part, concept in zip(parts, concepts, strict=True):
                # Every segment, not just the leaf: a parent needs a canonical spelling too.
                spellings.setdefault(concept, Counter())[part] += 1
            totals[concepts[-1]] += 1
            if len(parts) > 1:
                chains.setdefault(concepts[-1], Counter())[tuple(concepts)] += 1
    return totals, spellings, chains


def _most_common_spelling(counter: Counter[str]) -> str:
    """
    Return the spelling used most often, breaking ties alphabetically.

    Ties are the norm in a short session (two photos, two spellings), so they cannot be left to
    insertion order if the run is to be reproducible. The order itself is by code point, which is
    arbitrary but stable in any script.
    """
    return min(counter.items(), key=lambda item: (-item[1], item[0]))[0]


def _most_common_chain(counter: Counter[tuple[str, ...]]) -> tuple[str, ...]:
    """Return the hierarchy used most often, breaking ties toward the deeper chain."""
    return max(counter.items(), key=lambda item: (item[1], len(item[0]), item[0]))[0]


def _spell(concepts: Iterable[str], spellings: dict[str, Counter[str]]) -> list[str]:
    """Render a chain of concepts with each segment's majority spelling."""
    return [_most_common_spelling(spellings[concept]) for concept in concepts]


def _plural_map(spellings: dict[str, Counter[str]]) -> dict[str, str]:
    """Map each English concept onto its singular's, where the loose key keeps the two apart."""
    keys = concept_keys(*counter for counter in spellings.values())
    canonical = {concept: keys[next(iter(counter))] for concept, counter in spellings.items()}
    for concept, singular in canonical.items():
        if singular != concept:
            spellings[singular].update(spellings[concept])
    return canonical


def _variant_map(spellings: dict[str, Counter[str]], *, fold_plurals: bool) -> dict[str, str]:
    """
    Map each concept onto the busier concept it is merely a variant of, if there is one.

    This is what unifies inflected forms in a language whose morphology nothing here knows: "Закаты"
    folds into "Закат" and "Landschaften" into "Landschaft" because they are close enough as
    strings, and because the more frequent one is settled first. Concepts too short for that
    judgement stand on their own (see :func:`~photo_tagger.vocabulary.fuzzy_key_match`), so "Alle"
    never swallows "Alles".

    A concept whose spellings differ only in case is already one concept by this point; this pass is
    strictly about wording that the loose key alone cannot equate. Every concept takes part, parents
    included, so a hierarchy converges the same way its leaves do.

    Closeness alone merged different words of one shoot: "Bride" into "Bridge", "Lighting" into
    "Lightning". So a variant must also extend the word it folds into (an ending added, as both
    examples above do), and English takes no part: there, only the plurals that the loose key misses
    are folded, and what is left close in spelling is another word.
    """
    if fold_plurals:
        return _plural_map(spellings)
    mentions = Counter({concept: counter.total() for concept, counter in spellings.items()})
    canonical: dict[str, str] = {}
    # Accepted concepts by first character. fuzzy_key_match only ever accepts a stem that starts
    # like the concept, so a stem from another bucket could never have been the target: skipping
    # those gives the same answer, and spares a large shoot a comparison with every concept.
    accepted: dict[str, list[str]] = {}
    # Sort by (-count, concept) so ties break deterministically regardless of worker arrival order.
    for concept, _count in sorted(mentions.items(), key=lambda item: (-item[1], item[0])):
        stems = [other for other in accepted.get(concept[:1], ()) if is_inflection(concept, other)]
        target = fuzzy_key_match(concept, stems)
        if target is None:
            accepted.setdefault(concept[:1], []).append(concept)
            canonical[concept] = concept
        else:
            canonical[concept] = target
            # The variant's spellings join the winner's tally, so a session that says "Закаты"
            # twice and "Закат" once still writes the form it used most.
            spellings[target].update(spellings[concept])
    return canonical


def build_session_vocabulary(
    keyword_lists: Iterable[Iterable[str]],
    *,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    user_vocabulary: Vocabulary | None = None,
) -> Vocabulary:
    """
    Derive one session's vocabulary from the keywords its photos generated.

    For every concept the session mentioned, the spelling used most often becomes the canonical one
    and the hierarchy used most often becomes its chain, with every segment of that chain rendered
    in its own majority spelling.

    What counts as "the same concept" depends on *output_language* exactly as it does for a
    vocabulary file: singular and plural are one concept in English, two in a language whose plurals
    this code cannot read (see :func:`~photo_tagger.vocabulary.folds_plurals`). Whatever the
    language, :func:`_variant_map` then folds the close-enough leftovers together, which is how a
    Russian or German shoot converges without anyone teaching this module those languages. A term of
    *user_vocabulary* is never folded, in any language (see :func:`_is_term`).
    """
    fold_plurals = folds_plurals(output_language)
    totals, spellings, chains = _count_keywords(
        keyword_lists,
        fold_plurals=fold_plurals,
        user_vocabulary=user_vocabulary,
    )
    free = {
        concept: counter
        for concept, counter in spellings.items()
        if not any(_is_term(word, user_vocabulary) for word in counter)
    }
    canonical = {concept: concept for concept in spellings}
    canonical |= _variant_map(free, fold_plurals=fold_plurals)

    merged_chains: dict[str, Counter[tuple[str, ...]]] = {}
    for leaf, seen in chains.items():
        target = merged_chains.setdefault(canonical[leaf], Counter())
        for chain, count in seen.items():
            # Collapse duplicate segments if parent and child folded into the same concept. The last
            # of them stays, so the chain still ends on the leaf it was counted under.
            mapped = tuple(reversed(dict.fromkeys(canonical[s] for s in reversed(chain))))
            if len(mapped) > 1:
                target[mapped] += count

    # Aggregate leaf totals under their canonical concept so a leaf folded into a parent-only
    # concept is not dropped from the vocabulary.
    canonical_totals: Counter[str] = Counter()
    for concept, count in totals.items():
        canonical_totals[canonical[concept]] += count

    entries: list[KeywordEntry] = []
    for concept, _count in sorted(canonical_totals.items(), key=lambda item: (-item[1], item[0])):
        if (seen := merged_chains.get(concept)) is not None and seen:
            chain = _spell(_most_common_chain(seen), spellings)
        else:
            chain = [_most_common_spelling(spellings[concept])]
        # The folded variants become the leaf's synonyms: the vocabulary matches without edit
        # distance, so "Landschaften" finds "Landschaft" only by being named. Built as an entry,
        # not a "{...}" line, so a brace or a "|" in a spelling cannot break the parse.
        variants = [spelling for spelling in spellings[concept] if spelling != chain[-1]]
        entries.append(KeywordEntry(chain=chain, synonyms=variants))
    return Vocabulary.from_entries(entries, fold_plurals=fold_plurals)


def _one_vote_per_shot(members: list[Path], keywords: Mapping[Path, list[str]]) -> list[Path]:
    """
    Leave out each RAW that holds its JPEG's very keywords: the pair is one shot and one answer.

    A RAW+JPEG pair gets one model answer (see photo_tagger.pipeline.pairs). Counted twice, that
    answer outvoted a photo of its own in the shoot's tally of spellings and hierarchies.
    """
    pairs = pairs_by_name(members)
    return [
        path for path in members if path not in pairs or keywords[path] != keywords[pairs[path]]
    ]


def _is_filed(keyword: str, user_vocabulary: Vocabulary | None) -> bool:
    """Say whether *keyword* ends on a term of the user's vocabulary (see :func:`_is_term`)."""
    _, parts = parse_hierarchical_keyword(keyword)
    return bool(parts) and _is_term(parts[-1], user_vocabulary)


def join_shoot(
    keywords: Iterable[str],
    vocabulary: Vocabulary,
    user_vocabulary: Vocabulary | None,
) -> list[str]:
    """
    Snap one photo's *keywords* onto its shoot's *vocabulary*, those of the user's own aside.

    The run's --vocabulary filed its terms photo by photo. The majority of the shoot knows no
    better: it moved the one bird among the cranes of a building site to the machines.
    """
    joined: list[str] = []
    for keyword in keywords:
        snapped = vocabulary.snap([keyword])
        # A keyword that only this photo has is not the shoot's to file under another's parents.
        if snapped.unmatched or _is_filed(keyword, user_vocabulary):
            joined.append(keyword)
        else:
            joined += snapped.keywords
    return dedupe_keywords(joined)


def harmonize_shoot(
    keywords: Mapping[Path, list[str]],
    shoot: Iterable[Path],
    *,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    user_vocabulary: Vocabulary | None = None,
) -> tuple[Vocabulary, dict[Path, list[str]]]:
    """
    Make one shoot's keywords agree with themselves: its vocabulary, and each photo snapped onto it.

    *shoot* lists the photos in capture order, which the vocabulary is built in; a photo missing
    from *keywords* (its analysis failed) is left out. The CLI runs this as it writes a session and
    the GUI over the finished proposals, so both land on the same keywords for the same photos. The
    terms of *user_vocabulary* (the run's --vocabulary) have no vote and stay as they are.
    """
    members = [path for path in shoot if path in keywords]
    vocabulary = build_session_vocabulary(
        (
            [keyword for keyword in keywords[path] if not _is_filed(keyword, user_vocabulary)]
            for path in _one_vote_per_shot(members, keywords)
        ),
        output_language=output_language,
        user_vocabulary=user_vocabulary,
    )
    if not vocabulary:
        return vocabulary, {path: keywords[path] for path in members}
    return vocabulary, {
        path: join_shoot(keywords[path], vocabulary, user_vocabulary) for path in members
    }

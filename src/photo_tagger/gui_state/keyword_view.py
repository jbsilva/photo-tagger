"""The editable keyword field: parsing it, showing hierarchies, and the diff against the photo."""

import html
import unicodedata
lazy from collections.abc import Collection, Iterable, Mapping

from photo_tagger.i18n import _
from photo_tagger.keywords import dedupe_keywords, fold_key, merge_keywords
from photo_tagger.models import KeywordSet
lazy from photo_tagger.vocabulary import Vocabulary


def parse_keyword_lines(text: str) -> list[str]:
    """
    Parse the editable keyword field (one keyword per line) into a clean list.

    Repeats are collapsed case-insensitively so the change counts stay honest; the model (and a
    pasting user) sometimes repeats a keyword.
    """
    return dedupe_keywords(text.splitlines())


def keywords_to_text(keywords: list[str]) -> str:
    """Render keywords one per line for the editable text field."""
    return "\n".join(keywords)


def _merge(
    base: KeywordSet,
    lines: list[str],
    vocabulary: Vocabulary | None,
    *,
    typed: Collection[str] = (),
    spelled: Mapping[str, str] = frozendict(),
) -> KeywordSet:
    """
    Merge *lines* into *base* by the CLI's own rules, with *typed* the lines a person wrote.

    The merge must not touch the spelling of a *vocabulary*: a catalog that keeps its keywords in
    lower case means it, and title-casing "gegenlicht" on the way out would write the near-duplicate
    the vocabulary exists to prevent. Below it, *spelled* holds the photo's own spellings to keep.
    The vocabulary's hierarchies are written in any case, and so are the typed ones: both say where
    the keyword belongs, while the model only guesses.
    """
    if vocabulary is None:
        return merge_keywords(base, lines, verbatim=spelled, fixed=typed)
    return merge_keywords(
        base,
        lines,
        verbatim={**spelled, **vocabulary.spellings},
        fixed=vocabulary.own_chains(lines, base.hierarchical).union(typed),
    )


def _still_named(existing: KeywordSet, lines: Collection[str]) -> KeywordSet:
    """
    Return the part of *existing* that *lines* still name, each entry as the photo spells it.

    A line names a hierarchy (with its parents) or a flat keyword that it shows exactly, as
    :func:`keyword_lines` renders the photo. Only the way an accent is typed does not count, as a
    person cannot see it; a line in another case is an edit. The merge is made for a model's answer:
    it capitalizes lower-case words and starts a hierarchy at its second level. An overwrite that
    ran the photo's own keywords through it changed keywords that nobody touched.
    """
    composed = {unicodedata.normalize("NFC", line) for line in lines}

    def shown(line: str) -> bool:
        return unicodedata.normalize("NFC", line) in composed

    chains = [entry for entry in existing.hierarchical if shown(chain_to_display(entry))]
    levels = {fold_key(level) for chain in chains for level in chain.split("|")}

    def flat(keywords: list[str]) -> list[str]:
        return [word for word in keywords if shown(word) or fold_key(word) in levels]

    return KeywordSet(
        subject=flat(existing.subject),
        hierarchical=[
            entry
            for entry in existing.hierarchical
            if any(fold_key(f"{chain}|").startswith(fold_key(f"{entry}|")) for chain in chains)
        ],
        weighted=flat(existing.weighted),
    )


def keywords_to_save(
    existing: KeywordSet,
    edited_keywords: list[str],
    *,
    overwrite: bool,
    vocabulary: Vocabulary | None = None,
    proposed: Collection[str] = (),
) -> KeywordSet:
    """
    Build the :class:`KeywordSet` to write from the edited keywords.

    Merges with the existing keywords unless *overwrite* is set, in which case the existing keywords
    that no edited line names are dropped first. Hierarchical entries (``Duck<Bird<Animal``) are
    parsed by :func:`merge_keywords` exactly as the CLI does. *proposed* are the lines the model
    proposed; a person typed the others.
    """
    named = _still_named(existing, set(edited_keywords))
    merged = _merge(
        named if overwrite else existing,
        edited_keywords,
        vocabulary,
        typed=set(edited_keywords).difference(proposed),
        spelled={
            fold_key(level): level
            for entry in (*named.weighted, *named.hierarchical, *named.subject)
            for level in entry.split("|")
        },
    )
    # Overwrite clears what the file holds beyond these keywords, an emptied list included.
    merged.replace = overwrite
    return merged


# A nested name -> children mapping used to fold cumulative hierarchy paths into one tree.
type _Tree = dict[str, "_Tree"]


def chain_to_display(path: str) -> str:
    """
    Convert a Lightroom root-first ``A|B|C`` path to the GUI's leaf-first ``C<B<A`` notation.

    The editable keyword field already speaks the '<' form (it is what the model emits and what the
    CLI documents), so every read-only view uses it too instead of leaking the on-disk '|'.
    """
    return "<".join(reversed(path.split("|")))


def keyword_lines(keywords: KeywordSet) -> list[str]:
    """
    Render a keyword set as the shortest list of lines that reproduces it, sorted.

    Each hierarchy shows once, as its deepest chain (``Duck<Bird<Animal``); the intermediate flat
    copies Lightroom also stores (Animal, Bird) are folded into it. Flat keywords that belong to no
    hierarchy join them. This mirrors what a user would type to reproduce the same metadata.

    Sorting is what lets the Existing and New columns be read side by side: a keyword lands on the
    same line in both. The '<' notation is leaf-first, so sorting the rendered line sorts by leaf.
    """
    chains = [entry for entry in keywords.hierarchical if "|" in entry]
    folded = [fold_key(entry) for entry in chains]
    deepest = [
        entry
        for entry, path in zip(chains, folded, strict=True)
        if not any(other.startswith(f"{path}|") for other in folded)
    ]
    covered = {fold_key(segment) for entry in chains for segment in entry.split("|")}
    lines = [chain_to_display(entry) for entry in deepest]
    lines += [kw for kw in keywords.subject if fold_key(kw) not in covered]
    return sorted(lines, key=str.casefold)


def format_existing_keywords(keywords: KeywordSet) -> str:
    """Render existing keywords one per line, in the same ``<`` notation as the editable field."""
    return "\n".join(keyword_lines(keywords))


def normalize_keyword_lines(
    keywords: list[str],
    *,
    vocabulary: Vocabulary | None = None,
) -> list[str]:
    """
    Fold an edited keyword list into the shortest list that writes the same metadata, sorted.

    A model returns its flat keywords and its hierarchies as two lists, so every leaf reached the
    field twice (``Beach`` and ``Beach<Sandy Area<Outdoor Area``). Merging expands every chain into
    its levels, so the bare copies were noise. Run through the save's own merge, so the field shows
    what the file would get. Applied when a proposal arrives, never while the user types.
    """
    return keyword_lines(_merge(KeywordSet(), keywords, vocabulary))


def _walk_tree(node: _Tree, prefix: str, lines: list[str]) -> None:
    """Append *node*'s children to *lines* with ``tree``-style guide characters."""
    entries = list(node.items())
    for index, (name, child) in enumerate(entries):
        last = index == len(entries) - 1
        lines.append(prefix + ("└─ " if last else "├─ ") + name)
        _walk_tree(child, prefix + ("   " if last else "│  "), lines)


def hierarchy_tree_text(paths: Iterable[str]) -> str:
    """
    Render Lightroom ``A|B|C`` paths as a ``tree``-style diagram with branch guides.

    Cumulative paths ("A|B", "A|B|C") collapse into one branch, so the view shows the taxonomy shape
    rather than repeating every prefix line. Roots sit at column zero and children hang off
    ``├─``/``└─`` connectors like the CLI ``tree`` command, which reads far better than plain two-
    space indentation.
    """
    root: _Tree = {}
    for path in paths:
        node = root
        for segment in path.split("|"):
            node = node.setdefault(segment, {})

    lines: list[str] = []
    for name, child in root.items():
        lines.append(name)
        _walk_tree(child, "", lines)
    return "\n".join(lines)


# Diff states for a keyword when comparing the existing flat subjects to what a save writes.
ADDED = "added"


REMOVED = "removed"


UNCHANGED = "unchanged"


def keyword_diff(existing: KeywordSet, written: KeywordSet) -> list[tuple[str, str]]:
    """
    Compare the flat keywords a photo has to those of *written* (see :func:`keywords_to_save`).

    Returns ``(keyword, state)`` pairs where state is :data:`ADDED`, :data:`REMOVED`, or
    :data:`UNCHANGED`. The keywords that will be written come first in write order, then any that
    would be dropped (only possible with an overwrite). Compared as the merge compares.
    """
    existing_folds = {fold_key(kw) for kw in existing.subject}
    result_folds = {fold_key(kw) for kw in written.subject}
    diff = [(kw, UNCHANGED if fold_key(kw) in existing_folds else ADDED) for kw in written.subject]
    diff += [(kw, REMOVED) for kw in existing.subject if fold_key(kw) not in result_folds]
    return diff


# How keyword_diff_html draws each state: the inline style, then the marker before the keyword.
_DIFF_STYLE: frozendict[str, tuple[str, str]] = frozendict(
    {
        ADDED: ("color:#3fb950", "+&nbsp;"),
        REMOVED: ("color:#f85149;text-decoration:line-through", "&minus;&nbsp;"),
    },
)


_UNCHANGED_STYLE = ("color:#8a8a8a", "&nbsp;&nbsp;&nbsp;")


def keyword_diff_html(diff: Iterable[tuple[str, str]]) -> str:
    """Render a :func:`keyword_diff` as HTML: green added, red struck-through removed, grey kept."""
    rows: list[str] = []
    for keyword, state in diff:
        safe = html.escape(keyword)
        style, marker = _DIFF_STYLE.get(state, _UNCHANGED_STYLE)
        rows.append(f'<span style="{style}">{marker}{safe}</span>')
    return "<br>".join(rows) or _("(no change)")

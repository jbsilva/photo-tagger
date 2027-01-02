"""
The optional model pass over a trimmed keyword list: synonyms and a hierarchy.

:mod:`photo_tagger.vocabulary.build` decides which keywords survive, and counting settles that
better than a model could. What counting cannot settle is meaning. Two questions are left over:

* Are "Golden Light" and "Golden Hour" one keyword or two? Loose matching folds case, punctuation,
  and plurals, so it already unifies "Animal" and "Animals". It cannot know that "Sea Hawk" is an
  osprey.
* Where does a keyword belong? A hierarchy has to come from somewhere, and a catalog a tool has
  been writing to is not a trustworthy source: derived from one, "Beach" ends up under "Sand".

The second question is why the model is asked for a *parent* as well as a category, and that field
earns its place: without it, asked only for synonyms, a model folds "Battery Pack" into "Camera
Accessories" and "Black" into "Color", destroying the narrower keyword. Naming the relation it
actually sees is what stops it reaching for the wrong one. Saying so in the prompt did not.

Both are judgment, so both are asked of the model, and only these two. Nothing here decides whether
a keyword is kept: that has already happened, deterministically, before this module runs.

Three things keep an opt-in model pass from making the file worse:

* **No invented keywords.** Every term the model returns is matched back to a term that was sent;
  anything else is dropped with a warning. The model regroups the list, it does not write it.
* **Nothing is lost.** A term folded into another is written as a ``{synonym}`` rather than deleted,
  so a photo tagged with it still matches.
* **A failed chunk changes nothing.** Terms in a chunk that errors, or that the model omits, keep
  the shape the deterministic pass gave them.

Categories are chosen once, up front, and every chunk assigns against that one fixed list. Asking
each chunk to invent its own would give "Animal" in one and "Animals" in the next, which is exactly
the sprawl this command exists to end.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from http import HTTPStatus
lazy from collections.abc import Collection, Iterable, Sequence

from loguru import logger
from pydantic import BaseModel, Field, field_validator
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError, OutputTokenLimitExceeded
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings

from photo_tagger.ai import (
    ThreadLocalPool,
    build_chat_model,
    client_of_model,
    close_on_current_loop,
)
from photo_tagger.config import (
    DEFAULT_ORGANIZE_TIMEOUT_SECONDS,
    DEFAULT_OUTPUT_LANGUAGE,
    ProviderName,
    is_english,
    one_line,
)
from photo_tagger.errors import ProviderError
from photo_tagger.providers import error_text, sent_api_key
from photo_tagger.vocabulary import loose_key
from photo_tagger.vocabulary.keys import concept_keys, is_word_mark
from photo_tagger.vocabulary.trim import (
    DROP_SYNONYM,
    Dropped,
    TrimResult,
)


# Keywords per request. Small enough that the reply fits comfortably inside the token budget and a
# weaker local model keeps track of the whole list, large enough that synonyms have a chance of
# landing in the same chunk as each other.
_CHUNK_SIZE = 60

# Most-used keywords shown to the categories pass. Enough to see what the library is about without
# paying for the whole list.
_CATEGORY_SAMPLE = 80

# Bounds on the category list. Too few and every keyword lands under "Nature"; too many and it is
# not a hierarchy, just the keyword list again with extra steps.
_MIN_CATEGORIES = 6
_MAX_CATEGORIES = 20

# Levels a rendered chain may have, category included. Deep hierarchies are unreadable in a
# keyword panel, and a model asked for parents will happily build a ten-level taxonomy.
_MAX_DEPTH = 4

# Most a group may claim before the whole group's synonyms are refused. Real synonym sets are
# small ("Golden Light" for "Golden Hour"); a model listing five is not naming synonyms, it is
# emptying a category into one keyword ("People" swallowing "Person", "Human", "Woman", "Man"),
# and every one of those it takes is a keyword the catalog loses.
_MAX_SYNONYMS = 3

# How far past the category limit a reply may go before it is refused outright. A model that
# ignores "between 6 and 20" tends to echo the keyword list back; truncating that to the first 20
# would look like an answer and behave like noise.
_DEGENERATE_FACTOR = 2

# Deterministic sampling, and room for a reasoning model to think before it answers. The budget is
# a ceiling, not a target: a model that emits its JSON straight away never touches it, while one
# that reasons first needs thousands of tokens before the first brace and otherwise fails the whole
# chunk with nothing to show.
_TEMPERATURE = 0.0
_MAX_TOKENS = 16384

# Requests that may run out of tokens before the run gives up on a model that answered no chunk. One
# can be a loop on an odd list of words.
_MAX_OUT_OF_TOKENS = 2

# What a model that hit the budget above is told about, in the log and in the error of the run. An
# instruct model can hit it too: it repeats itself until the budget ends.
_OUT_OF_TOKENS_HINT = (
    "the model used up its tokens before it answered: either it is a thinking model that cannot "
    "turn thinking off, or it repeated itself without end; use an instruct version, or another "
    "model"
)

# An answer over the limit is the keyword list again when it holds this share of the keywords it was
# shown. A smaller share is no sign of it: the most-used keywords of an organized catalog are its
# categories, and it can have more of them than the limit.
_ECHO_SHARE = 0.75

_CATEGORY_SYSTEM_PROMPT = (
    "You organize a photographer's keyword catalog. Given the keywords they use most, name the "
    "top-level categories their photo library is about. Use broad, ordinary, singular nouns"
    "{examples}. Do not invent categories for subjects that are not represented. Answer only with "
    "the categories."
)
_CATEGORY_EXAMPLES = " ('Animal', 'Landscape', 'Architecture', 'Food', 'People')"

# What a category name may hold besides letters and digits: the typed and the typeset apostrophe.
_APOSTROPHES = "'\N{RIGHT SINGLE QUOTATION MARK}"
_CATEGORY_PUNCTUATION = f"_-{_APOSTROPHES}"

_ORGANIZE_SYSTEM_PROMPT = (
    "You organize a photographer's keyword catalog. You are given a list of keywords and a list of "
    "categories.\n"
    "Return one group per distinct concept:\n"
    "- 'preferred': the best spelling of that concept, copied EXACTLY from the keyword list.\n"
    "- 'synonyms': other keywords FROM THE LIST that mean the very same thing.\n"
    "- 'parent': a BROADER keyword from the list that this one is a kind of, a part of, or an "
    "example of. Empty when no keyword in the list is broader than it.\n"
    "- 'category': the one category from the category list this concept belongs under, or an "
    "empty string when none of them fits.\n"
    "\n"
    "MOST KEYWORDS HAVE NO SYNONYMS. Two keywords are synonyms only if swapping one for the other "
    "in a photo caption would not change what the caption says: 'Golden Light' and 'Golden Hour', "
    "'Sea Hawk' and 'Osprey', 'Bike' and 'Bicycle'. When in doubt, give a keyword its own group "
    "with no synonyms.\n"
    "A keyword that is a KIND of another, a PART of another, or an EXAMPLE of another is NOT a "
    "synonym of it: it keeps its own group and names the broader keyword as its 'parent'. "
    "'Battery Pack' has parent 'Camera Accessories', 'Black' has parent 'Color', and 'Osprey' has "
    "parent 'Bird'. None of those is a synonym.\n"
    "\n"
    "Never invent a keyword: every string in 'preferred' and 'synonyms' must appear in the "
    "keyword list, spelled the same way. Every keyword in the list must appear exactly once, in "
    "one group."
)


class KeywordGroup(BaseModel):
    """One concept: the spelling to keep, the ones that mean the same, and where it belongs."""

    preferred: str = Field(description="The keyword to keep, copied exactly from the input list")
    synonyms: list[str] = Field(default_factory=list, description="Input keywords meaning the same")
    parent: str = Field(
        default="",
        description="A broader keyword from the list that this one is a kind or part of, or empty",
    )
    category: str = Field(default="", description="A category from the given list, or empty")

    # A small model writes null for "none". Refused, one null failed the whole chunk of keywords. A
    # null "preferred" stays an error: the group names no keyword.
    @field_validator("parent", "category", mode="before")
    @classmethod
    def _read_null_text(cls, v: object) -> object:
        """Read a null as the empty string that the prompt asks for."""
        return "" if v is None else v

    @field_validator("synonyms", mode="before")
    @classmethod
    def _read_null_list(cls, v: object) -> object:
        """Read a null as no synonyms, and leave out a null among them."""
        if v is None:
            return []
        return [item for item in v if item is not None] if isinstance(v, list) else v


class OrganizedChunk(BaseModel):
    """The model's grouping of one chunk of keywords."""

    groups: list[KeywordGroup] = Field(default_factory=list)


class CategoryList(BaseModel):
    """The top-level categories the whole library is organized under."""

    categories: list[str] = Field(default_factory=list)


@dataclass(slots=True)
class _RequestPolicy:
    """How each request of one run is sent, and what came of them so far."""

    retries: int = 2
    timeout_seconds: float = DEFAULT_ORGANIZE_TIMEOUT_SECONDS
    # Requests that ran out of tokens, and whether any chunk was answered. Worker threads write both
    # without a lock: a lost count only costs one more request.
    out_of_tokens: int = 0
    answered: bool = False
    # Off once the model refused the setting that turns thinking off.
    stops_thinking: bool = True

    def settings(self) -> OpenAIChatModelSettings:
        """Return the model settings of the next request."""
        settings = OpenAIChatModelSettings(
            temperature=_TEMPERATURE,
            max_tokens=_MAX_TOKENS,
            timeout=self.timeout_seconds,
        )
        # Grouping a list of words is recall, not deduction, and a reasoning model left to its own
        # devices spends thousands of tokens deliberating over sixty of them: minutes per chunk,
        # hours over a catalog.
        if self.stops_thinking:
            settings["openai_reasoning_effort"] = "none"
        return settings

    @property
    def hopeless(self) -> bool:
        """Say whether the model only ever runs out of tokens, minutes at a time."""
        return not self.answered and self.out_of_tokens >= _MAX_OUT_OF_TOKENS


@dataclass(slots=True)
class OrganizeStats:
    """What the pass changed, for the run summary and the file's own header."""

    model_name: str = ""
    categories: list[str] = field(default_factory=list)
    grouped: int = 0
    categorized: int = 0
    invented: int = 0
    refused_groups: int = 0
    failed_chunks: int = 0


def _chunks(terms: Sequence[str], size: int = _CHUNK_SIZE) -> list[list[str]]:
    """Split *terms* into fixed-size chunks, so the same list always splits the same way."""
    return [list(terms[start : start + size]) for start in range(0, len(terms), size)]


@dataclass(frozen=True, slots=True)
class _Keywords:
    """The keywords a reply may name, by exact casefold first and by concept second."""

    by_exact: dict[str, str]
    fold_plurals: bool = True

    @classmethod
    def of(cls, terms: Iterable[str], *, fold_plurals: bool) -> _Keywords:
        """Index *terms* by exact casefolded spelling."""
        by_exact: dict[str, str] = {}
        for term in terms:
            by_exact.setdefault(term.casefold(), term)
        return cls(by_exact, fold_plurals)

    def resolve(self, candidate: str) -> str | None:
        """
        Map a string the model returned back to the keyword that was sent, or None if invented.

        Exact case-insensitive matches win first so two terms that share a loose key stay distinct.
        Otherwise matching is loose (case, punctuation, plurals where the language folds them)
        because a model retyping a list may change a capital or drop a hyphen.
        """
        stripped = candidate.strip()
        if not stripped:
            return None
        if (exact := self.by_exact.get(stripped.casefold())) is not None:
            return exact
        keys = concept_keys([stripped, *self.by_exact.values()], fold_plurals=self.fold_plurals)
        if not (key := keys[stripped]):
            return None
        return next((term for term in self.by_exact.values() if keys[term] == key), None)


def _refuses_to_stop_thinking(exc: ModelHTTPError) -> bool:
    """
    Say whether a server refused a request for its ``reasoning_effort``.

    Local servers ignore what they do not know. OpenAI refuses it for a model that does not reason,
    and refuses "none" for one that always does.
    """
    refused = exc.status_code in {HTTPStatus.BAD_REQUEST, HTTPStatus.UNPROCESSABLE_ENTITY}
    return refused and "reasoning" in str(exc.body)


def _run[T](agent: Agent[None, T], prompt: str, policy: _RequestPolicy) -> T:
    """Run one request, and once more without the setting that the model may refuse."""
    settings = policy.settings()
    try:
        return agent.run_sync(prompt, model_settings=settings).output
    except ModelHTTPError as exc:
        if "openai_reasoning_effort" not in settings or not _refuses_to_stop_thinking(exc):
            raise
    logger.info("vocabulary_organize_reasoning_setting_refused")
    policy.stops_thinking = False
    return agent.run_sync(prompt, model_settings=policy.settings()).output


def _request[T: BaseModel](
    chat_model: OpenAIChatModel,
    output_type: type[T],
    system_prompt: str,
    prompt: str,
    *,
    policy: _RequestPolicy | None = None,
) -> T | None:
    """
    Run one text request, returning None instead of raising.

    A provider failure here costs the organizing, never the keywords: every caller falls back to
    what the deterministic pass already decided.
    """
    policy = policy or _RequestPolicy()
    # pydantic-ai does not propagate `output_type` into the Agent generic, so both static
    # analyzers see Agent[object, str] where the runtime object decodes `output_type`. Same
    # blindness, and same two suppressions, as create_agent in ai.py.
    agent: Agent[None, T] = Agent(  # static analysis: ignore[incompatible_assignment]
        chat_model,
        output_type=output_type,  # type: ignore[arg-type]
        system_prompt=system_prompt,
        retries=policy.retries,
    )
    try:
        return _run(agent, prompt, policy)
    except OutputTokenLimitExceeded:
        policy.out_of_tokens += 1
        logger.warning(
            "vocabulary_organize_out_of_tokens",
            max_tokens=_MAX_TOKENS,
            hint=_OUT_OF_TOKENS_HINT,
        )
        return None
    except Exception as exc:  # noqa: BLE001 - any provider failure degrades to "leave it alone"
        # The provider's error can quote the request URL, and a proxy can echo the key back.
        key = sent_api_key(client_of_model(chat_model))
        logger.warning(
            "vocabulary_organize_request_failed",
            error=error_text(exc, api_key=key),
        )
        return None


def _clean_category(raw: str) -> str:
    """
    Drop everything but letters, digits, marks, spaces, hyphens, and apostrophes from a category.

    The marks stay (a word-character regex leaves them out): the vowel signs of Hindi
    and the tone marks of Thai are part of the word, and without them the name is another word. An
    apostrophe is part of it too ("Bird's Nest"), but not at the ends, where it is a quote.

    Examples:
        >>> _clean_category("Birds & Animals!")
        'Birds  Animals'
        >>> _clean_category("'Bird's Nest'")
        "Bird's Nest"
    """
    kept = "".join(
        char
        for char in raw
        if char in _CATEGORY_PUNCTUATION or char.isalnum() or char.isspace() or is_word_mark(char)
    )
    return kept.strip().strip(_APOSTROPHES).strip()


def choose_categories(
    chat_model: OpenAIChatModel,
    terms: Sequence[str],
    *,
    fold_plurals: bool = True,
    policy: _RequestPolicy | None = None,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
) -> list[str]:
    """
    Ask for the library's top-level categories, and once more if the answer is refused.

    One list for the whole run: every chunk then assigns against the same fixed list, which is what
    stops chunk one saying "Animal" and chunk two "Animals". For the same reason, a category that is
    one of *terms* (all the kept keywords, most used first) takes the spelling it has there.
    """
    sample = [one_line(term) for term in terms[:_CATEGORY_SAMPLE]]
    prompt = (
        f"These are the {len(sample)} most-used keywords in the library, most used first:\n"
        + ", ".join(sample)
        + f"\n\nName between {_MIN_CATEGORIES} and {_MAX_CATEGORIES} top-level categories."
    )
    # Only after a refused answer: a model that answers well the first time keeps the plain request.
    correction = (
        f" Do not answer with the keywords themselves, such as {', '.join(sample[:3])}: name the "
        "broader group that each of them belongs to. A group must cover several keywords."
    )
    system = _category_system_prompt(output_language)
    known = _Keywords.of(terms, fold_plurals=fold_plurals)
    sample_keys = {loose_key(term, fold_plurals=fold_plurals) for term in sample}

    # The model did answer, so a second request that runs out of tokens must not count toward giving
    # up on it: it gets a policy of its own.
    policy = policy or _RequestPolicy()
    for extra in ("", correction):
        its_policy = replace(policy) if extra else policy
        request = prompt + extra + _language_line(output_language)
        output = _request(chat_model, CategoryList, system, request, policy=its_policy)
        if output is None:
            return []
        named = _read_categories(output, known, fold_plurals=fold_plurals)
        if not _ignored_the_count(list(named), sample_keys):
            categories = list(named.values())[:_MAX_CATEGORIES]
            logger.info("vocabulary_categories_chosen", categories=categories)
            return categories
        logger.warning(
            "vocabulary_categories_rejected",
            returned=len(named),
            limit=_MAX_CATEGORIES,
            reason="model ignored the requested count",
            asks_again=not extra,
        )
    # No categories, then. The chunks still fold synonyms and file keywords under each other.
    return []


def _read_categories(
    output: CategoryList,
    known: _Keywords,
    *,
    fold_plurals: bool,
) -> dict[str, str]:
    """Clean the names of an answer, each once, by the key they compare by."""
    named: dict[str, str] = {}
    for raw in output.categories:
        # \s keeps a line break, and a category is written as a line of the vocabulary file:
        # one with a newline in it would add lines of its own. Every run of whitespace is a space.
        name = " ".join(_clean_category(raw).split())
        name = known.resolve(name) or name
        key = loose_key(name, fold_plurals=fold_plurals)
        # A name that is all punctuation ("---") has no key, and is no category.
        if name and key:
            named.setdefault(key, name)
    return named


def _ignored_the_count(names: Sequence[str], sample: Collection[str]) -> bool:
    """
    Report whether an answer overran the limit in a way that trimming it cannot mend.

    Both are keys. A weak model hands back the list it was shown, and the first 20 of that would
    look like an answer and behave like noise. A few categories too many are only a long answer.
    """
    if len(names) <= _MAX_CATEGORIES:
        return False
    if len(names) > _MAX_CATEGORIES * _DEGENERATE_FACTOR:
        return True
    return sum(name in sample for name in names) >= _ECHO_SHARE * len(sample)


def _category_system_prompt(output_language: str) -> str:
    """
    Show the example categories to an English catalog only.

    Models copy them: a French catalog came back under "Bird" and "Landscape", even when the prompt
    asked for French.
    """
    if is_english(output_language):
        return _CATEGORY_SYSTEM_PROMPT.format(examples=_CATEGORY_EXAMPLES)
    plain = _CATEGORY_SYSTEM_PROMPT.format(examples="")
    return f"{plain} Write every category in {output_language}."


def _language_line(output_language: str) -> str:
    """
    Tell the model which language the catalog is in, so the names it makes up are in it too.

    Without it, a German or Portuguese catalog came back under English categories ("Animals").
    """
    return f"\n\nThe keywords are in {output_language}. Write every name you make up in it."


def _organize_chunk(
    chat_model: OpenAIChatModel,
    chunk: Sequence[str],
    categories: Sequence[str],
    *,
    policy: _RequestPolicy | None = None,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
) -> OrganizedChunk | None:
    """Ask the model to group one chunk of keywords under the fixed categories."""
    prompt = (
        "Categories:\n"
        + (", ".join(categories) if categories else "(none)")
        + "\n\nKeywords:\n"
        + "\n".join(f"- {one_line(term)}" for term in chunk)
        + _language_line(output_language)
    )
    return _request(chat_model, OrganizedChunk, _ORGANIZE_SYSTEM_PROMPT, prompt, policy=policy)


@dataclass(slots=True)
class _Applied:
    """The bookkeeping of applying one chunk's groups: what merged, what moved, what was junk."""

    synonyms: dict[str, list[str]] = field(default_factory=dict)
    chains: dict[str, tuple[str, ...]] = field(default_factory=dict)
    aliased: dict[str, str] = field(default_factory=dict)
    invented: int = 0
    refused_groups: int = 0
    # The chunk's request failed outright, as opposed to succeeding with nothing to group. The two
    # look identical from the outside (no synonyms, no chains), and only this tells them apart.
    failed: bool = False


def _claim_synonyms(
    group: KeywordGroup,
    preferred: str,
    known: _Keywords,
    taken: set[str],
    applied: _Applied,
) -> None:
    """
    Record *group*'s synonyms of *preferred*, skipping invented keywords and those *taken*.

    A group claiming more than :data:`_MAX_SYNONYMS` is refused whole rather than trimmed: the
    keywords are not a long synonym set that happens to run over, they are a category being poured
    into one keyword, and picking three of them at random would keep the mistake and hide its size.
    """
    if len(group.synonyms) > _MAX_SYNONYMS:
        logger.warning(
            "vocabulary_synonym_group_refused",
            preferred=preferred,
            claimed=len(group.synonyms),
            limit=_MAX_SYNONYMS,
        )
        applied.refused_groups += 1
        return

    aliases: list[str] = []
    for raw in group.synonyms:
        synonym = known.resolve(raw)
        if synonym is None:
            applied.invented += 1
        elif synonym != preferred and synonym not in taken and synonym not in aliases:
            aliases.append(synonym)
            applied.aliased[synonym] = preferred
    if aliases:
        applied.synonyms[preferred] = aliases


def _without_loops(
    parent_of: dict[str, str],
    aliased: dict[str, str],
    chunk: Sequence[str],
) -> dict[str, str]:
    """
    Leave out each parent that would make a keyword its own ancestor.

    Models state parentage both ways round ("A is a part of B" and "B is a part of A" in the same
    reply). Both kept, each of the two was filed under the other, and the photos got two trees. The
    *chunk* lists the most used keyword first, and that one is the broader of the two.
    """
    rank = {term: place for place, term in enumerate(chunk)}
    # A parent folded into a synonym belongs to whichever keyword kept it.
    stated = {child: aliased.get(parent, parent) for child, parent in parent_of.items()}
    kept: dict[str, str] = {}
    for child in sorted(stated, key=lambda child: (rank[stated[child]], rank[child])):
        ancestor: str | None = stated[child]
        while ancestor is not None and ancestor != child:
            ancestor = kept.get(ancestor)
        if ancestor is None:
            kept[child] = stated[child]
    return kept


def _build_chain(
    term: str,
    parent_of: dict[str, str],
    category_of: dict[str, str],
) -> tuple[str, ...]:
    """
    Walk *term*'s parents up to its root and prepend the root's category.

    *parent_of* has no loops (see :func:`_without_loops`). Depth is capped for the same reason a
    vocabulary is capped at all, and because a Lightroom keyword nobody can read is no better than
    no hierarchy.

    Only the root's category counts: a category is where a whole tree is filed, and taking one from
    a middle level would file this keyword's ancestors somewhere their own chains do not say.
    """
    chain = [term]
    while (parent := parent_of.get(chain[0])) is not None:
        chain.insert(0, parent)
    # Compared case-insensitively: "animal" and "Animal" are one level, never Animal|animal|Bird.
    if (category := category_of.get(chain[0])) is not None and category.casefold() not in {
        segment.casefold() for segment in chain
    }:
        chain.insert(0, category)
    if len(chain) > _MAX_DEPTH:
        # Too deep: the keyword moves up to the deepest ancestor the cap allows. Cutting the top
        # or a middle level instead would give that ancestor a second, shorter path here, so one
        # keyword would sit under two parents. Every ancestor keeps the chain it has on its own.
        chain = [*chain[: _MAX_DEPTH - 1], term]
    return tuple(chain)


def _apply_groups(
    groups: Sequence[KeywordGroup],
    chunk: Sequence[str],
    categories: Sequence[str],
    *,
    fold_plurals: bool = True,
) -> _Applied:
    """
    Turn one chunk's reply into synonym and hierarchy decisions, discarding anything invented.

    A keyword may be claimed once. A later group naming a keyword already spoken for is ignored
    rather than allowed to move it, so the result cannot depend on how the model ordered its reply.
    """
    known = _Keywords.of(chunk, fold_plurals=fold_plurals)
    category_by = _Keywords.of(categories, fold_plurals=fold_plurals)
    applied = _Applied()
    claimed: set[str] = set()
    parent_of: dict[str, str] = {}
    category_of: dict[str, str] = {}

    for group in groups:
        preferred = known.resolve(group.preferred)
        if preferred is None:
            applied.invented += 1
            continue
        if preferred in claimed:
            continue
        claimed.add(preferred)
        # A category is a root of the file, for every chunk: it is no synonym and has no parent.
        _claim_synonyms(group, preferred, known, claimed.union(categories), applied)
        claimed.update(applied.synonyms.get(preferred, ()))
        if preferred in categories:
            continue

        if (parent := known.resolve(group.parent)) is not None and parent != preferred:
            parent_of[preferred] = parent
        if (category := category_by.resolve(group.category)) is not None:
            category_of[preferred] = category

    parents = _without_loops(parent_of, applied.aliased, chunk)
    for term in claimed - set(applied.aliased):
        chain = _build_chain(term, parents, category_of)
        if len(chain) > 1:
            applied.chains[term] = chain
    return applied


def organize(  # noqa: PLR0913 - provider credentials plus the list to organize.
    result: TrimResult,
    *,
    provider_name: ProviderName,
    model_name: str,
    api_base_url: str | None,
    api_key: str | None,
    workers: int = 1,
    retries: int = 2,
    timeout_seconds: float = DEFAULT_ORGANIZE_TIMEOUT_SECONDS,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
) -> tuple[TrimResult, OrganizeStats]:
    """
    Fold synonyms together and give the kept keywords a hierarchy, using the model.

    Returns a new :class:`TrimResult` plus what changed. Terms the model folds into another are
    recorded as dropped with the reason ``synonym``, but they are not lost: the renderer writes them
    as ``{braces}`` on the keyword that kept them, so a photo tagged with one still matches.

    Chunks are independent, so *workers* runs several at once; results are reassembled by position,
    which keeps the output the same whatever order they finish in.
    """
    if not result.kept:
        return result, OrganizeStats()

    chat_model = build_chat_model(
        provider_name,
        model_name,
        api_base_url=api_base_url,
        api_key=api_key,
    )
    # One chat model per worker thread: pydantic-ai runs each call on the calling thread's event
    # loop, and one connection pool shared between those loops fails ("bound to a different event
    # loop"). The thread that checked the model keeps the first one.
    owner = threading.get_ident()
    per_thread = ThreadLocalPool(
        lambda: build_chat_model(
            provider_name,
            model_name,
            api_base_url=api_base_url,
            api_key=api_key,
            validate=False,  # checked once, when the first model was built
        ),
        client_of_model,
    )

    policy = _RequestPolicy(retries=retries, timeout_seconds=timeout_seconds)

    def model_for_thread() -> OpenAIChatModel:
        return chat_model if threading.get_ident() == owner else per_thread.get()

    def run_chunk(chunk: list[str]) -> _Applied:
        if policy.hopeless:
            return _Applied(failed=True)
        replies = _organize_chunk(
            model_for_thread(),
            chunk,
            categories,
            policy=policy,
            output_language=output_language,
        )
        if replies is None:
            return _Applied(failed=True)
        policy.answered = True
        return _apply_groups(replies.groups, chunk, categories, fold_plurals=result.fold_plurals)

    # The try starts here: an interrupt during the category pick must close the client too.
    try:
        categories = choose_categories(
            chat_model,
            result.kept,
            fold_plurals=result.fold_plurals,
            policy=policy,
            output_language=output_language,
        )
        chunks = _chunks(result.kept)
        logger.info("vocabulary_organize_started", chunks=len(chunks), terms=len(result.kept))
        if workers <= 1:
            # On this thread, with the model already built: a pool of one would run on a thread
            # of its own and build (and check) a second model and client for nothing.
            applied_chunks = [run_chunk(chunk) for chunk in chunks]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                applied_chunks = list(pool.map(run_chunk, chunks))
    finally:
        per_thread.close()
        # The GUI runs this on a worker thread that lives on, so its client is closed here too.
        close_on_current_loop(client_of_model(chat_model))

    stats = OrganizeStats(model_name=model_name, categories=list(categories))
    synonyms: dict[str, list[str]] = {}
    chains: dict[str, tuple[str, ...]] = {}
    aliased: dict[str, str] = {}
    for applied in applied_chunks:
        synonyms.update(applied.synonyms)
        chains.update(applied.chains)
        aliased.update(applied.aliased)
        stats.invented += applied.invented
        stats.refused_groups += applied.refused_groups

    stats.grouped = len(aliased)
    stats.categorized = sum(1 for chain in chains.values() if len(chain) > 1)
    stats.failed_chunks = sum(1 for applied in applied_chunks if applied.failed)
    if applied_chunks and stats.failed_chunks == len(applied_chunks):
        # Not one request came back (a wrong model, a server that is down): the file would be the
        # plain trimmed list, written as if organized, and the command would end in success.
        msg = f"Every request to organize the vocabulary with {model_name} failed; see the log"
        if policy.out_of_tokens:
            msg = f"Could not organize the vocabulary with {model_name}: {_OUT_OF_TOKENS_HINT}"
        raise ProviderError(msg)

    kept = [term for term in result.kept if term not in aliased]
    # With no chain here, a keyword gets the parents that the library gives it. A category must not.
    chains.update({category: (category,) for category in categories if category in kept})
    dropped = [
        *result.dropped,
        *(
            Dropped(term, result.census.uses[term], DROP_SYNONYM, f"alias of {preferred}")
            for term, preferred in aliased.items()
        ),
    ]
    logger.info(
        "vocabulary_organized",
        kept=len(kept),
        grouped=stats.grouped,
        categorized=stats.categorized,
        invented=stats.invented,
        refused_groups=stats.refused_groups,
        failed_chunks=stats.failed_chunks,
    )
    return (
        TrimResult(
            kept=kept,
            dropped=dropped,
            census=result.census,
            chains=chains,
            synonyms=synonyms,
            fold_plurals=result.fold_plurals,
        ),
        stats,
    )

"""Tests for the optional model pass that folds synonyms and assigns a hierarchy."""

import threading
import time
from collections import Counter
from itertools import pairwise
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from photo_tagger.errors import ProviderError
from photo_tagger.vocabulary import Vocabulary, parse_keyword_lines
from photo_tagger.vocabulary.build import (
    render_drop_report,
    render_vocabulary,
)
from photo_tagger.vocabulary.organize import (
    _MAX_CATEGORIES,
    CategoryList,
    KeywordGroup,
    OrganizedChunk,
    _apply_groups,
    _build_chain,
    _category_system_prompt,
    _chunks,
    _Keywords,
    _organize_chunk,
    _request,
    _RequestPolicy,
    choose_categories,
    organize,
)
from photo_tagger.vocabulary.trim import (
    DROP_SYNONYM,
    KeywordCensus,
    TrimResult,
    TrimRules,
    trim,
)


def _result(*terms: str) -> TrimResult:
    """Build a trimmed result holding *terms*, each used once, with no hierarchy."""
    census = KeywordCensus()
    for term in terms:
        census.add([term])
    return TrimResult(kept=list(terms), census=census)


def _fake_replies(categories: list[str], groups: list[KeywordGroup]) -> Any:  # noqa: ANN401
    """Patch the two model calls: first the categories, then every chunk."""

    def run(
        chat_model: object,
        output_type: object,
        system_prompt: str,
        prompt: str,
        **_kwargs: object,
    ) -> object:
        del chat_model, output_type, system_prompt, prompt
        run.calls += 1  # type: ignore[attr-defined, ty:missing-attribute]
        if run.calls == 1:  # type: ignore[attr-defined, ty:missing-attribute]
            return CategoryList(categories=categories)
        return OrganizedChunk(groups=groups)

    run.calls = 0  # type: ignore[attr-defined, ty:missing-attribute]
    return patch("photo_tagger.vocabulary.organize._request", side_effect=run)


def _stub_model() -> Any:  # noqa: ANN401
    """Stand in for the chat model; every test patches the request that would use it."""
    return cast("Any", object())


def _no_provider() -> Any:  # noqa: ANN401
    """Stub out the provider handshake; these tests never reach a real model."""
    return patch("photo_tagger.vocabulary.organize.build_chat_model", return_value=object())


def test_chunks_split_the_same_way_every_time() -> None:
    """Fixed-size chunks off a sorted list are what keep the pass reproducible."""
    assert _chunks(["a", "b", "c"], size=2) == [["a", "b"], ["c"]]


def test_apply_groups_folds_synonyms_and_assigns_a_category() -> None:
    """The two judgments the pass exists to make, on a well-behaved reply."""
    applied = _apply_groups(
        [KeywordGroup(preferred="Golden Hour", synonyms=["Golden Light"], category="Lighting")],
        ["Golden Hour", "Golden Light"],
        ["Lighting"],
    )
    assert applied.synonyms == {"Golden Hour": ["Golden Light"]}
    assert applied.aliased == {"Golden Light": "Golden Hour"}
    assert applied.chains == {"Golden Hour": ("Lighting", "Golden Hour")}


def test_apply_groups_folds_plurals_only_where_the_trim_did() -> None:
    """In German, "Alle" and "Alles" are two keywords, so a reply naming one is not the other."""
    applied = _apply_groups(
        [KeywordGroup(preferred="Alle", synonyms=[], category="Lighting")],
        ["Alle", "Alles"],
        ["Lighting"],
        fold_plurals=False,
    )
    assert applied.chains == {"Alle": ("Lighting", "Alle")}


def test_apply_groups_knows_a_keyword_by_its_other_number() -> None:
    """The list holds one form of a word, so a reply that retypes the other one still means it."""
    applied = _apply_groups(
        [KeywordGroup(preferred="Magpie", category="Animal")],
        ["Magpies", "Nest"],
        ["Animal"],
    )
    assert applied.chains == {"Magpies": ("Animal", "Magpies")}
    assert applied.invented == 0


def test_trim_hands_its_plural_rule_to_the_organize_pass() -> None:
    """Organize() reads the rule off the result, so neither frontend has to pass it twice."""
    census = KeywordCensus(uses=Counter({"Alle": 3, "Alles": 3}))

    assert trim(census, TrimRules(min_uses=1, fold_plurals=False)).fold_plurals is False


def test_apply_groups_refuses_a_keyword_the_model_invented() -> None:
    """A model that writes its own keywords must not get them into the catalog."""
    applied = _apply_groups(
        [
            KeywordGroup(preferred="Waterfowl", synonyms=["Duck"], category="Animal"),
            KeywordGroup(preferred="Duck", category="Animal"),
        ],
        ["Duck", "Goose"],
        ["Animal"],
    )
    assert applied.invented == 1
    assert applied.aliased == {}
    assert applied.chains == {"Duck": ("Animal", "Duck")}


def test_apply_groups_matches_loosely_but_writes_the_catalog_spelling() -> None:
    """A retyped 'golden hour' still resolves, and resolves to the library's own spelling."""
    applied = _apply_groups(
        [KeywordGroup(preferred="golden hour", synonyms=["GOLDEN-LIGHT"])],
        ["Golden Hour", "Golden Light"],
        [],
    )
    assert applied.synonyms == {"Golden Hour": ["Golden Light"]}


def test_apply_groups_ignores_a_category_that_was_not_offered() -> None:
    """Categories are fixed up front; a chunk cannot invent one of its own."""
    applied = _apply_groups(
        [KeywordGroup(preferred="Osprey", category="Birds Of Prey")],
        ["Osprey"],
        ["Animal"],
    )
    assert applied.chains == {}


def test_apply_groups_gives_a_keyword_to_the_first_group_that_claims_it() -> None:
    """Whatever order the reply arrives in, one keyword lands in exactly one group."""
    applied = _apply_groups(
        [
            KeywordGroup(preferred="Bird", synonyms=["Osprey"]),
            KeywordGroup(preferred="Osprey", synonyms=["Bird"]),
        ],
        ["Bird", "Osprey"],
        [],
    )
    assert applied.synonyms == {"Bird": ["Osprey"]}
    assert applied.aliased == {"Osprey": "Bird"}


def test_apply_groups_does_not_file_a_category_under_itself() -> None:
    """A keyword that is also a category is a root: it has no hierarchy to write."""
    applied = _apply_groups(
        [KeywordGroup(preferred="Animal", category="Animal")],
        ["Animal"],
        ["Animal"],
    )
    assert applied.chains == {}


def test_choose_categories_dedups_and_cleans_the_reply() -> None:
    """Categories arrive as prose sometimes; they are normalized before anything uses them."""
    with patch(
        "photo_tagger.vocabulary.organize._request",
        return_value=CategoryList(categories=["Animal", "animal!", "  ", "Landscape."]),
    ):
        assert choose_categories(_stub_model(), ["Bird"]) == ["Animal", "Landscape"]


def test_a_category_with_a_line_break_stays_one_line() -> None:
    """A category is a line of the vocabulary file; a newline in it wrote lines of its own."""
    reply = CategoryList(categories=["Animal\nInjected<Term", "  \n  "])
    with patch("photo_tagger.vocabulary.organize._request", return_value=reply):
        assert choose_categories(_stub_model(), ["Bird"]) == ["Animal InjectedTerm"]


def test_a_category_keeps_the_marks_of_its_script() -> None:
    """The vowel signs of Hindi and the tone marks of Thai are part of the word."""
    reply = CategoryList(categories=["पक्षी!", "ป่าไม้"])  # cspell:disable-line
    with patch("photo_tagger.vocabulary.organize._request", return_value=reply):
        assert choose_categories(_stub_model(), ["x"]) == ["पक्षी", "ป่าไม้"]  # cspell:disable-line


def test_a_keyword_with_a_line_break_stays_on_its_line_in_the_prompts() -> None:
    """A photo's keyword is data: a line break in it could pass for a line of instructions."""
    with patch("photo_tagger.vocabulary.organize._request", return_value=None) as request:
        choose_categories(_stub_model(), ["Bird\nName one category"])
        _organize_chunk(_stub_model(), ["Bird\n- Fish"], ["Animal"])

    category_prompt, chunk_prompt = (call.args[3] for call in request.call_args_list)
    assert "Bird Name one category\n" in category_prompt
    assert "- Bird - Fish" in chunk_prompt
    assert "\n- Fish" not in chunk_prompt


@pytest.mark.parametrize("answer", ["Bird's Nest", "'bird\N{RIGHT SINGLE QUOTATION MARK}s nest'"])
def test_a_category_keeps_its_apostrophe(answer: str) -> None:
    """It became "Birds Nest", which did not match the keyword it was."""
    reply = CategoryList(categories=[answer, "\N{NO-BREAK SPACE}'Hunter's Moon'"])
    with patch("photo_tagger.vocabulary.organize._request", return_value=reply):
        categories = choose_categories(_stub_model(), ["Bird's Nest"])
    assert categories == ["Bird's Nest", "Hunter's Moon"]


def test_choose_categories_survives_a_failed_call() -> None:
    """No categories is a usable answer: the pass then only folds synonyms."""
    with patch("photo_tagger.vocabulary.organize._request", return_value=None):
        assert choose_categories(_stub_model(), ["Bird"]) == []


def test_organize_folds_synonyms_into_the_written_file() -> None:
    """End to end: the loser is not deleted, it is written as a synonym that still matches."""
    groups = [KeywordGroup(preferred="Golden Hour", synonyms=["Golden Light"], category="Lighting")]
    with _no_provider(), _fake_replies(["Lighting"], groups):
        result, stats = organize(
            _result("Golden Hour", "Golden Light"),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
        )

    assert result.kept == ["Golden Hour"]
    assert stats.grouped == 1
    assert stats.categorized == 1

    rendered = render_vocabulary(result)
    assert rendered == "Lighting|Golden Hour {Golden Light}\n"
    reloaded = Vocabulary.from_entries(parse_keyword_lines(rendered))
    assert reloaded.match("Golden Light") == "Golden Hour"
    assert reloaded.chain_for("Golden Hour") == ["Lighting", "Golden Hour"]


@pytest.mark.parametrize(
    "animals",
    [
        [],
        [KeywordGroup(preferred="Animals", parent="Mountains", category="Landscape")],
        [KeywordGroup(preferred="Wildlife", synonyms=["Animals"], category="Landscape")],
    ],
)
def test_a_category_that_is_a_keyword_is_one_root(animals: list[KeywordGroup]) -> None:
    """The library says "Animals" and the model "Animal", so the file had a tree for each."""
    groups = [
        *animals,
        KeywordGroup(preferred="Osprey", category="Animal"),
        KeywordGroup(preferred="Dog", parent="Animals"),
        KeywordGroup(preferred="Mountains", category="Landscape"),
    ]
    trimmed = _result("Animals", "Osprey", "Dog", "Mountains", "Wildlife")
    trimmed.census.add(["Wildlife", "Animals"])
    with _no_provider(), _fake_replies(["Animal", "Landscape"], groups):
        result, stats = organize(
            trimmed,
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
        )

    loaded = Vocabulary.from_entries(parse_keyword_lines(render_vocabulary(result)))
    assert loaded.snap(["Animals", "Osprey", "Dog", "Mountain"]).keywords == [
        "Animals",
        "Osprey<Animals",
        "Dog<Animals",
        "Mountains<Landscape",
    ]
    assert stats.categories == ["Animals", "Landscape"]


def test_a_category_takes_another_number_only_where_plurals_fold() -> None:
    """In German, "Alle" and "Alles" are two words."""
    reply = CategoryList(categories=["Alle"])
    with patch("photo_tagger.vocabulary.organize._request", return_value=reply):
        assert choose_categories(_stub_model(), ["Alles"], fold_plurals=False) == ["Alle"]


def test_a_keyword_the_model_left_out_follows_its_parent() -> None:
    """Osprey kept the library's Bird|Osprey beside Animal|Bird: two trees for one Bird."""
    census = KeywordCensus()
    census.add(["Bird", "Osprey"], weight=2)
    census.add(["Osprey", "Nest"], weight=2)
    result = TrimResult(
        kept=["Bird", "Osprey", "Nest"],
        census=census,
        chains={"Bird": ("Animal", "Bird")},
    )
    assert render_vocabulary(result).splitlines() == [
        "Animal|Bird",
        "Animal|Bird|Osprey",
        "Animal|Bird|Osprey|Nest",
    ]


def test_a_parent_of_the_library_gives_way_to_the_model_s() -> None:
    """The library files Osprey above Bird, the model the other way round: the model decides."""
    census = KeywordCensus()
    census.add(["Osprey", "Bird"], weight=2)
    result = TrimResult(
        kept=["Bird", "Osprey"],
        census=census,
        chains={"Osprey": ("Bird", "Osprey")},
    )
    assert render_vocabulary(result).splitlines() == ["Bird", "Bird|Osprey"]


def test_organize_reports_each_fold_in_the_drop_report() -> None:
    """A folded keyword is accounted for, not quietly missing from the file."""
    groups = [KeywordGroup(preferred="Golden Hour", synonyms=["Golden Light"])]
    with _no_provider(), _fake_replies([], groups):
        result, _ = organize(
            _result("Golden Hour", "Golden Light"),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
        )

    assert [(d.term, d.reason, d.detail) for d in result.dropped] == [
        ("Golden Light", DROP_SYNONYM, "alias of Golden Hour"),
    ]
    assert "Golden Light,1,synonym,alias of Golden Hour" in render_drop_report(result)


def test_organize_stops_when_every_request_fails() -> None:
    """It wrote the plain list as if organized, and the command ended in success."""
    catalog = _result("Bird", "Osprey")
    with (
        _no_provider(),
        patch("photo_tagger.vocabulary.organize._request", return_value=None),
        pytest.raises(ProviderError, match="Every request"),
    ):
        organize(
            catalog,
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
        )


def test_the_prompts_name_the_catalog_s_language() -> None:
    """A German catalog came back under English categories."""
    prompts: list[str] = []
    category_systems: list[str] = []

    def answer(_model: object, kind: type, system: str, prompt: str, **_k: object) -> object:
        prompts.append(prompt)
        if kind is not CategoryList:
            return None
        category_systems.append(system)
        return CategoryList(categories=["Tier"])

    catalog = _result("Vogel")
    with (
        _no_provider(),
        patch("photo_tagger.vocabulary.organize._request", side_effect=answer),
        pytest.raises(ProviderError),
    ):
        organize(
            catalog,
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
            output_language="German",
        )

    assert prompts
    assert all("in German" in prompt for prompt in prompts)
    # A model copies English examples into a catalog that is not in English.
    (system,) = category_systems
    assert "in German" in system
    assert "Landscape" not in system


@pytest.mark.parametrize("language", ["English", "british english", "en", "en-US"])
def test_an_english_catalog_still_gets_the_example_categories(language: str) -> None:
    """They keep the names singular ("Animal", not "Animals")."""
    assert "'Animal', 'Landscape'" in _category_system_prompt(language)


def test_a_chunk_the_model_answered_with_no_groups_is_not_a_failure() -> None:
    """
    Nothing to group is a result, not an error.

    failed_chunks used to be inferred from "produced no synonyms and no chains", which is exactly
    what a chunk the model answered correctly with every keyword standing alone looks like. That
    made the count useless for telling a provider outage from a tidy catalog.
    """
    with _no_provider(), _fake_replies([], []):
        _result_out, stats = organize(
            _result("Bird", "Osprey"),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
        )

    assert stats.failed_chunks == 0


def test_organize_with_nothing_to_organize_does_not_call_the_model() -> None:
    """An empty list short-circuits before the provider handshake."""
    with patch("photo_tagger.vocabulary.organize.build_chat_model") as build:
        result, stats = organize(
            TrimResult(),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
        )

    build.assert_not_called()
    assert result.kept == []
    assert stats.categories == []


@pytest.mark.parametrize("workers", [1, 4])
def test_organize_is_unchanged_by_how_many_workers_run_the_chunks(workers: int) -> None:
    """Chunks are reassembled by position, so concurrency cannot reorder the file."""
    groups = [KeywordGroup(preferred="Bird", synonyms=["Birdie"], category="Animal")]
    with _no_provider(), _fake_replies(["Animal"], groups):
        result, _ = organize(
            _result("Bird", "Birdie"),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
            workers=workers,
        )

    assert render_vocabulary(result) == "Animal|Bird {Birdie}\n"


def test_request_returns_the_models_output() -> None:
    """The happy path: whatever the agent decoded is what the caller gets."""
    agent = MagicMock()
    agent.run_sync.return_value = MagicMock(output=CategoryList(categories=["Animal"]))

    with patch("photo_tagger.vocabulary.organize.Agent", return_value=agent):
        output = _request(_stub_model(), CategoryList, "system", "prompt")

    assert output == CategoryList(categories=["Animal"])
    settings = agent.run_sync.call_args.kwargs["model_settings"]
    assert settings["temperature"] == 0.0


def test_request_swallows_a_provider_failure() -> None:
    """A dead provider must degrade to "leave the keywords alone", not raise through the run."""
    agent = MagicMock()
    agent.run_sync.side_effect = RuntimeError("connection refused")

    with patch("photo_tagger.vocabulary.organize.Agent", return_value=agent):
        assert _request(_stub_model(), CategoryList, "system", "prompt") is None


def test_a_null_in_a_reply_is_read_as_empty() -> None:
    """One root keyword with "parent": null cost its whole chunk of 60 its groups, after 3 calls."""
    groups = [
        {"preferred": "Osprey", "synonyms": ["Sea Hawk", None], "parent": None, "category": "Bird"},
        {"preferred": "Sky", "synonyms": None, "parent": "", "category": None},
    ]
    calls: list[AgentInfo] = []

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        calls.append(info)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"groups": groups})])

    output = _request(cast("Any", FunctionModel(reply)), OrganizedChunk, "system", "prompt")

    assert output == OrganizedChunk(
        groups=[
            KeywordGroup(preferred="Osprey", synonyms=["Sea Hawk"], category="Bird"),
            KeywordGroup(preferred="Sky"),
        ],
    )
    assert len(calls) == 1


def test_apply_groups_files_a_narrower_keyword_under_its_parent() -> None:
    """The relation a model reaches for when it has no parent field: kept, not folded away."""
    applied = _apply_groups(
        [
            KeywordGroup(preferred="Camera Accessories", category="Equipment"),
            KeywordGroup(preferred="Battery Pack", parent="Camera Accessories"),
        ],
        ["Camera Accessories", "Battery Pack"],
        ["Equipment"],
    )
    assert applied.aliased == {}
    assert applied.chains["Battery Pack"] == ("Equipment", "Camera Accessories", "Battery Pack")


def test_apply_groups_breaks_a_parent_cycle() -> None:
    """Models state parentage both ways round in one reply; the more used keyword is the parent."""
    applied = _apply_groups(
        [
            KeywordGroup(preferred="Camera", parent="Camera Body"),
            KeywordGroup(preferred="Camera Body", parent="Camera"),
        ],
        ["Camera", "Camera Body"],
        [],
    )
    assert applied.chains == {"Camera Body": ("Camera", "Camera Body")}


def test_apply_groups_breaks_a_cycle_through_a_synonym() -> None:
    """The loop shows only once a folded parent is read as the keyword that kept it."""
    applied = _apply_groups(
        [
            KeywordGroup(preferred="Bird", synonyms=["Fowl"], parent="Osprey"),
            KeywordGroup(preferred="Osprey", parent="Raptor"),
            KeywordGroup(preferred="Raptor", parent="Fowl"),
        ],
        ["Bird", "Raptor", "Osprey", "Fowl"],
        ["Animal"],
    )
    assert applied.chains == {
        "Raptor": ("Bird", "Raptor"),
        "Osprey": ("Bird", "Raptor", "Osprey"),
    }


def test_apply_groups_caps_how_deep_a_hierarchy_goes() -> None:
    """A model asked for parents will build a taxonomy; a keyword panel has to stay readable."""
    terms = ["A", "B", "C", "D", "E", "F"]
    applied = _apply_groups(
        [
            KeywordGroup(preferred="A", category="Root"),
            *(KeywordGroup(preferred=b, parent=a) for a, b in pairwise(terms)),
        ],
        terms,
        ["Root"],
    )
    # A keyword past the cap moves up under the deepest ancestor allowed, and keeps its name.
    assert applied.chains["F"] == ("Root", "A", "B", "F")
    assert applied.chains["D"] == ("Root", "A", "B", "D")
    assert applied.chains["C"] == ("Root", "A", "B", "C")
    # Each keyword has one path: every parent's own chain is the prefix its children carry.
    for chain in applied.chains.values():
        parent = chain[-2]
        if parent in applied.chains:
            assert applied.chains[parent] == chain[:-1]


def test_apply_groups_files_a_tree_under_its_root_category_only() -> None:
    """A category given to a middle keyword would contradict the chain of its own parent."""
    applied = _apply_groups(
        [
            KeywordGroup(preferred="Bird"),
            KeywordGroup(preferred="Osprey", parent="Bird", category="Places"),
        ],
        ["Bird", "Osprey"],
        ["Places"],
    )
    assert "Bird" not in applied.chains
    assert applied.chains["Osprey"] == ("Bird", "Osprey")


def test_apply_groups_moves_a_parent_onto_the_keyword_that_kept_it() -> None:
    """A parent folded into another keyword resolves to the one that kept it, not to nothing."""
    applied = _apply_groups(
        [
            KeywordGroup(preferred="Camera", synonyms=["Digital Camera"]),
            KeywordGroup(preferred="Strap", parent="Digital Camera"),
        ],
        ["Camera", "Digital Camera", "Strap"],
        [],
    )
    assert applied.chains["Strap"] == ("Camera", "Strap")


def test_apply_groups_ignores_a_parent_the_model_invented() -> None:
    """Same rail as everywhere else: a parent must be a keyword the library really uses."""
    applied = _apply_groups(
        [KeywordGroup(preferred="Osprey", parent="Raptor")],
        ["Osprey"],
        [],
    )
    assert applied.chains == {}


def test_apply_groups_refuses_a_group_that_swallows_a_category() -> None:
    """A group claiming Person, Human, Woman and Man is not a synonym set, it is a category."""
    applied = _apply_groups(
        [KeywordGroup(preferred="People", synonyms=["Person", "Human", "Woman", "Man"])],
        ["People", "Person", "Human", "Woman", "Man"],
        [],
    )
    assert applied.aliased == {}
    assert applied.synonyms == {}
    assert applied.refused_groups == 1


def test_apply_groups_still_takes_a_synonym_set_of_a_believable_size() -> None:
    """The cap refuses the implausible, not the ordinary."""
    applied = _apply_groups(
        [KeywordGroup(preferred="Golden Hour", synonyms=["Golden Light", "Warm Light"])],
        ["Golden Hour", "Golden Light", "Warm Light"],
        [],
    )
    assert applied.synonyms == {"Golden Hour": ["Golden Light", "Warm Light"]}
    assert applied.refused_groups == 0


def test_choose_categories_refuses_a_reply_that_echoes_the_keyword_list() -> None:
    """A model ignoring "6 to 20" echoes the list; 20 of those are noise, not a tree."""
    echoed = CategoryList(categories=[f"Keyword {index}" for index in range(60)])
    with patch("photo_tagger.vocabulary.organize._request", return_value=echoed):
        assert choose_categories(_stub_model(), ["Bird"]) == []


def _ask_for_categories(*answers: list[str] | None) -> tuple[list[str], list[str]]:
    """Choose categories for forty keywords; return them, and the prompts that were sent."""
    prompts: list[str] = []
    replies = iter(answers)

    def answer(_model: object, _kind: type, _system: str, prompt: str, **_k: object) -> object:
        prompts.append(prompt)
        reply = next(replies)
        return None if reply is None else CategoryList(categories=reply)

    with patch("photo_tagger.vocabulary.organize._request", side_effect=answer):
        return choose_categories(_stub_model(), _FORTY_KEYWORDS), prompts


_FORTY_KEYWORDS = [f"Keyword{chr(ord('A') + n // 26)}{chr(ord('a') + n % 26)}" for n in range(40)]


@pytest.mark.parametrize(
    "echo",
    [
        _FORTY_KEYWORDS,  # the whole list, which is not over twice the limit
        [name.upper() for name in _FORTY_KEYWORDS[5:35]],  # retyped, and 30 of the 40
        [f"Invented {chr(ord('A') + n // 26)}{chr(ord('a') + n % 26)}" for n in range(41)],
    ],
)
def test_an_answer_that_ignored_the_count_is_asked_again(echo: list[str]) -> None:
    """Qwen3-VL named all 40 keywords, and the first 20 of them passed for categories."""
    categories, prompts = _ask_for_categories(echo, ["Animal", "Nature"])
    assert categories == ["Animal", "Nature"]
    first, second = prompts
    assert "Do not answer with the keywords" not in first
    assert "Do not answer with the keywords themselves, such as KeywordAa" in second


@pytest.mark.parametrize("second", [_FORTY_KEYWORDS, None])
def test_a_second_answer_that_is_no_use_leaves_no_categories(second: list[str] | None) -> None:
    """One more request, not a loop: the pass then goes on without categories."""
    categories, prompts = _ask_for_categories(_FORTY_KEYWORDS, second)
    assert categories == []
    assert len(prompts) == 2  # noqa: PLR2004 - the first try and one more


@pytest.mark.parametrize(
    "answer",
    [
        # An organized catalog: every photo counts for its root, so the roots are the top keywords.
        _FORTY_KEYWORDS[:_MAX_CATEGORIES],
        _FORTY_KEYWORDS[:29],  # the same, with more roots than the limit
    ],
)
def test_categories_that_are_also_keywords_are_kept(answer: list[str]) -> None:
    """A category may be one of the keywords ("Bird"), so that alone is no echo."""
    categories, prompts = _ask_for_categories(answer)
    assert categories == answer[:_MAX_CATEGORIES]
    assert len(prompts) == 1


def test_a_second_request_out_of_tokens_does_not_end_the_run() -> None:
    """The model answered once, so one odd chunk after it is not yet a model that only thinks."""
    policy = _RequestPolicy()
    replies = iter([CategoryList(categories=_FORTY_KEYWORDS), None])

    def answer(*_args: object, policy: _RequestPolicy, **_kwargs: object) -> object:
        if (reply := next(replies)) is None:
            policy.out_of_tokens += 1
        return reply

    with patch("photo_tagger.vocabulary.organize._request", side_effect=answer):
        assert choose_categories(_stub_model(), _FORTY_KEYWORDS, policy=policy) == []
    assert policy.out_of_tokens == 0


def test_choose_categories_keeps_a_reply_that_merely_runs_over() -> None:
    """A few too many is a long answer, not a broken one: it is trimmed, not thrown away."""
    over = CategoryList(categories=[f"Category {index}" for index in range(25)])
    with patch("photo_tagger.vocabulary.organize._request", return_value=over):
        categories = choose_categories(_stub_model(), ["Bird"])
    assert len(categories) == _MAX_CATEGORIES


def test_request_asks_for_no_reasoning() -> None:
    """Grouping words is recall, not deduction, and deliberation costs minutes per chunk."""
    agent = MagicMock()
    agent.run_sync.return_value = MagicMock(output=CategoryList(categories=["Animal"]))

    with patch("photo_tagger.vocabulary.organize.Agent", return_value=agent):
        _request(_stub_model(), CategoryList, "system", "prompt")

    assert agent.run_sync.call_args.kwargs["model_settings"]["openai_reasoning_effort"] == "none"


@pytest.mark.parametrize(
    "message",
    [
        "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
        "Unsupported value: 'reasoning_effort' does not support 'none' with this model.",
    ],
)
def test_a_model_that_refuses_the_reasoning_setting_is_asked_without_it(message: str) -> None:
    """OpenAI refuses it for gpt-4o and o3: every request failed, and so did the command."""
    agent = MagicMock()
    agent.run_sync.side_effect = [
        ModelHTTPError(400, "gpt-4o", {"message": message, "param": "reasoning_effort"}),
        MagicMock(output=CategoryList(categories=["Lighting"])),
        MagicMock(output=OrganizedChunk(groups=[KeywordGroup(preferred="Golden Hour")])),
    ]
    with _no_provider(), patch("photo_tagger.vocabulary.organize.Agent", return_value=agent):
        _, stats = organize(
            _result("Golden Hour"),
            provider_name="openai",
            model_name="gpt-4o",
            api_base_url=None,
            api_key=None,
        )

    assert stats.categories == ["Lighting"]
    settings = [call.kwargs["model_settings"] for call in agent.run_sync.call_args_list]
    assert ["openai_reasoning_effort" in sent for sent in settings] == [True, False, False]


def test_the_setting_a_model_refused_is_not_sent_with_the_correction() -> None:
    """The second request for categories had kept the setting from before it was refused."""
    agent = MagicMock()
    agent.run_sync.side_effect = [
        ModelHTTPError(400, "gpt-4o", {"message": "no", "param": "reasoning_effort"}),
        MagicMock(output=CategoryList(categories=_FORTY_KEYWORDS)),
        MagicMock(output=CategoryList(categories=["Lighting"])),
    ]
    with patch("photo_tagger.vocabulary.organize.Agent", return_value=agent):
        assert choose_categories(_stub_model(), _FORTY_KEYWORDS) == ["Lighting"]

    settings = [call.kwargs["model_settings"] for call in agent.run_sync.call_args_list]
    assert ["openai_reasoning_effort" in sent for sent in settings] == [True, False, False]


@pytest.mark.parametrize(
    ("status", "body"),
    [(400, {"message": "context length exceeded"}), (500, {"message": "reasoning parser died"})],
)
def test_another_refused_request_is_not_sent_again(status: int, body: object) -> None:
    """Only the setting is a reason to ask again: any other error would come back the same."""
    agent = MagicMock()
    agent.run_sync.side_effect = ModelHTTPError(status, "m", body)

    with patch("photo_tagger.vocabulary.organize.Agent", return_value=agent):
        assert _request(_stub_model(), CategoryList, "system", "prompt") is None
    assert agent.run_sync.call_count == 1


def test_keywords_resolve_an_exact_spelling_before_a_loose_one() -> None:
    """Two kept terms that share a loose key ("Cat", "Cats") each resolve to themselves."""
    known = _Keywords.of(["Cat", "Cats"], fold_plurals=True)
    assert known.resolve("cats") == "Cats"
    assert known.resolve("Cat") == "Cat"
    assert known.resolve("CAT!") == "Cat"


def test_organize_forwards_the_retry_count_to_every_request() -> None:
    """--retries reaches the category call and each chunk call, not a fixed default."""
    groups = [KeywordGroup(preferred="Golden Hour", category="Lighting")]
    with _no_provider(), _fake_replies(["Lighting"], groups) as request:
        organize(
            _result("Golden Hour"),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
            retries=5,
        )

    assert [call.kwargs["policy"].retries for call in request.call_args_list] == [5, 5]


def test_organize_forwards_the_timeout_to_every_request() -> None:
    """--organize-timeout reaches the category call and each chunk call."""
    agent = MagicMock()
    agent.run_sync.side_effect = [
        MagicMock(output=CategoryList(categories=["Lighting"])),
        MagicMock(output=OrganizedChunk(groups=[KeywordGroup(preferred="Golden Hour")])),
    ]
    with _no_provider(), patch("photo_tagger.vocabulary.organize.Agent", return_value=agent):
        organize(
            _result("Golden Hour"),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
            timeout_seconds=42.0,
        )

    sent = [call.kwargs["model_settings"]["timeout"] for call in agent.run_sync.call_args_list]
    assert sent == [42.0, 42.0]


def test_a_model_that_only_thinks_is_named_as_the_cause() -> None:
    """
    A thinking model spent its whole budget on each request (issue #22).

    The run said only that every request failed, and a longer timeout could never help. Each request
    takes minutes, so the run stops after two instead of sending the other chunks.
    """
    calls: list[int] = []

    def think(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        calls.append(1)
        return ModelResponse(
            parts=[ThinkingPart("Hmm, is a buzzard a bird?")],
            finish_reason="length",
        )

    with (
        patch(
            "photo_tagger.vocabulary.organize.build_chat_model",
            return_value=FunctionModel(think),
        ),
        patch("photo_tagger.vocabulary.organize.client_of_model"),
        patch("photo_tagger.vocabulary.organize.close_on_current_loop"),
        pytest.raises(ProviderError, match=r"thinking model.*repeated itself.*instruct version"),
    ):
        organize(
            _result(*(f"Keyword {n}" for n in range(300))),
            provider_name="ollama",
            model_name="qwen3-vl:30b-a3b-thinking",
            api_base_url=None,
            api_key=None,
        )

    assert len(calls) == 2  # noqa: PLR2004 - the categories and the first of five chunks


def test_each_organize_worker_thread_gets_its_own_chat_model() -> None:
    """
    One chat model shared by worker threads fails across their event loops.

    That is the --workers bug of the tagging pipeline; the organizer had the same pool.
    """
    seen: dict[int, set[int]] = {}
    lock = threading.Lock()

    def record(model: object, *_args: object, **_kwargs: object) -> OrganizedChunk:
        with lock:
            seen.setdefault(threading.get_ident(), set()).add(id(model))
        time.sleep(0.01)  # let every worker take a chunk
        return OrganizedChunk(groups=[])

    terms = [f"Term{i:03d}" for i in range(240)]  # four chunks of 60
    with (
        patch(
            "photo_tagger.vocabulary.organize.build_chat_model",
            side_effect=lambda *_a, **_k: object(),
        ),
        patch("photo_tagger.vocabulary.organize.choose_categories", return_value=[]),
        patch("photo_tagger.vocabulary.organize._organize_chunk", side_effect=record),
    ):
        organize(
            _result(*terms),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
            workers=4,
        )
    models_by_thread = list(seen.values())
    assert all(len(models) == 1 for models in models_by_thread)
    all_models = set().union(*models_by_thread)
    assert len(all_models) == len(models_by_thread)


def test_one_worker_builds_and_checks_one_model() -> None:
    """A pool of one ran on its own thread, so it built (and checked) a second model and client."""
    terms = [f"Term{i:03d}" for i in range(120)]  # two chunks
    with (
        patch(
            "photo_tagger.vocabulary.organize.build_chat_model",
            side_effect=lambda *_a, **_k: object(),
        ) as build,
        patch("photo_tagger.vocabulary.organize.choose_categories", return_value=[]),
        patch(
            "photo_tagger.vocabulary.organize._organize_chunk",
            return_value=OrganizedChunk(groups=[]),
        ),
    ):
        organize(
            _result(*terms),
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
            workers=1,
        )
    assert build.call_count == 1


def test_an_interrupted_category_pick_still_closes_the_client() -> None:
    """The pick ran before the try, so Ctrl+C there left the model's client open."""
    model = object()
    catalog = _result("Bird")
    with (
        patch("photo_tagger.vocabulary.organize.build_chat_model", return_value=model),
        patch(
            "photo_tagger.vocabulary.organize.choose_categories",
            side_effect=KeyboardInterrupt,
        ),
        patch("photo_tagger.vocabulary.organize.client_of_model", return_value="client") as client,
        patch("photo_tagger.vocabulary.organize.close_on_current_loop") as close,
        pytest.raises(KeyboardInterrupt),
    ):
        organize(
            catalog,
            provider_name="lmstudio",
            model_name="test-model",
            api_base_url=None,
            api_key=None,
        )
    client.assert_called_with(model)
    close.assert_called_once_with("client")


def test_a_category_of_punctuation_alone_is_no_category() -> None:
    """A name of dashes alone has no key, yet it was kept as a category."""
    reply = CategoryList(categories=["---", "Animal"])
    with patch("photo_tagger.vocabulary.organize._request", return_value=reply):
        assert choose_categories(_stub_model(), ["Bird"]) == ["Animal"]


def test_a_category_spelled_like_the_root_in_another_case_is_not_added_again() -> None:
    """Compared by exact case, it filed Bird as animal|Animal|Bird."""
    chain = _build_chain("Bird", {"Bird": "Animal"}, {"Animal": "animal"})

    assert chain == ("Animal", "Bird")

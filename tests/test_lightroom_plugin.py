"""
Tests for the Lightroom Classic plugin as a whole.

``tests/data/lightroom_sdk.lua`` stands in for the Lightroom SDK, and a shell script for the
command. Only Lightroom itself can show that the real SDK agrees with the stand-in.
"""

import json
import shlex
import sys
from pathlib import Path

import pytest
from lightroom_helpers import (
    PLUGIN,
    FakeLightroom,
    LuaValue,
    answer,
    lua_runtime,
    to_python,
)
from lupa import lua51

from photo_tagger.telemetry.state import FIRST_RUN_NOTICE


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the plugin runs on macOS only")


@pytest.fixture
def lightroom(tmp_path: Path) -> FakeLightroom:
    """Return the plugin in a fake Lightroom."""
    return FakeLightroom(tmp_path)


def test_tagging_fills_the_catalog(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """Answers land on the photo and its virtual copies, and a text that was there stays."""
    lightroom.sdk.addKeyword("duck", lightroom.sdk.addKeyword("animal"))
    photo = lightroom.select("a.jpg")
    titled, captioned = lightroom.select("a.jpg", "Mine"), lightroom.select("a.jpg", "", "My words")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.run()

    assert (photo.title, photo.caption) == ("Duck on a Lake", "A duck swims.")
    assert (titled.title, titled.caption) == ("Mine", "A duck swims.")
    assert (captioned.title, captioned.caption) == ("Duck on a Lake", "My words")
    # The catalog's own keywords are used, not a second "Animal" or "Duck".
    assert to_python(photo.keywordPaths(photo)) == ["animal|duck", "Sunset"]
    assert lightroom.sdk.dialogTitle == "Tag 3 photos"
    assert lightroom.sdk.progress == "1 of 1"
    assert list(lightroom.sdk.bezels.values()) == ["Photo Tagger tagged 3 of 3"]
    assert lightroom.sdk.deleted == str(tmp_path / "temp" / "photo-tagger-lightroom")


def test_a_keyword_the_photo_has_elsewhere_is_not_added(
    lightroom: FakeLightroom,
    tmp_path: Path,
) -> None:
    """A curated tree does not get a second Duck at its top, as photo-tagger itself avoids too."""
    photo = lightroom.select("a.jpg")
    place = lightroom.sdk.addKeyword("Wildlife")
    photo.keywords[1] = lightroom.sdk.addKeyword("Duck", place)
    found = answer(
        tmp_path / "a.jpg",
        written_keywords=["wildlife", "Animal", "Duck", "Lake"],
        hierarchical_keywords=["Animal|Duck"],
    )
    lightroom.install_answers(found)
    lightroom.run()
    assert to_python(photo.keywordPaths(photo)) == ["Wildlife|Duck", "Lake"]


def test_the_choices_of_the_dialog_count(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """The user can replace a title, leave captions alone, and add no keywords."""
    photo = lightroom.select("a.jpg", title="Mine")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.sdk.choices = lightroom.lua.table(
        titleMode="replace",
        captionMode="never",
        addKeywords=False,
        hint="Ana's pond",
    )
    program = lightroom.root / "photo-tagger"
    script = program.read_text(encoding="utf-8")
    lightroom.install(f"printf '%s\\n' \"$@\" >'{tmp_path}/arguments'\n{script}")
    lightroom.run()
    assert "--hint=Ana's pond" in (tmp_path / "arguments").read_text(encoding="utf-8")
    assert (photo.title, photo.caption) == ("Duck on a Lake", "")
    assert not list(photo.keywords.values())


def test_a_canceled_dialog_saves_nothing(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """Trying Replace and then Cancel must not make the next run replace titles."""
    lightroom.select("a.jpg")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.sdk.choices = lightroom.lua.table(titleMode="replace", hint="Ana's wedding")
    lightroom.sdk.dialog = "cancel"
    lightroom.run()
    assert lightroom.sdk.prefs.titleMode == "empty"
    assert not list(lightroom.sdk.undo.values())

    lightroom.sdk.dialog = "ok"
    lightroom.run()
    assert lightroom.sdk.prefs.titleMode == "replace"
    # A hint about these photos is wrong for the next ones.
    assert lightroom.sdk.prefs.hint is None


def test_a_failed_photo_is_reported(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """The other photos are tagged, and the dialog says why one was not."""
    good, bad = lightroom.select("a.jpg"), lightroom.select("b.jpg")
    failed = answer(tmp_path / "b.jpg", status="failed", title=None, error="timed out")
    lightroom.install_answers(answer(tmp_path / "a.jpg"), failed, status=1)
    lightroom.run()

    assert (good.title, bad.title) == ("Duck on a Lake", "")
    assert "tagged 1 of 2" in lightroom.message
    assert "b.jpg: timed out" in lightroom.message


def test_a_run_that_never_started_shows_its_error(lightroom: FakeLightroom) -> None:
    """With no answers at all, the user sees what photo-tagger said."""
    lightroom.select("a.jpg")
    lightroom.install_answers(status=1, log="cannot reach the model server\n")
    lightroom.run()
    assert "cannot reach the model server" in lightroom.message
    assert not list(lightroom.sdk.undo.values())


def test_a_run_that_failed_without_a_word_is_explained(lightroom: FakeLightroom) -> None:
    """The dialog must not be empty."""
    lightroom.select("a.jpg")
    lightroom.install_answers(status=1)
    lightroom.run()
    assert "photo-tagger stopped and gave no reason." in lightroom.message


def test_a_long_list_of_problems_is_cut(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """A dead server fails every photo, and a dialog has only so much room."""
    names = [f"{number}.jpg" for number in range(7)]
    for name in names:
        lightroom.select(name)
    failed = [answer(tmp_path / name, status="failed", error="") for name in names]
    lightroom.install_answers(*failed, status=1)
    lightroom.run()
    assert lightroom.message.count(".jpg: failed") == 5  # noqa: PLR2004
    assert "And 2 more." in lightroom.message


def test_a_missing_file_is_counted(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """A photo on a drive that is not connected is named in the report, and not sent."""
    lightroom.select("a.jpg")
    lightroom.sdk.addPhoto("/Volumes/away/b.jpg", "", "")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.run()
    assert "tagged 1 of 2" in lightroom.message
    assert "Files not found (offline or moved): 1." in lightroom.message


def test_a_photo_deleted_during_the_run_does_not_cost_its_batch(
    lightroom: FakeLightroom,
    tmp_path: Path,
) -> None:
    """The command refuses a run that names a missing file, and hours can pass until a batch."""
    lightroom.select("a.jpg")
    kept, gone = lightroom.select("kept.mov"), lightroom.select("gone.mov")
    line = shlex.quote(json.dumps(answer(tmp_path / "kept.mov")))
    lightroom.install(
        'case "$*" in\n'
        f"*a.jpg*) rm '{tmp_path}/gone.mov';;\n"
        "*gone.mov*) echo 'does not exist' >&2; exit 2;;\n"
        f"*) printf '%s\\n' {line};;\nesac",
    )
    lightroom.run()
    assert (kept.title, gone.title) == ("Duck on a Lake", "")
    assert "offline or moved): 1." in lightroom.message


def test_a_photo_removed_meanwhile_does_not_cost_the_others(
    lightroom: FakeLightroom,
    tmp_path: Path,
) -> None:
    """An error rolls back all writes of a gate, and the user keeps working during a run."""
    names = [f"{number}.jpg" for number in range(5)]
    photos = [lightroom.select(name) for name in names]
    photos[2].removed = True
    lightroom.install_answers(*(answer(tmp_path / name) for name in names))
    lightroom.run()
    assert [photo.title for photo in photos].count("Duck on a Lake") == 4  # noqa: PLR2004
    assert [len(photo.keywords) for photo in photos] == [2, 2, 0, 2, 2]
    assert "tagged 4 of 5" in lightroom.message
    assert "no longer in the catalog" in lightroom.message


def test_a_refused_keyword_costs_only_itself(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """The photo still gets its title and its other keywords, and the user hears of the problem."""
    photo = lightroom.select("a.jpg")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.sdk.refusedKeyword = "Animal"
    lightroom.run()
    assert photo.title == "Duck on a Lake"
    # Without its parent, Duck would land at the top level.
    assert to_python(photo.keywordPaths(photo)) == ["Sunset"]
    assert "tagged 1 of 1" in lightroom.message
    assert "refused keyword" in lightroom.message


def test_a_photo_behind_a_symlink_is_tagged(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """The command answers with the real path, and Lightroom knows the link."""
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.jpg").touch()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    photo = lightroom.sdk.addPhoto(str(tmp_path / "link" / "a.jpg"), "", "")
    lightroom.install_answers(answer((tmp_path / "real" / "a.jpg").resolve()))
    lightroom.run()
    assert photo.title == "Duck on a Lake"


def test_a_refused_video_does_not_cost_the_photos(
    lightroom: FakeLightroom,
    tmp_path: Path,
) -> None:
    """Videos run apart, because photo-tagger without the video extra refuses the whole run."""
    video, photo = lightroom.select("clip.mov"), lightroom.select("a.jpg")
    line = shlex.quote(json.dumps(answer(tmp_path / "a.jpg")))
    lightroom.install(
        'case "$*" in\n'
        "*clip.mov*) echo 'install the video extra' >&2; exit 1;;\n"
        f"*) printf '%s\\n' {line};;\nesac",
    )
    lightroom.run()
    assert (photo.title, video.title) == ("Duck on a Lake", "")
    assert "install the video extra" in lightroom.message


def test_a_long_selection_is_written_in_parts(lightroom: FakeLightroom) -> None:
    """A crash in the second part must not cost the answers of the first."""
    for number in range(501):
        lightroom.select(f"{number}.jpg")
    line = json.dumps(answer(Path("%s"), written_keywords=[], hierarchical_keywords=[]))
    # The second part has one photo, and fails.
    lightroom.install(
        'case "$*" in\n*/500.jpg*) echo broken >&2; exit 1;;\nesac\n'
        'while [ "$1" != -i ]; do shift; done; shift\n'
        f'printf {shlex.quote(line + chr(92) + "n")} "$@"',
    )
    lightroom.run()
    assert "tagged 500 of 501" in lightroom.message
    assert "broken" in lightroom.message


def test_a_cancel_stops_the_run_and_keeps_its_answers(
    lightroom: FakeLightroom,
    tmp_path: Path,
) -> None:
    """Cancel signals photo-tagger, harder each time, and finished answers are still written."""
    photo, video = lightroom.select("a.jpg"), lightroom.select("later.mov")
    lightroom.install_answers(answer(tmp_path / "a.jpg"), status=130)
    lightroom.sdk.signalsToStop = 3
    lightroom.run()
    signals = to_python(lightroom.sdk.signals)
    assert [sent["signal"] for sent in signals] == ["INT", "TERM", "KILL"]
    # The photos in flight get time to finish, and nothing but the run itself is signaled.
    first, second, third = (sent["at"] for sent in signals)
    assert (second - first, third - second) == (90, 10)
    pid = tmp_path / "temp" / "photo-tagger-lightroom" / "1" / "pid"
    assert {sent["pid"] for sent in signals} == {pid.read_text(encoding="utf-8").strip()}
    # The batch with the video does not start.
    assert lightroom.sdk.runs == 1
    assert (photo.title, video.title) == ("Duck on a Lake", "")
    assert list(lightroom.sdk.bezels.values()) == ["Photo Tagger tagged 1 of 2"]


def test_a_busy_catalog_can_be_tried_again(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """A long import must not cost the answers."""
    photo = lightroom.select("a.jpg")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.sdk.busy = 2
    lightroom.run()
    assert photo.title == "Duck on a Lake"


def test_discarded_tags_end_the_run(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """The user can give up on a busy catalog, and hears that nothing was saved."""
    lightroom.select("a.jpg")
    lightroom.select("later.mov")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.sdk.busy, lightroom.sdk.confirm = 1, "cancel"
    lightroom.run()
    assert "tagged 0 of 2" in lightroom.message
    assert "not saved" in lightroom.message
    assert lightroom.sdk.runs == 1


def test_the_telemetry_notice_reaches_the_user(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """The command prints it once, to a log that nobody reads."""
    lightroom.select("a.jpg")
    lightroom.install_answers(answer(tmp_path / "a.jpg"), log=f"{FIRST_RUN_NOTICE}\n")
    lightroom.run()
    assert FIRST_RUN_NOTICE in lightroom.message


@pytest.mark.parametrize("log", ["", "Unused Tokens: ['b.jpg'].\n"])
def test_an_old_photo_tagger_is_named(lightroom: FakeLightroom, tmp_path: Path, log: str) -> None:
    """
    One too old gives no hierarchy, or takes no second path.

    Nothing is written.
    """
    photo = lightroom.select("a.jpg")
    old = answer(tmp_path / "a.jpg")
    del old["hierarchical_keywords"]
    lightroom.install_answers(*([] if log else [old]), log=log)
    with pytest.raises(lua51.LuaError, match=r"<AgErrorText>.*Update photo-tagger"):
        lightroom.run()
    assert photo.title == ""


def test_a_missing_program_is_explained(lightroom: FakeLightroom) -> None:
    """The user learns where to choose it."""
    lightroom.select("a.jpg")
    lightroom.run()
    assert "Plug-in Manager" in lightroom.message


def test_no_selection_is_not_the_whole_filmstrip(lightroom: FakeLightroom, tmp_path: Path) -> None:
    """Lightroom offers every photo of the view when none is selected."""
    photo = lightroom.select("a.jpg")
    lightroom.install_answers(answer(tmp_path / "a.jpg"))
    lightroom.sdk.nothingSelected = True
    lightroom.run()
    assert "Select the photos" in lightroom.message
    assert photo.title == ""


def test_the_menu_item_runs_with_any_selection() -> None:
    """With photosSelected, it is gray when only videos are selected."""
    info = lua_runtime().execute((PLUGIN / "Info.lua").read_text(encoding="utf-8"))
    (item,) = info.LrLibraryMenuItems.values()
    assert (PLUGIN / item.file).is_file()
    assert item.enabledWhen == "anythingSelected"


def test_the_program_can_be_chosen_in_the_plugin_manager(lightroom: FakeLightroom) -> None:
    """The section shows whether a program was found, and the button changes it."""
    lightroom.install("")
    program = lightroom.sdk.prefs.program
    lightroom.sdk.prefs.program = ""

    def section() -> LuaValue:
        provider = lightroom.run(lightroom.run("Info.lua").LrPluginInfoProvider)
        view = lightroom.lua.eval('import("LrView").osFactory()')
        return provider.sectionsForTopOfDialog(view)[1]

    row, found = section()[1], section()[2]
    assert section().bind_to_object.program == ""
    assert row[2].value == "program"
    assert found.title == "Found now: nothing"
    lightroom.sdk.chosenFile = program
    row[3].action()
    assert section()[2].title == f"Found now: {program}"

"""Tests for the window's Qt-free video logic: previews, scan types, cache keys, and notes."""

import shutil
import tomllib
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from photo_tagger.cache import build_cache_namespace, build_video_cache_namespace
from photo_tagger.config import DEFAULT_VIDEO_EXTENSIONS
from photo_tagger.gui_state.files import live_photo_candidates, takes_videos, with_videos
from photo_tagger.gui_state.items import PhotoItem
from photo_tagger.gui_state.previews import preview_jpeg
from photo_tagger.gui_state.runs import (
    GenerateOptions,
    cache_namespace,
    video_cache_namespace,
    video_sidecar_note,
)
from photo_tagger.gui_state.saving import SaveOptions, photo_item_to_report_row
from photo_tagger.gui_state.settings_file import GuiConfigValues, config_toml_text
from photo_tagger.gui_state.usage import WindowFacts, window_settings


_CLIP = Path(__file__).parent / "data" / "video" / "landscape.mp4"
_THUMB = 64
_PANE = 300


def _size(data: bytes) -> tuple[int, int]:
    return Image.open(BytesIO(data)).size


def test_a_photo_preview_is_the_photo(tmp_path: Path) -> None:
    """No video module is involved."""
    photo = tmp_path / "IMG.jpg"
    Image.new("RGB", (200, 100), "red").save(photo)

    assert max(_size(preview_jpeg(photo, max_size=_THUMB))) == _THUMB


class TestVideoPreviews:
    """A thumbnail is one frame; the pane shows the contact sheet."""

    @pytest.fixture(autouse=True)
    def _needs_pyav(self) -> None:
        pytest.importorskip("av")

    def test_a_thumbnail_is_one_frame(self, tmp_path: Path) -> None:
        """The clip is 160x90, so a 64 px frame keeps its shape."""
        clip = tmp_path / "clip.mp4"
        shutil.copy(_CLIP, clip)

        width, height = _size(preview_jpeg(clip, max_size=_THUMB))

        assert width == _THUMB
        assert height < width

    def test_the_pane_shows_the_sheet(self, tmp_path: Path) -> None:
        """The sheet fills the pane's long side."""
        clip = tmp_path / "clip.mp4"
        shutil.copy(_CLIP, clip)

        assert max(_size(preview_jpeg(clip, max_size=_PANE, sheet_frames=4))) == _PANE


def test_include_videos_adds_the_video_types() -> None:
    """Only when the box is checked; a blank video list adds nothing."""
    assert with_videos("jpg", DEFAULT_VIDEO_EXTENSIONS, videos=False) == "jpg"
    assert with_videos("jpg", "mp4,mov", videos=True) == "jpg,mp4,mov"
    assert takes_videos("jpg,MP4")
    assert not takes_videos("jpg,cr3")


def test_the_video_cache_key_ignores_the_photo_image_settings() -> None:
    """A new JPEG size for photos must not throw the videos' answers away."""
    small = GenerateOptions(jpeg_dimensions=512)
    large = GenerateOptions(jpeg_dimensions=2048)

    assert video_cache_namespace("m", small) == video_cache_namespace("m", large)
    assert cache_namespace("m", small) != cache_namespace("m", large)
    assert video_cache_namespace("m", small) != cache_namespace("m", small)


@pytest.mark.parametrize("hint", ["", "All taken in Peru"])
def test_the_config_hint_gives_the_cache_keys_of_the_cli(hint: str) -> None:
    """The CLI hashes the prompt and the run's hint apart, so an answer of one replays in both."""
    options = GenerateOptions(user_prompt="Describe it.", run_hint=hint)

    assert cache_namespace("m", options) == build_cache_namespace(
        "m",
        base_prompt="Describe it.",
        hint=hint,
        vocabulary="",
        temperature=options.temperature,
        frequency_penalty=options.frequency_penalty,
        jpeg_dimensions=options.jpeg_dimensions,
        jpeg_quality=options.jpeg_quality,
        output_language=options.output_language,
    )
    assert video_cache_namespace("m", options) == build_video_cache_namespace(
        "m",
        base_prompt="Describe it.",
        hint=hint,
        vocabulary="",
        temperature=options.temperature,
        frequency_penalty=options.frequency_penalty,
        output_language=options.output_language,
    )


def test_thinking_turned_off_has_its_own_cache_keys_in_the_window_too() -> None:
    """An answer given with no thinking is another answer, so it must not replay as the other."""
    on, off = GenerateOptions(), GenerateOptions(thinking=False)

    assert cache_namespace("m", on) != cache_namespace("m", off)
    assert video_cache_namespace("m", on) != video_cache_namespace("m", off)


def test_the_save_note_appears_only_for_a_video_the_mode_would_write_into() -> None:
    """A sidecar mode already writes sidecars: nothing to say then."""
    clip, photo = Path("CLIP.mp4"), Path("IMG.jpg")

    assert video_sidecar_note([clip, photo], "none")
    assert video_sidecar_note([clip], "all") == ""
    assert video_sidecar_note([photo], "none") == ""


def _values(**changes: object) -> GuiConfigValues:
    values: dict[str, object] = {
        "provider_name": "lmstudio",
        "model_name": "m",
        "api_base_url": None,
        "extensions": "jpg",
        "recursive": True,
        "write_title": True,
        "write_description": True,
        "write_keywords": True,
        "preserve_keywords": True,
        "sidecar_mode": "all",
        "backup_xmp": True,
        "telemetry_enabled": False,
    }
    values.update(changes)
    return GuiConfigValues(**values)  # type: ignore[arg-type, ty:invalid-argument-type]


def test_the_box_is_saved_as_the_cli_setting() -> None:
    """[video] videos, so the CLI's tag takes videos when the window does."""
    document = tomllib.loads(config_toml_text(_values(videos=True)))

    assert document["video"]["videos"] is True


def test_telemetry_reports_the_window_video_settings() -> None:
    """The box, and the sheet settings the config file gives."""
    facts = WindowFacts(
        url="http://localhost:1234/v1",
        custom_url=False,
        api_key=False,
        cache=True,
        jpeg_dimensions=1024,
        vocabulary_terms=0,
        copyright=None,
        watch_interval=5.0,
        watch_settle=2.0,
        video_live_photos=True,
        video_frames=4,
    )

    settings = window_settings(_values(videos=True), facts)

    assert (settings.videos, settings.video_live_photos, settings.video_frames) == (True, True, 4)


def test_the_window_csv_says_photo_or_video() -> None:
    """The GUI's export fills the media column the CLI's report has."""
    video = photo_item_to_report_row(PhotoItem(path=Path("/c/CLIP.mov")), SaveOptions())
    photo = photo_item_to_report_row(PhotoItem(path=Path("/c/IMG.jpg")), SaveOptions())

    assert (video.media, photo.media) == ("video", "photo")


def test_only_the_videos_a_folder_scan_found_are_checked_for_live_photos(tmp_path: Path) -> None:
    """A clip named by hand stays; a photo is never a Live Photo clip."""
    folder = tmp_path / "card"
    folder.mkdir()
    photo, scanned, named = folder / "IMG_1.JPG", folder / "IMG_1.MOV", folder / "IMG_2.MOV"
    for path in (photo, scanned, named):
        path.write_bytes(b"x")

    assert live_photo_candidates([photo, scanned, named], [named]) == [scanned]


def test_a_path_that_cannot_be_resolved_is_compared_as_it_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A share that went away must not raise on the window's thread: the clip is still checked."""
    clip = tmp_path / "IMG_1.MOV"

    def broken(_self: Path, *, strict: bool = False) -> Path:
        raise OSError(strict)

    monkeypatch.setattr(Path, "resolve", broken)

    assert live_photo_candidates([clip], [tmp_path / "IMG_2.MOV"]) == [clip]

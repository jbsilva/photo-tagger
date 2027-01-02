"""Tests for finding the RAW+JPEG pairs of a batch."""

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from photo_tagger.metadata import FieldSources
from photo_tagger.metadata.write_plan import pairs_by_name, raws_by_photo
from photo_tagger.pipeline.pairs import EarlierPhotos, jpegs_first, raw_jpeg_pairs


_TAKEN = datetime(2026, 5, 1, 10, 30, 0)  # noqa: DTZ001 - capture times are camera-local.
_LATER = datetime(2026, 5, 1, 10, 31, 0)  # noqa: DTZ001 - capture times are camera-local.


def test_pairs_by_name_matches_a_raw_and_a_jpeg_in_one_folder() -> None:
    """The name is compared without case, so a camera's IMG.NEF and img.jpg are one shot."""
    raw, jpeg = Path("a/IMG_1.NEF"), Path("a/img_1.jpg")

    assert pairs_by_name([raw, jpeg]) == {raw: jpeg}


def test_pairs_by_name_never_pairs_a_video() -> None:
    """
    A video of the same name is no RAW: an iPhone's IMG_1.MOV is a clip, not the JPEG's twin.

    As an unknown suffix it counted as a RAW, and would have been analyzed from the JPEG's pixels.
    """
    raw, jpeg, video = Path("a/IMG_1.CR3"), Path("a/IMG_1.JPG"), Path("a/IMG_1.MOV")

    assert pairs_by_name([raw, jpeg, video]) == {raw: jpeg}
    assert raws_by_photo([jpeg, video]) == {}


def test_pairs_by_name_keeps_folders_apart() -> None:
    """Two folders can each hold an IMG_1: they are different shots."""
    assert pairs_by_name([Path("a/IMG_1.CR3"), Path("b/IMG_1.JPG")]) == {}


def test_pairs_by_name_leaves_two_jpegs_of_one_name_unpaired() -> None:
    """Which JPEG belongs to the RAW is a guess, so neither pairs with it."""
    files = [Path("a/IMG_1.CR3"), Path("a/IMG_1.jpg"), Path("a/IMG_1.jpeg")]

    assert pairs_by_name(files) == {}


def test_pairs_by_name_gives_two_raws_the_same_jpeg() -> None:
    """A CR3 and the DNG made from it both take the camera's JPEG."""
    cr3, dng, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.dng"), Path("a/IMG_1.JPG")

    assert pairs_by_name([cr3, dng, jpeg]) == {cr3: jpeg, dng: jpeg}


def test_pairs_by_name_ignores_photo_formats_that_are_not_raw() -> None:
    """A TIFF export next to the JPEG is a photo of its own, not a RAW to stand in for."""
    assert pairs_by_name([Path("a/IMG_1.tif"), Path("a/IMG_1.jpg")]) == {}


def test_raw_jpeg_pairs_keeps_a_pair_with_one_capture_time() -> None:
    """The same frame saved twice carries one capture time in both files."""
    raw, jpeg = Path("a/IMG_1.NEF"), Path("a/IMG_1.JPG")
    times = {raw: _TAKEN, jpeg: _TAKEN}

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value=times):
        assert raw_jpeg_pairs([raw, jpeg]) == {raw: jpeg}


def test_raw_jpeg_pairs_drops_a_pair_taken_at_different_times() -> None:
    """A camera's IMG_1234.CR3 and a phone's IMG_1234.JPG share a name, not a shot."""
    raw, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.JPG")
    times = {raw: _TAKEN, jpeg: _LATER}

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value=times):
        assert raw_jpeg_pairs([raw, jpeg]) == {}


def test_raw_jpeg_pairs_drops_a_pair_without_capture_times() -> None:
    """Without a time on either file, nothing shows that the two are one shot."""
    raw, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.JPG")

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value={}):
        assert raw_jpeg_pairs([raw, jpeg]) == {}


def test_raw_jpeg_pairs_reads_nothing_without_a_pair_by_name() -> None:
    """A batch with no shared names costs no ExifTool call."""
    with patch("photo_tagger.pipeline.pairs._camera_times") as read:
        assert raw_jpeg_pairs([Path("a/IMG_1.CR3"), Path("a/IMG_2.JPG")]) == {}

    read.assert_not_called()


def test_raw_jpeg_pairs_ignores_the_time_in_the_shared_sidecar() -> None:
    """IMG.xmp belongs to both files, so its time says nothing about whether they are one shot."""
    raw, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.JPG")
    sidecar_time = {"EXIF:DateTimeOriginal": "2024:06:01 10:00:00"}
    sources = {
        raw: FieldSources(image={"EXIF:DateTimeOriginal": "2024:06:01 10:00:00"}),
        jpeg: FieldSources(image={"EXIF:CreateDate": "2026:05:01 09:00:00"}, sidecar=sidecar_time),
    }

    with patch("photo_tagger.pipeline.pairs.read_field_sources", return_value=sources):
        assert raw_jpeg_pairs([raw, jpeg]) == {}


def test_raw_jpeg_pairs_reads_the_time_the_camera_wrote() -> None:
    """A JPEG without DateTimeOriginal still pairs by the CreateDate the camera wrote."""
    raw, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.JPG")
    sources = {
        raw: FieldSources(image={"EXIF:DateTimeOriginal": "2026:05:01 10:30:00"}),
        jpeg: FieldSources(image={"EXIF:CreateDate": "2026:05:01 10:30:00"}),
    }

    with patch("photo_tagger.pipeline.pairs.read_field_sources", return_value=sources):
        assert raw_jpeg_pairs([raw, jpeg]) == {raw: jpeg}


def test_jpegs_first_puts_each_raw_right_after_its_jpeg() -> None:
    """A RAW listed before its JPEG moves behind it, and every other photo keeps its place."""
    cr3, dng, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.DNG"), Path("a/IMG_1.JPG")
    other = Path("a/IMG_2.JPG")

    ordered = jpegs_first([cr3, other, dng, jpeg], {cr3: jpeg, dng: jpeg})

    assert ordered == [other, jpeg, cr3, dng]


def test_jpegs_first_keeps_the_order_without_pairs() -> None:
    """With no pairs, the order is the one the window asked for."""
    files = [Path("b.CR3"), Path("a.JPG")]

    assert jpegs_first(files, {}) == files


def test_raws_by_photo_maps_a_jpeg_to_the_first_raw_of_its_name() -> None:
    """A CR3 and the DNG made from it share the JPEG's sidecar; the first by name seeds it."""
    cr3, dng, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.DNG"), Path("a/IMG_1.JPG")

    assert raws_by_photo([jpeg, dng, cr3, Path("a/IMG_2.JPG")]) == {jpeg: cr3}


def test_raws_by_photo_finds_a_raw_that_the_run_was_not_given(tmp_path: Path) -> None:
    """The default file types leave a NEF out, and the JPEG then hid what it holds."""
    raw = tmp_path / "IMG_1.NEF"
    for name in ("IMG_1.NEF", "IMG_2.txt", "IMG_2.jpg_original", "IMG_3.MOV"):
        (tmp_path / name).touch()
    photos = [tmp_path / name for name in ("img_1.jpg", "IMG_1.jpeg", "IMG_1.HEIC")]
    others = [tmp_path / name for name in ("IMG_2.jpg", "IMG_3.jpg", "IMG_1.MOV")]

    assert raws_by_photo([*photos, *others]) == dict.fromkeys(photos, raw)


def test_raws_by_photo_prefers_the_raw_spelled_as_the_photo(tmp_path: Path) -> None:
    """On Linux, IMG.CR3 and img.CR3 are two shots, and img.jpg belongs to the second."""
    upper, lower, photo = (tmp_path / name for name in ("IMG.CR3", "img.CR3", "img.jpg"))

    assert raws_by_photo([upper, lower, photo]) == {photo: lower}


def test_raws_by_photo_takes_the_first_raw_when_none_is_spelled_as_the_photo() -> None:
    """A RAW in lower case took the place of the first by name."""
    first, second = Path("a/IMG.CR3"), Path("a/img.NEF")
    photo = Path("a/Img.jpg")

    assert raws_by_photo([second, first, photo]) == {photo: first}


def test_raws_by_photo_lists_no_folder_without_a_sidecar_to_write(tmp_path: Path) -> None:
    """A listing costs seconds on a network share, and a save into the photo has no use for it."""
    (tmp_path / "IMG.CR3").touch()
    photo = tmp_path / "IMG.jpg"

    with patch("photo_tagger.metadata.write_plan._raws_in") as listed:
        assert raws_by_photo([photo], "raw") == {}
        assert raws_by_photo([photo], "all", {".jpg": "photo"}) == {}
    listed.assert_not_called()
    assert raws_by_photo([photo], "raw", {".jpg": "both"}) == {photo: tmp_path / "IMG.CR3"}


def _earlier(*files: Path, limit: int = 100) -> EarlierPhotos:
    """Return what a watch remembers once it has an answer for each of *files*."""
    earlier = EarlierPhotos(limit=limit)
    for file in files:
        earlier.add(file)
    return earlier


def test_raw_jpeg_pairs_finds_a_partner_from_an_earlier_batch() -> None:
    """In a watch, the later file of a pair maps to the earlier one, whichever kind it is."""
    raw, jpeg = Path("a/IMG_1.NEF"), Path("a/IMG_1.JPG")
    same_time = {raw: _TAKEN, jpeg: _TAKEN}

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value=same_time):
        assert raw_jpeg_pairs([raw], earlier=_earlier(jpeg)) == {raw: jpeg}
        assert raw_jpeg_pairs([jpeg], earlier=_earlier(raw)) == {jpeg: raw}
        # A pair that came whole in an earlier batch is that batch's business.
        assert raw_jpeg_pairs([Path("a/IMG_2.JPG")], earlier=_earlier(raw, jpeg)) == {}


def test_the_file_with_the_answer_comes_before_the_jpeg_of_the_batch() -> None:
    """A RAW whose write failed comes again with its JPEG: the RAW's pixels have the answer."""
    cr3, dng, jpeg = Path("a/IMG_1.CR3"), Path("a/IMG_1.DNG"), Path("a/IMG_1.JPG")
    same_time = dict.fromkeys((cr3, dng, jpeg), _TAKEN)

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value=same_time):
        pairs = raw_jpeg_pairs([cr3, dng, jpeg], earlier=_earlier(cr3))

    assert pairs == {dng: cr3, jpeg: cr3}


def test_an_answered_file_of_another_shot_leaves_the_pair_of_the_batch() -> None:
    """The camera started its numbers again, and an old DNG has the name of today's pair."""
    old, raw, jpeg = Path("a/IMG_1.DNG"), Path("a/IMG_1.CR3"), Path("a/IMG_1.JPG")
    times = {old: _LATER, raw: _TAKEN, jpeg: _TAKEN}

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value=times):
        assert raw_jpeg_pairs([raw, jpeg], earlier=_earlier(old)) == {raw: jpeg}


@pytest.mark.parametrize(("old", "new"), [("JPG", "NEF"), ("NEF", "JPG")])
def test_a_new_shot_under_a_used_name_shares_its_answer(old: str, new: str) -> None:
    """The camera started its numbers again: the answer the name had is of the photo moved away."""
    first, second = Path(f"a/IMG_1.{new}"), Path(f"a/IMG_1.{old}")
    same_time = {first: _TAKEN, second: _TAKEN}

    with patch("photo_tagger.pipeline.pairs._camera_times", return_value=same_time):
        # *second* had the answer of the old shot; of the new one, *first* came and got it.
        assert raw_jpeg_pairs([second], earlier=_earlier(second, first)) == {second: first}


@pytest.mark.parametrize("other", ["MOV", "HEIC", "PNG"])
def test_a_file_that_never_pairs_hides_no_answer(other: str) -> None:
    """The clip of a Live Photo came between the JPEG and the RAW, with an answer of its own."""
    raw, jpeg = Path("a/IMG_1.DNG"), Path("a/IMG_1.JPG")
    earlier = _earlier(jpeg, Path(f"a/IMG_1.{other}"))

    with patch(
        "photo_tagger.pipeline.pairs._camera_times",
        return_value={raw: _TAKEN, jpeg: _TAKEN},
    ):
        assert raw_jpeg_pairs([raw], earlier=earlier) == {raw: jpeg}


def test_a_jpeg_never_takes_the_answer_of_another_jpeg() -> None:
    """The second one may be a crop or an edited copy, and both have the time of the shot."""
    first, second = Path("a/IMG_1.jpg"), Path("a/IMG_1.jpeg")

    with patch("photo_tagger.pipeline.pairs._camera_times") as read:
        assert raw_jpeg_pairs([second], earlier=_earlier(first)) == {}

    read.assert_not_called()


def test_earlier_photos_forget_the_oldest() -> None:
    """A watch that runs for days remembers no more than its limit, the latest files."""
    first, second, third = (Path(f"a/IMG_{n}.JPG") for n in range(3))

    assert _earlier(first, second, first, third, limit=2).snapshot() == (first, third)

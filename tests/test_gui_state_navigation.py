"""Tests for the folder tree, the open place, and the Back and Forward history."""

from pathlib import Path, PureWindowsPath

from photo_tagger.gui_state.navigation import (
    FolderNode,
    Location,
    NavigationHistory,
    build_tree,
    flat_labels,
    location_crumb,
    navigation_shortcuts,
    paths_under,
    photo_root,
)


def test_build_tree_groups_files_under_their_folder() -> None:
    """A single folder of files becomes one top node labelled with its absolute path."""
    forest = build_tree([Path("/photos/a.jpg"), Path("/photos/b.jpg")])
    assert len(forest) == 1
    assert forest[0].path == Path("/photos")
    # str(Path(...)) rather than a literal: Windows renders the same path with backslashes.
    assert forest[0].label == str(Path("/photos"))
    assert forest[0].files == [Path("/photos/a.jpg"), Path("/photos/b.jpg")]
    assert forest[0].folders == []


def test_build_tree_nests_subfolders_under_parent() -> None:
    """Subfolders nest under the parent folder with a relative label."""
    forest = build_tree([Path("/p/a.jpg"), Path("/p/sub/b.jpg")])
    assert len(forest) == 1
    top = forest[0]
    assert top.label == str(Path("/p"))
    assert top.files == [Path("/p/a.jpg")]
    assert [f.label for f in top.folders] == ["sub"]
    assert top.folders[0].files == [Path("/p/sub/b.jpg")]


def test_build_tree_collapses_single_child_chains() -> None:
    """A chain of single, file-less folders collapses into one labelled node."""
    forest = build_tree([Path("/p/x/y/b.jpg")])
    assert len(forest) == 1
    assert forest[0].label == str(Path("/p/x/y"))
    assert forest[0].files == [Path("/p/x/y/b.jpg")]


def test_build_tree_keeps_a_branching_single_root_together() -> None:
    """A folder whose subfolders each hold files stays one top node with both children."""
    forest = build_tree([Path("/p/a/x.jpg"), Path("/p/b/y.jpg")])
    assert len(forest) == 1
    assert forest[0].label == str(Path("/p"))
    assert sorted(f.label for f in forest[0].folders) == ["a", "b"]


def test_build_tree_splits_disjoint_roots() -> None:
    """Files under unrelated roots become separate top-level nodes (no '/' wrapper)."""
    forest = build_tree([Path("/r1/x.jpg"), Path("/r2/y.jpg")])
    assert sorted(node.label for node in forest) == [str(Path("/r1")), str(Path("/r2"))]


def test_build_tree_empty() -> None:
    """No paths yields no nodes."""
    assert build_tree([]) == []


def test_paths_under_filters_by_folder() -> None:
    """paths_under keeps only the paths beneath a folder, preserving order."""
    paths = [Path("/a/1.jpg"), Path("/b/2.jpg"), Path("/a/sub/3.jpg")]
    assert paths_under(paths, Path("/a")) == [Path("/a/1.jpg"), Path("/a/sub/3.jpg")]
    assert paths_under(paths, Path("/b")) == [Path("/b/2.jpg")]


def _photo_at(name: str, folder: str = "/shoot") -> Location:
    """Build a photo location, the thing the detail pane shows."""
    return Location(path=Path(folder) / name, is_dir=False)


def _folder_at(path: str) -> Location:
    """Build a folder location, the thing the thumbnail grid shows."""
    return Location(path=Path(path), is_dir=True)


def test_history_starts_empty() -> None:
    """A fresh history has nowhere to go and nothing open."""
    history = NavigationHistory()
    assert history.current is None
    assert history.peek_back() is None
    assert history.peek_forward() is None
    assert history.back() is None
    assert history.forward() is None


def test_history_back_returns_to_the_grid_a_photo_was_opened_from() -> None:
    """The folder grid -> photo -> Back round trip, which is what the arrows are for."""
    history = NavigationHistory()
    grid = _folder_at("/shoot")
    history.visit(grid)
    history.visit(_photo_at("a.jpg"))

    assert history.peek_back() == grid
    assert history.back() == grid
    assert history.current == grid


def test_history_walks_a_trail_of_photos_both_ways() -> None:
    """Back retraces photo by photo, and Forward replays the steps it undid."""
    history = NavigationHistory()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        history.visit(_photo_at(name))

    assert history.back() == _photo_at("b.jpg")
    assert history.back() == _photo_at("a.jpg")
    assert history.back() is None  # nothing before the first photo
    assert history.forward() == _photo_at("b.jpg")
    assert history.forward() == _photo_at("c.jpg")
    assert history.forward() is None


def test_history_visiting_after_going_back_drops_the_forward_trail() -> None:
    """Browsing on from a place stepped back to ends the forward trail there."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.visit(_photo_at("b.jpg"))
    history.back()

    history.visit(_photo_at("c.jpg"))

    assert history.peek_forward() is None
    assert history.back() == _photo_at("a.jpg")


def test_history_ignores_revisiting_the_open_place() -> None:
    """Re-recording the place already shown is a no-op, so Back never lands on it twice."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.visit(_photo_at("b.jpg"))

    history.visit(_photo_at("b.jpg"))

    assert history.peek_back() == _photo_at("a.jpg")
    assert history.back() == _photo_at("a.jpg")


def test_history_leave_makes_back_return_to_the_place_just_closed() -> None:
    """Emptying the pane keeps the place in the trail, so Back reopens it."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))

    history.leave()

    assert history.current is None
    assert history.back() == _photo_at("a.jpg")


def test_history_leave_on_an_empty_pane_changes_nothing() -> None:
    """Leaving twice must not stack the same place onto the trail."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.leave()
    history.leave()

    assert history.back() == _photo_at("a.jpg")
    assert history.back() is None


def test_history_prune_forgets_places_that_left_the_list() -> None:
    """A removed photo is dropped from both trails, so Back skips over it."""
    history = NavigationHistory()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        history.visit(_photo_at(name))
    history.back()  # b.jpg open, c.jpg ahead

    history.prune(lambda location: location.path.name != "c.jpg")

    assert history.current == _photo_at("b.jpg")
    assert history.peek_forward() is None
    assert history.back() == _photo_at("a.jpg")


def test_history_prune_of_the_open_place_leaves_the_pane_empty() -> None:
    """Removing the open photo empties the pane; Back then lands on the one before it."""
    history = NavigationHistory()
    history.visit(_photo_at("a.jpg"))
    history.visit(_photo_at("b.jpg"))

    history.prune(lambda location: location.path.name != "b.jpg")

    assert history.current is None
    assert history.back() == _photo_at("a.jpg")


def test_history_forgets_the_oldest_place_past_its_limit() -> None:
    """The trail is capped, so a long session cannot grow it without bound."""
    history = NavigationHistory(limit=2)
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        history.visit(_photo_at(name))

    assert history.back() == _photo_at("c.jpg")
    assert history.back() == _photo_at("b.jpg")
    assert history.back() is None  # a.jpg fell off the end


def test_location_crumb_names_a_photo_with_its_folder() -> None:
    """A photo's crumb carries the folder, since file names alone repeat across shoots."""
    assert location_crumb(_photo_at("DSC_0042.NEF", "/pics/Shoot 1")) == "Shoot 1 / DSC_0042.NEF"


def test_navigation_shortcuts_follow_the_platform() -> None:
    """Each platform gets its own idiom: browser keys on macOS, file manager keys elsewhere."""
    assert navigation_shortcuts("darwin") == ("Ctrl+[", "Ctrl+]", "Ctrl+Up")
    assert navigation_shortcuts("linux") == ("Alt+Left", "Alt+Right", "Alt+Up")
    assert navigation_shortcuts("win32") == ("Alt+Left", "Alt+Right", "Alt+Up")


def test_location_crumb_names_a_folder_by_itself() -> None:
    """A folder's crumb is its own name, and the full path when it has none."""
    assert location_crumb(_folder_at("/pics/Shoot 1")) == "Shoot 1"
    # A filesystem root has no name, so the crumb falls back to the path. Windows renders that
    # root as "\", hence str() rather than a "/" literal.
    root = Path("/")
    assert location_crumb(Location(path=root, is_dir=True)) == str(root)


def test_folder_node_is_constructible() -> None:
    """FolderNode is a plain dataclass usable directly in tests and rendering."""
    node = FolderNode(path=Path("/x"), label="/x", folders=[], files=[Path("/x/a.jpg")])
    assert node.label == "/x"


def test_photo_root_is_the_deepest_folder_every_photo_shares() -> None:
    """The flat list's top: Up stops there instead of at the drive's root."""
    assert photo_root([Path("/p/a/1.jpg"), Path("/p/b/2.jpg")]) == Path("/p")
    assert photo_root([Path("/p/a/1.jpg")]) == Path("/p/a")
    assert photo_root([]) is None
    # Two Windows drives share no folder, so each drive's photos have a root of their own.
    assert photo_root([PureWindowsPath(r"C:\p\a.jpg"), PureWindowsPath(r"D:\p\b.jpg")]) is None


def test_flat_labels_keep_plain_names_inside_one_folder() -> None:
    """With nothing to disambiguate, the flat list reads exactly like the nested one."""
    paths = [Path("/photos/a.jpg"), Path("/photos/b.jpg")]
    assert flat_labels(paths) == {paths[0]: "a.jpg", paths[1]: "b.jpg"}


def test_flat_labels_show_the_path_below_the_shared_folder() -> None:
    """Two folders holding the same filename stay told apart once the grouping is gone."""
    first, second = Path("/photos/shoot1/DSC_0042.NEF"), Path("/photos/shoot2/DSC_0042.NEF")

    labels = flat_labels([first, second])

    assert labels == {
        first: str(Path("shoot1") / "DSC_0042.NEF"),
        second: str(Path("shoot2") / "DSC_0042.NEF"),
    }


def test_flat_labels_fall_back_to_the_full_path_without_a_shared_root() -> None:
    """Paths with no common root at all (mixed absolute and relative) still label uniquely."""
    absolute, relative = Path("/photos/a.jpg"), Path("shoot/b.jpg")

    labels = flat_labels([absolute, relative])

    assert labels == {absolute: str(absolute), relative: str(relative)}


def test_flat_labels_of_an_empty_list() -> None:
    """An empty list labels nothing, rather than reaching for a common root that is not there."""
    assert flat_labels([]) == {}


def test_returning_to_the_place_left_needs_one_back_not_two() -> None:
    """Leave() then visit() of the same place parked it twice, so Back first went nowhere."""
    history = NavigationHistory()
    first = Location(path=Path("/a.jpg"), is_dir=False)
    second = Location(path=Path("/b.jpg"), is_dir=False)
    history.visit(first)
    history.visit(second)
    history.leave()
    history.visit(second)
    assert history.back() == first

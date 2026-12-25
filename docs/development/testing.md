---
icon: lucide/flask-conical
---

# Testing

photo-tagger uses pytest with a small set of plugins that the project configures in advance. As a
result, a plain `uv run pytest` already runs the suite with branch coverage, parallelism, and
randomized order. This page explains how to run the tests and what that configured setup gives you.

## Running the suite

Run the full test suite from the project root:

```bash
uv run poe test
```

The `test` task gives any extra arguments to pytest. To run a single test by name, pass a substring
match to `-k`. pytest selects every test whose name contains the value:

```bash
uv run poe test -k test_name
```

!!! tip

    While you work on one change, run only the test that you care about with `-k`. It skips the rest of
    the suite (and the parallel startup cost), so the feedback loop stays fast. Run the full
    `uv run poe test` again before you commit.

## What the configured setup does

The project wires the plugins below into the default pytest run. As a result, you get their behavior
without extra flags.

| Plugin                | What it adds                                                           |
| --------------------- | ---------------------------------------------------------------------- |
| `pytest-cov`          | Branch coverage, with `term-missing` output and `reports/coverage.xml` |
| `pytest-xdist`        | Parallel execution across CPUs via `--numprocesses=logical`            |
| `pytest-random-order` | Randomized test order each run                                         |
| `inline-snapshot`     | Inline snapshot assertions stored next to the test code                |
| `hypothesis`          | Property-based tests that generate their own inputs                    |

### Branch coverage

Coverage runs in branch mode through `pytest-cov`. The terminal report uses `term-missing`, so it
lists the line (and branch) numbers that no test exercised. `pytest-cov` also writes a
machine-readable report to `reports/coverage.xml`. Tools such as SonarCloud pick up that report.

### Parallelism

`pytest-xdist` runs tests in parallel with `--numprocesses=logical`, on every logical CPU. A hook in
`tests/conftest.py` lowers the priority of the run, so the desktop stays responsive meanwhile. To
use fewer workers, set `PYTEST_XDIST_AUTO_NUM_WORKERS`. Because the tests run in parallel, never
assume a test order. Tests must not depend on each other or on shared mutable state.

### Randomized order

`pytest-random-order` shuffles the test order on every run. This shows hidden ordering dependencies
between tests. In such a dependency, one test passes only because an earlier test left some state
behind.

### Inline snapshots

`inline-snapshot` keeps expected values inline in the test source, not in separate fixture files. If
an expected value changes on purpose, you can update the snapshot in place instead of editing it by
hand.

## Property-based tests

The `tests/test_properties_*.py` files use [Hypothesis](https://hypothesis.readthedocs.io), and so
do the fuzz tests in `tests/test_deflate_dng.py`.

Hypothesis generates many inputs for one test. If an input fails, it shrinks that input to its
smallest form. An example test checks one input. A property test checks a rule that must hold for
every input. For example, a second keyword merge with the same answer changes nothing, and a damaged
DNG file gives an image or a `DngDecodeError`.

Use a property test for code that reads text or files from the user, the model, or a camera. Keep
the example tests too: they show the known shapes, and a property test shows what nobody listed.

A profile sets how many inputs each test gets. Select it with the `HYPOTHESIS_PROFILE` environment
variable:

| Profile    | Inputs per test | Use                                       |
| ---------- | --------------- | ----------------------------------------- |
| `default`  | 100             | Every normal run                          |
| `thorough` | 20,000          | A deliberate bug hunt, about a minute     |
| `mutation` | 30              | The runs of mutmut (see the next section) |

```bash
HYPOTHESIS_PROFILE=thorough uv run poe test tests/test_properties_*.py tests/test_deflate_dng.py
```

Hypothesis stores each failing input in `.hypothesis/` and tries it first on the next run. git
ignores that folder.

## Mutation testing

Coverage tells you which lines a test runs. It cannot tell you whether a test catches a wrong line.
[mutmut](https://mutmut.readthedocs.io) makes small changes to the code (a mutant) and runs the
tests against each one. A mutant that no test catches shows a gap in the assertions.

!!! warning "Run mutmut in the dev container"

    Run mutmut only in the [dev container](index.md#getting-set-up), not on your own machine. A mutant
    can change where the code writes or deletes. For example, a mutant that breaks the lookup of
    `XDG_STATE_HOME` sends `prune_journals` to your real state folder, where it deletes your undo
    journals. The test fixtures redirect these folders, but a mutant can break the redirect too. The
    container holds no files of yours other than the repository, so a mutant cannot reach them.

    The container mounts the repository folder itself, so commit or stash your changes before a run.
    Then `git status` shows any file that a mutant changed, and git can restore it.

    mutmut also starts one test process per CPU, and some mutants loop until a timeout stops them. The
    container uses the CPUs of your machine, so that load can freeze the desktop. Give Docker a CPU
    limit, or pass `--max-children` with a number lower than your CPU count.

mutmut is in its own dependency group, and the `mutate` task installs it. A run of the whole package
takes a long time, so give the task a pattern that names the mutants of one module:

```bash
uv run poe mutate "photo_tagger.keywords*"     # One module
uv run --group test --group mutation mutmut results            # The mutants that survived
uv run --group test --group mutation mutmut show <mutant-name> # One mutant as a diff
```

mutmut runs the suite in a copy of the code under `mutants/`, which git ignores. If you change a
test, delete `mutants/` before the next run, or mutmut uses the old copy.

Not every survivor is a gap. A change to the arguments of a log call, or a change that gives the
same result by another way, is an equivalent mutant: no test can catch it. If the mutant changes
what the code does, add a test that catches it.

mutmut renames each function, and calls it from a function of its own. A test that reads a function
name or the caller off the stack cannot pass on the copy, so `[tool.mutmut]` in `pyproject.toml`
deselects it.

## Integration tests

Integration tests carry the `integration` marker: the tests in `tests/test_metadata_exiftool.py`
drive the real `exiftool` binary. They are part of the default run, and they skip when no `exiftool`
is on the `PATH`. To run only them, use `-m`:

```bash
uv run poe test -m integration
```

!!! note

    CI installs ExifTool and sets `PHOTO_TAGGER_REQUIRE_EXIFTOOL=1`, which turns that skip into a
    failure. A missing binary cannot let them pass unseen there. See
    [Installation](../getting-started/installation.md) for the tools to install locally.

## Recorded ExifTool answers

`tests/test_recorded_exiftool.py` runs the metadata readers on what the real ExifTool answered for a
few fixture photos: a single keyword as a plain string, a list, a number-like keyword, captions,
GPS, and a RAW with a sidecar. A fake written by hand tends to use a list for every keyword, which
ExifTool does not. The answers are in `tests/data/exiftool/recorded.json`. If a reader changes what
it asks ExifTool for, the test fails with "no recorded call". Then record the answers again:

```bash
uv run poe record-exiftool-fixtures
```

## GUI tests

The project tests the optional desktop GUI in two layers. As a result, the suite stays green whether
or not you installed the `gui` extra:

- `tests/test_gui_state.py` covers the Qt-free logic in the `gui_state` package. It imports no
    PySide6, so it always runs and counts toward coverage like any other module.
- `tests/gui/` exercises the real window and workers, one file per area. Each file calls
    `pytest.importorskip("PySide6")`. If the extra is absent, pytest skips the folder. The tests use
    Qt's `offscreen` platform to build widgets without a display server. The main CI test job does
    not install the extra. A separate `gui-tests` job in `tests.yml` installs it and runs the folder
    on Linux and Windows. The release workflow, `publish.yml`, runs it on Linux before it builds the
    package.

`tests/gui/` carries the `gui` marker, and the default run leaves it out. Even offscreen, each test
process opens a Qt app that talks to the window server. On macOS, several of them in parallel froze
the desktop for minutes. To run the GUI tests, use the `test-gui` task. It installs the extra,
points Qt at the offscreen platform, and runs the tests in one process:

```bash
uv run poe test-gui
```

The `gui/` package itself is the Qt event-loop shell. The offscreen GUI tests do drive its widgets
and workers. But coverage cannot measure the event loop, and the runtime attributes from `shiboken`
confuse the static tools. For these reasons, `[tool.coverage.run].omit` in `pyproject.toml` excludes
the whole package from coverage. Keep testable logic in `gui_state` (covered), not in `gui/`
(omitted). See [Code quality](code-quality.md) for why the project also excludes `gui/` from the
type checker and static analyzer.

## Coverage target

Aim for 90%+ coverage. Each time you change behavior, add or update tests. This keeps the suite in
line with what the code actually does. The CI test job fails below 90% (`--cov-fail-under=90`). A
local run of a few tests has no floor. For the lint, type-check, and analysis steps that run
together with the tests, see [Code quality](code-quality.md).

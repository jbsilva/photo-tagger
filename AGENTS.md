# CLAUDE.md

This file gives guidance to Claude Code (claude.ai/code) for work in this repository.

## Architecture

`photo-tagger` is a single CLI package under `src/photo_tagger/`. The flow is: discover files → read
existing metadata → build a prompt → call a vision model → merge keywords → write XMP/IPTC. Each
module owns one part of that pipeline:

- `cli/`: the cyclopts CLI frontend. `cli/app.py` builds the app, registers the commands, and holds
  `doctor`, `gui`, and `main()`. Keep it thin. Each other command has a module of its own:
  `cli/tag.py` (the default `tag`), `cli/watch.py`, `cli/fields.py` (`show` and `set`),
  `cli/vocabulary.py`, and `cli/undo.py`. Each translates domain errors into exit codes.
  `cli/run.py` holds what `tag` and `watch` share (`RunSetup` and `process_batch`),
  `cli/telemetry.py` holds CLI beacons and `CommandReporter`, `cli/telemetry_command.py` holds the
  `telemetry` command (status, on, off, preview), and `cli/reports.py` holds `--json`, `--csv-file`,
  and `--summary-file`. `cli/options.py` layers cyclopts `Parameter` annotations over `settings.py`,
  and `cli/config_source.py` holds `ConfigFileSource`, the hook that layers the config file and the
  environment under the flags. A new flag needs two parts: a field with its built-in default in
  `settings.py`, and the same field with its cyclopts annotation in `cli/options.py`. Never add a
  flag in a command module: a flag of one command with no setting behind it (show's `--all`) is an
  `Annotated` alias in `cli/options.py` that the command's signature names. `photo_tagger/main.py`
  is a shim for the old entry point `photo_tagger.main:main`, which the conda-forge recipe still
  runs.
- `settings.py`: the cyclopts-free settings schema shared by the CLI and the GUI (the option
  dataclasses, `load_defaults`, and mappers into pipeline, pacing, copyright, and vocabulary types).
- `providers.py`: the backend registry. A `ProviderBackend` (Strategy) bundles the parts that differ
  per backend: the listing URL, the listing parser, and the provider factory. The shared HTTP code
  exists once. To add a backend, add one entry to `_BACKENDS` (with the label users see), its
  defaults in `config.py`, and a name to the `ProviderName` Literal there. A test makes sure that
  the two stay in sync.
- `ai.py`: builds the pydantic-ai `Agent` from a backend and runs inference.
- `pipeline/`: `types.py` (the options, outcomes, and totals, and `PixelSource`: what the model sees
  and its cache key), `analysis.py` (`analyze_photo()`, over `pixels.py`: the sources of a photo and
  a video, and `answers.py`: the cache, the model call, the repair, and the vocabulary; those two
  meet only in `analysis.py`), `analyzer.py` (`Analyzer`: a run's agents, one per worker thread, its
  cache, and their teardown; the CLI batch and the GUI's generate worker both analyze through it),
  and the batch in four layers, each importing only the ones before it: `context.py` (the state a
  batch shares), `photo.py` (`_process_photo()`: analyze and write one photo), `passes.py` (one
  pass, serial or on a thread pool), `sessions.py` (shoot mode), and `batch.py` (`run_batch()`: the
  passes, the retry pass, and the totals). `pairs.py` finds the RAW+JPEG pairs of a batch, which the
  `Analyzer` then analyzes once, from the JPEG. All but the types are lazy imports of the package,
  so importing the types never loads the model SDKs. `failures.py` names why a photo failed (a
  coarse bucket and the exception), for the CLI, the GUI, and telemetry alike.
- `metadata/`: all ExifTool reads and writes, split into `tags.py` (the field table: which tags a
  read looks at and a write sets), `codec.py` (pure payload/IPTC and diff logic), `exiftool_io.py`,
  `scan.py`, `scan_cache.py` (what the last scan found, on disk: for the surveys only, never for a
  read that a write follows), `read.py`, `write.py` (one file), `write_plan.py`, `photo_write.py`,
  and `undo.py`. `write_photo()` in `photo_write.py` is the one write path: the pipeline, `set`, and
  the GUI's saves all pass it a `PhotoChanges` and a `WritePolicy`. `prompt_context.py` turns what a
  photo already carries into the prompt's metadata section. `keywords.py`: the merge logic for
  hierarchical keywords.
- `vocabulary/`: controlled vocabulary matching (`matcher.py`), the keys it compares by (`keys.py`),
  the file reader (`keyword_file.py`), the library census and shared `build_vocabulary()`
  (`build.py`), the pure trimming rules (`trim.py`), optional model organization (`organize.py`),
  and shoot harmonization (`sessions.py`). `build.py` may import `organize.py`, and both import
  `trim.py`, never the other way (an import-linter contract).
- `script_guard.py`: flags generated text that mixes writing systems (a CJK word in English output).
  It is pure and knows no languages. It reads the dominant script from the text itself and does not
  map `--output-language` to a script. Thus callers run it again on cache replays, and the cache
  stores no verdict. `--repair-language` then asks the model again, with the prompt in
  `config.build_repair_prompt`. `language_repair.py` holds that repair once for both frontends: each
  passes the one model call it makes, and gets back the answer to keep and a `RepairStatus`. The
  repair runs before the cache write, so a rerun never pays for a repair that worked. One that came
  back mixed leaves the original cached and is asked again.
- `fields.py`: the copyright and credit fields a run writes (`ExtraFields`), and `--set`.
  `templates.py` parses and fills their notice templates: chains of tags with quoted fallbacks. It
  is pure: the tag values arrive as a mapping, read before the write.
- `watch.py`: the folder watcher (it polls) behind the `watch` command and GUI watch mode.
- `models.py`: shared data types. `GeneratedMetadata` is the schema of the model, next to
  `InferenceResult` and `KeywordSet` (the typed value object that replaced the old
  `dict[str, list[str]]`).
- `telemetry/` (inside `src/photo_tagger/`): the anonymous usage beacons (`__init__.py`), pure event
  dataclasses (`events.py`), consent logic (`consent.py`), install state (`state.py`), privacy
  reducers (`facts.py`), and cached hardware probing (`hardware.py`). A new field needs a line in
  `docs/telemetry.md`.
- `video/`: optional video tagging, in the `[video]` extra. A video becomes one contact sheet of
  frames for the model, and its tags go to an XMP sidecar, never into the video file. Only this
  package imports PyAV (an import-linter contract), and only lazily. `support.py` says whether PyAV
  loads and which decoders its FFmpeg lacks, for `doctor`. `fingerprint.py` lets a rerun find a
  video's cached answer with no decode. Bump `SHEET_VERSION` in `prepare.py` with any change to how
  a sheet is made (decode, `tonemap.py`, frame choice, layout): the fingerprint would otherwise
  replay answers about the old sheet. The macOS app excludes PyAV (GPL FFmpeg).
- `deflate_dng.py`: decodes the DNG files that LibRaw rejects (integer samples under Deflate, as the
  Insta360 X6 writes them). If rawpy fails on a DNG, `image_io.py` calls it. It is a workaround. If
  a rawpy update brings a LibRaw that decodes these files, the test
  `test_rawpy_still_rejects_integer_deflate_dng` fails. Then delete the module and its call.
- `cache.py`, `locking.py`, `atomic.py`, `image_io.py`, `discovery.py`, `progress.py`,
  `logging_setup.py`, `diagnostics.py`, `programs.py`: small helpers with one purpose each.
  `programs.py` finds every helper program (ExifTool too) by absolute path, never in the current
  directory. `errors.py`: the hierarchy of domain exceptions.
- `gui/`: the optional PySide6 desktop frontend (the `photo-tagger gui` command). It reviews before
  it writes, reusing `analyze_photo()` and `build_vocabulary()` on background threads.
  `gui/main_window.py` holds the window, `gui/workers.py` holds the background jobs, and
  `gui/app.py` holds `launch`. Each part of the window has a module of its own: a dialog, a menu, or
  a pane such as `detail_pane.py` or `folder_grid.py`. `gui/library_panel.py` is the photo list
  side: adding and removing photos, the search, the view, bulk selection, and the right-click menus;
  it reads the window through `LibraryHost`. `gui/review_controller.py` is the right side: what is
  open, the reads opening a photo needs, the grid, the detail pane, and Back, Forward, and Up
  (through `ReviewHost`). `gui/run_coordinator.py` drives the runs (generate, and the passes,
  harmonization, and save a batch chains) and knows when the window is busy; it reads the window
  through the `RunHost` protocol. Its `saves` (`gui/save_runs.py`) does the writing: one photo, a
  batch, or a watch's second try, with their undo journals. `gui_state/` holds its Qt-free logic
  (including `usage.py` for telemetry tracking), with unit tests. The GUI only adds to the pipeline:
  no pipeline code knows about Qt. PySide6 is in the `[gui]` extra, and the code imports it lazily.
- `lightroom/photo-tagger.lrplugin/` (outside the package): the Lightroom Classic plugin, in Lua
  5.1. It runs `photo-tagger --dry-run --json` on the selection and writes the answers into the
  catalog, so the fields of an NDJSON line are its contract. `Command.lua` (the shell script of a
  run), `Answers.lua` (what of an answer goes on a photo), and `Json.lua` know nothing of Lightroom.
  `TagPhotos.lua` is the menu item and drives the rest: `OptionsDialog.lua`, `Runner.lua` (one run
  and its Cancel), and `CatalogWriter.lua` with `Keywords.lua` (the write gates). The tests run all
  of it from Python: `test_lightroom_rules.py`, and `test_lightroom_plugin.py` on a stand-in for the
  SDK (`tests/data/lightroom_sdk.lua`).
- `telemetry/` (outside the package): the collector. It holds the Cloudflare Worker, its D1
  migrations, the marimo dashboard, and the OpenTofu configuration for the Cloudflare resources in
  `telemetry/infra/`. See `telemetry/README.md`.

The version has a single source. `photo_tagger.__version__` reads the metadata of the installed
distribution, so `[project].version` in `pyproject.toml` is the only source in the code. Do not add
a hardcoded version string again. `scripts/check_version_sync.py` makes sure that the docs that
people maintain by hand agree with it.

## Code style

- Python 3.15: use modern syntax. PEP 695 generics, `match`, structural pattern matching, and PEP
  758 `except` without parentheses (`except ValueError, TypeError:`) are all fine.
- Import at the top of the file, never in a function. Use `lazy from x import y` for a name that
  only an annotation needs, or that loads something heavy (the model SDKs, PyAV, the HTTP client).
  `@dataclass` reads the types of its fields when the class is created, which loads a lazy import.
  For a heavy type, add an alias (`type _Stats = Stats`) and use the alias in the field. One case
  still needs the old form, with a comment: a `try` that must catch the failed import.
- Make a constant lookup table a `frozendict`, so no caller can change it for the rest of the run. A
  `frozendict` is not a `dict`: check for `Mapping` where either can arrive.
- Keep code, comments, and docstrings within 100 columns.
- Write comments and docstrings in plain, simple language. Explain the _why_, not the _what_.
- Never use an em-dash (`—`) or an en-dash (`–`). Rephrase instead: use a colon, a semicolon,
  parentheses, or two sentences. A spaced hyphen is not a substitute, because it means something
  else. Hyphens are for compound words (`event-scoped`) and ranges (`09:00 - 17:30`).

## Tests and code quality

- Patch a name in the module that uses it, not in the one that defines it. A `lazy` name binds at
  its first use, so one first used under a patch at the source keeps the fake for every later test.

- Add or update tests each time you change behavior. The target is a coverage of 90% or more.

- Run `uv run poe test` for the full suite, or `uv run poe test -k test_name` for a single test.
  Extra arguments go to pytest.

- Run mutmut (`uv run poe mutate`) only in the dev container, never on the host. A mutant can send a
  write or a delete to the user's real files, and a full run loads every CPU. See the warning in
  `docs/development/testing.md`.

- Keep functions small and focused. If a function becomes complex (deep nesting, many branches, hard
  to test), refactor it before you add more to it. Extract helpers, and split responsibilities.

- SonarQube reports many false positives. If a finding clearly does not apply, silence it with
  `# NOSONAR` and a one-line reason. By default, fix the finding and do not silence it.

- Write the reason after a `# noqa` code without a comma. Ruff ignores the text, but SonarQube reads
  it as more codes and reports rule S7632. Example: `# noqa: PLR0913 - every kwarg is one knob.`

- GUI code has special rules. Put testable GUI logic in the `gui_state` package (plain Python, with
  normal coverage). The `gui/` package is the Qt shell, and two tools leave it out:

  - Coverage leaves it out through `[tool.coverage.run].omit` and `sonar.coverage.exclusions`. Thus
    SonarQube does not count its lines (untested in CI) against the coverage of new code.
  - pycroscope leaves it out through a `# static analysis: ignore` header at the top of each module.
    pycroscope imports the modules it checks, and shiboken makes Qt attributes at runtime, so it
    misreads the Qt shell.

  ty checks `gui/` like the rest of the code. It needs PySide6's stubs, so `poe typecheck`, the ty
  hook, and the CI lint job all install the `[gui]` extra. A new module in `gui/` needs the
  pycroscope header. Copy it from an existing module.

  The window reaches the model, ExifTool, and the desktop's alerts through `GuiServices`
  (`gui/services.py`), one argument of `MainWindow`: a test passes fakes there (an agent on
  pydantic-ai's FunctionModel, from `tests/fakes.py`) rather than patching each module.

  A part of the window reports back to the window through Qt signals: `status` for the status line,
  `used` for a feature count in telemetry, and a signal for each request. It asks the window for
  what it needs through callables that its constructor takes. The window owns the photos and the
  runs, and connects the parts to each other. A new part follows the same pattern. The tests give
  the window fakes through `GuiServices`; for a core name a job calls deeper down (a metadata read),
  `_patch_gui` in `tests/gui_helpers.py` patches every module that imports it.

  Each background job runs through a `WorkerRunner` from `gui/threads.py`, one per kind of job. It
  starts the thread, and its `join` or `release` cuts the worker loose and frees the thread. Never
  create a `QThread` by hand.

  The GUI tests live in `tests/gui/`, one file per part of the window (the photo tree, the folder
  grid, undo, the viewer), with their fixtures in `tests/gui/conftest.py` and shared helpers in
  `tests/gui_helpers.py`. No type checker reads them (`[tool.ty.src]`, and a `# mypy: ignore-errors`
  header for zuban): their test doubles stand in for Qt threads, menus, and workers. To test the
  GUI, run `uv run poe test-gui`, which installs the extra and runs Qt offscreen in one process. The
  files carry the `gui` marker, so `poe test` leaves them out: several Qt processes in parallel
  froze the desktop. Those tests call `importorskip` for PySide6, so the suite stays green without
  the extra.

## Tasks

The development tasks are [Poe the Poet](https://poethepoet.natn.io) tasks under `[tool.poe]` in
`pyproject.toml`. `uv run poe` lists them. Use a task, and do not type its command again. If a new
command becomes part of the routine, add a task for it.

## Before committing

```bash
uv run poe check    # The three tasks below, in order; stops at the first failure
```

```bash
uv run poe lint         # ruff check --fix .
uv run poe format       # ruff format .
uv run poe hooks        # prek run -a (all pre-commit hooks)
```

The hooks include the three checks below, so `check` does not run them a second time. Run one alone
while you fix what it found:

```bash
uv run poe typecheck    # ty check
uv run poe pycroscope   # Semi-static analyzer (complements ty)
uv run poe imports      # lint-imports (the layering contracts in [tool.importlinter])
```

`uv run poe zuban` is a second opinion on demand: a strict, mypy-compatible check that no hook or CI
job runs. It cannot parse unpacking in a comprehension yet, so ignore its syntax errors there and
the undefined names that follow from them. A line that both checkers refuse for a good reason takes
one comment for the two: `# type: ignore[arg-type, ty:invalid-argument-type]`.

The configuration of `pycroscope` is under `[tool.pycroscope]` in `pyproject.toml`. pycroscope does
not find this file by itself. If you run it directly, always pass `--config-file pyproject.toml`.
The `pycroscope` task and the pre-commit hook already do this.

[`zizmor`](https://docs.zizmor.sh) (`uv run zizmor .`) audits everything under `.github/workflows/`.
It runs as a pre-commit hook and in `zizmor.yml`, which also uploads SARIF to the Security tab. A
workflow edit must keep the audit clean:

- Pin each action to a full commit SHA.
- Set `persist-credentials: false` on every checkout.
- Use no caching in `publish.yml`.
- Give each job the narrowest `permissions`.

The `/ci` skill ([.claude/skills/ci/SKILL.md](.claude/skills/ci/SKILL.md)) holds the full local
pipeline for CI and the SonarQube refresh. Claude can run it, but not often:

- Each run takes about 1 to 2 minutes and uploads to SonarCloud. Run it to make sure that a set of
  changes works, not in a loop.
- Run it at most twice per round of fixes, to make sure that the findings are gone. Do not run it
  again only because the `mcp__sonarqube__*` tools still show old data. Wait until you have a real
  set of changes to test.

The `mcp__sonarqube__*` tools query the findings of the last upload.

`.mcp.json` configures two MCP servers: `sonarqube` (self-hosted Docker, full toolset) and
`sonarqubeCloud` (cloud-native HTTP, smaller toolset). The default is `sonarqube`. If the Docker
server is not available (for example, Docker is not running), switch to `sonarqubeCloud`. In all
other cases, use `sonarqube`.

## Git

- Make small, atomic commits: one logical change per commit.
- Commit as you go. After you finish a discrete change (a single fix, one refactor, the related
  edits in one file), run the pre-commit checks. Then make the commit, before you move to the next
  change. Do not collect many unrelated edits into one large commit at the end of a session.
- Write clear commit messages: a short imperative subject, and a body that explains the _why_.

## Things Claude must never do

- Never push to GitHub, unless the user asks for it explicitly in this turn. Local commits are fine.
  `git push` is not.
- Never skip hooks (`--no-verify`, `--no-gpg-sign`). If a hook fails, fix the cause.
- A restart of gpg-agent has approval in advance. If a commit hangs, times out, or fails with a
  pinentry or gpg-agent error (common after the laptop wakes from sleep), Claude MUST run
  `gpgconf --kill gpg-agent` itself with the Bash tool and retry the commit. Do not stop and wait
  for the user. This command is the standard fix, it is safe at any time, and the commit cannot
  complete until the agent restarts.
- Never commit real secrets. If `django-vars.env` or `docker/.env` shows values that are not
  placeholders in a staged diff, stop and tell the user.
- Never silence lint, type, or SonarQube findings only to make CI pass. Fix the cause. Silence a
  finding only with a documented reason.
- Never rewrite shared history (`git rebase`, `git reset --hard`, a force-push) on a branch that is
  on the remote, unless the user asks.

## Context management

At compaction, keep: the list of files that changed in this session, any failing tests, any open
SonarQube findings, and any pending todos. Drop large file dumps and the output of exploratory
searches.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:1105d646 -->

## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and
commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git
remote; `.beads/issues.jsonl` is a passive export. See
https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and
anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or
orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or
  Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and
  suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git
  policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run
  quality gates, commit, and push as part of session close. A current "do not commit" or "do not
  push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit
user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**

- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.

<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->

## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at
`.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global
install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context
  automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git
remote; `.beads/issues.jsonl` is a passive export. See
https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and
anti-patterns.

<!-- END BEADS CODEX SETUP -->

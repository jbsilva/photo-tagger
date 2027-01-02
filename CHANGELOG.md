# Changelog

This file lists all notable changes to this project. The format follows the
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) guide. The version numbers follow the
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) rules.

## [Unreleased]

## [0.14.1](https://github.com/jbsilva/photo-tagger/compare/v0.14.0...v0.14.1) - 2027-01-02

### Fixed

- Tagging in another `--output-language` no longer files keywords under English categories, such as
  `Object` and `Place` in French. To clean a photo tagged before, tag it again with
  `--overwrite-keywords` and, if you use one, a new `--cache-file`.
- `vocabulary --organize` with another `--output-language` no longer gets English categories from
  some models.
- The `vocabulary --organize` error for a model that ran out of tokens no longer blames thinking
  alone: an instruct model can repeat itself until the end.
- `vocabulary --organize` asks once more when a model repeats your keywords as the categories.
- `vocabulary --organize` keeps the apostrophe of a category: `Bird's Nest` became `Birds Nest`.
- `vocabulary --organize` works with hosted models that refuse `reasoning_effort`, such as `gpt-4o`.
- `vocabulary --organize` files two keywords in one tree, not two, when a model names each of them
  as the parent of the other.
- `vocabulary --organize` files a keyword that the model left out under its parent's new place. The
  library's own place for it made a second tree.
- A JPEG or HEIF that makes the sidecar it shares with a RAW no longer hides the RAW's own keywords,
  title, rating, and notice when the run leaves the RAW out (`--ext`, `--skip-tagged`), or when the
  two names differ in case.
- `--set` wins over `--copyright`, `--artist`, and the generated title also when the tag has no
  group or only its family: `--set XMP:Rights=...` and `--set Title=...`.
- Control characters in a title, description, or keyword no longer rewrite the file on every save.
- `set` says which `--set` tags an XMP sidecar cannot hold, and that a delete in a sidecar leaves
  the tag in the photo or video. It dropped the first in silence and reported the second as done.
- `undo` no longer says "restored" when the backup it has is from after the run's first write.
- `undo` takes `img.xmp` and `IMG.xmp` for one file where the disk does. It left such a sidecar
  there.
- An uncompressed TIFF with a rotation no longer reaches the model as scrambled rows.
- A 32-bit TIFF with values above the 16-bit range no longer reaches the model as a white or black
  page.
- A video whose pictures stay for seconds (a slide show, a screen recording) keeps the picture it
  opens with in its contact sheet.
- An API key with a line break at its end works, and no longer shows in the error. One that no
  request can carry, such as a key in curly quotes, gets a plain error, not a traceback.
- Ctrl-C while the `--notify` alert is on its way no longer loses the `--summary-file`.
- GUI: **Harmonize Shoots Now** leaves keywords picked by hand alone after their save too.
- GUI: a caption cleared by hand is cleared again by a save after an undo.
- GUI: a photo saved while its folder is still being read no longer stays marked as untagged.
- GUI: **Save Selected** writes an edit made on one file of a RAW+JPEG pair for both. The other
  file's generated title and keywords replaced it in the sidecar they share.

## [0.14.0](https://github.com/jbsilva/photo-tagger/compare/v0.13.1...v0.14.0) - 2027-01-02

### Added

- `--no-thinking` (`thinking = false` under `[inference]`) asks a reasoning model to answer without
  thinking first. In the desktop app, uncheck **Settings > Let the Model Think First**.
- `vocabulary --organize-timeout`, and **Request timeout** in **Build Vocabulary**, set the timeout
  of one organize request.

### Changed

- An `--organize` request may take 600 seconds, not 180, before it times out.

### Fixed

- `vocabulary --organize` says so when a model used up its tokens on thinking, and names the way
  out. It said only that every request failed.
- The documentation named Ollama's `qwen3-vl`, a version that always thinks. It now names the
  `instruct` version.

## [0.13.1](https://github.com/jbsilva/photo-tagger/compare/v0.13.0...v0.13.1) - 2027-01-01

### Changed

- **Build Vocabulary**, `photo-tagger vocabulary`, and the **Tagged** column remember what they read
  (`scan-cache.sqlite` in the state folder), so only new and changed photos are read again.

### Fixed

- GUI: the thumbnail grid of a large folder no longer fills the memory. It kept an image of every
  photo below the folder, about 0.5 MB each.
- A vocabulary build no longer holds the keywords of every photo in memory until the last is read.

## [0.13.0](https://github.com/jbsilva/photo-tagger/compare/v0.12.0...v0.13.0) - 2026-12-31

### Added

- `-i` takes several paths, so `photo-tagger -i photos/*.jpg` works. It took the first photo and
  stopped with "Unused Tokens".
- A Lightroom Classic plugin (macOS) tags the selected photos and writes into the catalog, where
  Undo works. See `docs/usage/lightroom.md`.
- The `--json` lines carry `hierarchical_keywords`.

### Changed

- A recursive scan no longer enters the library of another app (Apple Photos, iPhoto, Lightroom
  previews, Capture One) or a QNAP trash folder. To tag the photos in a library, name it in `-i`.
- `tag` and `watch` warn when different photos of one name (`IMG_7.png` and `IMG_7.jpg`) are about
  to share a sidecar, where the second title replaces the first.
- An install takes about 95 MB less: it no longer brings the SDKs of Anthropic and Google, logfire,
  and other packages that nothing here uses. `--otel` now fails without the `[otel]` extra.
- `--vocabulary` files a keyword that the file lacks under its nearest parent that the file has. It
  kept the model's own parents, so a new species started a second tree beside the catalog's.
- GUI: the telemetry dialog is shorter and says what the stats are for. **Show Details** opens the
  page that lists every field.

### Fixed

- "No image files found in" shows the path as it is. On Windows it doubled each backslash.
- A WebM that a browser recorded, or an MKV of a recorder that was killed, is tagged. Its header
  names no length, so it failed as cut short.
- A video with a damaged stretch (a card error, a repaired recording) is tagged from the frames that
  still decode. One bad packet in an MP4 or a MOV failed the whole clip.
- A HEIF photo in HDR (PQ from a Canon, HLG from a Sony) reaches the model in normal colors, as an
  HDR video does. It came out flat and pale, its whites a mid gray.
- A 12-bit grayscale TIFF reaches the model at its real brightness, and a 16-bit one that stores
  white as 0 as a positive. The first came out almost black, the second as a negative.
- A video whose header mirrors the picture (a flip saved without a re-encode, some front cameras) is
  shown to the model as a player shows it. It came out upside down.
- `--sidecar-mode raw` embeds the metadata in a `.hif` photo (Canon, Sony, Fujifilm, Nikon) and a
  `.jfif`; they counted as RAW files. A `.hif` written in place no longer counts as failed.
- `--sidecar-mode raw` writes a sidecar for a BMP, ICO, PPM, PGM, or PBM photo, which ExifTool
  cannot write into. Each one failed after its model call, on every run.
- `--skip-from`, the search box, and **Name Pattern...** match an accented name that an old Mac disk
  stores in the other Unicode form. A photo on the skip list was tagged.
- `--append-to-skip-file` adds no second line for a photo that the list names in another case, in
  the other Unicode form, or with a `./` in its path.
- `--max-keywords` keeps the hierarchy of each keyword it keeps, and counts the two as one. It cut
  the hierarchies first, so a cap of 15 or less often wrote none.
- `--repair-language` with several workers pays for one repair, not two, when both files of a
  RAW+JPEG pair replay a cached answer that mixes writing systems.
- `--session-gap` harmonizes a shoot whose photos all failed at first and came back in the retry
  pass. Each photo was written with its own spellings.
- A provider URL with a query string (a gateway's `?api-key=...`) works for the model calls too: the
  model check passed, then every photo failed.
- A file named `.jpg` that holds PostScript fails as unreadable; it was run through Ghostscript,
  with no time limit. EPS and WMF files are no longer opened under any name.
- `watch -r` logs a symlinked folder that it does not follow once, not at every poll.
- `watch` and the window's **Watch Folder** tag a new photo that reuses the name of one you moved
  away; they ignored it for as long as they ran.
- `watch` keeps running when it cannot read the `--skip-from` list for a moment. It tries the photos
  again later. A list that it cannot read at the start stops it, before `--csv-file` is replaced.
- `watch` tags nothing while a `--skip-from` list that it has seen is gone (its share dropped, an
  editor replaces it). It took the list for an empty one and tagged the photos on it.
- A `--skip-from` list behind a read error of its folder or share stops the run; it counted as
  missing, and the photos on it were tagged again.
- `--session-gap` leaves the terms of a `--vocabulary` file as they are. The majority of a shoot
  rewrote `Shorts` to `Short`, and moved a bird `Crane` to the machines.
- Vocabulary: a term in two trees goes only to the tree that the photo's keywords name. A flat copy,
  or one whose parents fit both trees, also put it in the first tree.
- Vocabulary: `Bird<Sports` finds the file's `Sports|Bird|Shuttlecock` also when no line ends on
  `Bird`. It went to the first path that names one, such as `Animal|Bird|Osprey`.
- Vocabulary: a flat keyword goes with its parent where the file has both in two trees. With
  `Crane<Machine` on the photo, a flat `White Crane` was still filed under the bird.
- Vocabulary: `Crane` goes where its own line (`Machine|Crane`) puts it. An earlier, longer path
  through it (`Animal|Bird|Crane|White Crane`) took even `Crane<Machine` to the birds.
- Vocabulary: `Bird|Crane` lands under `Animal` also when `Animal|Bird|Crane|White Crane` comes
  later in the file. A photo with both cranes got two trees.
- A keyword that the photo stores with its accent as a mark of its own (`Café` from a macOS folder
  name) is the same keyword as the model's `Café`. The photo got both.
- The cut copy that IPTC holds of a keyword over 64 bytes is dropped also when a mark for its accent
  makes the copy itself longer than that. The next save wrote it into XMP.
- The `vocabulary_dropped` list of a strict run holds the 200 terms rejected most, busiest first. It
  stopped at the first 200 of the run, as did the search for near matches.
- `vocabulary --organize` reads a `null` in the model's reply as empty. One of them failed the whole
  request, and up to 60 keywords stayed ungrouped.
- `vocabulary --organize` spells a category as the keyword of the library that it is. The file had a
  tree for `Animal` and one for `Animals`.
- A `{synonym}` of the vocabulary that a photo has, or that you type in the GUI, stays as it is. A
  save added its term too, under parents that neither the photo nor the file had.
- `vocabulary --from-export` keeps each tree (up to 5) that the export files a keyword under; it
  kept one. The drop report lists the places left out, also for a build from photos.
- `vocabulary --from-export` keeps the parents of a list of one-line paths (`Animal|Bird|Crane`). It
  wrote a bare `Crane` where `Animal` and `Bird` had no line of their own.
- The vocabulary's hierarchy, and one typed in the GUI, is written also when the photo already has
  the keyword under other parents. Only its parents were added, as stray flat keywords.
- GUI: an edited keyword list saved with **Overwrite Existing > Keywords** keeps the photo's own
  keywords as they are; it capitalized lower-case ones and dropped the top-level entries.
- Vocabulary: `Magpie` matches a file's `Magpies`, and a shoot or a built file keeps one of the two.
  `Mosquitoes`, `Hooves`, and the like match their singular; `Uses` no longer matches `US`.
- Vocabulary: `Women`, `Men`, and compounds such as `Fishermen` match `Woman`, `Man`, and
  `Fisherman`, and the other way round.
- Ctrl-C with `--workers` above 1 no longer hangs the run at 100% CPU, and an ExifTool that stops in
  the middle of its work, or as soon as it starts, is an error instead of an endless wait.
- `--skip-tagged`, `vocabulary` scans, and shoot mode no longer hang on a folder where ExifTool
  warns about most photos.
- The log says why ExifTool refused a write (a PNG named `.jpg`, a file left by a crash), not only
  "a non-zero exit status".
- Keywords and captions in UTF-8 IPTC that lacks the charset marker are read right. `José` came back
  as `JosÃ©`, and a save wrote that into the photo or its sidecar.
- Latin-1 IPTC such as `MALMÖ…`, `MALMÖ’S`, or `Café…”` keeps its letters in a save that turns the
  block into UTF-8. The accented letter and the mark after it became one foreign letter.
- A keyword such as `Łódź` keeps its letters in IPTC also when the block has accented text in a
  field of another program (`OwnerID`, `DocumentNotes`). Only the XMP copy was whole.
- `set` writes the photos it can read when one of the batch is damaged, and names every photo it
  cannot read. Before, one empty file failed them all.
- A `tag` or `watch` run whose `--json` reader goes away still writes its summary file, and lists
  every written photo in the CSV report and the skip list. It warns how many photos are not done.
- `show` reports a photo or a sidecar it cannot read, with exit status 1 and an `error` key in
  `--json`. Before, a damaged file read as "no metadata".
- A photo whose name is not UTF-8 no longer costs a run its summary, or the photo its JSON line, its
  CSV row and its lines in the log file.
- A configuration file that starts with a byte order mark, as Windows PowerShell 5.1 writes it, is
  read. Before, every command stopped with "Invalid statement (at line 1, column 1)".
- `--skip-tagged` skips the tagged photos of a folder that also holds a file name that is not UTF-8,
  and stops the run when it cannot read the tags. It took both for "no photo is tagged".
- `tag` and `watch` stop with a message when ExifTool is missing, and keep the last CSV report. They
  ended in a traceback and a crash beacon, after they emptied the report.
- `--sidecar-mode both` puts your copyright, or a title you preserve, into a photo also when only
  its sidecar has one. One file of each RAW+JPEG pair was left without it.
- A JPEG saved before its RAW keeps the RAW's own keywords, and with `--preserve-title` its title,
  in the sidecar the two share. The JPEG's replaced them there; the RAW file itself was not touched.
- `--preserve-title` and `--preserve-description` keep a caption that a RAW holds in IPTC or EXIF
  also when the RAW is saved first. The JPEG's went into the shared sidecar, which hid it.
- `--dry-run` of `tag` and `set` lists no credit for a JPEG where the real run keeps the RAW's, and
  `set` counts that JPEG as one that kept its credit.
- GUI: after a save that kept the title in the sidecar or the notice of the RAW, **Existing** no
  longer shows yours in its place, and a title that you typed goes on with the next save.
- GUI: a save of a JPEG that makes the sidecar it shares with its RAW shows in the RAW's **Type**
  too, and a title cleared in the RAW alone no longer counts as gone while the sidecar has it.
- GUI: a **Watch Folder** that saves also saves a photo again whose save failed, after the same
  waits as `watch`. A share that was down only for the write cost the photo its tags.
- GUI: a long save keeps a copyright notice that another app gave a later photo in the meantime. It
  read the notices of all photos at its start, and wrote yours over the new one.
- GUI: a grid sorted by **Tagged** is in order again when the metadata scan is done.
- GUI: Enter closes the photo viewer; it zoomed out.
- GUI: the photo viewer no longer opens over a dialog that you opened while it loaded, and the
  status line about the contact sheet of a video goes away when the sheet is built.
- GUI: a save of a photo that you generated but never opened writes its title and description when
  only a sidecar that the save leaves alone holds them. It skipped both, unlike `tag`.
- A locked photo that refuses a write no longer collects locked copies of itself beside it, one more
  with each try.
- A JPEG keeps the creator and the copyright notice of its RAW in the sidecar the two share, also
  with `set` and in the GUI. It put yours over them; `--no-preserve-copyright` still does.
- `photo-tagger config` prints valid TOML for an emoji and an infinite number, and prints accented
  letters as themselves instead of as escapes.
- `photo-tagger config` and the GUI read a configuration value as a run does: a quoted `"4"` or
  `"true"` and a date count. `config` and `doctor` name a value that no run accepts.
- `config` and `doctor` name a `vocabulary` or `prompt_file` that does not exist, a folder where a
  file goes, and a `newer_than` that is not before `older_than`. They said that all is well, and
  then no run started.
- A table or a nested array where a configuration key takes a plain value stops a run, as `doctor`
  says. The run ignored it, or took `log_folder = []` as the current folder.
- A number or a date as a path in the configuration file (`skip_from = 2024`) counts from the folder
  of that file, as a path in quotes does. It counted from the current folder.
- `undo` of a run that still writes, such as a `watch`, keeps the photos that the run tags in the
  meantime for the next `undo`. They were dropped from its journal.
- When `undo` can put nothing back, it names the command for the run before. A sidecar deleted by
  hand kept its run the newest one, so a plain `undo` never got past it.
- `undo`, `set`, `show`, `doctor`, `vocabulary`, and a usage error print a long path on one line.
  They broke it at 80 columns when the output went to a pipe or a file.
- The log, `--csv-file`, `--json`, and the window show the first 500 characters of a provider's
  error. They held the whole HTML page that a gateway answered with, for each photo.
- Japanese, Chinese, Korean, or Russian text with a Latin letter or a short abbreviation (`Tシャツ`,
  `SUV`) is no longer flagged as mixed, and `--repair-language` no longer pays for a second call.
- Two runs that create the same `--cache-file` at the same moment both use it. One of them ran
  without a cache.
- After Ctrl-C, the log and telemetry no longer count the photos the run never reached as failed.
  The summary file has their number in `not_reached`; `failed_files` still lists them.
- `--csv-file` and `--json` list each photo once. One that failed and then came back in the retry
  pass had two rows, the first of them `failed`.
- A second Ctrl-C, with `--workers` above 1, no longer costs a run its summary, or the photos then
  in flight their lines in the skip list.
- An `api_key`, `api_base_url`, or `otel_endpoint` of the wrong type in the configuration file, such
  as an array, no longer appears in the warning or the usage error about it.
- `photo-tagger telemetry preview` shows the whole beacon. It left out the hardware on a new install
  and the names of your config keys, flags, and environment variables.
- A server address, a login, an email address, or a hexadecimal API key given as `--model` by
  mistake reaches a telemetry beacon only as `redacted`. Models of `xai-org` keep their names.
- Telemetry redacts every login in `--model`, also `org/user:password@4host` and `user@host`. It
  names a `.llamafile`, a `.pt` file given with its folder, and an alias such as `Qwen3.VL`.
- Telemetry drops the organization of a fine-tuned model also behind a URL, a host, or a provider
  (`openai/ft:gpt-4o:my-org:...`). Only an id at the very start of `--model` lost it.
- The telemetry notice of the CLI shows once more because 0.12.0 began to report videos (counts and
  coarse length ranges). It is shorter and links to the full list.
- Telemetry: a `watch` that an error or a closed `--json` reader ends after its first batch reports
  its session, as one that you stop does.
- Telemetry names the CPU model on Windows, not its family number. On Windows and Linux without an
  NVIDIA card, it names every GPU, not only the first, which is often the integrated one.
- Ctrl-C while the CLI waits for a telemetry beacon no longer reports a finished run twice, and no
  longer changes the exit code of a finished run or command to 130, or hides a crash.
- GUI: the telemetry beacon of a batch save names its failed writes `metadata-write`, as the CLI
  does. It sent only their number.
- GUI: telemetry counts a Save This Photo only when it wrote the photo, not when it failed or had
  nothing to write.
- GUI: text typed by hand stays when a watch, **Retry Failed**, **Retry Generation**, or a
  **Generate** that waited for the Live Photo check then generates the photo.
- GUI: a run does not start when the chosen vocabulary file cannot be read, as on the CLI; it wrote
  the model's own keywords instead.
- GUI: a save no longer says that a cleared title is gone when the photo's files could not be read
  as it was opened. The photo is read again the next time.
- GUI: **Remove** and **Clear List** ask again when a watch generated more photos while their
  question was open; those proposals were dropped without a word.
- GUI: a **Generate** that waited for the Live Photo check starts when an undo that ran meanwhile
  ends, not after some later run. The Live Photo clips leave the list then too.
- GUI: **Clear List** drops a **Generate** that waits for the Live Photo check; it started the run,
  with a model call for each photo just removed.
- GUI: **Save Settings as Defaults** removes the API key of another provider from the config file,
  and says so. The key went to the new provider's server before.
- GUI: settings are saved into the file that `$PHOTO_TAGGER_CONFIG` names also when it does not
  exist yet. They went into your own configuration file.
- GUI: a warning says when the configuration file cannot be used. The app started on the built-in
  settings without a word.
- GUI: a value of the wrong type in the config file, such as `extensions = ["jpg"]` or a quoted
  `"false"`, no longer stops the window from opening or switches the option on.
- GUI: a mistake in `sidecar_overrides` is shown at start, and the good entries still hold. A save
  wrote into the photos they protect.
- GUI: a mistake in the copyright settings stops a save with a message. The save left out the
  credit.
- GUI: `hint` in the config file's `[inference]` table reaches the model. Only the CLI sent it.
- GUI: **Build Vocabulary** asks before it replaces an existing file. A second build wiped the edits
  you made by hand.
- GUI: opening a photo whose caption or keywords hold a no-break space no longer counts as an edit,
  and a save keeps the space.
- GUI: photos dropped on a text field, such as Keywords or Description, join the list; the field
  typed their `file://` addresses before.
- GUI: **Remove** and the Delete key take the thumbnails selected in the grid off the list; Remove
  took their whole folder, and Delete did nothing.
- GUI: thumbnails no longer turn into grey tiles in a folder of more than 500 photos.
- GUI: an undo of **Save This Photo** keeps an edit that another program made between two saves of
  the photo. It put the file back as it was before the first save.
- GUI: an open thumbnail grid shows the photos that a folder watch or a drop adds to its folder.
- GUI: runs and **Save Settings as Defaults** keep the `[pacing]` values of the config file. A rest
  above 240 minutes became 240, and a window below 0.1 minutes became 0.1.
- GUI: **Watch Folder** understands a typed `~`, and asks before it watches a folder that is not
  there. It watched nothing without a word.
- GUI: copyright fields cleared in the dialog stay cleared after **Save Settings as Defaults** when
  the config file held them under `[output]`. The next run wrote the old name again.
- GUI: **Save Settings as Defaults** works with a config file that has `telemetry = false` at the
  top level. It refused to save anything. The opt-out stays.
- GUI: **Save After Generating** writes a photo that mixes writing systems also when the second
  request for it fails. It counted as failed and stayed unsaved, although its first answer was good.
- GUI: with a copyright set, **Cancel** and closing the window stop a save also before its first
  write. Both waited until the tags of every photo in the save were read.
- GUI: **Save Selected** finishes a title, description, or keyword list that you cleared when only
  the sidecar was written before. After you changed **Write To**, it still passed the photo over.
- GUI: **Save Selected** no longer freezes the window at its start when thousands of photos are on a
  network share. It looked for the sidecar of each one first.
- GUI: **Refresh** and **Test Connection** no longer freeze the window while the model server does
  not answer.
- `vocabulary` and **Build Vocabulary** refuse to write over the keyword export they read, or the
  report over the new file. The keywords that a build dropped were gone from the export.
- `watch` refuses an `--interval` or a `--settle` above a day. `--interval inf` ended in a
  traceback, and with `--settle inf` no new photo was ever tagged.
- Windows: a command whose reader closes the pipe early (`show --json | more`, then `q`) ends
  quietly, as on macOS and Linux, instead of with a traceback and a crash beacon.
- GUI: **Export CSV Report** adds `.csv` to the whole name that you type, and asks before that name
  replaces a file. `photos.2024-05` went over `photos.csv` without a word.
- GUI: **Check**, **Uncheck**, and **Check Only** in the right-click menu no longer freeze the
  window on a big folder. They took 3 s for 3000 photos.
- GUI: a grid with **Show > Selected** follows the checkboxes of the list and its right-click menu.
  It kept the photos that were checked before.
- GUI: when you remove the open photo, the next one in the list opens. The list lost its place, and
  the next arrow key started from the top.
- GUI: a folder that you collapse in the list stays collapsed. **Check All**, a search, and each
  photo that a folder watch added opened it again.
- GUI: the photo viewer zooms with the trackpad pinch, which did nothing, and Ctrl+scroll zooms by
  how far you scroll. Each small move was a whole step, and a sideways one zoomed out.
- GUI: a grid whose photos are all removed stops decoding their thumbnails. It kept a CPU busy until
  another folder opened.
- With backups off, undo names the copy that photo-tagger keeps of a photo that a failed write
  damaged. Only the log named it.
- `watch` and **Watch Folder** give a later RAW or JPEG of a shot the answer that the shot has, in
  whatever order the files land, and also when one failed at first (a write, or a copy cut short).
  They asked the model again.
- Telemetry: the first look-up of the CPU and the GPU takes at most 1.5 seconds, not 4. On a slow
  machine it outlasted the wait at the exit, and no CLI beacon arrived.
- `config` no longer names the environment as the source of a URL and an API key that no command
  uses, when the file holds a `provider_name` that does not exist.
- `packaging/build_macos_app.sh` works with GNU coreutils first in `PATH`, and stops when it cannot
  make the icon. It built an app with the icon of PyInstaller.
- `--notify-sound` rings the terminal bell again on a machine that has no sound player. The progress
  bar swallowed it.
- `vocabulary --help` names the `--from-export` flag. It named `--export`, which does not exist.
- GUI: the preview, the photo viewer, and the thumbnails are sharp on a Retina or a scaled Windows
  screen. They were drawn at half its resolution, and **100%** in the viewer showed 200%.
- GUI: the photo viewer stops the zoom of a large photo at about 4:1, to save memory. At 8:1 its
  picture took 1.6 GB.
- GUI: in Portuguese, the note about Live Photo clips left out of the list is no longer in English,
  and the tooltip of **Send Anonymous Telemetry** no longer says everything twice.
- GUI: a screen reader names the photo list, the search box, and each **Existing** and **New**
  field. The preview takes the Tab key, and Enter or Space on it opens the photo viewer.
- GUI: the status line no longer counts the last photo after you remove it.
- GUI: photos added from a slow network share show in the list at once. The window looked for the
  sidecar of each one first, and froze meanwhile.
- GUI: a click on the preview of a big RAW file no longer freezes the window until the photo viewer
  opens.
- GUI: **Watch Folder** tries a photo whose generation failed again, after 5 minutes and then longer
  waits, up to 8 times, as `watch` does. It gave up, and a saving watch never wrote the photo. It
  also tries again when it could not read the prompt or vocabulary file.

## [0.12.0](https://github.com/jbsilva/photo-tagger/compare/v0.11.1...v0.12.0) - 2026-12-22

This release also includes everything in 0.12.0b1 below: video tagging and RAW+JPEG pairs.

### Added

- `watch` tries a photo that failed again, after 5 minutes and then longer waits, up to 8 times. The
  summary file names the photos that no retry can fix in `permanently_failed_files`.
- GUI: icons show where a save writes, per photo in the list and the detail pane, and for the batch
  in the status bar: amber into the photo file, red with no backup. A status-bar icon flips the
  backup.

### Fixed

- A rerun with nothing new no longer rewrites a photo that Lightroom saved since. Lightroom drops
  copies of some tags, and putting them back moved the file's modified date.
- GUI: **Save This Photo** writes only the fields you edited on a photo you did not generate, as
  **Save Selected** does, and says when there is nothing to save.
- `watch` and `set` read the config keys that share a command name: `vocabulary`, `set_tags`, and
  the `[telemetry]` opt-out, which `watch` ignored.
- A run with several workers on photos and videos no longer fails photos with "bound to a different
  event loop" after a worker analyzed a video.
- A keyword longer than IPTC's 64 bytes no longer reads back as a second, cut keyword, which the
  next save wrote into XMP.
- `--duty` rests during a `watch` that tags one photo per batch; it never rested before.
- `tag`, `watch`, `show`, `set`, and `vocabulary` stop with a clear message when ExifTool is older
  than 13.00, as Ubuntu 24.04's is; they crashed before.
- A telemetry state file that is not UTF-8 no longer stops `tag`, `watch`, or `telemetry off`.
- Undo no longer skips a photo whose name holds a Unicode line separator.
- Undo restores a photo that a failed or interrupted write had already changed, and no longer fails
  for good on a photo of another owner in a shared folder.
- A write that raises fails one photo, not its whole shoot batch.
- `--set` keeps a value's leading space; the file was rewritten on every run before.
- Videos: a one-frame clip is tagged, an extreme aspect ratio no longer breaks the sheet, HDR colors
  follow the stream's own matrix (each video is decoded once more), and a playlist renamed to `.mp4`
  is refused.
- A PNG with a transparent color is shown to the model on white, and a panorama DNG under Deflate no
  longer fails.
- A skip list that is not UTF-8 is a clear error, and `telemetry off` fails when it cannot store the
  choice.
- The console log has colors only on a terminal, so `2> run.log` stays plain text, and `NO_COLOR`
  works.
- Vocabulary: Hindi, Thai, Arabic, and Hebrew words that differ by a sign or a tone mark no longer
  match each other; `é` typed as two characters is one term; "brownies", "axes", and "quizzes" find
  their terms.
- `vocabulary build` picks the same spelling on every run, counts all spellings of a keyword for
  `--max-terms`, keeps the synonyms of terms that `--organize` folds, and counts the files of one
  shot once.
- GUI: an automatic retry keeps the edits made by hand, and undo refreshes both photos of a RAW+JPEG
  pair.
- GUI: a photo whose metadata could not be read is read again when it is reopened, and a config file
  that is not UTF-8 shows a warning.
- GUI: the harmonization after a run changes only the photos of that run, and its closing line keeps
  the notes about failures.

### Changed

- photo-tagger now requires Python 3.15. To move a uv install made under Python 3.14, run
  `uv tool upgrade --python 3.15 photo-tagger`.
- Each command starts faster: it no longer loads logfire, which nothing here uses.

## [0.12.0b1](https://github.com/jbsilva/photo-tagger/compare/v0.11.1...v0.12.0b1) - 2026-12-19

### Added

- A RAW and a JPEG with the same name, folder, and capture time count as one photo. The model sees
  the JPEG once, and both files get the same metadata. `--no-pair-raw-jpeg` (`pair_raw_jpeg` in
  `[output]`) turns this off. `watch` and the GUI's watch pair the two files also when they arrive
  in different polls ([#18](https://github.com/jbsilva/photo-tagger/issues/18)).
- Videos: a folder scan tags its videos too (`--no-videos` leaves them out), from one contact sheet
  of their frames, into a `clip.mp4.xmp` sidecar. Without the `video` extra, `tag` and `watch` skip
  them with a note. The clip of an iPhone Live Photo is skipped, HDR frames are tone-mapped, videos
  join shoots, and a cached rerun does not decode the video again. `--video-layout frames` sends the
  frames as separate images. The GUI has an Include videos box
  ([#19](https://github.com/jbsilva/photo-tagger/issues/19)).

### Fixed

- `--preserve-title` and `--preserve-description` keep only a caption in a file that the save
  writes. A JPEG embedded under `--sidecar-mode raw` no longer keeps the title of its RAW's sidecar.
- A RAW whose paired JPEG does not decode (for example, a JPEG cut short by a failed card copy) is
  analyzed from its own pixels and no longer fails with the JPEG.
- A JPEG that creates the `IMG.xmp` it shares with its RAW starts it from the RAW's own XMP, as the
  RAW does. The rating and rights the camera wrote into the RAW are no longer hidden.
- On Linux, two threads that started ExifTool at the same moment hung a run with `--workers`,
  `watch`, or the desktop app. This no longer occurs.

## [0.11.1](https://github.com/jbsilva/photo-tagger/compare/v0.11.0...v0.11.1) - 2026-12-10

### Fixed

- If the IPTC digest matched before a write, and each IPTC tag that the write changes has its XMP
  partner, photo-tagger now updates `Photoshop:IPTCDigest`. ExifTool and Lightroom then no longer
  report the XMP as out of sync ([#17](https://github.com/jbsilva/photo-tagger/issues/17)).

## [0.11.0](https://github.com/jbsilva/photo-tagger/compare/v0.10.1...v0.11.0) - 2026-12-09

### Added

- `--max-keyword-depth N` (`max_keyword_depth` in `[output]`) limits new keyword hierarchies to N
  levels. `1` writes flat keywords only. `2` writes `Animal|Bird|Duck` as `Animal|Duck`.
- `undo` works on the second run over a file too. A run that finds an `*_original` from an earlier
  run copies the file next to its journal first (up to 2 GiB per run, kept for the 5 newest runs),
  and its undo restores from that copy.
- Without `--cache-file`, two copies of a photo in one run cost one model call, not two. The run
  hashes the image data only when two of its files have the same size.
- With `--vocabulary`, the end of a run names the unmatched keywords that are close to a term
  (`Ospray` to `Osprey`), in the log and in the summary's `vocabulary_near` field, so you can add
  them as synonyms.
- `--config PATH` on any command reads that configuration file, as `PHOTO_TAGGER_CONFIG` does.
  `photo-tagger config` prints each setting and where its value came from (the file, the
  environment, or the default), and `config path` prints the path of the file.
- `--vocabulary` matches a keyword that lacks an accent to the term the file spells with one
  (`Sao Paulo` to `São Paulo`), unless the file holds both spellings (`Ano` and `Año`).
- `photo-tagger telemetry` says whether beacons are sent and which switch decides. `telemetry off`
  and `telemetry on` store a choice that the CLI and the GUI share, and `telemetry preview` prints a
  beacon as your machine would send it. A toggle checked by hand in the GUI now overrules
  `DO_NOT_TRACK` for the CLI too, as a cleared one already turned the CLI off.
- photo-tagger warns about each key in `config.toml` that it does not read, such as a typo or a key
  that a release renamed. For a renamed key, the warning names the new one. `doctor` lists them too.
- `doctor` marks a check that passes with something worth a look as `NOTE`, and still exits 0.
- photo-tagger warns when it sends an API key over plain `http://` to another machine, where anyone
  on the network can read it.

### Changed

- After each write, photo-tagger reads the written tags back. A tag that ExifTool dropped without a
  warning (an EXIF tag in a PNG) now fails the photo, as a refused value does, so the run reports it
  instead of writing it again on every run.
- `vocabulary` prints its errors to stderr, as `show` and `set` do.
- `--frequency-penalty 0` leaves the parameter out of the request, so reasoning models and gateways
  that refuse it work.
- With `--workers` above 1 and `--session-gap`, a batch keeps one set of worker threads and ExifTool
  processes for all its shoots. Before, each shoot started new ones, and each one-photo shoot opened
  two more ExifTool processes.
- The CLI starts about 0.4 s faster. It loads the model libraries only in the commands that call a
  model, so `--help`, `show`, `set`, `undo`, and `doctor` no longer wait for them.
- `--vocabulary` no longer matches a keyword by edit distance, which rewrote real words into other
  real words (`Bride` into `Bridge`, `Cattle` into `Castle`). Case, punctuation, spacing, and
  English plurals still match. In other languages, an added ending matches (`Landschaften` to
  `Landschaft`), by the same rule as `--session-gap`. Declare other variants as `{synonyms}`.
- `--session-gap` no longer merges two close words of one shoot (`Bride` and `Bridge`). In English
  it merges only plurals. In other languages, a variant must add an ending to the word it joins
  (`Landschaften` to `Landschaft`).
- A path in the configuration file can start with `~`, and a relative path counts from the folder of
  the configuration file instead of the current folder. `doctor` lists every path as it reads it.
  Before, `vocabulary = "~/keywords.txt"` failed, and `log_folder = "logs"` made a `logs` folder
  wherever the command ran, a photo library included. If a relative path in your file meant the
  folder you run photo-tagger from, make it absolute.
- The top-level `language` key in `config.toml` is now `interface_language`, so it cannot be taken
  for the `[inference] output_language`. Rename it in your file: a `language` key left there draws a
  warning. The `--lang` alias is gone; use `--output-language`.
- The retry pass skips a photo that failed with HTTP 422, or that Pillow refused as too large.
  Waiting does not fix these, so the second call was wasted.
- Writes go into the photo in place, so it keeps its Finder tags, creation date, symlinks, and hard
  links. The `*_original` backup is now a copy, and undo copies it back into the file. A write with
  no fresh backup keeps a `*.photo-tagger-*.tmp` copy until it ends. If the write fails after it
  changed the file (a full disk, Ctrl-C), that copy or the backup stays, and the log names it.
- A configuration file that is not valid TOML, or cannot be read, stops the CLI with exit 2 and
  names the problem. So does a `PHOTO_TAGGER_CONFIG` that names no file. Before, the run went on
  with all defaults. `doctor` still runs and reports it.
- photo-tagger needs ExifTool 13.00 or later. An older one stops the run with a clear message, and
  `doctor` shows the version it found.
- The CLI writes its logs to `~/.local/state/photo-tagger/logs` instead of `./logs` in the current
  folder, and deletes log files older than 10 days. Before, old logs were never deleted.
- The inference cache key now hashes your prompt, hint, and vocabulary terms, not the prompt text
  built from them. Cached results from runs with `--hint` or `--vocabulary` are not reused once.
- GUI: generation uses the `[inference]`, `[provider] retries`, `max_keywords`, and `prompt_file`
  settings, as the CLI does, and shares the CLI's cache entries. Results the GUI cached before are
  not reused once.
- With `--workers`, each worker reuses one ExifTool process instead of starting one per photo.
- Numeric settings are checked against their range from flags, the environment, and `config.toml`
  alike, so a value such as `temperature = 2.5` now stops the run.
- Environment variables now beat `config.toml` in the CLI. The order is CLI, then environment, then
  configuration file, then built-in default, `OTEL_EXPORTER_OTLP_*` included. The desktop app takes
  its settings from the configuration file only. If you export a variable such as `OPENAI_API_KEY`
  and also set that value in the file, the exported one now wins. The log names each setting the
  environment changed.
- With `--preserve-copyright`, a sidecar write also keeps a notice embedded in the photo, so the
  sidecar cannot hide it. `--no-preserve-copyright-from-photo` checks only the sidecar.

### Removed

- The settings environment variables now start with `PHOTO_TAGGER_`, and the old bare names no
  longer work. To migrate, add the prefix: `TEMPERATURE` becomes `PHOTO_TAGGER_TEMPERATURE`, and so
  on for `RETRIES`, `MAX_TOKENS`, `JPEG_DIMENSIONS`, `JPEG_QUALITY`, `TIMEOUT_SECONDS`,
  `FREQUENCY_PENALTY`, `DUTY_PERCENT`, `BATTERY_FLOOR`, `BATTERY_RESUME`, `WORK_MINUTES`, and
  `MAX_PAUSE_MINUTES`. The one exception is `MODEL_NAME`, which becomes `PHOTO_TAGGER_MODEL`.
  `doctor` names each old variable that is still set. Provider URL and key variables such as
  `OPENAI_API_KEY` keep their names.
- photo-tagger no longer reads `.photo-tagger.toml` from the current folder, because an untrusted
  folder could change `exiftool_path`, provider URLs, or prompts. A warning names the ignored file;
  set `PHOTO_TAGGER_CONFIG` to it or move it to `~/.config/photo-tagger/config.toml`.

### Fixed

- GUI: with **Harmonize** chained after a run, the run-finished alert comes when harmonization ends.
  Before, it came when generation ended, before the keywords were harmonized.
- `--session-gap` reads a capture time corrected in the XMP sidecar, and dates a photo without one
  by its `CreateDate` or `DateCreated`. Before, it read only the photo's own `DateTimeOriginal` and
  fell back to the file time.
- A list in `config.toml` with items of the wrong type (`set_tags = [123]`) is reported and ignored
  like any other bad value. Before, it passed the check and failed later in the run.
- `--session-gap` in a language other than English no longer merges words that only share a stem
  (`Fotograf` and `Fotografie`), and never merges two terms your `--vocabulary` lists separately.
- The desktop app refuses an empty `prompt_file` with a warning, as the CLI does. Before, it sent
  the default prompt without a word.
- `photo-tagger vocabulary --from-export` keeps each `{synonym}` of the export on its keyword in the
  file it writes. Before, every synonym became a keyword of its own.
- `--vocabulary` and `--session-gap` match `Lens` to `Lenses` and `Gas` to `Gases`. Before, the
  plural rules read `Lens` as a plural of `Len`. They also match common irregular plurals: `Leaves`
  to `Leaf`, `Wolves` to `Wolf`, `Mice` to `Mouse`, `Volcanoes` to `Volcano`.
- `--vocabulary` files the parents of a one-line path under their own chain: `Bird` in
  `Animal|Bird|Osprey` lands as `Bird<Animal`. It also matches a decomposed accent, counts a tab as
  4 columns of indent, and no longer folds `glasses` into `glass` or `news` into `new`. Cached
  results stay valid.
- The desktop app refuses a number out of range in `config.toml` (a `temperature` of 9, a
  `jpeg_quality` of 0) with a warning in the log, and uses the built-in value, as the CLI already
  did. A number or a table as `exiftool_path` is ignored too; before, it stopped the window from
  opening.
- The prompt names which GPS number is the latitude and which is the longitude
  (`latitude 38.7, longitude -9.1`). Before, the model got two bare numbers. Cached results stay
  valid.
- A recursive scan logs each symlinked folder it does not follow (`directory_symlink_not_followed`),
  so a photo missing from a run can be traced. The `--skip-from` list gets a newline before a new
  entry when its last line has none, and a path entry with `./` or `//` still matches.
- `photo-tagger vocabulary` and the GUI builder count a RAW+JPEG pair (same folder, same name) as
  one photo. Before, each keyword of a pair got two votes, so `--min-uses 2` kept terms that only
  one shot used.
- GUI: opening a photo no longer freezes the window while ExifTool reads its metadata. The fields
  stay off until the read lands, so nothing typed races the values it fills in.
- GUI: **Save This Photo** writes in the background, so the window no longer freezes while ExifTool
  writes the photo (seconds on a network share).
- GUI: opening a photo no longer freezes the window while its preview decodes, which takes seconds
  for a large RAW file. The preview loads in the background, one photo at a time.
- GUI: a setting changed while a batch runs now applies to the next batch. The batch's retry pass,
  mixed-script pass, and shoot harmonization keep the model, language, vocabulary, and prompt the
  batch began with.
- GUI: **Remove** and **Clear List** ask before they drop photos with unsaved proposals or edits, as
  closing the window does. Before, the work was lost without a word.
- A prompt file that is not UTF-8 stops the run with a message, in the CLI and the GUI. Before, the
  CLI stopped with a traceback. GUI: a folder named like `<2024>` shows as written in the Back and
  Forward tooltips.
- Telemetry collector: a request with a negative `Content-Length` is refused, and a refused method
  gets an `Allow: POST` header.
- Telemetry turned off in the GUI stays off for the CLI. The GUI's disclosure counts as shown only
  once its dialog is closed, and a crash in the GUI follows the toggle as it is in the window, even
  when saving the choice failed. Before, the CLI kept sending, and a crash while the dialog was open
  hid the disclosure for good.
- Telemetry sends `redacted` as the model name when `--model` holds what looks like an API key or a
  `user:password@host` login. Before, a key typed into the wrong flag was sent as it was.
- Telemetry sends only the model name of a model served from a private registry (`llava:latest`, not
  `ollama.corp:5000/llava:latest`). Crash beacons no longer take your own folder named
  `photo_tagger` for the package and name the scripts in it.
- `--vocabulary` keeps every tree a term sits in (`Animal|Bird|Crane` and
  `Machine|Construction|Crane`), and picks the one the model's parents point to. Before, the second
  replaced the first. With `--vocabulary-strict`, a chain whose leaf the file lacks keeps its
  nearest known parent instead of being dropped.
- On Windows, saving a report, the configuration, or a journal tries again for about a second when a
  virus scanner holds the file. Before, the save failed.
- On Windows, the GUI's ExifTool check no longer flashes a console window, nor do the notifier and
  the telemetry hardware probe.
- An `undo` stopped with Ctrl-C drops the files it already put back from the journal. Before, the
  next `undo` found them changed and refused them.
- A notice template drops control characters from the tags it reads (such as a camera's NUL
  padding). A tag over 256 characters (a caption pasted into a name field) counts as missing, so the
  template's fallback is written.
- `--repair-language` leaves a Greek letter in a camera or unit name (`Sony α7IV`, `50μm`) alone.
- `--repair-language` asks about a photo once. If the repair comes back mixed again (the photo shows
  that text, such as a sign), the cache notes it, and later runs do not pay for the repair again.
  Before, such a title was flagged as mixed, and the model was asked again.
- A path flag written as `--vocabulary=~/keywords.txt` expands the `~`. A shell does not expand it
  after `=`, so before, the path named a folder called `~` in the current folder.
- A photo with nothing left to write (every field switched off or kept as the photo has it) counts
  as done. Before, it failed, and the retry pass asked the model again.
- A photo whose XMP sidecar holds keywords is read with the sidecar's keywords only, as Lightroom
  reads a RAW. Before, the photo's own keywords were added back, so a set saved to the sidecar to
  replace them returned on the next run.
- GUI: emptying a title or description by hand and saving clears it in the file. Before, an empty
  field left the old text in place. When only the XMP sidecar is written and the image file still
  holds the text, the status line says so: save into the image file to remove it.
- GUI: **Save Selected** saves photos edited by hand that were never generated, and a copyright
  stamp keeps their edits. Before, they were skipped, or only the notice was written.
- `PHOTO_TAGGER_EXIFTOOL` and `exiftool_path` expand a leading `~`. Before, `~` was read as a folder
  named `~`. A relative `exiftool_path` counts from the folder of the configuration file, and a
  relative `PHOTO_TAGGER_EXIFTOOL` from the current folder.
- GUI: Build Vocabulary keeps its "Working..." line when it is opened again during a build, and asks
  "Use this vocabulary?" over the main window when the dialog was closed before the build ended.
- GUI: the Language menu checks the language in effect when `interface_language` is spelled another
  way (`pt-br`) or names a language without a catalog. Before, no entry was checked.
- GUI: in the flat list, Up stops at the folder that holds all the photos. Before, it climbed to the
  drive's root, through grids that showed nothing.
- GUI: a folder grid filtered by status (such as Saved or Failed) follows a run as it goes. Before,
  a photo whose status changed kept its place until the filter was picked again.
- GUI: a thumbnail opens its photo even when the search hides that photo's row in the list. Before,
  the click did nothing.
- GUI: **Select > Check Only > Untagged** (or **No copyright**) leaves a photo the scan could not
  read as it was. Before, it unchecked it as if it were tagged.
- GUI: **Add Photos...** adds the picked photos when the **File types** box is blank. Before, it
  added nothing.
- GUI: what you type in a photo while a run goes on stays when that photo's proposal comes in. The
  proposal fills only the fields you did not edit. Before, it replaced your text as you typed.
- GUI: **Save Settings as Defaults** asks before it writes a base URL that holds a user name, a
  password, or a key (`?api-key=...`) into the configuration file as plain text.
- A new sidecar for a RAW starts with the XMP the RAW itself carries (rating, creator, rights).
  Lightroom reads a RAW's metadata from its sidecar, so before, these vanished from its view.
- A save keeps the top-level keywords Lightroom writes without a `|` (such as `Places`). Before,
  they were dropped from `HierarchicalSubject`. A keyword like `Animal<Animal` is one level.
- Undo of a RAW+JPEG pair that `--workers` saved at the same time no longer leaves an
  `IMG.xmp_original` behind.
- A `--newer-than` or `--older-than` that is no ISO 8601 date is a usage error (exit 2) that names
  the format, before the run starts. Before, it exited 1.
- `set` counts a photo that already held the values asked for apart from the ones it wrote, and says
  so. Before, it counted that photo as written, although no file changed.
- `show` and `set` print their errors to stderr, so `show --json | jq` reads only the report. A
  Ctrl-C during `set` says how many photos were written and where the undo journal is.
- Pacing on Linux reads the charge of every battery a laptop has, and skips an empty bay. Before, it
  read the first battery only.
- Log lines print above the progress bar instead of breaking it in two.
- The CLI's `--csv-file` fills `existing_title` and `existing_description`. They were always empty.
- A run with nothing left to tag writes zeros to `--summary-file`. Before, the file kept the numbers
  of the last run that tagged.
- `--json` lines carry `written_keywords` and `error`. An error text in the CSV, the NDJSON, the
  log, or the GUI no longer shows a key or password from a URL, nor the API key itself.
- `undo` steps back one run at a time: a run whose files are all back leaves the list, and a partial
  undo keeps only what is left, so `undo --force` can finish it. A journal that is not UTF-8 gives a
  clear error, and `--dry-run` says "would be put back".
- `--repair-language` no longer accepts an English repair that came back entirely in another script,
  asks for a transliteration of text the photo shows, and reports Japanese words with a long vowel
  (`ラーメン`) whole.
- A photo whose metadata write failed is written again in the retry pass without a second model
  call. Before, the model was asked again, and a paid API billed both answers.
- Failed photos are sorted into the right category in summaries and telemetry: provider errors,
  connection drops, and unreadable metadata used to count as "other". A photo that cannot be
  decoded, is gone, or may not be opened is not retried.
- Ollama accepts a model name without its tag (`llava` for `llava:latest`), as Ollama itself does. A
  custom OpenAI-compatible gateway that has no model list (404) no longer stops the run. `doctor`
  passes it with a note, because a mistyped URL also answers 404.
- A provider URL with a query string keeps it, and a malformed URL or port gives a clear error
  instead of a traceback. `OTEL_EXPORTER_OTLP_ENDPOINT` keeps its query string too.
- A `--provider` that differs from the one in `config.toml` no longer takes that file's URL or API
  key. Before, an OpenAI key could go to a saved LM Studio address, or a saved key to Ollama.
- GUI: cancelling a run puts each photo it did not reach back in its old state. Before, a saved
  photo came back as unsaved.
- GUI: a photo whose save failed says so, and Retry Failed leaves it alone instead of generating it
  again over your edits. A successful generation turns Save back on for a photo that could not be
  read when it was first opened.
- `--preserve-copyright` stops on a photo whose file name ExifTool cannot be sent (a line break in
  it), instead of reading it as holding no notice and writing over the real one.
- GUI: a configuration value of the wrong kind (`retries = "four"`, an unknown `sidecar_mode`) is
  ignored with a warning in the log, and the built-in default applies. Before, it crashed a part of
  the window later.
- `watch` goes on after a batch that could not run at all (for example, a provider that is down for
  a while), and offers its photos again 5 minutes later. Before, the first such batch ended the
  watch.
- `watch` waits until a photo that arrives during the watch has held still for the settle time.
  Before, a copy that kept the camera's old file time could be tagged while it was still being
  written.
- `vocabulary --organize` names its categories in the catalog's language (`--output-language`, or
  the GUI's metadata language), and stops with exit 1 when every request to the model fails. Before,
  a German catalog got English categories, and a failed run wrote an unorganized file.
- `vocabulary` counts the spellings of one keyword together for `--min-uses` (`Osprey` once and
  `Ospreys` once make two uses), and no longer treats keywords made only of symbols as one keyword.
- `vocabulary --from-export` alone keeps every term of the export: `--min-uses` counts uses in
  photos, which an export does not list. Unset, it is now 1 for such a build and 2 for one from
  photos; a value you set is kept, with a warning for an export. The GUI's **Used at least this
  often** has an **Automatic** setting for the same rule. A build that keeps no keyword writes no
  file and exits 1. Before, it wrote a file of comments that `--vocabulary` refused, and exited 0.
- Photos with a color profile (Display P3 from a phone, Adobe RGB or ProPhoto from an export) reach
  the model converted to sRGB, and Lab and 32-bit float images keep their colors. Before, their
  colors shifted, and a Lab image came out in false colors.
- A RAW file that rawpy cannot decode fails with a clear message. Before, the camera's small preview
  inside it (160x120 in a NEF or ARW) went to the model, which described a blurred stamp.
- A photo with a damaged XMP sidecar, or one that vanished, fails instead of being written as if it
  had no metadata. `set` writes nothing when it cannot read the notices it must preserve.
- A value ExifTool refuses to store, such as `--set XMP-xmp:Rating=five`, fails the photo and is
  named in the log. Before, the photo was reported as written, and every run wrote it again.
- Sidecars named the digiKam and darktable way (`IMG.CR3.xmp`) are read and written. Before, their
  keywords went unread and a save made a second sidecar.
- A `--set` tag written in another spelling (`xmp-dc:title`) replaces the generated value. Before,
  both stayed and every run rewrote the file.
- A quoted or unclear `[telemetry] enabled` value (such as `"false"`) counts as off. Before, it
  switched telemetry on.
- `tag` and `watch` say why they stop on an error such as a copyright template that does not parse.
  Before, they ended with exit 1 and no message.
- A title or description of only spaces from the model is refused and asked for again, instead of
  being written over the photo's real one.
- GUI: a save never writes photos of an earlier batch that you left unchecked, and a manual Generate
  during a watch that saves no longer saves without review.
- `--overwrite-keywords` (and Overwrite in the window) now replaces every keyword list, including
  the Lightroom hierarchy, and clearing all keywords removes them. Before, old keywords could come
  back.
- A caption stored only in IPTC (`Caption-Abstract`) is read, kept by `--preserve-description`, and
  shown by `show`. A save writes the new description there too, so the old one no longer lingers.
- HEIC and HEIF photos, the format iPhones save, can be tagged. Before, every one failed with
  "cannot identify image file". This adds the `pillow-heif` dependency.
- Photos up to 500 megapixels open, for example from 200 MP phone cameras. Before, anything over 179
  MP failed as a "decompression bomb".
- RAW photos reach the model with the camera's white balance, not a daylight default that turned
  indoor photos orange.
- 16-bit grayscale PNG and TIFF files, such as film scans, reach the model in their real tones.
  Before, they arrived almost entirely white.
- Folder scans skip hidden files and folders (macOS `._` files, `.Trashes`) and NAS system folders
  such as Synology's `@eaDir`, which hold thumbnails of every photo.
- `--skip-from` accepts a file that does not exist yet and skips nothing, so the documented resume
  recipe works on the first run. Unless `--append-to-skip-file` names the same file, a missing file
  draws a warning, since a typo there tags the whole library again.
- With `--workers` above 1, model calls no longer fail with "bound to a different event loop". About
  a third of the photos failed before. Each worker now has its own connection to the model server.
- A timed-out model request is sent once more, not twice, so `--timeout-seconds 60` no longer allows
  about three minutes per request.
- LM Studio and llama.cpp no longer receive `OPENAI_API_KEY` when they have no key of their own. The
  OpenAI SDK read it by itself and sent it to their URL.
- An XMP city and country are read again: they reach the prompt, `show`, the CSV report, and the
  window. Before, only the IPTC values were found.
- Writing a title, description, or copyright notice keeps the other languages of that field. Before,
  a save deleted a German caption, for example.
- GUI: saving a RAW and a JPEG that share one sidecar keeps the keywords of both. Before, the second
  save dropped the keywords the first had just written.
- Keywords and titles that look like numbers keep their text: `2024.10` no longer turns into
  `2024.1`, and `1e3` no longer into `1000.0`, when a photo is read and written again.
- A relative `XDG_STATE_HOME` is ignored, so undo journals no longer land in the current folder.
- GUI: **Save** and **Generate** stay off for the open photo while a run is in flight.
- With `--workers`, a RAW and a JPEG that share one sidecar no longer drop each other's keywords.
- A photo whose metadata cannot be read now fails, in the CLI and the GUI, instead of having its
  keywords and title replaced.
- GUI: closing the window during a model call no longer crashes, and a background save keeps what
  you typed in the open photo.
- GUI: closing the window during a model call takes at most about 5 seconds. Before, it waited for
  the model's answer. A save in progress still finishes the photo it is writing.
- GUI: **Cancel** during **Harmonize** keeps the keywords, and an ExifTool that cannot start fails
  each photo with its reason.
- GUI: **Save Settings as Defaults** writes valid TOML for a value with line breaks.
- `vocabulary` writes its files atomically and creates missing parent folders.
- The macOS app includes the telemetry hardware probe and a valid bundle version.
- `--telemetry=false` now also stops the crash beacon, and `--help` and `--version` no longer start
  the hardware probes.
- `watch` waits the settle time for a photo stamped in the future too. Before, a copy from a camera
  whose clock runs ahead could be tagged before it was complete.
- The Deflate DNG decoder refuses an image over 250 MP before it allocates the pixels.
- A folder scan skips a file it cannot inspect, and logs a folder it cannot list. Before, such a
  file ended the scan, and an unreadable subfolder was left out without a word.
- With `--workers`, a photo whose ExifTool could not start now fails with its reason in the reports,
  and the CSV report's `error` column is filled.
- `vocabulary` reads Lightroom's CSV keyword export and counts a shared parent once per photo.
  `--organize` keeps the keyword itself, and one parent path, when a chain is too deep.
- A reader that stops early, as in `--json | head`, now ends the run at once and quietly. Before,
  tagging went on and the run exited with 120.
- `watch` checks its options at startup and counts only the photos it tagged, and runs that start in
  the same second no longer share a log file.
- `doctor`, `show`, `set`, and `undo` print file names with square brackets as they are, and `show`
  and `set` say when ExifTool is missing.
- `[output] dry_run` and `[display] json_output` no longer apply to `undo`, `set`, or `show`, and
  `--notify-sound=false` no longer turns off a saved `notify = true`.
- GUI: the window no longer takes `MODEL_NAME`, `TEMPERATURE`, or the pacing variables from the
  environment as its defaults, so **Save Settings as Defaults** cannot write them into
  `config.toml`.
- CSV reports also neutralize a cell that starts with `|`, or with `=` behind a zero-width space. A
  spreadsheet could read either as a command or a formula.
- Undoing a RAW+JPEG pair that shared a new sidecar no longer leaves an `_original` backup, and undo
  counts files instead of journal lines.
- `--set` refuses a bare group name such as `XMP=`, `EXIF=`, or `Canon=` (the maker notes), which
  ExifTool reads as "every tag in that block" and would wipe.
- `--set` refuses more ExifTool option names (such as `if` and `execute`) and names that end in `-`.
  Notice templates handle `%G` and `%%` on a photo dated only by its year.
- XMP sidecars no longer get the IPTC and EXIF tags that ExifTool dropped, and PNG writes skip IPTC.
  IPTC text in unmarked UTF-8 now reads back correctly.
- A save writes to an existing `IMG.XMP` sidecar instead of creating a second `IMG.xmp` beside it.
- A damaged DNG whose tags name one large value many times now fails at once. Before, it could read
  a terabyte from a small file.
- `--vocabulary` now matches `bow tie` to a term `Bow ties`, and no longer reads the `'s` of a term
  such as `Bird's` as a plural. Before, `Bow ties` became `Bow ty`.
- A generated keyword with a `|` inside a level, such as `Duck<Animal|Bird`, now writes every parent
  path. Before, a second run on the same photo added a parent path with the wrong capitalization.
- A damaged DNG file now fails as an image-read error. Before, some raised another error, asked for
  terabytes of memory, or gave an all-black image.

### Security

- A new XMP sidecar is never created through a symlink that points nowhere. Before, such a link at
  the sidecar's name placed the new file wherever it pointed.
- The telemetry collector refuses a beacon whose session ID is not a UUID, and its replies tell
  browsers not to sniff or cache them.
- The CLI's log file is owner-only from the moment it exists, in an owner-only folder. Before,
  another user could open it in the moment before its mode was set and read what came later.
- Keywords in the prompts of `vocabulary --organize` and of `--repair-language` are flattened to one
  line, as EXIF values already were, so a keyword cannot fake a line of instructions.
- Undo journals are created readable by their owner alone. A journal names every photo a run wrote,
  with its folders.
- The telemetry collector accepts only the fields photo-tagger sends, so a client can no longer set
  its own sample weight. It refuses a request that is not JSON before it reads the body, and an
  install id that is not a UUID.
- Crash beacons hide the function name of a frame whose module they cannot name, such as your own
  script, as they already hid its module.
- Crash beacons send `?` for an exception class that your own script or plugin defines, and for its
  module. Before, both names were sent as they were.
- Logs, `doctor`, and error messages hide the user name, password, query values, and fragment of
  provider and OpenTelemetry URLs.
- GUI: **Save Settings as Defaults** no longer writes `OPENAI_API_KEY` or `OPENAI_BASE_URL` from the
  environment into `config.toml`.
- CSV reports also neutralize a formula after leading spaces, tabs, or line breaks, and EXIF values
  in the prompt are flattened to one line, so photo metadata cannot fake a prompt section.
- `undo` refuses journal entries that point at a symlink, name a backup outside the photo's folder,
  or hold malformed values.
- `set` refuses the numbered ExifTool options (`if0=`, `execute1=`) and `api`, `charset`, `d`, and
  `sep`, as it already refused `if` and `execute`.
- A file name with a line break or a leading `-` can no longer pass options to ExifTool. A bulk scan
  skips such a file and reads the rest of the folder.

## [0.10.1](https://github.com/jbsilva/photo-tagger/compare/v0.10.0...v0.10.1) - 2026-10-26

### Changed

- The documentation moved to <https://docs.tagger.photo/>. The old address sends you there.

### Fixed

- DNG files from the Insta360 X6 no longer fail with an image-read error. LibRaw cannot decode their
  Deflate-compressed integer data, so photo-tagger decodes it itself.
- If a background job that the GUI let go of comes to an end, the GUI no longer crashes with a
  segmentation fault. A thumbnail decode after **Remove Unchecked** was one way to cause it.

## [0.10.0](https://github.com/jbsilva/photo-tagger/compare/v0.9.0...v0.10.0) - 2026-10-11

### Added

- `--artist`, `--copyright`, `--rights`, `--marked`, and `--set TAG=VALUE` write your credit and
  notice into EXIF, XMP, and IPTC. `{year}` comes from each photo's capture date, and a placeholder
  can chain tags with a fallback (`{EXIF:Artist|"Unknown"}`). A photo keeps the notice and the
  creator it has, unless you pass `--no-preserve-copyright`. `--set` takes only metadata tags (not
  `FileName` or `Directory`), and `--no-write-copyright` skips the whole block for one run. The
  configuration table is `[copyright]`.
- `photo-tagger set` writes those fields with no model call. `photo-tagger show` prints what a photo
  carries and names the tag behind each value.
- GUI: **Settings > Copyright...** sets the notice, and **Save Selected** stamps it on photos that
  you did not generate. The **No copyright** filter and a `C` mark show which photos have a notice.
- `--duty` and `--battery-floor` rest a long run between work windows, so the battery charges and
  the fans wind down. `--max-pause-minutes` caps a rest, and the `[pacing]` table holds them. In the
  GUI: **Settings > Pacing...**.
- Each run flags the photos whose text mixes writing systems (a stray `陶笛` in English output), in a
  `foreign_terms` CSV column and `--json` key and in `flagged_files` of `--summary-file`.
  `--repair-language` asks the model again for those photos only.
- GUI: **Save After Generating** writes each run's photos when it ends. First it retries the failed
  photos and the ones with mixed writing systems.
- `--sidecar-override EXT=TARGET` sends one file type elsewhere. `dng=photo` writes into each DNG,
  as Lightroom Classic expects. The configuration key is `sidecar_overrides`.
- `--notify` shows a desktop notification with the tally when a batch ends, and `--notify-sound`
  adds a sound. In the GUI: **Settings > Notify When a Run Ends**.
- `--otel` sends an OpenTelemetry trace of each model call to the collector at `--otel-endpoint`. It
  needs the `[otel]` extra, and it never sends the photo. The generated text goes only with
  `--otel-content`.
- GUI: the arrow of the **Remove** button offers **Remove Checked** and **Remove Unchecked**.
- Each save records photo-tagger in the file (`EXIF:ProcessingSoftware` and an `xmpMM:History`
  event), as digiKam and Lightroom do.
- Telemetry reports the configuration and the outcome of each run, and GUI runs and sessions. Crash
  reports carry the stack trace, without paths or messages, and a failed photo reports its error
  class and HTTP status. See [docs/telemetry.md](docs/telemetry.md). You see the notice once more.

### Changed

- `--jpeg-dimensions` defaults to 640 px instead of 1280. This saves about a second per photo on a
  local 30B model. For small text in the frame, use 896 or 1024.
- `max_tokens` is no longer part of the cache namespace, so a new cap keeps the cache. The cache
  starts fresh once after the upgrade.
- `PHOTO_TAGGER_TELEMETRY` replaces `PHOTO_TAGGER_NO_TELEMETRY`, which still turns telemetry off.
  `0`, or any value that is not a "yes", turns telemetry off. `1` sends it even with
  `DO_NOT_TRACK=1` set, and so does the GUI toggle when you check it by hand.
- The telemetry collector keeps events with no expiry date. Before, they expired after three months.
- A save leaves out a tag that the file type cannot hold, such as IPTC in WebP.
- photo-tagger needs cyclopts 5.2.0 and pydantic-ai 2.54.0 or later.

### Fixed

- A save writes only the tags whose value changed. If no value changed, the file stays untouched.
- IPTC is written as UTF-8. A name like Łukasz no longer becomes `?ukasz`, and a long value is cut
  between characters.
- A value with a line break is written as one value. Before, the rest of the line ran as ExifTool
  arguments.
- Undo no longer restores a `*_original` backup that an earlier run left behind.
- On Windows, photo-tagger never runs ExifTool or another helper program from the current folder.
- A crash report no longer goes out before you see the telemetry notice.
- A typed `--embed-in-photo` now beats a `sidecar_mode` saved in the configuration file.
- Ctrl-C in `watch` now stops the watch, and `watch` now takes `--lock-file` as `tag` does.
- A photo whose sidecar ExifTool cannot read keeps its own keywords and title. Before, it was tagged
  as if it had none, and its keywords were replaced instead of merged.
- `vocabulary --organize` folds plurals only for English, as the trim step does.
- An answer that runs past `--max-tokens` (a model in a repetition loop) is asked again, twice,
  instead of failing.
- GUI: the window uses `jpeg_dimensions` from the configuration, not a fixed 640 px.
- GUI: **Uncheck Already Tagged** no longer freezes the window. The **Tagged** scan reads in
  batches, shows a progress bar with **Stop**, skips folders you remove, and no longer restarts
  forever on a photo it cannot read, or skips a photo you add back while it runs.
- The prompt forbids a foreign word as the name of the subject.
- pydantic-ai's first-run banner no longer prints.

## [0.9.0](https://github.com/jbsilva/photo-tagger/compare/v0.8.0...v0.9.0) - 2026-09-18

### Added

- `--sidecar-mode {all,none,raw,both}` picks the write target. `all` writes a sidecar per photo, and
  `none` writes inside each photo. `raw` splits by file type: a sidecar for RAW, embedded metadata
  for the rest. `both` writes each photo and a sidecar beside it. `--write-sidecar` /
  `--embed-in-photo` are now shorthand. In the GUI: the save menu's **Write To** submenu.
- `--preserve-title` and `--preserve-description` keep a title or description the photo already has.
  They fill in only the photos without one. Both still default to replacing. In the GUI: the save
  menu's **Overwrite Existing** submenu, one entry per field.
- GUI: a search box above the photo list matches by text or glob (`*_edit.jpg`) and only narrows
  what the list shows. Hidden photos are still generated and saved.
- GUI: the photo list can be shown flat (**View as List**), so a sort runs across every photo
  instead of inside each folder.
- GUI: the **Select** menu can check, uncheck, or check only the photos matching a file type,
  status, or name pattern.
- GUI: clicking the preview opens the photo in a window that zooms up to 8:1 and pans.
- GUI: both keyword columns now render and sort the same way, so they read line by line. Each
  hierarchy shows once, as its deepest chain, instead of every leaf appearing twice.
- GUI: each existing title and description says which file it came from, and names a value the
  sidecar shadows (`shadows "default" in the image file`).

### Fixed

- Embedding metadata now works on photos whose maker notes ExifTool cannot parse, which some cameras
  write. Before, ExifTool refused the write. Now, the write is retried once with minor errors
  ignored, and the event is logged. Maker notes and image data come through byte for byte.
- Embedding a description replaces `EXIF:ImageDescription` too, not only its XMP copies. A
  camera-written placeholder used to survive every save in IFD0.
- An existing title and description are read from the XMP sidecar first, then the image file. A
  stale caption in the photo shadowed the one just written beside it.
- A tag that is present but empty no longer shadows the tag photo-tagger falls back to.
- `photo-tagger vocabulary --report` now quotes a keyword that a spreadsheet can run as a formula.
  `--csv-file` already quotes it the same way.
- GUI: saving configuration into a configuration file with a syntax error reports the problem
  instead of crashing the window.
- Merging keywords no longer writes a duplicate to `XMP-lr:WeightedFlatSubject`.
- A run that fails while starting up closes the `--cache-file` it had already opened.
- The telemetry probes and the GUI's **Reveal in Finder** run their helper program by absolute path,
  so Windows cannot pick one up from the photo folder instead.
- GUI: a generate run that dies while starting up no longer leaves the window disabled.

## [0.8.0](https://github.com/jbsilva/photo-tagger/compare/v0.7.0...v0.8.0) - 2026-09-03

### Added

- `--vocabulary PATH`: keep generated keywords inside a controlled vocabulary, so a curated catalog
  stops collecting near-duplicates. Reads a Lightroom keyword export or a plain list. Matching
  ignores case, punctuation, and typos, and every match takes the file's own spelling and hierarchy.
- `--vocabulary-strict`: drop a keyword the vocabulary does not cover instead of writing it as it
  came.
- `--session-gap MINUTES`: group the batch into shoots by capture time and make each shoot agree
  with itself, so forty frames of one bird stop reaching the catalog as `Osprey`, `Ospreys`, and
  `Bird|Osprey`.
- `photo-tagger vocabulary`: build that vocabulary from the keywords your library already uses, read
  off the photos with ExifTool. `--organize` adds an opt-in model pass that folds synonyms and adds
  a hierarchy. Nothing is written to your photos.
- `photo-tagger undo`: put back what a run wrote, from the journal every run now records. On by
  default (`--no-undo-log`).
- `photo-tagger watch`: tag photos as they arrive, each one once it stops changing.
- GUI: all of the above, without a terminal. Keyword rules live in **Settings**, the three commands
  in **Tools**.
- GUI: **Back** and **Forward** over the photos and folder grids you visited, as arrows above the
  pane and in a new **Go** menu. Opening a photo from a thumbnail grid used to be a one-way trip.

### Changed

- The HTTP dependency moved from `httpx` to `httpx2`.

### Fixed

- `--skip-tagged` and the GUI's **Tagged** column credit every photo that shares one XMP sidecar, so
  a RAW and JPEG pair no longer reads as half untagged.
- When `<` is also mixed in, `>` still separates a keyword hierarchy.
- Keyword files, skip lists, and the prompt file are read as `utf-8-sig`, so a byte-order mark no
  longer corrupts the first line.
- When two runs share one file, `--append-to-skip-file` is safe.
- A rejected credential (401 or 403) skips the retry pass instead of paying for a second round of
  failing requests.
- Tokens spent on failed calls are counted, so the summary no longer understates spend.
- Tagging a batch that turns out to be empty no longer truncates the previous `--csv-file` report.
- When photo-tagger parses the flags, it makes sure that `--log-folder` is valid, and a logging
  failure exits cleanly.
- `photo-tagger doctor` reports its warning about a redirected ExifTool binary.
- A missing `exiftool` binary no longer raises a bare traceback out of a metadata read or write.
  Reads degrade with a logged warning, as they always did for other ExifTool errors, and a write
  reports the photo as failed.
- The first run no longer stalls on exit while telemetry probes the hardware.
- GUI: removing a folder from a large list, quitting the window, and the first drag-and-drop no
  longer crash.
- GUI: closing with unsaved proposals asks first.
- GUI: the window no longer freezes on a folder that is still loading or a metadata scan of a large
  folder, **Cancel** during a save is honored, and **Clear List** is refused while a save runs.
- GUI: unchecking a subfolder repaints the folders above it.
- GUI: a single-photo **Save** reports an ExifTool error instead of dying silently.
- GUI: a per-photo **hint** no longer enters the shared cache.

### Security

- The LM Studio provider no longer falls back to `OPENAI_API_KEY`. It is the default provider, so a
  real OpenAI key went as a bearer token to whatever `--url` pointed at.
- The API key is redacted from provider error logs and messages.
- CSV report cells that start with `=`, `+`, `-`, or `@` are quoted, so a file name or a generated
  title cannot run as a spreadsheet formula (CWE-1236).
- Log files are created owner-only (mode 0600) on POSIX systems.

## [0.7.0](https://github.com/jbsilva/photo-tagger/compare/v0.6.0...v0.7.0) - 2026-08-08

### Added

- GUI: the bottom bar now shows the time **elapsed** and the estimated time **left** next to the
  progress bar, for both generating and saving (`2:30 elapsed · 8:10 left`).

- GUI: a **Keep ExifTool Backup** toggle in the Save options menu (the CLI's `--no-backup-xmp`).
  Saving used to always leave a `*_original` copy of every photo behind, which on a large batch
  doubles the disk space used. It defaults to on and persists via _Save Settings as Defaults_.

### Changed

- GUI: **Save Selected** now writes on a background thread (sharing one ExifTool process for the
  batch) instead of blocking the window. Saving a large batch used to freeze the interface behind
  the OS busy cursor with no sign of progress, which looked like a crash. It now reports per photo,
  and **Cancel** stops it after the file in flight.

## [0.6.0](https://github.com/jbsilva/photo-tagger/compare/v0.5.0...v0.6.0) - 2026-07-11

### Added

- Anonymous crash reports: an unhandled exception sends the exception _type_ and its code location
  inside photo-tagger (`module:function:line`), never the error message (messages can embed paths).
  Same opt-outs as the usage telemetry. It is capped per process. The one-time telemetry notice
  re-shows once for existing installs so the expanded disclosure is seen.
- Telemetry now reports coarse hardware facts: CPU/GPU model, logical cores, and RAM in whole GB. It
  probes these once and caches them. Telemetry also reports per-run outcome counters: successes,
  failures, cache hits, retry recoveries, workers, token totals, model time, and the dry-run flag.
  It reports failure buckets too, with fixed labels like `timeout` or `metadata-write`. This makes
  breakage measurable instead of anecdotal.
- The telemetry dashboard grew sections for adoption, usage, hardware & performance, and reliability
  & crashes, plus a global interface filter (all/CLI/GUI).
- When it opens, the inference cache prunes entries older than 180 days, so `cache.sqlite` stops
  growing forever (every configuration change orphans its old namespace).
- A short pause before the retry pass, so an overloaded model server is not immediately re-hit.

### Changed

- `--append-to-skip-file` records full paths instead of bare filenames. This means duplicate camera
  names across folders (`A/IMG_0001.CR3`, `B/IMG_0001.CR3`) can no longer make a resumed run
  silently skip unprocessed photos. Old name-only skip files keep working.
- Configuration file values now pass through the same conversion and validation as CLI flags. A
  mistyped value now fails with a clean error at startup instead of a traceback mid-run.
- Photos with identical pixel content in one concurrent run share a single model call instead of
  each paying their own.
- CSV reports are written as `utf-8-sig` so Excel renders accented titles and keywords correctly.

### Fixed

- Passing any CLI flag from an option group no longer silently resets the group's other
  configuration file values to built-in defaults. For example, `--temperature` used to revert a
  configured `max_tokens`.
- `--dry-run` no longer appends previewed photos to `--append-to-skip-file`, which made later real
  runs skip photos that never got metadata.
- The description mirror is written to `XMP-tiff:ImageDescription`. The previous `XMP-exif` tag was
  silently rejected by ExifTool, so the mirror never reached the file.
- Keyword capitalization no longer corrupts acronyms and apostrophes. `NYC` stays `NYC` instead of
  becoming `Nyc`, and `bird's nest` no longer becomes `Bird'S Nest`.
- One corrupt or zero-byte photo no longer makes the whole folder read as untagged, and it no longer
  gets re-tagged as a result. The batched ExifTool reads salvage the healthy files. `--skip-tagged`
  and the GUI's Tagged column now tell a file that ExifTool cannot read apart from a file with no
  metadata.
- Windows: file locking works again. Before, the PID note written into the held lock file raised an
  error on every acquisition. The batched metadata reads no longer miss every file because of
  path-separator differences.
- Ctrl-C during concurrent batch start-up is honored instead of grinding through every queued photo.
  Never-submitted photos are reported as pending.
- A single over-long or blank keyword from the model no longer burns the whole validation retry
  budget (full vision calls). The items are cleaned instead.
- GUI: streamed-in thumbnails no longer swallow the next grid click. A non-domain error during
  generation no longer leaves the window stuck in the running state. Removing photos prunes the
  visible grid and thumbnail cache. Bulk actions no longer kick you out of the photo or folder you
  are reviewing.
- When PySide6/shiboken6 is actually missing, the `gui` command suggests installing the `[gui]`
  extra. Other import errors surface as themselves.
- A failed cache initialization no longer leaks its SQLite connection.

## [0.5.0](https://github.com/jbsilva/photo-tagger/compare/v0.4.0...v0.5.0) - 2026-07-09

### Added

- The GUI is translated at runtime (gettext) and ships a complete Brazilian Portuguese (`pt_BR`)
  translation. Pick a language with **Settings > Language**, the `language` configuration key, or
  `PHOTO_TAGGER_LANG`. The default follows the OS locale.
- New `llamacpp` provider for llama.cpp's `llama-server`. Default endpoint
  `http://localhost:8080/v1`. Env vars are `LLAMA_CPP_BASE_URL` and `LLAMA_CPP_API_KEY`. When
  `llama-server` starts with `--api-key`, it needs `LLAMA_CPP_API_KEY`.
- Anonymous, opt-out usage telemetry with a one-time first-run notice. Disable it with
  `--no-telemetry`, `PHOTO_TAGGER_NO_TELEMETRY=1` (or `DO_NOT_TRACK=1`), `enabled = false` under
  `[telemetry]` in the configuration file, or the GUI's **Settings > Send Anonymous Telemetry**
  toggle.
- GUI redesign: split **Generate**/**Save** buttons with option menus, and thumbnail badges.
  Multi-selection now has bulk actions, and tree columns cover file type, status, and
  already-tagged. Keyword-change details are collapsible. Reveal-in-file-manager works on Windows,
  Linux, and macOS. CSV export is included.
- The GUI now caches results by default (sharing the CLI's cache format), with skip-cache actions
  for forcing a fresh generation.
- **Settings > Save Settings as Defaults** merges into the existing configuration file instead of
  rewriting it. It keeps comments and unknown keys.
- Windowed `photo-tagger-gui` entry point, so the desktop app launches without a console window.
- `exiftool_path` configuration key and `PHOTO_TAGGER_EXIFTOOL` env var for ExifTool installs not on
  `PATH`. A GUI launched from Finder also inherits the login shell's `PATH` automatically.
- `packaging/build_macos_app.sh` builds a standalone, double-clickable macOS app with PyInstaller.

### Changed

- Console logging is capped at `INFO` from import (so nothing above it leaks before the CLI flags
  apply), and file logs are serialized as JSON lines.
- System prompt now demands English-only, single-script output and at most one hierarchy chain per
  keyword.

### Fixed

- The GUI's telemetry beacon is flushed before the process exits instead of being lost.
- The GUI result cache is keyed on the image content hash, so **Embed in Photo** no longer
  invalidates it.
- Hierarchical keywords written with `>` separators are parsed as hierarchies instead of being
  mangled, and model keywords are deduplicated.
- Ctrl-C during a concurrent batch no longer miscounts photos that finished while the pool drained.

## [0.4.0](https://github.com/jbsilva/photo-tagger/compare/v0.3.0...v0.4.0) - 2026-06-26

### Changed

- The `--cache-file` inference cache is now keyed on the image data only (ExifTool's
  `ImageDataHash`) instead of a hash of the whole file. Writing metadata into a photo no longer
  changes the key. A rerun over the same folder hits the cache, even after `--embed-in-photo` wrote
  tags on the first pass. Formats ExifTool cannot hash that way fall back to the whole-file hash.
  Existing cache files are repopulated on the next run.

## [0.3.0](https://github.com/jbsilva/photo-tagger/compare/v0.2.2...v0.3.0) - 2026-06-22

### Added

- Optional desktop GUI (`photo-tagger gui`), via the `gui` extra
  (`pip install 'photo-tagger[gui]'`). A PySide6 review-before-write frontend: drag in photos or
  folders, generate proposals, then review and edit each photo's title, description, and keywords
  (with a live Lightroom-hierarchy preview) before saving. PySide6 is imported lazily, so the base
  CLI never depends on Qt.
- New `openai` provider for any hosted OpenAI-compatible endpoint. Set `OPENAI_BASE_URL` / `--url`
  and `OPENAI_API_KEY` / `--api-key`. When no key is configured, it fails fast.
- New `photo-tagger doctor` command: a pre-flight check that ExifTool is on PATH and the provider is
  reachable and serves the requested model. It exits non-zero on failure.
- `--csv-file PATH` on the `tag` command writes a per-photo CSV report (existing/written metadata,
  camera, location, GPS, usage, timing), alongside `--summary-file` and `--json`.
- `--write-keywords` / `--no-write-keywords` (default on) refreshes the title and description while
  leaving existing keywords on disk untouched.
- A PEP 561 `py.typed` marker so downstream projects can consume the package's type hints.

### Changed

- Backends now live in a `photo_tagger.providers` registry. Adding a backend is a single entry.
- Existing keywords use a typed `KeywordSet` value object instead of a bare `dict[str, list[str]]`.
- The package version is read from installed distribution metadata, so `pyproject.toml` is the only
  code-side source of truth.
- CLI option groups moved out of `main.py` into `photo_tagger.cli_options`.

### Fixed

- Hierarchical keywords are generated reliably again. The model schema has a dedicated `hierarchies`
  field for taxonomy chains (`Golden Eagle<Bird of Prey<Animal`), instead of expecting embedded `<`
  in the flat `keywords` list. The model had stopped doing that. (The CLI cache is keyed on the user
  prompt only, so delete a stale `--cache-file` to pick this up on already-processed photos. The GUI
  never caches.)

## [0.2.2](https://github.com/jbsilva/photo-tagger/compare/v0.2.1...v0.2.2) - 2026-05-30

### Added

- MIT License. The `LICENSE` file now ships in the sdist via PEP 639 `license-files`. The deprecated
  `License :: OSI Approved :: MIT License` classifier was dropped.

### Changed

- System prompt now forbids emitting the camera body, lens model, or capture timestamp as keywords.
  These describe equipment, not subject content. Earlier runs sometimes copied literal EXIF strings,
  for example `Canon Eos R5M2` and `Rf200-800Mm F6.3-9 Is Usm`, into the keyword list.

### Fixed

- `create_agent` no longer has a code path that used to leave the provider unbound for a value
  outside the supported set. Provider construction moved into `_build_provider`, which returns from
  each branch and ends in `assert_never`. This keeps the match exhaustive for the type checker.

## [0.2.1](https://github.com/jbsilva/photo-tagger/compare/v0.2.0...v0.2.1) - 2026-05-27

### Fixed

- When the TOML file, not the CLI, set `summary_file` (or another `Path` field), a successful run
  raised an error while writing the summary file. The error was
  `AttributeError: 'str' object has no attribute 'parent'`. `apply_overrides` now coerces string
  TOML values to `Path` for fields annotated as `Path` or `Path | None`.

## [0.2.0](https://github.com/jbsilva/photo-tagger/compare/v0.1.0...v0.2.0) - 2026-05-26

### Added

- TOML configuration file. Search order: `$PHOTO_TAGGER_CONFIG`, `./.photo-tagger.toml`,
  `~/.config/photo-tagger/config.toml`. CLI flags still win. See
  [`.photo-tagger.example.toml`](.photo-tagger.example.toml) for a template.
- `--workers N` for thread-pool concurrency (default 1). The model server is usually the bottleneck.
- `--cache-file PATH` SQLite cache of model outputs keyed by image content hash plus model, prompt,
  and sampling configuration. When nothing relevant changed, reruns skip the model entirely. WAL
  mode is enabled.
- `--lock-file PATH` is an exclusive file lock. If another `photo-tagger` already holds it, the new
  run refuses to start. Cross-platform (Linux, macOS, Windows).
- `--summary-file PATH` writes a JSON run summary on completion (success counts, failed files, token
  usage, wall time). The write is atomic, and photo-tagger creates the parent directory.
- `--json` emits one NDJSON line per processed photo on stdout. Logs and progress stay on stderr so
  `| jq` works.
- `--skip-tagged` skips files whose image or sidecar already has keywords, description, or title
  (catches photos tagged in Lightroom or by hand).
- `--append-to-skip-file PATH` records each successful filename so a later run with
  `--skip-from PATH` resumes where this one stopped.
- `--newer-than` / `--older-than` ISO 8601 mtime filters. Naive timestamps are read as local time.
- `--prompt-file PATH` replaces the default user prompt with file contents. Existing photo metadata
  is still appended.
- `--max-keywords N` caps the AI keyword count per photo before merging with existing tags.
- `--dry-run` runs the model and logs the proposed metadata without writing.
- `--timeout-seconds` is a per-image hard cap. The retry loop handles the abort.
- `--frequency-penalty` (default 0.5) suppresses chant-style token loops observed with Qwen3-VL at
  low temperature.
- `--progress` / `--no-progress` rich progress bar (auto-disabled on non-tty stderr).
- Graceful Ctrl-C in batch runs.
- Token usage tracking per call (`InferenceResult`) and per batch (`BatchTotals`).

### Changed

- System prompt rewritten: anchors on visible image content, treats EXIF/GPS as corroborative
  evidence only, refuses to copy existing keywords as filler.
- Default console log level is now `INFO` (was `DEBUG`).
- Default `MAX_TOKENS` raised to 1200.
- Progress bar routed to stderr. It stays clean alongside `--json`.
- Existing keywords are de-duplicated case-insensitively at read time.
- When persisting merged keywords, `WeightedFlatSubject` is now written back.
- `--ext` matches case-insensitively. Its default is aligned with the README.

### Fixed

- When the PID file write failed after lock acquire, the lock leaked.
- `parse_hierarchical_keyword` returning `['']` for empty input.
- StubAgent exposing `usage` as a callable instead of an attribute.
- Pydantic-AI deprecation: access `result.usage` as a property.
- EXIF orientation is now honored. PIL file handles are closed eagerly.
- Over-long keyword lists are truncated rather than failing validation.
- Cache and lock startup errors degrade to warnings instead of failing the run.
- Cache I/O errors are treated as warnings, not photo failures.
- Skip-list appender is now thread-safe under `--workers > 1`.
- Numeric env vars (`JPEG_QUALITY`, `TEMPERATURE`, and others) parse safely with a warning instead
  of crashing.

### Security

- `--api-key` warns that CLI args are visible in process listings. Prefer env vars instead
  (`OLLAMA_API_KEY`, `LM_STUDIO_API_KEY`, `OPENAI_API_KEY`).
- Lock file permissions tightened to `0o600`.

## [0.1.0](https://github.com/jbsilva/photo-tagger/releases/tag/v0.1.0) - 2026-02-16

Initial release.

### Added

- `photo-tagger` CLI that asks a vision-language model to analyze each photo and writes
  Lightroom-compatible metadata (title, one-sentence description, and hierarchical keywords).
- RAW and standard image support: CR3, CR2, NEF, JPG, PNG, and more.
- XMP sidecars are used by default. `--embed-in-photo` writes metadata directly into the image
  instead.
- By default, keywords merge with existing metadata. `--overwrite-keywords` replaces them instead.
  `--no-write-title` / `--no-write-description` skip those fields.
- `--no-backup-xmp` to skip the ExifTool `_original` snapshot.
- Provider support for Ollama and LM Studio via their OpenAI-compatible APIs. Select the provider
  with `--provider`. Set the endpoint and credentials via `--url` / `--api-key`, or with env vars
  (`OLLAMA_BASE_URL`, `OLLAMA_API_KEY`, `LM_STUDIO_BASE_URL`, `LM_STUDIO_API_KEY`,
  `OPENAI_API_KEY`).
- Repeatable `-i/--input` accepts files and directories. `--ext` filters by extension, and
  `-r/--recursive` walks subdirectories.
- Inference knobs: `-m/--model`, `--temperature`, `--max-tokens`, `--retries`, `--jpeg-dimensions`,
  `--jpeg-quality`. Each also has an env-var override (`MODEL_NAME`, `TEMPERATURE`, and more).
- In-memory JPEG conversion to keep token usage low.
- Structured log files for debugging and auditing.

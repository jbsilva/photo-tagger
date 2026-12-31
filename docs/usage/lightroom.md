# Lightroom Classic plugin

The plugin tags the photos and videos you select in Lightroom Classic. It runs photo-tagger in the
background and writes the title, the caption, and the keywords into the Lightroom catalog. It does
not write to your files, and you do not need _Read Metadata from Files_. If _Automatically write
changes into XMP_ is on in the Catalog Settings, Lightroom itself saves the new tags to the files.

The plugin works on macOS only for now. It does not work with the cloud version of Lightroom, which
has no plugins of this kind.

## Install the plugin

1. Install the photo-tagger command. See [Installation](../getting-started/installation.md).
2. Choose the model in the [configuration file](../getting-started/configuration.md). Put its URL
    and API key there too: Lightroom does not see the environment variables of your shell.
3. Download the [photo-tagger repository](https://github.com/jbsilva/photo-tagger), and keep its
    folder `lightroom/photo-tagger.lrplugin` in a permanent place.
4. In Lightroom Classic, open _File > Plug-in Manager_, click _Add_, and choose that folder.
5. Read the _Photo Tagger_ section on the right. If it says "Found now: nothing", click _Choose_ and
    pick the `photo-tagger` program. The command `which photo-tagger` in a terminal prints its
    place.

The plugin needs a photo-tagger newer than 0.12.0. If yours is too old, the plugin says so.

## Tag photos

1. Start your model server.
2. In the Library module, select the photos.
3. Choose _Library > Plug-in Extras > Tag Selected Photos_.
4. Choose what to do with titles and captions: fill in the empty ones (the default), replace them,
    or leave them alone. A hint tells the model a fact about all the photos of this run, such as
    the place.
5. Click _Tag_.

The progress bar at the top left shows how far the run is. The plugin saves the tags after every 500
photos and at the end. If you cancel the run, it still saves the answers that are ready, which can
take a minute. If you quit Lightroom during a run, the tags since the last save are lost.

New keywords join the ones a photo has. The plugin never removes a keyword. It uses a keyword that
your catalog already has at the same place in the hierarchy, whatever its capital letters. A keyword
that your catalog has only at another place becomes a second one. To prevent that, set a
[vocabulary](cli-reference.md#controlled-vocabulary) in the configuration file.

_Edit > Undo_ takes the tags of the last save off again. New keywords can stay in the Keyword List
without photos; _Metadata > Purge Unused Keywords_ removes them.

## Telemetry

photo-tagger sends [anonymous usage stats](../telemetry.md) from the plugin too. To turn them off,
run `photo-tagger telemetry off`. An opt-out in your shell (`DO_NOT_TRACK=1`) does not reach
Lightroom.

## What the model knows

The model sees the photo file, not your Develop edits. It also gets the metadata that the file or
its sidecar holds. If you want it to know what you typed in Lightroom, first choose _Metadata > Save
Metadata to File_.

Lightroom does the writing, and you choose the photos and the fields in Lightroom. So these settings
of the configuration file have no effect here: where metadata goes (`sidecar_mode`), backups, the
undo journal, the copyright fields, which fields to write or preserve, the filters and skip lists,
and the CSV and summary reports.

Videos need the [video extra](videos.md). Without it, the plugin tags the photos and shows why the
videos were left out.

A photo whose file is offline is skipped, even if it has a Smart Preview.

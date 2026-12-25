---
icon: lucide/film
---

# Videos

photo-tagger can tag videos as well as photos. It gives a video a title, a description, and
keywords, the same fields that a photo gets. The video file itself is never written: the tags go to
an XMP sidecar next to it.

## How it works

The model does not watch the video. photo-tagger picks up to 9 frames from across the clip. It puts
them on one image, a contact sheet (a grid of frames in time order). The model describes the video
from that sheet. One video costs one model call, about as much as two or three photos.

photo-tagger picks the frames with care:

- It splits the clip into equal parts and takes the sharpest frame of each part.
- It skips frames that are almost black or almost white, such as a lens cap or a flash.
- It drops a frame that looks almost the same as a frame it already took. A clip that barely changes
    gets fewer frames, and a short clip gets fewer frames too.

The prompt tells the model the length of the clip and the order of the frames. No text goes on the
sheet, because words in the image end up in the keywords.

## Install the video extra

Video tagging needs the `video` extra, which brings [PyAV](https://pyav.basswood-io.com/) to decode
the frames. The conda-forge package `photo-tagger-gui` already includes it. See
[Installation](../getting-started/installation.md#optional-video-tagging). Then run
`photo-tagger doctor` to make sure that PyAV loads and that it reads the usual codecs (H.264, HEVC,
AV1, ProRes, VP9).

Without the extra, `tag` and `watch` skip the videos in a folder, say so once, and tag the photos. A
video that you name with `--input` stops the run with the install command.

The standalone macOS app does not tag videos. The FFmpeg in the PyAV wheels is a GPL build, and the
app does not ship it.

## Tag videos

A folder scan takes the videos next to the photos, and a video that you name with `--input` is
always taken:

```bash
photo-tagger --input ~/Movies/2026-trip --recursive
```

To tag the photos alone, add `--no-videos`, or set `videos = false` in the `[video]` table of the
configuration file.

`--video-ext` sets the file types that the scan takes. The default is
`mp4,mov,m4v,3gp,avi,mkv,mts,m2ts,webm`. The [CLI reference](cli-reference.md#videos) lists every
video flag. In the desktop window, the **Include videos** entry in the arrow menu of the **Add
Photos...** button does the same. It is on by default.

`watch` waits until a copied video opens before it tags it. A half-copied MP4 has no index yet, so
the watcher tries again at the next poll.

A live recording, such as the WebM of a browser, can have no length in its header. photo-tagger then
reads the whole file once to measure it, before it takes the frames.

## Where the tags go

The tags of `clip.mp4` go to `clip.mp4.xmp`, next to the video. The name keeps the extension of the
video, so `clip.mp4` and `clip.mov` in one folder get two sidecars. If the folder already holds a
`clip.xmp` and no other file named `clip`, photo-tagger updates that sidecar instead.

`--sidecar-mode` and `--embed-in-photo` do not change where the tags of a video go. If you ask to
write into the files (`--embed-in-photo`, `--sidecar-mode none`, or `--sidecar-mode both`),
photo-tagger tells you so.

| App               | Reads `clip.mp4.xmp`                       |
| ----------------- | ------------------------------------------ |
| Immich            | Yes                                        |
| digiKam           | Yes                                        |
| Lightroom Classic | No: it reads the metadata inside the video |

`show`, `set`, and `undo` work on videos and their sidecars. `show` also reads the camera and date
that the video file carries (`QuickTime:Model` and `QuickTime:CreationDate`).

## iPhone Live Photos

A Live Photo is a photo and a short MOV clip with the same name. A folder scan skips the clip,
because the photo already shows the moment. The clip costs a model call for nothing new. The clip
carries a content identifier that links it to its photo. The scan reads that identifier, so the skip
works even if the photo is in another folder. `--video-live-photos` takes the clips too. A clip that
you name with `--input` is always taken.

## Shoots

With `--session-gap`, videos join shoots by capture time, as photos do. A phone clip carries its
local time and its time zone, so it lands between the photos that you took before and after it. A
clip that carries only a UTC time takes the time zone of the nearest photo in the batch, if that
photo is at most 6 hours away. Otherwise, the clip takes the time zone of your computer, and the log
says so. A clip with no time at all gets a session of its own: it is tagged, but not harmonized with
a shoot.

## Rerun a folder

With `--cache-file`, a rerun does not ask the model about a video again. It also does not decode the
video again: photo-tagger finds the cached answer by a fingerprint of the file (its size, its first
and last 64 KB, its header, and the sheet settings). See [Caching](../architecture/caching.md).

## Tune the sheet

| Flag                 | Default | What it changes                                                                                                                                                                               |
| -------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--video-frames`     | `9`     | The most frames on the sheet, from 1 to 16.                                                                                                                                                   |
| `--video-sheet-size` | `1536`  | The long side of the sheet in pixels. A larger sheet shows more detail and costs the model more time.                                                                                         |
| `--video-layout`     | `sheet` | `frames` sends each frame as its own image in one request, at half the sheet size. It costs more input tokens, and the model must take several images. See [Choose a model](#choose-a-model). |

## Choose a model

Use `qwen/qwen4-35b-a3b` (`-m qwen/qwen4-35b-a3b`) for the most detail, or the default
`qwen/qwen3-vl-30b` for speed. [AI providers](../architecture/ai-providers.md) suggests Qwen4 if you
have about 5 GB more memory. A test on 25 real clips compared three models. The clips were phone
HDR, Canon 4:2:2 and Canon Log, 8K 360-degree, drone, and portrait clips, from 2 seconds to 26
minutes long. The models ran in LM Studio on a Mac, with the default sheet and `--max-tokens 4000`.

| Model                        | Time per clip (median) | Input tokens | Output tokens |
| ---------------------------- | ---------------------- | ------------ | ------------- |
| `qwen/qwen4-35b-a3b`         | 9 s                    | about 5,100  | about 500     |
| `qwen/qwen3-vl-30b`          | 6 s                    | about 2,400  | about 200     |
| `google/gemma-4-26b-a4b-qat` | 26 s                   | about 1,200  | about 1,900   |

The input tokens include the prompt. A model that takes fewer tokens sees less of the sheet.

Qwen4 gave the most specific answers. It named the hornet on a brick step, and it described the dark
and flat clips well. It still made two mistakes: it read an AirPods Pro 3 box as an iPhone box, and
it saw a key in a door lock where the clip shows insects at a hole in a wooden board.

Qwen3-VL is about 1.5 times faster. Its answers are shorter and plainer ("a wasp" for the hornet),
but rarely wrong. It read the AirPods box correctly. At the hole in the board, it saw birds.

Gemma 4 was the least specific, and it made more mistakes. It saw "a dark wood surface with a hole"
at the insects, and an ant where the others saw a hornet. Gemma 4 also reasons before it answers,
which makes it about three times slower than Qwen4. That reasoning needs more output tokens than the
default `--max-tokens` of 1,200: raise it if you use Gemma 4.

`--video-layout frames` gave the same quality as the sheet with Qwen4, for about 1.6 times the input
tokens. Keep the default sheet.

## Limits

- The model sees frames only. It does not hear the audio.
- A 360-degree video is shown as its flat projection, which the model can misread.
- HDR video (HLG and PQ, as phones record it) is tone-mapped to normal colors first. A clip with
    unusual color tags can still look flat on the sheet.
- photo-tagger reads the metadata inside a video but never writes it. Apps that read only the
    metadata inside the video, such as Lightroom Classic, do not see the tags.

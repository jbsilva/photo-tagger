# Video test clips

The video tests decode these clips with the real PyAV. Each clip is a few kilobytes and stands for
one edge case. `scripts/make_video_fixtures.py` made them with ffmpeg and ExifTool. To change a clip
or add one, edit that script and run it again:

```bash
uv run poe make-video-fixtures
```

The output bytes differ from run to run, so the tests check what a clip holds, never its hash.

| Clip                 | What it is                                                                     |
| -------------------- | ------------------------------------------------------------------------------ |
| `landscape.mp4`      | 4 s of H.264, 160x90, a keyframe each second.                                  |
| `av1.mp4`            | 4 s of AV1, 160x90. Its decoder skips packets of zeros without an error.       |
| `portrait.mov`       | 2 s of H.264, 160x90 with a 90 degree display matrix: shown as 90x160.         |
| `upside_down.mp4`    | 1 s with a 180 degree display matrix, as from a camera held upside down.       |
| `start_offset.mts`   | 4 s of MPEG-TS whose timestamps start at 600 s, as AVCHD cameras write them.   |
| `anamorphic.mp4`     | 120x90 pixels of a 4:3 shape (SAR 4:3), shown as 160x90.                       |
| `remuxed_aspect.mp4` | 120x90 square pixels; only the MP4 box says 4:3 pixels (as `-c copy -aspect`). |
| `cover_art.mkv`      | An MKV whose first video stream is a cover image; the movie is the second.     |
| `short.mp4`          | 0.5 s (five frames).                                                           |
| `one_keyframe.mp4`   | 6 s with one keyframe only, as a screen recording can be.                      |
| `live_photo/`        | `IMG_0001.JPG` and `IMG_0001.MOV`, linked by `Keys:ContentIdentifier`.         |
| `truncated.mp4`      | An MP4 cut at 60% of its bytes: no moov atom, as during a copy.                |
| `embedded_xmp.mp4`   | An MP4 with its own XMP packet: a title, a keyword, and a rating of 3.         |
| `context.mp4`        | Keys Make, Model, CreationDate (with an offset), GPSCoordinates, and Keywords. |
| `hdr_hlg.mp4`        | 1 s of 10-bit HEVC, BT.2020, HLG transfer (`arib-std-b67`), white at 75%.      |
| `hdr_pq.mp4`         | The same scene in PQ (`smpte2084`), white at 203 cd/m2.                        |
| `hdr_sdr.mp4`        | The same scene in 8-bit H.264 BT.709: the SDR reference.                       |
| `not_a_video.mp4`    | A text file with a video extension.                                            |

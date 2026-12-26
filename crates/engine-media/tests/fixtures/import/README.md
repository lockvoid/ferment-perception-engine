# Import fixtures

Short clips in the formats the importer accepts or refuses, for the import
tests. `<clip>.png` holds the reference pictures of `<clip>`: its first three
frames, one below the other. `mpeg2.ts.simple.png` is the same reference
decoded with FFmpeg's simple IDCT.

[generate_import.py](../generate_import.py) produces every file here from
synthetic pictures and tones with FFmpeg, except the five `dxv-*.mov` clips
below. Run it on macOS from the repository root:

```sh
export FFMPEG_DIR="$PWD/vendor/ffmpeg/host"
python3 crates/engine-media/tests/fixtures/generate_import.py            # all files
python3 crates/engine-media/tests/fixtures/generate_import.py mpeg2.ts   # only the named clips
```

- `FFMPEG_DIR` is the FFmpeg build of this repository. It makes the reference
  pictures and encodes `v410.mov` and the WebP clips.
- `FERMENT_FIXTURE_FFMPEG` is the program that encodes the other clips. It needs
  libx264 and libtheora, which the build of this repository leaves out. The
  default is `/opt/homebrew/bin/ffmpeg`.

The five `dxv-*.mov` clips were made with Resolume Alley 7.29.0 from this
project's own synthetic colour-bar clip and cut to their first two frames by
stream copy. `dxv.mov`, without a suffix, comes from FFmpeg like the rest. The
generator repeats the cut only when `FERMENT_VIDEO_SAMPLES` names a folder
with the full Alley exports in `dxv/`. Without it, the five clips stay as they
are.

# Native decoder fixtures

## Small synthetic fixtures

Generated on macOS with the Homebrew FFmpeg CLI 9.0.1 from the synthetic
sources below. All frames are 256×256. The tests compare the visible
Y′CbCr samples against a software decoder, including the last row and column.
The MP4 edit list excludes three H.264 preroll packets with negative PTS.

```sh
clip() {
    output=$1
    shift
    ffmpeg -f lavfi -i testsrc2=s=256x256:r=12:d=2 -color_range tv \
        -colorspace bt709 -color_trc bt709 -color_primaries bt709 -g 8 "$@" "$output"
}

for bits in 8 10; do
    if [ "$bits" = 8 ]; then format=yuv420p; else format=yuv420p10le; fi
    clip vp9-$bits.mp4 -c:v libvpx-vp9 -pix_fmt "$format" -lag-in-frames 0 \
        -auto-alt-ref 0 -deadline realtime -cpu-used 6 -threads 3 -b:v 450k
    clip av1-$bits.mp4 -c:v libaom-av1 -pix_fmt "$format" -lag-in-frames 0 \
        -cpu-used 7 -threads 3 -crf 33 -strict experimental
done
clip ref16.mp4 -c:v libx264 -pix_fmt yuv420p \
    -x264-params 'open-gop=1:ref=16:bframes=3:b-pyramid=none:scenecut=0'
ffmpeg -ss 0.25 -i ref16.mp4 -c copy -t 1.3 -use_editlist 1 edit.mp4
ffmpeg -i ref16.mp4 -c copy -frames:v 3 -bsf:v 'noise=amount=1' broken.mp4
clip h264-422.mp4 -pix_fmt yuv422p10le -c:v libx264
clip hevc-422.mp4 -pix_fmt yuv422p10le -tag:v hvc1 -c:v libx265 \
    -x265-params 'pools=2:log-level=error:frame-threads=2'
ffmpeg -f lavfi -i testsrc2=s=256x256:r=12:d=1 -color_range tv -colorspace bt709 \
    -color_trc bt709 -color_primaries bt709 -g 6 -c:v libx265 -pix_fmt yuv420p \
    -tag:v hvc1 -x265-params 'pools=2:log-level=error:frame-threads=2' hevc-8.mp4
ffmpeg -f lavfi -i color=c=black:size=256x256:rate=10:duration=0.3 \
    -vf "format=yuv420p10le,geq=lum='if(lt(X\,64)\,64\,if(lt(X\,128)\,397\,if(lt(X\,192)\,721\,940)))':cb=512:cr=512" \
    -c:v libx265 -tag:v hvc1 -x265-params 'lossless=1:log-level=error:pools=2:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:range=limited' \
    -pix_fmt yuv420p10le -colorspace bt2020nc -color_primaries bt2020 \
    -color_trc arib-std-b67 -color_range tv hlg.mp4
ffmpeg -f lavfi -i color=c=red:size=256x256:rate=12:duration=2 \
    -vf 'format=yuv422p10le,geq=lum=64+N*10:cb=400:cr=512' \
    -c:v prores_ks -profile:v 0 -pix_fmt yuv422p10le proxy.mov
```

The rotated variable frame rate fixture changes the spacing every fourth frame.

```sh
ffmpeg -display_rotation 90 -i hevc-422.mp4 -c copy \
    -bsf:v 'setts=pts=PTS+floor(PTS/4096)*1024:dts=DTS+floor(DTS/4096)*1024' vfr-422.mp4
```

The progressive Annex B transport streams reuse the synthetic MP4 pictures.
The test compares every decoded sample with the corresponding MP4 source.

```sh
for name in ref16 hevc-8; do
    ffmpeg -i "$name.mp4" -map 0:v -c copy -f mpegts "$name.ts"
done
```

## VideoToolbox preview sizes

Run these commands here on macOS to create the local inputs for
`uhd_preview_surfaces_match_the_frame_across_a_seek`. Each 10-bit HLG
clip has two frames so the decoder can return the first picture and seek
back to it while another picture is still available.

```sh
ffmpeg -v error -nostdin -n -f lavfi -i 'testsrc2=s=3840x2160:r=60,format=yuv422p10le' \
  -vf 'setparams=range=limited:color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc' \
  -frames:v 2 -c:v prores_ks -profile:v 2 -threads 2 prores-4k.mov
ffmpeg -v error -nostdin -n -f lavfi -i 'testsrc2=s=3840x2160:r=60,format=yuv420p10le' \
  -frames:v 2 -c:v libx265 -preset ultrafast -tag:v hvc1 \
  -x265-params 'log-level=error:pools=2:frame-threads=1:bframes=0:colorprim=9:transfer=18:colormatrix=9' hevc-4k.mov
```

From the repository root, run the opt-in test.

```sh
FERMENT_GATE_CLIPS="$PWD/crates/engine-media/tests/fixtures/gpu" \
  cargo test --locked -p ferment-engine-media --test macos_planes \
  uhd_preview_surfaces_match_the_frame_across_a_seek -- --ignored --exact
```

## 4K seek test

Place both local clips in `stress/` under this directory or under
`$FERMENT_GATE_CLIPS`. Run from the Perception repository root.

```sh
cargo test --locked -p ferment-engine-media --test libav_decode hdr_4k_hevc_preview_seeks -- --ignored --exact
```

The test requires both files. It seeks forward and back in the software
decoder, checking timestamps and pixels in 960×540 BT.709 BGRA previews.

Both excerpts come from [Netflix Open Content](https://opencontent.netflix.com/)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Source | Changes |
| --- | --- |
| [Meridian](https://s3.amazonaws.com/download.opencontent.netflix.com/Meridian/Meridian_UHD4k5994_HDR_P3PQ.mp4), Netflix, 2016 | Start at 03:17, target 64 Mb/s. |
| [Chimera](https://s3.amazonaws.com/download.opencontent.netflix.com/Chimera/Chimera_DCI4k5994p_HDR_P3PQ.mp4), Netflix, 2014 | Start at 09:00, remove two test slates, crop 128 pixels from each side of the 4096×2160 frame, target 86 Mb/s. |

VideoToolbox encoded three minutes of video only per clip (10,789 frames,
3840×2160 HEVC Main 10, 4:2:0, BT.2020 PQ) at the original 60000/1001 fps.
The untagged 8-bit H.264 sources were interpreted as P3-D65/PQ per Netflix
with an assumed limited-range BT.709 matrix. Use these for load testing.
The 10-bit transcode cannot restore precision for color reference work.

SHA-256 of the two local excerpts

```text
6695f621488318e65149c44febcdf905fa2adfe974efb801c244b8e9ead8619e  HDR-02-Netflix-Meridian-4K60.mp4
9c75db5c32f48d86fe2d61cd1f91d800c933f00faca05e10fe1f5d12ed25db67  HDR-03-Netflix-Chimera-Coaster-4K60.mp4
```

## Local synthetic workloads

Run in this directory with Bash and an FFmpeg CLI built with libx265.
HyprZero's GPU interop test uses `hd.mp4`. Its indexing and thumbnail tests
use the 24 HLG clips in `hlg/`. The local `hlg/clips.json` records metadata
and SHA-256 digests for the original set. Different encoders can change the
digests. These commands preserve existing files.

```bash
ffmpeg -v error -nostdin -n -f lavfi -i 'testsrc2=s=1920x1080:r=60' \
  -frames:v 320 -c:v libx265 -preset ultrafast -tag:v hvc1 -pix_fmt yuv420p10le \
  -color_primaries bt2020 -colorspace bt2020nc -color_trc arib-std-b67 -crf 27 \
  -x265-params 'log-level=error:pools=4:bframes=3:scenecut=0:open-gop=1:ref=8:keyint=72:temporal-layers=3' hd.mp4

mkdir -p hlg
for n in {1..24}
do
    file=$(printf 'hlg/hlg%02d.mp4' "$n")
    seconds=$((3 + (n - 1) % 6))
    source="testsrc2=s=3840x2160:r=60:d=$seconds,hue=h=$((n*14)),noise=alls=3:allf=t:all_seed=$n,format=yuv420p10le"
    ffmpeg -v error -nostdin -n -filter_threads 2 -f lavfi -i "$source" \
      -an -c:v libx265 -preset ultrafast -pix_fmt yuv420p10le -crf 24 -tag:v hvc1 \
      -colorspace bt2020nc -color_primaries bt2020 -color_trc arib-std-b67 \
      -x265-params 'log-level=error:colorprim=9:transfer=18:colormatrix=9:open-gop=1:scenecut=0:keyint=120:min-keyint=120:bframes=3:pools=6:frame-threads=3' \
      -movflags +faststart "$file"
done
```

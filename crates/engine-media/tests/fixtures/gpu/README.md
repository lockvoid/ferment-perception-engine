# Native decoder fixtures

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

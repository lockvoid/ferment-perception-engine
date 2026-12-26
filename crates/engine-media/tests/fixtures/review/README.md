# Review fixtures

Synthetic clips for `tests/pipeline_review.rs`. FFmpeg's `testsrc` draws a
frame counter, so every picture differs. Each AVI carries the same bitstream as
its MP4: AVI stores only decode times, MP4 stores presentation times too. A key
picture every 18 pictures gives each clip three groups, so that a seek can land
on the pictures shown just before a key picture.

Made with an FFmpeg build that has libx264 and libx265, from this folder:

```sh
ffmpeg -f lavfi -i testsrc=size=256x256:rate=25:duration=2 \
    -c:v libx264 -preset veryfast -bf 2 -g 18 -x264-params scenecut=0 \
    -pix_fmt yuv420p -bitexact -an bframes.mp4
ffmpeg -i bframes.mp4 -c copy -bsf:v h264_mp4toannexb -bitexact bframes.avi
ffmpeg -f lavfi -i testsrc=size=256x256:rate=25:duration=2 \
    -c:v mpeg4 -bf 2 -g 18 -q:v 4 -bitexact -an asp.mp4
ffmpeg -i asp.mp4 -c copy -bitexact asp.avi
ffmpeg -f lavfi \
    -i "color=black:size=256x256:rate=25:duration=1,format=gray,geq=lum='floor(X/64)*85'" \
    -c:v libx264 -preset veryfast -pix_fmt yuvj420p -color_range pc \
    -colorspace bt709 -bitexact -an full-range.mp4
ffmpeg -f lavfi -i testsrc=size=256x256:rate=25:duration=0.2 \
    -c:v libx265 -x265-params log-level=error:info=0 -pix_fmt yuv444p \
    -tag:v hvc1 -bitexact -an hevc-444.mp4
```

| File | Content |
| --- | --- |
| `bframes.mp4`, `bframes.avi` | H.264 High with two B-frames, 256×256, 50 pictures at 25 per second |
| `asp.mp4`, `asp.avi` | MPEG-4 Advanced Simple Profile with two B-frames, same pictures |
| `full-range.mp4` | H.264 in full range, 256×256, 25 pictures: four vertical bands of grey at 0, 85, 170 and 255 |
| `hevc-444.mp4` | HEVC 4:4:4, 256×256, 5 pictures. VideoToolbox decodes it into two planes of full-size chroma |

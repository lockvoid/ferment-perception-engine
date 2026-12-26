# Hap fixtures

The nine 256×256 movies are generated test patterns with a vertical alpha
ramp. Regenerate them with an FFmpeg build that enables libsnappy and the Hap
encoder.

```sh
for codec in hap hap_alpha hap_q
do
    for plan in snappy-1 snappy-4 none-1
    do
        ffmpeg -nostdin -v error -f lavfi \
          -i 'testsrc2=s=256x256:r=30,format=rgba,geq=r=r(X\,Y):g=g(X\,Y):b=b(X\,Y):a=Y' \
          -frames:v 3 -c:v hap -format "$codec" -compressor "${plan%-*}" \
          -chunks "${plan#*-}" -pix_fmt rgba "$codec-$plan.mov"
    done
done
```

The four-chunk Hap R file comes from our synthetic colour bars and alpha
ramp encoded by AVF Batch Converter 1.6.9.4 with the Vidvox library. It
contains the first two video samples, copied without re-encoding.

```sh
ffmpeg -nostdin -v error -i "$input" -map 0:v:0 -c:v copy -frames:v 2 hap-r-vidvox-4-chunks.mov
```

The full movie's SHA-256 is
`98b683f99b9c64cf57448244062b16ebb10b53a3ae71ef04e576b5b2ceec5787`.
The two-sample movie's SHA-256 is
`e707f939290f1b153cb7181837a755741bb41153084e7c8a77638eb1bcd1ba66`.

The opt-in tests use the other samples listed in [samples.toml](../samples.toml).
Set `FERMENT_VIDEO_SAMPLES` to the directory containing the external
`hap/` folder. `FERMENT_FFMPEG` selects the reference tool. To compare the
three TouchDesigner Hap Q Alpha movies with FFmpeg 9.1, supply equivalent
short-header copies with the same filenames in `FERMENT_HAP_SHORT_HEADERS`.
The engine always decodes the original files.

# Hostile input fixtures

Small files that contradict themselves, for `tests/hostile_input.rs` and the
unit test in `remux_audio.rs`. Everything is synthetic: FFmpeg 9.1 test sources
(the build `scripts/provision-ffmpeg` provides), and a few bytes changed with
Python 3.12. Encoding on one
thread keeps the MPEG-2 bytes repeatable. Run the recipes in this directory; `work` is any scratch directory.

```sh
make() { ffmpeg -loglevel error -nostdin -y "$@"; }
exact="-flags +bitexact -fflags +bitexact"
```

## `interlaced-240-then-64.ts`

Interlaced MPEG-2 whose height changes from 240 to 64 lines. Two transport
streams joined byte for byte; the second starts 0.24 s later.

```sh
clip() {
    make -f lavfi -i testsrc=size=$1:rate=25 -frames:v 6 \
        -vf setfield=tff,format=yuv420p -c:v mpeg2video -threads 1 \
        -flags +bitexact+ildct+ilme -bf 0 -g 3 -b:v 600k \
        -output_ts_offset $2 -fflags +bitexact "$3"
}
clip 320x240 0 work/a.ts
clip 320x64 0.24 work/b.ts
cat work/a.ts work/b.ts > interlaced-240-then-64.ts
```

FFmpeg's decoder drops the last 240-line picture at the new sequence header, so
the file decodes to five tall pictures and six short ones.

## `mono-then-stereo.mp3`, `stereo-then-mono.mp3`

One second of each channel count, forty frames apiece. There is no Xing header:
it would declare the length of the first part alone.

```sh
for n in 1 2; do
    make -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 -ac $n \
        -c:a libmp3lame -b:a 64k -write_xing 0 -id3v2_version 0 \
        -map_metadata -1 $exact work/$n.mp3
done
cat work/1.mp3 work/2.mp3 > mono-then-stereo.mp3
cat work/2.mp3 work/1.mp3 > stereo-then-mono.mp3
```

## `44100-then-48000.mp3`

The same, with one channel and a sample rate that changes instead.

```sh
for rate in 44100 48000; do
    make -f lavfi -i sine=frequency=440:sample_rate=$rate:duration=1 -ac 1 \
        -c:a libmp3lame -b:a 64k -write_xing 0 -id3v2_version 0 \
        -map_metadata -1 $exact work/$rate.mp3
done
cat work/44100.mp3 work/48000.mp3 > 44100-then-48000.mp3
```

## `one-second.mp3`

A valid file with an Info header. The test itself repeats the coded frames up to
16 MiB and writes the new byte count into the header, which then still declares
one second.

```sh
make -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 -ac 1 \
    -c:a libmp3lame -b:a 32k -write_xing 1 -id3v2_version 0 $exact one-second.mp3
```

## `title-f0.mkv`

The file title and the track name are the single byte `0xF0`, which opens a
four-byte UTF-8 sequence that never comes. Both start as one ASCII letter, so no
size changes. The file has no CRC elements.

```sh
make -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.2 -c:a aac \
    -b:a 64k -metadata title=T -metadata artist=Artist \
    -metadata:s:a:0 title=S -metadata:s:a:0 language=fre -write_crc32 0 \
    $exact title-f0.mkv
python3.12 - <<'EOF'
data = bytearray(open("title-f0.mkv", "rb").read())
# Title and Name elements: identifier, size 1, then the letter.
for element in (b"\x7b\xa9\x81T", b"\x53\x6e\x81S"):
    assert data.count(element) == 1
    data[data.index(element) + 3] = 0xF0
open("title-f0.mkv", "wb").write(data)
EOF
```

## `matrix-200.ts`

MPEG-2 whose sequence display extension carries `matrix_coefficients` 200, a
code no standard assigns. FFmpeg's own bitstream filter accepts the value.

```sh
make -f lavfi -i testsrc=size=64x48:rate=25 -frames:v 3 -vf format=yuv420p \
    -c:v mpeg2video -threads 1 -flags +bitexact -bf 0 \
    -bsf:v mpeg2_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=200 \
    -fflags +bitexact matrix-200.ts
```

## `data-past-packets.caf`

ALAC, because FFmpeg cannot write AAC into CAF; both have a packet table. The
data chunk is 16 bytes longer than the packets in the table.

```sh
make -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.5 -c:a alac \
    $exact work/valid.caf
python3.12 - <<'EOF'
import struct
data = bytearray(open("work/valid.caf", "rb").read())
at = 8
while data[at : at + 4] != b"data":
    at += 12 + struct.unpack(">q", data[at + 4 : at + 12])[0]
size = struct.unpack(">q", data[at + 4 : at + 12])[0]
data[at + 4 : at + 12] = struct.pack(">q", size + 16)
data[at + 12 + size : at + 12 + size] = bytes(16)
open("data-past-packets.caf", "wb").write(data)
EOF
```

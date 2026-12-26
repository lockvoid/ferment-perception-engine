"""Synthetic import fixtures. Run on macOS with FFMPEG_DIR set to the desktop SDK.

FERMENT_FIXTURE_FFMPEG names the full FFmpeg program that encodes most of the clips. See
import/README.md.
"""

import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parent / "import"
SDK = Path(os.environ["FFMPEG_DIR"]) / "bin" / "ffmpeg"
HOME = Path(os.environ.get("FERMENT_FIXTURE_FFMPEG", "/opt/homebrew/bin/ffmpeg"))
CASES = set(sys.argv[1:])


def run(tool, args, data=b""):
    return subprocess.run(
        [tool, "-nostdin", "-v", "error", "-y", *args],
        input=data, stdout=subprocess.PIPE, check=True, timeout=60,
    ).stdout


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))


def still_apng(source):
    # A one-frame invocation of the APNG muxer writes an ordinary PNG instead.
    png = source.read_bytes()
    offset = 8
    result = png[:offset]
    seen = False
    while offset < len(png):
        size = int.from_bytes(png[offset:offset+4], "big")
        tag = png[offset+4:offset+8]
        value = png[offset+8:offset+8+size]
        if tag == b"fcTL":
            if seen:
                break
            seen = True
        if tag == b"acTL":
            value = struct.pack(">II", 1, 0)
        result += chunk(tag, value)
        offset += 12 + size
    (ROOT / "single.apng").write_bytes(result + chunk(b"IEND", b""))


def video(name, encoding, *, size=(256, 256), alpha=False, fields=None, fps=25, frames=3, reject=False):
    if CASES and name not in CASES:
        return
    path = ROOT / name
    width, height = size
    print(name, flush=True)
    # A narrow moving stripe, a fixed horizontal boundary and a transparent margin.
    raw = bytearray()
    for n in range(frames * (2 if fields else 1)):
        x = width // 2 + n * 8
        for green, rows in ((48, height // 2), (128, height // 2)):
            bg = bytes((24, green, 96, 255))
            left = bytes((24, green, 96, 0)) if alpha else bg
            line = left * (width // 4) + bg * (x - width // 4)
            line += bytes((232, 224, 216, 255)) * 32 + bg * (width - x - 32)
            raw.extend(line * rows)
    args = ["-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
            "-r", str(fps * (2 if fields else 1)), "-i", "pipe:0"]
    if fields:
        args += ["-vf", f"tinterlace=interleave_{fields}"]
    if name.endswith(".gif"):
        args += ["-filter_complex", "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none"]
    args += ["-frames:v", str(frames), "-threads:v", "2", *encoding.split(), path]
    run(SDK if name == "v410.mov" or name.endswith(".webp") else HOME, args, raw)
    if name == "animated.apng":
        still_apng(path)
    if frames < 3 or reject:
        return
    # Keep three full, independently decoded RGBA frames as one vertical PNG.
    dec = {"vp8.webm": ["-c:v", "libvpx"], "vp9.webm": ["-c:v", "libvpx-vp9"]}
    # DNx records BT.709 in these headers. Unspecified sources use BT.601.
    matrix = "bt709" if name.startswith("dnx") else "bt601"
    filters = f"scale=flags=bilinear:in_color_matrix={matrix},format=bgra"
    if fields:
        filters = "bwdif=mode=send_frame:parity=auto:deint=interlaced," + filters
    reference(path, name, width, height, filters, dec.get(name, []), ".png")
    # x86 uses the simple integer IDCT. The automatic NEON implementation
    # rounds the moving MPEG-2 field edges differently before deinterlacing.
    if name == "mpeg2.ts":
        reference(path, name, width, height, filters, ["-idct", "simple"], ".simple.png")


def reference(path, name, width, height, filters, decode, suffix):
    bgra = run(SDK, [*decode, "-i", path, "-vf", filters, "-frames:v", "3",
                     "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgra", "pipe:1"])
    assert len(bgra) == width * height * 12, (name, len(bgra))
    rgba = bytearray(bgra)
    rgba[0::4], rgba[2::4] = bgra[2::4], bgra[0::4]
    row = 4 * width
    packed = b"".join(b"\0" + rgba[i:i+row] for i in range(0, len(rgba), row))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height * 3, 8, 6, 0, 0, 0))
    path.with_name(name + suffix).write_bytes(png + chunk(b"IDAT", zlib.compress(packed, 9)) + chunk(b"IEND", b""))


def sound(name, options):
    if CASES and name not in CASES:
        return
    print(name, flush=True)
    run(HOME, ["-f", "lavfi", "-i", "sine=f=1000:r=48000:d=0.16", "-ac", "2", "-c:a", *options.split(), ROOT / name])


ROOT.mkdir(exist_ok=True)
video("denied.asf", "-c:v wmv2", reject=True)
video("wmv2.avi", "-c:v wmv2", reject=True)
video("still.png", "-c:v png", frames=1)
video("single.gif", "-c:v gif", alpha=True, frames=1)
video("animated.gif", "-c:v gif", alpha=True)
video("animated.apng", "-c:v apng -f apng", alpha=True)
video("dnxhd.mxf", "-c:v dnxhd -b:v 60M -pix_fmt yuv422p", size=(1280, 720))
video("dnxhr.mov", "-c:v dnxhd -profile:v dnxhr_lb -pix_fmt yuv422p")
video("cfhd.mov", "-c:v cfhd -pix_fmt gbrap12le", alpha=True)
video("animated.webp", "-c:v libwebp_anim -lossless 1", alpha=True)
video("single.webp", "-c:v libwebp_anim -lossless 1", alpha=True, frames=1)
video("dxv.mov", "-c:v dxv")
video("qtrle.mov", "-c:v qtrle -pix_fmt argb", alpha=True)
video("png.mov", "-c:v png -pix_fmt rgba", alpha=True)
video("mpeg1.mpg", "-c:v mpeg1video -bf 0 -q:v 2 -f mpeg")
video("mpeg2.ts", "-c:v mpeg2video -bf 0 -q:v 2 -flags +ilme+ildct -field_order tt", fields="top")
video("avchd.mts", "-c:v libx264 -pix_fmt yuv420p -x264-params tff=1:bframes=0 -f mpegts",
      size=(1920, 1080), fields="top")
video("mpeg4.avi", "-c:v mpeg4 -q:v 2")
video("pal.dv", "-c:v dvvideo -pix_fmt yuv420p", size=(720, 576), fields="bottom")
video("theora.ogv", "-c:v libtheora -pix_fmt yuv420p -q:v 7")
video("v210.mov", "-c:v v210")
# FFmpeg 9: the v410 QuickTime sample entry is rawvideo in V30XLE.
video("v410.mov", "-c:v rawvideo -pix_fmt v30xle")
video("r210.mov", "-c:v r210")
video("h264.flv", "-c:v libx264 -pix_fmt yuv420p -bf 0")
video("vp8.webm", "-c:v libvpx -pix_fmt yuva420p -auto-alt-ref 0", alpha=True)
video("vp9.webm", "-c:v libvpx-vp9 -pix_fmt yuva420p -auto-alt-ref 0", alpha=True)
sound("ac3.mka", "ac3")
sound("eac3.mka", "eac3")
sound("mp2.mka", "mp2")
sound("f64le.wav", "pcm_f64le")
sound("f64be.caf", "pcm_f64be")
sound("bluray.m2ts", "pcm_bluray -mpegts_m2ts_mode 1 -f mpegts")
sound("dvd.vob", "pcm_dvd -f vob")
sound("s302m.ts", "s302m -strict experimental -f mpegts")


# Two-frame stream copies of our synthetic 1280x720 bars exported by
# Resolume Alley 7.29.0. No other media from this folder is redistributed.
if samples := os.environ.get("FERMENT_VIDEO_SAMPLES"):
    for kind in ("normal-alpha", "normal-alpha-straight", "hq", "hq-alpha", "hq-alpha-straight"):
        name = f"dxv-{kind}.mov"
        if CASES and name not in CASES:
            continue
        src = Path(samples) / "dxv" / name
        dst = ROOT / name
        run(SDK, ["-i", src, "-map", "0:v:0", "-map_metadata", "-1", "-frames:v", "2", "-c:v", "copy", dst])
        assert dst.stat().st_size <= 600_000

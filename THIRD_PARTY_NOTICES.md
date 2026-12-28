# Third-party notices

- The audio and video minimaps embed Noto Sans Regular and SemiBold, version 2.015, under the SIL Open Font License 1.1. [License](crates/engine-processors/src/resources/fonts/OFL.txt) · [Source and hashes](crates/engine-processors/src/resources/fonts/provenance.json)
- The saliency fixtures use resized copies of the OpenCV YuNet demo image. The generator pins the original image by SHA-256. [Upstream demo](https://huggingface.co/opencv/face_detection_yunet/blob/main/example_outputs/largest_selfie.jpg) · [MIT license](scripts/exports/video_saliency/LICENSE-YUNET)
- The vendored Core ML bindings retain their upstream Apache 2.0 and MIT license files. [Apache 2.0](vendor/coreml-native/LICENSE-APACHE) · [MIT](vendor/coreml-native/LICENSE-MIT)
- The ONNX Runtime C headers in the Windows ML adapter retain their Microsoft copyright and MIT terms. [MIT license](vendor/winml-native/LICENSE-ONNX-RUNTIME)
- Adapted FluidAudio and Pillow code has its own provenance and notices. [FluidAudio](crates/engine-processors/notices/THIRD_PARTY_NOTICES.md) · [Pillow](crates/engine-retrieval/THIRD_PARTY_NOTICES.md)
- The FastDVDnet export uses the vendored MIT-licensed architecture. [Upstream license](scripts/exports/fastdvdnet/vendor/LICENSE)

The library uses a dynamically linked LGPL build of FFmpeg. The provisioner records the upstream source and build inputs. Model weights and external test vectors have their own terms and are obtained separately. [FFmpeg license](https://ffmpeg.org/legal.html) · [Provisioning recipe](scripts/provision-ffmpeg)

## FFmpeg 9.1, build 7

[FFmpeg](https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz) uses LGPL-2.1-or-later.
The build applies three patches under the same license.

- [DXV texture access](scripts/ffmpeg-patches/0001-dxv-texture.patch) exposes
  the compressed blocks from the decoder (Ferment Perception Engine, 26 December 2026).
- [NotchLC alpha and chroma fixes](scripts/ffmpeg-patches/0002-notchlc-alpha.patch)
  backport changes by Joss Gray (12 and 24 July 2026) and Daniel Brodie (21 October 2026).
- [HEVC flush fix](scripts/ffmpeg-patches/0003-hevc-flush.patch) discards pending
  pictures on seek. On 28 December 2026 we backported
  [FFmpeg commit 2df6dab386](https://github.com/FFmpeg/FFmpeg/commit/2df6dab38614c2895367d0ad682edf71bbd64dbe)
  by Ronald S. Bultje (4 December 2026).

This software is based in part on the work of the Independent JPEG Group.
FFmpeg's `jfdctfst.c`, `jfdctint_template.c` and `jrevdct.c` are modified
versions of libjpeg files.

The desktop shared libraries include these static dependencies. The Windows
build also uses the two header packages and the toolchain and zlib libraries
in the last four rows.

| Project and source | Version | License |
| --- | --- | --- |
| [dav1d](https://code.videolan.org/videolan/dav1d/-/archive/1.5.5/dav1d-1.5.5.tar.bz2) | 1.5.5 | BSD-2-Clause |
| [LAME](https://downloads.sourceforge.net/project/lame/lame/4.1/lame-4.1.tar.gz) | 4.1 | LGPL-2.0-or-later |
| [libvpx](https://github.com/webmproject/libvpx/archive/refs/tags/v1.17.0.tar.gz) | 1.17.0 | BSD-3-Clause |
| [Opus](https://ftp.osuosl.org/pub/xiph/releases/opus/opus-1.6.1.tar.gz) | 1.6.1 | BSD-3-Clause |
| [libwebp](https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz) | 1.6.0 | BSD-3-Clause |
| [Snappy](https://github.com/google/snappy/archive/refs/tags/1.3.1.tar.gz) | 1.3.1 | BSD-3-Clause |
| [zimg](https://github.com/sekrit-twc/zimg/archive/refs/tags/release-3.0.6.tar.gz) | 3.0.6 | WTFPL-2.0 |
| [FreeType](https://downloads.sourceforge.net/project/freetype/freetype2/2.15.0/freetype-2.15.0.tar.xz) | 2.15.0 | FTL |
| [HarfBuzz](https://github.com/harfbuzz/harfbuzz/releases/download/15.2.0/harfbuzz-15.2.0.tar.xz) | 15.2.0 | MIT |
| [GNU FriBidi](https://github.com/fribidi/fribidi/releases/download/v1.0.18/fribidi-1.0.18.tar.xz) | 1.0.18 | LGPL-2.1-or-later |
| [libass](https://github.com/libass/libass/releases/download/0.17.5/libass-0.17.5.tar.xz) | 0.17.5 | ISC |
| [SRT](https://github.com/Haivision/srt/archive/refs/tags/v1.5.7.tar.gz) | 1.5.7 | MPL-2.0 |
| [nv-codec-headers](https://github.com/FFmpeg/nv-codec-headers/archive/refs/tags/n12.2.72.0.tar.gz) | n12.2.72.0 | MIT |
| [AMD AMF headers](https://github.com/GPUOpen-LibrariesAndSDKs/AMF/releases/download/v1.5.3/AMF-headers-v1.5.3.tar.gz) | 1.5.3 | MIT |
| [mingw-w64 runtime](https://www.mingw-w64.org/), statically linked into the Windows libraries | Debian `mingw-w64` packages | ZPL-2.1, public domain and MIT-style, per file |
| [winpthreads](https://www.mingw-w64.org/), statically linked into the Windows libraries | Debian `mingw-w64` packages | MIT and BSD-3-Clause |
| [libstdc++ and libgcc](https://gcc.gnu.org/), statically linked into the Windows libraries | GCC 14 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| [zlib](https://zlib.net/), statically linked into the Windows libraries | 1.3.1 | Zlib |

Portions of this software are copyright © 2026 The FreeType Project
(www.freetype.org). All rights reserved. This software uses the
[LAME MP3 encoder](https://lame.sourceforge.io/).

Run `scripts/provision-ffmpeg --build --package <target>` to rebuild the
libraries. The [source manifest](scripts/ffmpeg-sources.txt) pins the archives
and their SHA-256 digests. The distribution includes the original notices of
FFmpeg and the libraries in the source manifest in `licenses/`.

The source archives for FFmpeg, LAME and FriBidi and all three FFmpeg patches
accompany the release packages at
`https://public.lockvoid.com/ferment/studio/vendor/ffmpeg/<version>/`, which is
<https://public.lockvoid.com/ferment/studio/vendor/ffmpeg/9.1/> for this
release. The patches are published there as
`ffmpeg-9.1-7-0001-dxv-texture.patch`,
`ffmpeg-9.1-7-0002-notchlc-alpha.patch` and
`ffmpeg-9.1-7-0003-hevc-flush.patch`. The build recipe is
`scripts/provision-ffmpeg` with `scripts/ffmpeg-build`,
`scripts/ffmpeg-libraries`, `scripts/ffmpeg-sources.txt` and
`scripts/ffmpeg-patches/` of this repository at the commit that produced the
build.

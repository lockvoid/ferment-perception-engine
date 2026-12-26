"""Validate a configured FFmpeg build before installation.

Run in the FFmpeg build directory. Review the generated components.txt against
the toolchain and dependency changes before updating a target's expected list.
"""

import argparse
import difflib
from pathlib import Path
import re
import subprocess
import sys

COMPONENT = re.compile(
    r"^#define CONFIG_([A-Z0-9_]+_(DECODER|ENCODER|MUXER|DEMUXER|FILTER|PROTOCOL|INDEV|OUTDEV))\s+1$",
    re.MULTILINE,
)
GPL = re.compile(r"GNU\s+General\s+Public\s+License", re.IGNORECASE)


def check_components(expected):
    enabled = {
        f"{kind.lower()} {name.lower()}\n"
        for config in ("config.h", "config_components.h")
        for name, kind in COMPONENT.findall(Path(config).read_text())
    }
    if not enabled:
        raise SystemExit("Empty FFmpeg configuration")
    actual = sorted(enabled)
    Path("components.txt").write_text("".join(actual))
    if not expected.is_file():
        raise SystemExit(f"Missing {expected}. Review components.txt before adding it.")
    previous = expected.read_text().splitlines(keepends=True)
    if actual != previous:
        print("".join(difflib.unified_diff(previous, actual, str(expected), "components.txt")))
        raise SystemExit("FFmpeg component set changed")
    print(f"Component gate passed: {len(actual)} entries match {expected.name}")


def source_file(obj, source):
    # Out-of-tree builds produce a few generated sources in the build directory.
    if obj.name.endswith(".metallib.o"):
        # The makefile deletes the intermediate BIN2C file after the link.
        return source / obj.with_suffix("").with_suffix(".metal")
    for base in (obj, obj.with_name(obj.stem.removesuffix("_host") + ".o")):
        for directory in (Path("."), source):
            for ext in (".c", ".S", ".asm", ".m", ".cpp", ".rc"):
                path = directory / base.with_suffix(ext)
                if path.is_file():
                    return path
    raise SystemExit(f"Cannot identify the source of {obj}")


def check_headers(source, nm):
    """Refuse an FFmpeg object whose main source file has a GPL header.

    Proves: for every object in the build directory, the first 8 KB of the one
    source file it is compiled from do not name the GNU General Public License,
    or name the Lesser GPL as well, or the object defines no symbols.

    Does not prove: that the object is free of GPL code. Headers, templates and
    other files the source includes are not read, nor is a notice further into
    the file. A file that names both licenses passes without a closer look. The
    static dependencies (scripts/ffmpeg-sources.txt) are built elsewhere and are
    not inspected at all. Those need a review by hand when a version changes.
    """
    objects = list(Path(".").rglob("*.o"))
    if not objects:
        raise SystemExit("No FFmpeg objects to inspect")
    skipped = 0
    for obj in objects:
        path = source_file(obj, source)
        with path.open(errors="replace") as src:
            header = re.sub(r"\n[ \t]*[*/;#]+", " ", src.read(8192))
        # "GNU Lesser General Public License" does not match this expression.
        # Some source files quote both names when discussing licensing.
        if not GPL.search(header) or re.search(r"GNU\s+Lesser\s+General\s+Public\s+License", header, re.I):
            continue
        darwin = sys.platform == "darwin" and nm == "nm"
        flag = "-U" if darwin else "--defined-only"
        defined = subprocess.check_output([nm, flag, str(obj)], text=True).strip()
        # Apple clang emits a local section marker even for empty assembly.
        # Confirm zero total bytes before treating that marker as an empty object.
        if darwin and re.fullmatch(r"0+ t ltmp0", defined):
            sections = subprocess.check_output(["size", "-m", str(obj)], text=True)
            if re.search(r"^total 0$", sections, re.MULTILINE):
                defined = ""
        if defined:
            raise SystemExit(f"GPL header in {path}, compiled into {obj}")
        skipped += 1
        print(f"Skipping {obj}: no defined symbols")
    print(f"Header gate passed: {len(objects)} objects, {skipped} empty objects skipped")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    scope = args.add_mutually_exclusive_group(required=True)
    scope.add_argument("--expected", type=Path)
    scope.add_argument("--headers-only", action="store_true", help="Android narrow build")
    args.add_argument("--source", type=Path, required=True)
    args.add_argument("--nm", default="nm")
    opts = args.parse_args()
    check_headers(opts.source, opts.nm)
    if opts.expected:
        check_components(opts.expected)

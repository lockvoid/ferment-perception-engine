//! `scripts/provision-ffmpeg`'s download path, end to end.
//!
//! Every machine and every CI runner gets its libav\* libraries through that
//! path, and a mistake in it does not fail loudly — it leaves a half-unpacked
//! vendor tree that the next `cargo build` reports as a missing header. So the
//! test builds its own mirror out of the libraries this very binary is linked
//! against, serves it over `file://`, and provisions from it into a scratch
//! directory: fetch, digest check, unpack and the tree verification, exactly
//! as the CDN path runs them.
//!
//! Nothing here touches `vendor/ffmpeg` —
//! `FERMENT_FFMPEG_VENDOR` redirects the script, because wiping that tree
//! would pull the dylibs out from under the running test.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/engine-media has a repository root")
        .to_path_buf()
}

/// A default `scripts/provision-ffmpeg` pins (`NAME="${ENV:-default}"`),
/// read from the script so the test cannot drift away from it.
fn pinned(root: &Path, assignment: &str) -> String {
    let script = std::fs::read_to_string(root.join("scripts/provision-ffmpeg"))
        .expect("scripts/provision-ffmpeg is readable");
    script
        .lines()
        .find_map(|line| line.strip_prefix(assignment))
        .and_then(|rest| rest.split('}').next())
        .unwrap_or_else(|| panic!("the script pins {assignment}"))
        .to_owned()
}

/// The FFmpeg release the script pins.
fn pinned_version(root: &Path) -> String {
    pinned(root, "VERSION=\"${FFMPEG_VERSION:-")
}

/// The build number beside it: the same release compiled with a different
/// whitelist is a different artifact, and the archive is named by both.
fn pinned_build(root: &Path) -> String {
    pinned(root, "BUILD=\"${FFMPEG_BUILD:-")
}

/// A command in the script's own environment. The script is a bash program
/// and the justfile runs every recipe under bash (`set shell := ["bash",
/// "-uc"]`), so its `tar`, `zstd` and `curl` are the ones the test uses too,
/// not whichever an executable search finds first: on Windows that `tar` is
/// System32's bsdtar, which stalls behind an external compressor.
fn bash() -> Command {
    Command::new("bash")
}

fn have(tool: &str) -> bool {
    bash()
        .args(["-c", r#""$0" --version"#, tool])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Removes a test's scratch directory, also when the test fails.
struct Scrub(PathBuf);

impl Drop for Scrub {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_download_path_fetches_verifies_and_unpacks_a_mirror() {
    let root = repository_root();
    let version = pinned_version(&root);
    let build = pinned_build(&root);
    let target = current_target();
    let provisioned = provisioned(&root);
    let vendor = provisioned.parent().unwrap();

    if !provisioned.join("include/libavcodec/avcodec.h").exists() {
        println!("SKIP the_download_path…: no provisioned {target} tree to mirror");
        return;
    }
    if !have("zstd") || !have("tar") {
        println!("SKIP the_download_path…: tar + zstd are needed to build a mirror");
        return;
    }

    let scratch =
        std::env::temp_dir().join(format!("ferment-ffmpeg-mirror-{}", std::process::id()));
    let mirror = scratch.join("mirror");
    let into = scratch.join("vendor");
    std::fs::create_dir_all(&mirror).expect("scratch mirror directory");
    std::fs::create_dir_all(&into).expect("scratch vendor directory");
    let _scrub = Scrub(scratch.clone());

    // The mirror: the same archive shape `--package` produces, so the script
    // under test cannot tell this apart from the CDN. The archive is named
    // relative to the mirror: GNU tar reads a drive letter's colon as a host.
    let name = format!("ffmpeg-{version}-{build}-{target}-lgpl-shared.tar.zst");
    let packed = bash()
        .args([
            "-c",
            r#"tar --use-compress-program "zstd -1" -cf "$0" -C "$1" "$2""#,
        ])
        .arg(&name)
        .arg(vendor)
        .arg(&target)
        .current_dir(&mirror)
        .status()
        .expect("bash runs");
    assert!(packed.success(), "packing the mirror archive failed");

    let digest = sha256_hex(&mirror.join(&name));
    std::fs::write(
        mirror.join(format!("{name}.sha256")),
        format!("{digest}  {name}\n"),
    )
    .expect("mirror sidecar");

    let run = bash()
        .arg(root.join("scripts/provision-ffmpeg"))
        .arg(&target)
        .env(
            "FERMENT_FFMPEG_MIRROR",
            format!("file://{}", mirror.display()),
        )
        .env("FERMENT_FFMPEG_VENDOR", &into)
        .env("FFMPEG_VERSION", &version)
        .env("FFMPEG_BUILD", &build)
        .output()
        .expect("scripts/provision-ffmpeg runs");
    assert!(
        run.status.success(),
        "provisioning from the mirror failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
    assert!(
        into.join(&target)
            .join("include/libavcodec/avcodec.h")
            .exists(),
        "the provisioned tree has no libavcodec headers",
    );

    // A corrupted download must fail rather than leave a broken tree behind.
    // This is the case the digest exists for, so it gets asserted rather than
    // assumed: same archive, a sidecar that no longer describes it.
    std::fs::write(
        mirror.join(format!("{name}.sha256")),
        format!("{}  {name}\n", "0".repeat(64)),
    )
    .expect("tampered sidecar");
    let tampered = bash()
        .arg(root.join("scripts/provision-ffmpeg"))
        .arg(&target)
        .env(
            "FERMENT_FFMPEG_MIRROR",
            format!("file://{}", mirror.display()),
        )
        .env("FERMENT_FFMPEG_VENDOR", &into)
        .env("FFMPEG_VERSION", &version)
        .env("FFMPEG_BUILD", &build)
        .output()
        .expect("scripts/provision-ffmpeg runs");
    assert!(
        !tampered.status.success(),
        "a digest mismatch was accepted: {}",
        String::from_utf8_lossy(&tampered.stdout),
    );
    assert!(
        String::from_utf8_lossy(&tampered.stderr).contains("digest mismatch"),
        "the failure did not name the digest: {}",
        String::from_utf8_lossy(&tampered.stderr),
    );
}

fn current_target() -> String {
    // The script's own `host_target` mapping, for the platforms we build.
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        ("windows", _) => "x86_64-pc-windows-msvc",
        (os, arch) => panic!("unsupported host {os}/{arch}"),
    }
    .to_owned()
}

fn sha256_hex(path: &Path) -> String {
    let archive = std::fs::read(path).expect("the mirror archive is readable");
    Sha256::digest(archive)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

// -------------------------------------------------------------------------
// The dependency gate, host side.
//
// `scripts/provision-ffmpeg` runs this after every build and every download.
// It runs here too, because the vendor tree is what `cargo test` and the dev
// binary actually load, and because a bad dependency is invisible on the
// machine that produced it — it fails on a user's machine, at first import,
// as a dyld abort with no stack.

/// The dependencies a shipped library is allowed to name, by platform.
///
/// macOS: our own siblings through `@rpath`, plus the two prefixes every mac
/// is guaranteed to have. A `/opt/homebrew`, `/usr/local` or `/opt/local`
/// path is a library that exists only on the build box.
///
/// Only the macOS half of this file reads it — `otool` is the reader, and the
/// Android tree is gated by `assert_android_dependencies` in the script itself
/// (the NDK's `llvm-readelf`), not from here.
#[cfg(target_os = "macos")]
fn is_system_dependency(path: &str) -> bool {
    path.starts_with("@rpath/")
        || path.starts_with("/System/Library/")
        || path.starts_with("/usr/lib/")
}

/// Names `otool -L` prints for `library`, excluding its own install-name line.
#[cfg(target_os = "macos")]
fn linked_libraries(library: &Path) -> Vec<String> {
    let output = Command::new("otool")
        .arg("-L")
        .arg(library)
        .output()
        .expect("otool runs on macOS");
    assert!(
        output.status.success(),
        "otool failed on {}",
        library.display()
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .skip(1)
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_owned)
        .collect()
}

#[cfg(target_os = "macos")]
#[test]
fn the_vendored_libraries_link_nothing_outside_the_system() {
    let root = repository_root();
    let lib = provisioned(&root).join("lib");
    if !lib.is_dir() {
        println!("SKIP the_vendored_libraries…: run `just provision-ffmpeg-mac` first");
        return;
    }

    let mut checked = 0usize;
    let mut offenders: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&lib).expect("the vendored lib directory") {
        let path = entry.expect("a directory entry").path();
        // Skip the unversioned symlinks; each names the same real file.
        if path.extension().and_then(|e| e.to_str()) != Some("dylib")
            || std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink())
        {
            continue;
        }
        checked += 1;
        for dependency in linked_libraries(&path) {
            if !is_system_dependency(&dependency) {
                offenders.push(format!("{}: {dependency}", path.display()));
            }
        }
    }
    assert!(
        checked == 7,
        "expected the seven libav* dylibs, saw {checked}"
    );
    assert!(
        offenders.is_empty(),
        "the vendored libraries link outside the system — an artifact built \
         with configure's autodetect on, which loads only on the machine that \
         made it:\n  {}",
        offenders.join("\n  "),
    );
}

/// The predicate above only means something if it REJECTS something. Homebrew
/// is the exact shape of the failure this gate exists for — its FFmpeg links
/// forty libraries out of /opt/homebrew — so when it is installed, it stands
/// in as the negative case.
#[cfg(target_os = "macos")]
#[test]
fn the_dependency_predicate_rejects_a_homebrew_built_library() {
    // Pure cases first: these hold with or without Homebrew on the box.
    assert!(is_system_dependency("@rpath/libavutil.61.dylib"));
    assert!(is_system_dependency("/usr/lib/libSystem.B.dylib"));
    assert!(is_system_dependency(
        "/System/Library/Frameworks/VideoToolbox.framework/Versions/A/VideoToolbox"
    ));
    assert!(!is_system_dependency(
        "/opt/homebrew/opt/libx11/lib/libX11.6.dylib"
    ));
    assert!(!is_system_dependency("/usr/local/lib/libx264.164.dylib"));

    let brewed = Path::new("/opt/homebrew/opt/ffmpeg/lib/libavcodec.dylib");
    if !brewed.exists() {
        println!("SKIP the real-library half: Homebrew's ffmpeg is not installed");
        return;
    }
    let rejected: Vec<String> = linked_libraries(brewed)
        .into_iter()
        .filter(|dependency| !is_system_dependency(dependency))
        .collect();
    assert!(
        !rejected.is_empty(),
        "Homebrew's libavcodec links only system paths, which cannot be right — \
         the predicate has stopped rejecting anything",
    );
}

#[test]
fn desktop_build_has_both_tools_and_all_shared_libraries() {
    let root = repository_root();
    assert_eq!(pinned_version(&root), "9.1");
    assert_eq!(pinned_build(&root), "7");
    let dir = provisioned(&root);
    assert_eq!(
        std::fs::read_to_string(dir.join("BUILD")).unwrap().trim(),
        format!("{}-{}", pinned_version(&root), pinned_build(&root))
    );
    for lib in [
        "avcodec",
        "avdevice",
        "avfilter",
        "avformat",
        "avutil",
        "swresample",
        "swscale",
    ] {
        let link = if cfg!(windows) {
            format!("{lib}.lib")
        } else {
            format!("lib{lib}.{}", std::env::consts::DLL_EXTENSION)
        };
        assert!(dir.join("lib").join(&link).is_file(), "missing {link}");
    }
    let header = std::fs::read_to_string(dir.join("include/libavcodec/avcodec.h")).unwrap();
    assert!(header.contains("int av_dxv_texture("));
    for tool in ["ffmpeg", "ffprobe"] {
        let program = dir
            .join("bin")
            .join(format!("{tool}{}", std::env::consts::EXE_SUFFIX));
        let version = Command::new(&program).arg("-version").output().unwrap();
        assert!(version.status.success(), "{program:?} failed to start");
        let text = String::from_utf8(version.stdout).unwrap();
        assert!(text.contains(&format!("{tool} version {}", pinned_version(&root))));
        #[cfg(target_arch = "aarch64")]
        for flag in ["--disable-arm-crc", "--disable-pmull"] {
            assert!(
                text.contains(flag),
                "{program:?} lacks {flag} for GPL-free ARM CRC"
            );
        }
        for flag in ["--enable-gpl", "--enable-version3", "--enable-nonfree"] {
            assert!(!text.contains(flag), "{program:?} contains {flag}");
        }
        #[cfg(target_os = "macos")]
        assert!(
            linked_libraries(&program)
                .iter()
                .all(|p| is_system_dependency(p))
        );
    }
}

fn provisioned(root: &Path) -> PathBuf {
    std::env::var_os("FFMPEG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("vendor/ffmpeg").join(current_target()))
        .canonicalize()
        .expect("FFmpeg must be provisioned for the host")
}

#[test]
fn desktop_component_manifests_cover_the_release_contract() {
    let root = repository_root();
    for target in [
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
    ] {
        let components =
            std::fs::read_to_string(root.join(format!("scripts/ffmpeg-components/{target}.txt")))
                .unwrap();
        let entries: Vec<_> = components.lines().collect();
        assert!(entries.windows(2).all(|pair| pair[0] < pair[1]));
        for item in [
            "decoder dxv_decoder",
            "decoder notchlc_decoder",
            "decoder libdav1d_decoder",
            "decoder webp_anim_decoder",
            "decoder libvpx_vp8_decoder",
            "decoder libvpx_vp9_decoder",
            "decoder libopus_decoder",
            "encoder libmp3lame_encoder",
            "encoder libopus_encoder",
            "encoder libvpx_vp8_encoder",
            "encoder libvpx_vp9_encoder",
            "encoder libwebp_anim_encoder",
            "encoder libwebp_encoder",
            "encoder hap_encoder",
            "encoder prores_ks_encoder",
            "filter zscale_filter",
            "filter bwdif_filter",
            "filter drawtext_filter",
            "filter subtitles_filter",
            "filter ass_filter",
            "protocol libsrt_protocol",
            "indev lavfi_indev",
        ] {
            assert!(entries.contains(&item), "missing {item} in {target}");
        }
        for item in [
            "filter perlin_filter",
            "filter codecview_filter",
            "filter removegrain_filter",
            "decoder vvc_decoder",
            "demuxer vvc_demuxer",
            "indev vfwcap_indev",
        ] {
            assert!(!entries.contains(&item), "unexpected {item} in {target}");
        }
        assert!(!entries.iter().any(|line| line.contains("_cuvid_")));
        let required: &[&str] = match target {
            "aarch64-apple-darwin" => &[
                "decoder ac3_at_decoder",
                "decoder eac3_at_decoder",
                "encoder h264_videotoolbox_encoder",
                "encoder hevc_videotoolbox_encoder",
                "encoder prores_videotoolbox_encoder",
                "indev avfoundation_indev",
                "protocol https_protocol",
            ],
            "x86_64-pc-windows-msvc" => &[
                "encoder h264_mf_encoder",
                "encoder hevc_mf_encoder",
                "encoder h264_nvenc_encoder",
                "encoder hevc_nvenc_encoder",
                "indev dshow_indev",
                "indev gdigrab_indev",
                "protocol https_protocol",
            ],
            _ => &[],
        };
        for item in required {
            assert!(entries.contains(item), "missing {item} in {target}");
        }
    }
}

// -------------------------------------------------------------------------
// The refusals and the source cache, in a checkout of their own.
//
// Both scripts find their tree from their own path, so a copy under a scratch
// root keeps every directory they write or remove away from this checkout.

/// A scratch root with the named files of `scripts/` copied into it.
fn sandbox(name: &str, files: &[&str]) -> Scrub {
    let scratch =
        std::env::temp_dir().join(format!("ferment-ffmpeg-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    for file in files {
        let copy = scratch.join("scripts").join(file);
        std::fs::create_dir_all(copy.parent().unwrap()).expect("scratch scripts directory");
        std::fs::copy(repository_root().join("scripts").join(file), copy)
            .unwrap_or_else(|error| panic!("copying {file}: {error}"));
    }
    Scrub(scratch)
}

/// Runs the sandbox's `provision-ffmpeg`. `curl` is a shell function, so no
/// test reaches the network: it writes `body` to the output file and returns
/// `status`.
fn provision_offline(
    sandbox: &Scrub,
    args: &[&str],
    env: &[(&str, &Path)],
    body: &str,
    status: u8,
) -> std::process::Output {
    let mut command = bash();
    command
        .args([
            "-c",
            r#"curl() {
                while [[ "$1" != -o ]]; do shift; done
                printf %s "$FAKE_BODY" >"$2"
                return "$FAKE_STATUS"
            }
            export -f curl
            exec bash "$0" "$@""#,
        ])
        .arg(sandbox.0.join("scripts/provision-ffmpeg"))
        .args(args)
        .env("FAKE_BODY", body)
        .env("FAKE_STATUS", status.to_string())
        .env("FERMENT_FFMPEG_VENDOR", sandbox.0.join("vendor/ffmpeg"));
    for name in [
        "FFMPEG_SOURCE_DIR",
        "FERMENT_FFMPEG_MIRROR",
        "FFMPEG_VERSION",
        "FFMPEG_BUILD",
    ] {
        command.env_remove(name);
    }
    command.envs(env.iter().copied());
    command.output().expect("scripts/provision-ffmpeg runs")
}

#[test]
fn an_unknown_target_is_refused_before_any_directory_is_touched() {
    let sandbox = sandbox("target", &["provision-ffmpeg"]);
    let neighbour = sandbox.0.join("vendor/onnxruntime/keep");
    std::fs::create_dir_all(neighbour.parent().unwrap()).unwrap();
    std::fs::write(&neighbour, "keep").unwrap();
    for target in ["../onnxruntime", "aarch64-apple-darwin/..", "host", "."] {
        for args in [&[target][..], &[target, "--build"]] {
            let run = provision_offline(&sandbox, args, &[], "", 22);
            let stderr = String::from_utf8_lossy(&run.stderr);
            assert!(!run.status.success(), "{args:?} was accepted");
            assert!(
                stderr.contains(&format!("unknown target {target}")),
                "{args:?}: {stderr}"
            );
        }
    }
    assert!(neighbour.is_file());
    assert!(!sandbox.0.join("vendor/ffmpeg").exists());
    assert!(!sandbox.0.join("tmp").exists());
}

#[test]
fn a_target_without_a_component_list_is_refused_up_front() {
    let sandbox = sandbox("components", &["provision-ffmpeg"]);
    let build = pinned_build(&repository_root());
    for target in ["x86_64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        for args in [&[target][..], &[target, "--build"]] {
            let run = provision_offline(&sandbox, args, &[], "", 22);
            let stderr = String::from_utf8_lossy(&run.stderr);
            assert!(!run.status.success(), "{args:?} was accepted");
            assert!(
                stderr.contains(&format!(
                    "no verified component list for {target}: build {build} is produced for \
                     aarch64-apple-darwin, x86_64-pc-windows-msvc and x86_64-unknown-linux-gnu"
                )),
                "{args:?}: {stderr}"
            );
        }
    }
    assert!(!sandbox.0.join("vendor").exists());
    assert!(!sandbox.0.join("tmp").exists());

    // Android has no list either, on purpose: its narrow build is not gated by
    // one. It must still reach the download.
    let run = provision_offline(&sandbox, &["aarch64-linux-android"], &[], "", 22);
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stdout).contains("fetching"),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn an_unverified_source_tree_cannot_be_packaged() {
    let sandbox = sandbox("source-dir", &["provision-ffmpeg"]);
    let source = sandbox.0.join("source");
    std::fs::create_dir_all(&source).unwrap();
    let run = provision_offline(
        &sandbox,
        &["x86_64-pc-windows-msvc", "--build", "--package"],
        &[("FFMPEG_SOURCE_DIR", &source)],
        "",
        22,
    );
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(!run.status.success());
    assert!(
        stderr.contains("--package needs the pinned source"),
        "{stderr}"
    );
    assert!(!sandbox.0.join("tmp").exists());
}

#[test]
fn the_source_archive_gets_its_name_only_after_its_digest_is_verified() {
    let sandbox = sandbox("source-cache", &["provision-ffmpeg"]);
    let version = pinned_version(&repository_root());
    let archive = sandbox
        .0
        .join(format!("tmp/ffmpeg-src/ffmpeg-{version}.tar.xz"));
    let part = archive.with_extension("xz.part");
    let args = ["x86_64-pc-windows-msvc", "--build"];

    let interrupted = provision_offline(&sandbox, &args, &[], "half", 18);
    assert!(!interrupted.status.success());
    assert!(
        !archive.exists(),
        "an interrupted download kept the final name"
    );

    let wrong = provision_offline(&sandbox, &args, &[], "other bytes", 0);
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("digest mismatch"));
    assert!(!archive.exists(), "an unverified download kept the name");

    // The same fetch with the digest it expects. The bytes are no archive, so
    // the run still stops at the extraction that follows.
    let body = "the pinned bytes";
    let script = sandbox.0.join("scripts/provision-ffmpeg");
    let digest: String = Sha256::digest(body)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let pinned: String = std::fs::read_to_string(&script)
        .unwrap()
        .lines()
        .map(|line| {
            if line.starts_with("FFMPEG_SOURCE_SHA256=") {
                format!("FFMPEG_SOURCE_SHA256=\"{digest}\"\n")
            } else {
                format!("{line}\n")
            }
        })
        .collect();
    std::fs::write(&script, pinned).unwrap();
    provision_offline(&sandbox, &args, &[], body, 0);
    assert_eq!(std::fs::read_to_string(&archive).unwrap(), body);
    assert!(!part.exists());
}

#[test]
fn published_patches_carry_the_build_number() {
    if !have("zstd") || !have("tar") {
        println!("SKIP published_patches…: tar + zstd are needed to stage an artifact");
        return;
    }
    check_published_patches("6");
    check_published_patches("7");
}

fn check_published_patches(number: &str) {
    let root = repository_root();
    let version = pinned_version(&root);
    let artifact = format!("{version}-{number}");
    let mut patches = vec!["0001-dxv-texture.patch", "0002-notchlc-alpha.patch"];
    if number == "7" {
        patches.push("0003-hevc-flush.patch");
    }
    let sandbox = sandbox(
        "publish",
        &[
            "ffmpeg-publish",
            "ffmpeg-patches/0001-dxv-texture.patch",
            "ffmpeg-patches/0002-notchlc-alpha.patch",
            "ffmpeg-patches/0003-hevc-flush.patch",
        ],
    );
    let at = |path: &str| sandbox.0.join(path);

    // Stand-in source archives, with the two files the script pins them in.
    let cache = at("tmp/ffmpeg-src");
    let mirror = at("mirror");
    let staged = at(&format!("dist/ffmpeg-publish/{version}"));
    for dir in [&cache, &mirror, &staged] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let source = format!("ffmpeg-{version}.tar.xz");
    let sources = [source.as_str(), "lame-1.tar.gz", "fribidi-1.tar.xz"];
    for name in sources {
        std::fs::write(cache.join(name), name).unwrap();
        std::fs::copy(cache.join(name), mirror.join(name)).unwrap();
    }
    let digest = |name: &str| sha256_hex(&cache.join(name));
    std::fs::write(
        at("scripts/provision-ffmpeg"),
        format!("FFMPEG_SOURCE_SHA256=\"{}\"\n", digest(sources[0])),
    )
    .unwrap();
    std::fs::write(
        at("scripts/ffmpeg-sources.txt"),
        format!(
            "lame 1 url {} {}\nfribidi 1 url {} {}\n",
            digest(sources[1]),
            sources[1],
            digest(sources[2]),
            sources[2]
        ),
    )
    .unwrap();
    for target in [
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
    ] {
        let include = staged.join(target).join("include/libavutil");
        std::fs::create_dir_all(&include).unwrap();
        std::fs::write(include.join("avconfig.h"), "").unwrap();
        let name = format!("ffmpeg-{artifact}-{target}-lgpl-shared.tar.zst");
        let packed = bash()
            .args([
                "-c",
                r#"tar --use-compress-program "zstd -1" -cf "$0" "$1""#,
            ])
            .args([&name, target])
            .current_dir(&staged)
            .status()
            .unwrap();
        assert!(packed.success());
        let sidecar = format!("{name}.sha256");
        std::fs::write(
            staged.join(&sidecar),
            format!("{}  {name}\n", sha256_hex(&staged.join(&name))),
        )
        .unwrap();
        for file in [&name, &sidecar] {
            std::fs::copy(staged.join(file), mirror.join(file)).unwrap();
        }
    }

    // The pinned build also checks that the publisher's default matches.
    let build = if pinned_build(&root) == number {
        ""
    } else {
        number
    };
    let publish = |args: &[&str]| {
        let run = bash()
            .arg(at("scripts/ffmpeg-publish"))
            .args(args)
            .env_remove("FFMPEG_VERSION")
            .env("FFMPEG_BUILD", build)
            .output()
            .expect("scripts/ffmpeg-publish runs");
        let text = String::from_utf8_lossy(&run.stdout).into_owned();
        (run.status.success(), text)
    };
    let (staged_well, commands) = publish(&[]);
    assert!(staged_well, "{commands}");
    for patch in patches {
        let published = format!("ffmpeg-{artifact}-{patch}");
        assert!(
            commands.contains(&format!(
                "aws s3 cp scripts/ffmpeg-patches/{patch} \
                 s3://${{FERMENT_CDN_S3_BUCKET:?}}/ferment/studio/vendor/ffmpeg/{version}/{published} "
            )),
            "{patch} has no upload under its build number:\n{commands}"
        );
        std::fs::copy(
            at(&format!("scripts/ffmpeg-patches/{patch}")),
            mirror.join(published),
        )
        .unwrap();
    }

    let base = format!("file://{}", mirror.display());
    let (served_well, report) = publish(&["--check", "--base", &base]);
    assert!(served_well, "{report}");
}

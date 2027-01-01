#!/usr/bin/env python3
"""Build, verify, and archive release binaries for Mantle.

Subcommands:
  verify-tag  Check that a `vN` release tag matches HEAD's git commit count.
  package     Build `mantle` with the `dist` profile, bundle CUDA libs when requested,
              verify runtime linkage and `--version`, and write a `.tar.gz` or `.zip`.
  checksums   Generate a deterministic `SHA256SUMS` manifest for archives in a directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUDA_BUNDLE_PREFIXES = ("libcudart.so.", "libcublas.so.", "libcublasLt.so.")
CUDA_LINK_FLAGS = "-C link-arg=-Wl,--disable-new-dtags -C link-arg=-Wl,-rpath,$ORIGIN/lib"
TAG_RE = re.compile(r"^v([1-9][0-9]*)(-[0-9A-Za-z.-]+)?$")


def validate_variant_target(variant: str, target: str) -> None:
    if variant == "cuda" and "linux" not in target:
        raise SystemExit(
            f"CUDA release packaging is only supported for Linux targets (got {target})"
        )
    if variant == "vulkan" and "linux" not in target and "windows" not in target:
        raise SystemExit(
            "Vulkan release packaging is only supported for Linux and Windows targets "
            f"(got {target})"
        )


def variant_suffix(variant: str) -> str:
    if variant == "cuda":
        return "-cuda"
    if variant == "vulkan":
        return "-vulkan"
    return ""


def parse_release_tag(tag: str) -> tuple[int, str | None]:
    match = TAG_RE.fullmatch(tag)
    if not match:
        raise ValueError(
            f"invalid release tag {tag!r}: expected vN or vN-prerelease (for example v1232)"
        )
    return int(match.group(1)), match.group(2)


def git_commit_count() -> int:
    shallow = run_checked(
        ["git", "rev-parse", "--is-shallow-repository"],
        capture=True,
    ).stdout.strip()
    if shallow == "true":
        raise SystemExit(
            "cannot verify commit count in a shallow clone; fetch full history first"
        )
    out = run_checked(["git", "rev-list", "--count", "HEAD"], capture=True).stdout.strip()
    return int(out)


def git_short_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()
    return commit or None


def cmd_verify_tag(args: argparse.Namespace) -> int:
    tag = args.tag.strip()
    try:
        expected_count, _ = parse_release_tag(tag)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    actual_count = git_commit_count()
    if actual_count != expected_count:
        print(
            f"tag {tag} expects HEAD commit count {expected_count}, "
            f"found {actual_count}",
            file=sys.stderr,
        )
        return 1
    print(f"tag {tag} matches HEAD commit count ({actual_count})")
    return 0


def resolve_nvcc_root() -> Path | None:
    requested = os.environ.get("NVCC", "nvcc")
    nvcc = Path(requested) if os.sep in requested else Path(shutil.which(requested) or "")
    if not nvcc or not nvcc.is_file():
        return None
    resolved = nvcc.resolve()
    if resolved.parent.name == "bin":
        return resolved.parent.parent
    return None


def cuda_search_dirs(nvcc_root: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if nvcc_root is not None:
        candidates.append(nvcc_root / "lib64")
        candidates.append(nvcc_root / "targets" / "x86_64-linux" / "lib")
    candidates.extend(
        [
            Path("/usr/local/cuda/lib64"),
            Path("/usr/local/cuda/targets/x86_64-linux/lib"),
            Path("/usr/lib/x86_64-linux-gnu"),
        ]
    )
    out: list[Path] = []
    for path in candidates:
        if path.is_dir() and path not in out:
            out.append(path)
    return out


def run_checked(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=capture,
    )
    if result.returncode != 0:
        if capture:
            if result.stdout:
                print(result.stdout, file=sys.stderr)
            if result.stderr:
                print(result.stderr, file=sys.stderr)
        raise SystemExit(f"command failed ({result.returncode}): {' '.join(cmd)}")
    return result


def parse_ldd(output: str) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for line in output.splitlines():
        line = line.strip()
        if "=>" not in line:
            continue
        soname, rest = line.split("=>", 1)
        soname = soname.strip()
        rest = rest.strip()
        if rest.startswith("not found"):
            resolved[soname] = "not found"
        else:
            path_part = rest.split("(", 1)[0].strip()
            resolved[soname] = path_part
    return resolved


def bundle_cuda_libs(bin_path: Path, stage_dir: Path) -> list[str]:
    nvcc_root = resolve_nvcc_root()
    search_dirs = cuda_search_dirs(nvcc_root)

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    parts = [str(d) for d in search_dirs]
    if existing_ld:
        parts.append(existing_ld)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)

    ldd = run_checked(["ldd", str(bin_path)], env=env, capture=True)
    libs = parse_ldd(ldd.stdout)

    lib_dir = stage_dir / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)

    bundled_sonames: list[str] = []
    for prefix in CUDA_BUNDLE_PREFIXES:
        matches = [(name, path) for name, path in libs.items() if name.startswith(prefix)]
        if not matches:
            raise SystemExit(f"expected {prefix}* in `ldd {bin_path}`, found none:\n{ldd.stdout}")
        for soname, resolved in matches:
            if not resolved or resolved == "not found":
                raise SystemExit(
                    f"could not resolve {soname} for bundling (search dirs: {search_dirs})"
                )
            src = Path(resolved).resolve()
            if not src.is_file():
                raise SystemExit(f"resolved library path does not exist: {src}")
            dst = lib_dir / soname
            shutil.copy2(src, dst)
            os.chmod(dst, 0o755)
            bundled_sonames.append(soname)
            print(f"bundled {soname} <- {src}")

    if nvcc_root is not None:
        eula = nvcc_root / "EULA.txt"
        if eula.is_file():
            shutil.copy2(eula, lib_dir / "CUDA-EULA.txt")

    return sorted(bundled_sonames)


def verify_linux_cuda_bundle(stage_dir: Path, bundled_sonames: list[str]) -> None:
    binary = stage_dir / "mantle"
    readelf = run_checked(["readelf", "-d", str(binary)], capture=True)
    rpath_lines = [
        line for line in readelf.stdout.splitlines() if "RPATH" in line or "RUNPATH" in line
    ]
    if not any("[$ORIGIN/lib]" in line for line in rpath_lines):
        raise SystemExit(
            f"expected [$ORIGIN/lib] in ELF RPATH/RUNPATH of {binary}, got:\n"
            + "\n".join(rpath_lines)
        )
    for line in rpath_lines:
        if "/usr/local/cuda" in line or str(ROOT) in line:
            raise SystemExit(f"build-host path leaked into ELF RPATH/RUNPATH: {line}")

    clean_env = os.environ.copy()
    clean_env.pop("LD_LIBRARY_PATH", None)
    ldd = run_checked(["ldd", str(binary)], env=clean_env, capture=True)
    libs = parse_ldd(ldd.stdout)
    missing = [name for name, path in libs.items() if path == "not found"]
    if missing:
        raise SystemExit(f"unresolved shared libraries in staged CUDA binary: {missing}")

    expected_lib_dir = (stage_dir / "lib").resolve()
    for soname in bundled_sonames:
        resolved = libs.get(soname)
        if not resolved:
            raise SystemExit(f"bundled library {soname} missing from staged ldd output")
        resolved_path = Path(resolved).resolve()
        if resolved_path.parent != expected_lib_dir:
            raise SystemExit(
                f"{soname} resolved to {resolved_path} instead of {expected_lib_dir}"
            )


def verify_staged_binary(stage_dir: Path, exe_name: str, expected_tag: str) -> None:
    clean_env = os.environ.copy()
    clean_env.pop("LD_LIBRARY_PATH", None)
    result = run_checked([str(stage_dir / exe_name), "--version"], env=clean_env, capture=True)
    version_out = result.stdout.strip()
    expected_output = f"mantle {expected_tag}"
    if version_out != expected_output:
        raise SystemExit(
            f"`{exe_name} --version` printed {version_out!r}, expected {expected_output!r}"
        )
    print(f"verified: {version_out}")


def write_tar_gz(stage_dir: Path, archive_path: Path) -> None:
    root_name = stage_dir.name
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in sorted(stage_dir.rglob("*")):
            arcname = Path(root_name) / path.relative_to(stage_dir)
            tar.add(path, arcname=arcname.as_posix(), recursive=False)


def write_zip(stage_dir: Path, archive_path: Path) -> None:
    root_name = stage_dir.name
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(stage_dir.rglob("*")):
            if path.is_dir():
                continue
            arcname = (Path(root_name) / path.relative_to(stage_dir)).as_posix()
            zf.write(path, arcname=arcname)


def cmd_package(args: argparse.Namespace) -> int:
    tag = args.tag.strip()
    target = args.target.strip()
    variant = args.variant
    is_windows = "windows" in target

    validate_variant_target(variant, target)

    try:
        parse_release_tag(tag)
    except ValueError as err:
        raise SystemExit(str(err)) from err

    if not args.skip_build:
        cmd = [
            "cargo",
            "build",
            "--profile",
            "dist",
            "--locked",
            "-p",
            "mantle-app",
            "--target",
            target,
        ]
        env = os.environ.copy()
        env["MANTLE_VERSION"] = tag
        if commit := git_short_commit():
            env.setdefault("MANTLE_COMMIT", commit)
        env.setdefault(
            "MANTLE_BUILD_TIME",
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        if variant == "cuda":
            cmd.extend(["--features", "cuda"])
            env["MANTLE_CUDA_ARCH"] = args.cuda_arch
            existing_flags = env.get("RUSTFLAGS", "").strip()
            env["RUSTFLAGS"] = (
                f"{existing_flags} {CUDA_LINK_FLAGS}".strip()
                if existing_flags
                else CUDA_LINK_FLAGS
            )
        elif variant == "vulkan":
            cmd.extend(["--features", "vulkan"])
        print(f"running: {' '.join(cmd)}")
        run_checked(cmd, env=env)

    exe_name = "mantle.exe" if is_windows else "mantle"
    bin_path = ROOT / "target" / target / "dist" / exe_name
    if not bin_path.is_file():
        raise SystemExit(f"expected built binary at {bin_path}")

    stem = f"mantle-{tag}-{target}{variant_suffix(variant)}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_path = out_dir / (f"{stem}.zip" if is_windows else f"{stem}.tar.gz")

    with tempfile.TemporaryDirectory(prefix="mantle-release-") as tmp:
        stage_dir = Path(tmp) / stem
        stage_dir.mkdir(parents=True, exist_ok=True)

        dst_bin = stage_dir / exe_name
        shutil.copy2(bin_path, dst_bin)
        if not is_windows:
            os.chmod(dst_bin, os.stat(dst_bin).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        for extra in ("LICENSE", "README.md"):
            shutil.copy2(ROOT / extra, stage_dir / extra)

        if variant == "cuda":
            bundled = bundle_cuda_libs(bin_path, stage_dir)
            verify_linux_cuda_bundle(stage_dir, bundled)

        verify_staged_binary(stage_dir, exe_name, tag)

        if is_windows:
            write_zip(stage_dir, archive_path)
        else:
            write_tar_gz(stage_dir, archive_path)

    size_mib = archive_path.stat().st_size / (1024 * 1024)
    print(f"wrote {archive_path} ({size_mib:.2f} MiB)")
    return 0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_checksums(args: argparse.Namespace) -> int:
    directory = Path(args.dir)
    archives = sorted(
        p for p in directory.iterdir()
        if p.is_file() and (p.name.endswith(".tar.gz") or p.name.endswith(".zip"))
    )
    if not archives:
        raise SystemExit(f"no .tar.gz or .zip archives found in {directory}")

    out_path = Path(args.out) if args.out else directory / "SHA256SUMS"
    lines = [f"{sha256_file(archive)}  {archive.name}" for archive in archives]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(lines)} entries)")
    for line in lines:
        print(f"  {line}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify-tag", help="check tag matches HEAD commit count")
    p_verify.add_argument("--tag", required=True, help="release tag (e.g. v1232)")
    p_verify.set_defaults(func=cmd_verify_tag)

    p_pkg = sub.add_parser("package", help="build, verify, and archive a release binary")
    p_pkg.add_argument("--tag", required=True, help="release tag (e.g. v1232)")
    p_pkg.add_argument("--target", required=True, help="Rust target triple")
    p_pkg.add_argument("--variant", choices=("cpu", "cuda", "vulkan"), default="cpu")
    p_pkg.add_argument("--out-dir", default="dist", help="output directory for the archive")
    p_pkg.add_argument(
        "--cuda-arch",
        default="all",
        help="MANTLE_CUDA_ARCH value for CUDA builds (default: all)",
    )
    p_pkg.add_argument(
        "--skip-build",
        action="store_true",
        help="reuse an existing target/<target>/dist/mantle binary",
    )
    p_pkg.set_defaults(func=cmd_package)

    p_sum = sub.add_parser("checksums", help="write SHA256SUMS for release archives")
    p_sum.add_argument("--dir", default="dist", help="directory containing release archives")
    p_sum.add_argument("--out", default=None, help="output manifest path (default: <dir>/SHA256SUMS)")
    p_sum.set_defaults(func=cmd_checksums)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

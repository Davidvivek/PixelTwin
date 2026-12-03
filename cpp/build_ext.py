"""
build_ext.py — Compile PixelTwin's C++17 extension module into pixeltwin/_core*.

Supports GCC/Clang (e.g. MSYS2 UCRT64/MinGW64 g++) and MSVC cl.exe directly
without requiring CMake.

Usage
-----
    python cpp/build_ext.py
    python cpp/build_ext.py --compiler g++
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pybind11

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CPP_DIR = PROJECT_ROOT / "cpp"
OUT_DIR = PROJECT_ROOT / "pixeltwin"


def _find_compiler(preferred: str | None) -> tuple[str, str]:
    """Locate a working 64-bit C++17 compiler, returning (kind, executable)."""
    if preferred:
        exe = shutil.which(preferred)
        if not exe:
            raise FileNotFoundError(f"Requested compiler {preferred!r} not found on PATH.")
        kind = "msvc" if Path(exe).stem.lower() == "cl" else "gcc"
        return kind, exe

    candidates = [
        ("gcc", r"C:\msys64\ucrt64\bin\g++.exe"),
        ("gcc", r"C:\msys64\mingw64\bin\g++.exe"),
        ("gcc", "g++"),
        ("gcc", "clang++"),
        ("msvc", "cl"),
    ]
    for kind, cand in candidates:
        path = Path(cand)
        if path.is_absolute() and path.exists():
            return kind, str(path)
        found = shutil.which(cand)
        if found:
            return kind, found

    raise RuntimeError(
        "No C++17 compiler found. Install MSYS2 UCRT64 GCC (C:\\msys64\\ucrt64\\bin\\g++.exe) "
        "or MSVC Build Tools, then re-run: python cpp/build_ext.py"
    )


def build(compiler_arg: str | None = None) -> Path:
    """Compile cpp/bindings.cpp into pixeltwin/_core<EXT_SUFFIX>."""
    kind, compiler_exe = _find_compiler(compiler_arg)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (
        ".pyd" if sys.platform == "win32" else ".so"
    )
    out_path = OUT_DIR / f"_core{ext_suffix}"

    py_include = sysconfig.get_path("include")
    pybind_include = pybind11.get_include()
    src = CPP_DIR / "bindings.cpp"

    if kind == "gcc":
        cmd = [
            compiler_exe,
            "-O3",
            "-Wall",
            "-Wextra",
            "-std=c++17",
            "-shared",
            "-mpopcnt",
            f"-I{CPP_DIR}",
            f"-I{py_include}",
            f"-I{pybind_include}",
            str(src),
            "-o",
            str(out_path),
        ]
        if sys.platform == "win32":
            libs_dir = Path(sys.base_prefix) / "libs"
            py_ver = f"python{sys.version_info.major}{sys.version_info.minor}"
            cmd.extend([
                "-DMS_WIN64",
                f"-L{libs_dir}",
                f"-l{py_ver}",
                "-static-libgcc",
                "-static-libstdc++",
            ])
        else:
            cmd.append("-fPIC")
    else:
        libs_dir = Path(sys.base_prefix) / "libs"
        cmd = [
            compiler_exe,
            "/O2",
            "/std:c++17",
            "/EHsc",
            "/LD",
            f"/I{CPP_DIR}",
            f"/I{py_include}",
            f"/I{pybind_include}",
            str(src),
            f"/Fe:{out_path}",
            "/link",
            f"/LIBPATH:{libs_dir}",
        ]

    print(f"Compiler : {compiler_exe} ({kind})")
    print(f"Target   : {out_path}")
    print("Command  :", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Build succeeded: {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PixelTwin C++17 extension.")
    parser.add_argument(
        "--compiler",
        default=None,
        help="Optional compiler executable name or path (e.g. g++, clang++, cl).",
    )
    args = parser.parse_args()
    build(args.compiler)


if __name__ == "__main__":
    main()

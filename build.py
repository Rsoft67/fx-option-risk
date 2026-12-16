"""Compile the C++ core into a shared library: python build.py

Uses $CXX, then g++ or clang++, then the compiler shipped in the `ziglang` Python package (handy on Windows).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fxrisk" / {"win32": "fxcore.dll", "darwin": "libfxcore.dylib"}.get(sys.platform, "libfxcore.so")


def compiler() -> list[str]:
    for name in (os.getenv("CXX"), "g++", "clang++"):
        if name and shutil.which(name):
            return [name]
    return [sys.executable, "-m", "ziglang", "c++"]


def main() -> None:
    cmd = [*compiler(), "-std=c++17", "-O3", "-Wall", "-Wextra", "-shared"]
    if sys.platform != "win32":
        cmd += ["-fPIC", "-pthread", "-fvisibility=hidden"]
    elif "ziglang" not in cmd:
        cmd.append("-static")  # MinGW: include its runtime, which Python would not find
    cmd += [str(ROOT / "cpp" / "engine.cpp"), str(ROOT / "cpp" / "capi.cpp"), "-o", str(OUT)]
    subprocess.run(cmd, check=True)
    print("built", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()

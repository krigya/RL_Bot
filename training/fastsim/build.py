"""
Builds fastsim.dll, the fast simulator. Only needed after changing fastsim.cpp.

Needs the MSYS2 g++ compiler, and the RocketSim source in ~/rl_training/rocketsim-src:
    git clone --depth 1 -b v2.2.1 https://github.com/mtheall/RocketSim rocketsim-src
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path.home() / "rl_training"
SRC, OUT = DATA / "rocketsim-src", DATA / "fastsim-build"
GPP = Path(os.environ.get("GPP", "C:/msys64/mingw64/bin/g++.exe"))
# -ffp-contract=off keeps the rounding the same as in the official RocketSim package
FLAGS = ["-std=gnu++20", "-O3", "-march=native", "-ffp-contract=off", "-DNDEBUG", "-DRS_DONT_LOG=1",
         "-DXXH_INLINE_ALL=1", "-DXXH_STATIC_LINKING_ONLY=1", f"-I{SRC / 'libsrc'}", f"-I{SRC / 'src'}", "-w"]


def run(args):
    env = {**os.environ, "PATH": f"{GPP.parent};{os.environ['PATH']}"}
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, env=env)
    if r.returncode:
        sys.exit(f"{args[-1]}\n{r.stderr[-4000:]}{r.stdout[-2000:]}\nexit code {r.returncode}")


def compile_file(source: Path) -> Path:
    base = SRC if SRC in source.parents else HERE
    obj = OUT / source.relative_to(base).with_suffix(".o")
    if not obj.exists() or obj.stat().st_mtime < source.stat().st_mtime:
        obj.parent.mkdir(parents=True, exist_ok=True)
        run([GPP, *FLAGS, "-c", source, "-o", obj])
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8, help="files to compile at the same time")
    parser.add_argument("--out", type=Path, default=DATA / "fastsim.dll")
    args = parser.parse_args()
    sources = [*(SRC / "libsrc/bullet3-3.24").rglob("*.cpp"), *(SRC / "src").rglob("*.cpp"), HERE / "fastsim.cpp"]
    with ThreadPoolExecutor(args.jobs) as pool:
        objects = list(pool.map(compile_file, sources))
    listing = OUT / "objects.txt"
    listing.write_text("\n".join(f'"{o.as_posix()}"' for o in objects))
    run([GPP, "-shared", "-static", "-O3", "-s", f"@{listing}", "-o", args.out])
    print(f"Built {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

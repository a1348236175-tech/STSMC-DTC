"""Build the simulation datasets in a fresh copy, without training."""
import argparse
import shutil
from revision_baselines.roadmix_v1.road_input import choose
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "revision_baselines"


def steps():
    yield "roadmix_v1/prepare.py", "--out", "runs/roadmix_v12_readycheck_env1", "--seed", "2026112001"
    for seed in ("2026112001","2026112002"):
        folder = "datasets/roadmix_v12/env_"+seed
        yield "roadmix_v1/data.py","generate","--out",folder,"--seed",seed
        yield "roadmix_v1/data.py","verify","--out",folder
    for action in ("prepare","pilot","formal"):
        yield "roadmix_v2/generate.py",action


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build",action="store_true",help="Execute the listed steps")
    mode.add_argument("--check-road",action="store_true",help="Check input only")
    args = parser.parse_args()
    if args.build or args.check_road:
        try:
            path, sha = choose()
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print("Verified", path.name, sha, flush=True)
        if args.check_road:
            sys.exit(0)
    if args.build:
        if not __debug__:
            parser.error("Enable assertions for generator verification")
        if shutil.disk_usage(ROOT).free < 10 * 2**30:
            parser.error("Provide at least 10 GiB free for generation and validation")
        if any((BASE/key).exists() for key in ("datasets","runs")):
            parser.error("Use a clean copy; output folders already exist")
    print("Working directory:", BASE, flush=True)
    for cmd in steps():
        print("python -B",*cmd,flush=True)
        if args.build:
            subprocess.run([sys.executable,"-B",*cmd],cwd=BASE,check=True)

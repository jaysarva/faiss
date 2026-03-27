#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUILD_DIR = REPO_ROOT / "build-m4"
DEFAULT_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
DEFAULT_CMAKE = Path("/opt/homebrew/bin/cmake")


def as_repo_path(path_str):
    path = Path(path_str)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def run_step(name, cmd, cwd, env=None):
    start = time.time()
    completed = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    end = time.time()
    return {
        "name": name,
        "cmd": cmd,
        "cwd": str(cwd),
        "returncode": completed.returncode,
        "duration_s": end - start,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build, install, test, and benchmark the local 2DRC prototype."
    )
    parser.add_argument(
        "--build-dir",
        default=str(DEFAULT_BUILD_DIR),
        help="CMake build directory to use",
    )
    parser.add_argument(
        "--python",
        default=str(DEFAULT_PYTHON),
        help="Python executable to use for install/test/benchmark steps",
    )
    parser.add_argument(
        "--cmake",
        default=str(DEFAULT_CMAKE),
        help="CMake executable to use for rebuild",
    )
    parser.add_argument(
        "--benchmark-queries",
        type=int,
        default=1000,
        help="Number of SIFT1M queries to use for the benchmark report",
    )
    parser.add_argument(
        "--test-queries",
        type=int,
        default=1000,
        help="Number of SIFT1M queries to use in the integration tests",
    )
    parser.add_argument(
        "--efs",
        type=int,
        nargs="+",
        default=[16, 32, 64, 128],
        help="efSearch values to benchmark",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Write the full end-to-end report to this JSON path",
    )
    args = parser.parse_args()

    repo_root = REPO_ROOT
    build_dir = as_repo_path(args.build_dir)
    python_exe = as_repo_path(args.python)
    cmake_exe = Path(args.cmake)
    if not cmake_exe.is_absolute():
        cmake_exe = as_repo_path(args.cmake)

    if not python_exe.exists():
        raise SystemExit(f"python executable not found: {python_exe}")
    if not cmake_exe.exists():
        raise SystemExit(f"cmake executable not found: {cmake_exe}")

    output_json = (
        as_repo_path(args.output_json)
        if args.output_json
        else build_dir / "reports" / "hnsw_2drc_e2e_report.json"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    benchmark_json = output_json.with_name(output_json.stem + "_benchmark.json")

    env = os.environ.copy()
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["FAISS_2DRC_SIFT1M_NQ"] = str(args.test_queries)

    report = {
        "repo_root": str(repo_root),
        "build_dir": str(build_dir),
        "python": str(python_exe),
        "cmake": str(cmake_exe),
        "benchmark_queries": args.benchmark_queries,
        "test_queries": args.test_queries,
        "ef_values": [int(ef) for ef in args.efs],
        "steps": [],
    }

    steps = [
        (
            "build_swigfaiss",
            [str(cmake_exe), "--build", str(build_dir), "--target", "swigfaiss", "-j", "16"],
            repo_root,
        ),
        (
            "install_python_extension",
            [str(python_exe), "setup.py", "install"],
            build_dir / "faiss" / "python",
        ),
        (
            "run_2drc_tests",
            [str(python_exe), "-m", "pytest", "tests/test_hnsw_2drc.py", "-q"],
            repo_root,
        ),
        (
            "run_2drc_benchmark",
            [
                str(python_exe),
                "benchs/bench_hnsw_2drc.py",
                "--max-queries",
                str(args.benchmark_queries),
                "--output-json",
                str(benchmark_json),
                "--efs",
                *[str(ef) for ef in args.efs],
            ],
            repo_root,
        ),
    ]

    for name, cmd, cwd in steps:
        result = run_step(name, cmd, cwd, env=env)
        report["steps"].append(result)
        if result["returncode"] != 0:
            report["success"] = False
            with output_json.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
            raise SystemExit(result["returncode"])

    benchmark_summary = {}
    if benchmark_json.exists():
        with benchmark_json.open("r", encoding="utf-8") as handle:
            benchmark_summary = json.load(handle)

    report["benchmark_json"] = str(benchmark_json)
    report["benchmark_summary"] = benchmark_summary
    report["success"] = True

    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

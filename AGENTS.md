# AGENTS.md

Repository-local notes for working on Faiss in this checkout.

## Environment

- Machine used for validation: Apple M4 Max MacBook Pro, 64 GB RAM.
- Repo root: `/Users/jay.sarva/research/faiss`
- Use the repo-local virtualenv: `.venv`
- Use the local build directory: `build-m4`
- SIFT1M is staged in `sift1M/` and exposed to Faiss contrib through `data/sift1M -> ../sift1M`

Important:

- Do not use `/usr/bin/python3` for the dev loop. It is Apple Python 3.9 and does not match the local Faiss build.
- Use `.venv/bin/python` for Python commands.
- Use `/opt/homebrew/bin/cmake` and keep `/opt/homebrew/bin` on `PATH` for build commands.

## Pip Through Proxy

Direct `pip` access to the default index was unreliable here. The working pattern is:

```bash
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi-proxy.dev.databricks.com/simple}" \
  .venv/bin/pip install -q --upgrade pip setuptools wheel numpy packaging pytest
```

If the venv does not exist yet:

```bash
/opt/homebrew/bin/python3.13 -m venv .venv
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi-proxy.dev.databricks.com/simple}" \
  .venv/bin/pip install -q --upgrade pip setuptools wheel numpy packaging pytest
```

## One-Time Build Setup

Homebrew packages used successfully:

```bash
brew install cmake ninja swig numpy python-packaging python-setuptools pytest
```

Configure the repo with CPU-only Faiss and Python bindings:

```bash
cd /Users/jay.sarva/research/faiss

PATH="/opt/homebrew/bin:$PATH" /opt/homebrew/bin/cmake -S . -B build-m4 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_PYTHON=ON \
  -DFAISS_ENABLE_EXTRAS=OFF \
  -DBUILD_TESTING=OFF \
  -DFAISS_ENABLE_MKL=OFF \
  -DBLA_VENDOR=OpenBLAS \
  -DPython_EXECUTABLE=/Users/jay.sarva/research/faiss/.venv/bin/python \
  -DOpenMP_ROOT=/opt/homebrew/opt/libomp \
  -DCMAKE_PREFIX_PATH="/opt/homebrew/opt/libomp;/opt/homebrew/opt/openblas"
```

Initial build and install:

```bash
PATH="/opt/homebrew/bin:$PATH" /opt/homebrew/bin/cmake --build build-m4 --target swigfaiss -j 16
cd build-m4/faiss/python
../../../.venv/bin/python setup.py install
cd /Users/jay.sarva/research/faiss
```

## C++ Change Dev Loop

This is the loop to use after changing C++ code such as:

- `faiss/IndexHNSW.cpp`
- `faiss/impl/HNSW.cpp`
- `faiss/IndexHNSW.h`
- `faiss/impl/HNSW.h`

Steps:

1. Edit the C++ files.
2. Rebuild the Python extension target:

```bash
cd /Users/jay.sarva/research/faiss
PATH="/opt/homebrew/bin:$PATH" /opt/homebrew/bin/cmake --build build-m4 --target swigfaiss -j 16
```

3. Reinstall the rebuilt extension into the venv:

```bash
cd /Users/jay.sarva/research/faiss/build-m4/faiss/python
../../../.venv/bin/python setup.py install
cd /Users/jay.sarva/research/faiss
```

4. Re-run the SIFT1M HNSW verification:

```bash
OMP_NUM_THREADS=16 .venv/bin/python benchs/bench_hnsw.py 1 hnsw \
  > build-m4/bench_hnsw_sift1m_k1.log 2>&1
```

5. Inspect:

- `build-m4/bench_hnsw_sift1m_k1.log`

Reason for this exact loop:

- Rebuilding `swigfaiss` pulls in the C++ dependency graph for the Python extension.
- `setup.py install` is needed because the benchmark imports the installed `faiss` package from `.venv`, not the raw build tree.
- Using the installed package avoids accidentally importing the source tree namespace package from the repo root.

## SIFT1M Layout

Files used:

- `sift1M/sift_base.fvecs`
- `sift1M/sift_query.fvecs`
- `sift1M/sift_groundtruth.ivecs`
- `sift1M/sift_learn.fvecs`

The contrib dataset loader falls back to `data/`, so keep:

```bash
mkdir -p data
ln -sfn ../sift1M data/sift1M
```

Downloads that worked:

```bash
curl -fL --retry 3 -o sift1M/sift_query.fvecs \
  https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_query.fvecs
curl -fL --retry 3 -o sift1M/sift_groundtruth.ivecs \
  https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_groundtruth.ivecs
curl -fL --retry 3 -o sift1M/sift_learn.fvecs \
  https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_learn.fvecs
curl -fL --retry 3 -o sift1M/sift_base.fvecs \
  https://huggingface.co/datasets/qbo-odp/sift1m/resolve/main/sift_base.fvecs
```

## Current Verified Baseline

Command:

```bash
OMP_NUM_THREADS=16 .venv/bin/python benchs/bench_hnsw.py 1 hnsw \
  > build-m4/bench_hnsw_sift1m_k1.log 2>&1
```

Observed baseline:

- `efSearch 16`: `R@1 0.9043`
- `efSearch 32`: `R@1 0.9543`
- `efSearch 64`: `R@1 0.9801`
- `efSearch 128`: `R@1 0.9902`
- `efSearch 256`: `R@1 0.9922`
- Missing rate: `0.0000`

The benchmark log is the source of truth for regression checks.

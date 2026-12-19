# PixelTwin

Near-duplicate image search engine combining 64-bit perceptual hashing (`aHash`, `dHash`, `pHash`), banded Locality-Sensitive Hashing (`LSHIndex`), optional C++17 acceleration (`pixeltwin._core`), ORB + RANSAC geometric verification, and a ResNet-50 cosine-similarity learned baseline.

## Features

- **Perceptual Hashing (`pixeltwin/hashing.py`)**: 64-bit `ahash`, `dhash`, and DCT-based `phash` with vectorised Hamming distance computation.
- **Indexing (`pixeltwin/index.py`)**: Exact `BruteForceIndex` and sub-linear `LSHIndex` (contiguous band partitioning and seeded bit-sampling) with `.npz` persistence.
- **Optional C++17 Core (`cpp/`)**: Hardware `popcount` Hamming primitives and C++ `BruteForceIndex` / `LSHIndex` exposed via `pybind11` (`pixeltwin._core`), with automatic pure-Python fallback.
- **Geometric Verification (`pixeltwin/verify.py`)**: Lazy gray-zone `verify_candidates` pipeline using ORB descriptors, Lowe's ratio test, and RANSAC homography estimation.
- **Learned Baseline (`pixeltwin/embeddings.py`)**: `ResNet50Embedder` (2048-d penultimate features with `.npy` caching) and pure-NumPy `CosineEmbeddingIndex`.
- **Evaluation & Transforms (`pixeltwin/transforms.py`, `pixeltwin/eval.py`)**: 26 canonical synthetic transforms across 8 families (`jpeg`, `resize`, `crop`, `rotate`, `brightness`, `contrast`, `noise`, `combo`) plus IR and latency/memory metrics.
- **CLI (`pixeltwin/cli.py`)**: `pixeltwin index`, `pixeltwin query` (with `--verify` and `--json`), and `pixeltwin info`.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

To compile the optional C++17 extension (requires a 64-bit C++17 compiler such as `g++`, `clang++`, or MSVC `cl`):

```bash
python cpp/build_ext.py
```

Or run in Docker (builds `_core` automatically):

```bash
docker build -t pixeltwin .
docker run --rm pixeltwin info
```

## CLI Usage

Index a directory of images:

```bash
pixeltwin index ./images --recursive --out gallery.npz
```

Query an image against the saved index (with optional ORB + RANSAC gray-zone verification):

```bash
pixeltwin query ./probe.jpg --index gallery.npz --top 10 --verify
```

Inspect runtime capabilities (`HAS_CPP_CORE`, PyTorch availability, supported hashes):

```bash
pixeltwin info
```

## Benchmark Highlights

All numbers below are measured from scripts in `benchmarks/` and recorded under `results/`:

- **LSH Speedup (`results/benchmark_m2.json`, `N = 50,000`)**:
  - `BruteForceIndex`: `4.1200 ms` mean (`242.1 QPS`, `0.76 MB`)
  - `LSHIndex 8x8 (contiguous)`: `0.6096 ms` mean (`1,625.0 QPS`, `6.71×` speedup, `0.9900` recall)
  - `LSHIndex 4x16 (contiguous)`: `0.0673 ms` mean (`14,085.1 QPS`, `58.18×` speedup, `0.6250` recall)
- **Two-Stage LSH + ORB/RANSAC (`results/benchmark_m4.json`, `N = 650`)**:
  - Hash-only (`t <= 4`): `P = 1.0000`, `R = 0.6923`, `F1 = 0.8172`, `0.27 ms` mean
  - `LSH + ORB/RANSAC`: `P = 1.0000`, `R = 0.8185`, `F1 = 0.8999`, `88.45 ms` mean
- **Classical vs. Learned ResNet-50 Baseline (`results/benchmark_m5.json`, `N = 390`)**:
  - `LSH (t <= 16)`: `P = 0.9970`, `R = 0.8154`, `F1 = 0.8969`, `0.45 ms` mean (`0.13 MB`)
  - `LSH + ORB/RANSAC`: `P = 1.0000`, `R = 0.8154`, `F1 = 0.8981`, `267.80 ms` mean
  - `ResNet50 (cosine >= 0.95)`: `P = 1.0000`, `R = 0.2051`, `F1 = 0.3380`, `0.17 ms` mean (`3.05 MB` index memory)

## Testing

```bash
pytest
```

With the pure-Python fallback (`HAS_CPP_CORE=False`), `pytest` runs 243 tests (with 10 C++ parity tests skipped until `cpp/build_ext.py` is built).

## License

MIT — see [LICENSE](LICENSE).

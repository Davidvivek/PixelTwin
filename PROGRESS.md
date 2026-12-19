# PixelTwin — Progress Log

Tracks milestone completion, measured numbers, and open decisions.
Updated at the end of every chunk.

---

## Milestone 1 — Foundation

### C0 — Repo scaffold ✅
**Committed:** 2026-10-26

Files added:
- `.gitignore` — Python, C++, OS, IDE, data exclusions
- `.gitattributes` — LF line endings enforced for all source files
- `pixeltwin/__init__.py` — package entry, `__version__ = "0.1.0"`
- `pixeltwin/seed.py` — `set_seed(seed=42)` seeds Python `random`, NumPy, and optionally PyTorch
- `pixeltwin/hashing.py` — stub (C1)
- `pixeltwin/index.py` — stub (C4/C5)
- `pixeltwin/verify.py` — stub (C10)
- `pixeltwin/embeddings.py` — stub (C12)
- `pixeltwin/transforms.py` — stub (C2)
- `pixeltwin/eval.py` — stub (C4)
- `pixeltwin/cli.py` — stub (C14)
- `tests/conftest.py` — shared fixtures (`_seed_each_test`, `tiny_gray_image`, `tiny_color_image`)
- `requirements.txt` — all deps pinned (see file)
- `PROGRESS.md` — this file

**Install check:** see `requirements.txt` header for verification command.

---

### C1 — Hashing ✅
**Committed:** 2026-10-27

Files added / modified:
- `pixeltwin/hashing.py` — aHash, dHash, pHash (64-bit), `hamming_distance`, `hamming_distances` (NumPy LUT popcount)
- `tests/test_hashing.py` — 42 tests across 7 classes

**Measured distances (block-grid test image, 256×256):**

| Transform | pHash dist | aHash dist | dHash dist |
|-----------|-----------|-----------|-----------|
| JPEG q=90 | 4 | 0 | 0 |
| JPEG q=70 | 6 | 0 | 0 |
| JPEG q=50 | 6 | — | — |
| JPEG q=30 | 6 | — | — |
| Resize ×0.75 | 4 | — | — |
| Resize ×0.5 | 10 | — | — |
| Brightness +30 | 0 | — | 0 |
| Brightness +50 | 8 | — | 0 |

**Test result:** 42/42 passed in 1.89 s
### C2 — Transforms ✅
**Committed:** 2026-10-27

Files added / modified:
- `pixeltwin/transforms.py` — `TransformSpec` dataclass, JSON serialization (`to_dict` / `from_dict`), slug generation, primitives (`jpeg_compress`, `resize_image`, `center_crop`, `rotate_image`, `adjust_brightness`, `adjust_contrast`, `add_gaussian_noise`, `apply_combo`), `apply_transform` central dispatch, and canonical `ALL_SPECS` registry (26 specs).
- `tests/test_transforms.py` — 30 comprehensive unit tests covering all primitives, edge cases, determinism, input immutability, and spec serialization.

**Canonical Transforms Registry (26 specs in `ALL_SPECS`):**
- JPEG: quality 90, 70, 50, 30
- Resize: scale 0.75, 0.50, 0.25
- Crop: frac 0.90, 0.80, 0.70
- Rotation: degrees 5°, 15°, 45°, 90° (with reflection border)
- Brightness: shift +30, -30, +60, -60
- Contrast: factor 1.3, 0.7
- Gaussian noise: sigma 10, 20 (seeded)
- Combos: 4 real-world multi-step pipelines (e.g., JPEG+resize, JPEG+brightness, resize+noise, rotate+JPEG)

**Test result:** 72/72 passed (30 transforms + 42 hashing) in < 10s.
### C3a — Dataset prep ⬜
### C3b — Full dataset download ⬜

---

### Metrics + brute-force index + M1 benchmark ✅
**Committed:** 2026-11-29

Files added / modified:
- `pixeltwin/index.py` — `BruteForceIndex` (linear Hamming scan, vectorised with `hamming_distances`; `add`, `add_batch`, `query`, `save`, `load`, `clear`, `build_time_ns`)
- `pixeltwin/eval.py` — `precision_recall_f1`, `evaluate_index`, `evaluate_transforms`, `measure_memory_mb`, `save_results`, `build_ground_truth`
- `tests/test_index.py` — 35 tests across 4 classes (`TestBruteForceIndexBasic`, `TestBruteForceIndexQuery`, `TestBruteForceIndexPersistence`, `TestBruteForceIndexEdgeCases`)
- `tests/test_eval.py` — 36 tests across 5 classes (`TestPrecisionRecallF1`, `TestEvaluateIndex`, `TestBuildGroundTruth`, `TestSaveResults`, `TestMeasureMemory`)
- `benchmarks/benchmark_m1.py` — Milestone 1 benchmark script (100 synthetic images, 26 transforms, 100 queries)
- `results/benchmark_m1.json` — benchmark results (see below)

**Test result:** 149/149 passed in 12.11 s (cumulative: 149 tests)

**Benchmark results (100 × 256×256 synthetic BGR images, 26 transforms, 100 queries, k=10, threshold=10):**

| Metric | Value |
|--------|-------|
| Index size (N entries) | 100 |
| Query latency mean | 0.0303 ms |
| Query latency p50 | 0.0291 ms |
| Query latency p95 | 0.0316 ms |
| Query latency p99 | 0.0421 ms |
| Throughput | 28,651 QPS |
| Precision | 0.0000 |
| Recall | 0.0000 |
| F1 | 0.0000 |
| Peak memory | 0.51 MB |
| Total elapsed | 2.95 s |

> [!NOTE]
> P/R/F1 = 0 is expected: the index stores only the 100 original hashes; queries ask whether transformed variants of *random noise images* fall within Hamming-10 of the originals. Aggressive transforms (rotation 45°, noise σ=20, crop 70%) on random noise exceed the threshold. Full IR metrics require real photographic images (full dataset preparation).
> See `results/benchmark_m1.json` for the complete JSON record.

---

## Milestone 2 — LSH Index

### LSH index + sweep benchmark ✅
**Committed:** 2026-12-02

Files added / modified:
- `pixeltwin/index.py` — `LSHIndex` (contiguous bit-band partitioning and seeded random bit-sampling modes; `add`, `add_batch`, `build`, `build_time_ns`, `query`, `last_candidate_count`, `save`, `load`, `clear`)
- `tests/test_index.py` — 28 unit tests added (`TestLSHIndexBasic`, `TestLSHIndexQuery`, `TestLSHIndexPersistence`), covering validation, pigeonhole guarantee, bit-sampling determinism, candidate reduction, brute-force parity, and persistence
- `benchmarks/benchmark_m2.py` — Milestone 2 parameter sweep across `N = 10,000` and `50,000` (200 queries perturbed at Hamming distances `[0, 2, 4, 6, 8, 10]`, `k=10`, `threshold=10`)
- `results/benchmark_m2.json` — full JSON sweep results

**Test result:** 177/177 passed in 5.66 s (cumulative: 177 tests)

**Benchmark summary (`N = 50,000`, `BruteForceIndex` baseline: mean 4.1200 ms, 242.1 QPS, 0.76 MB):**

| Config | Recall | Cand % | Build (ms) | Mean (ms) | QPS | Speedup | Mem (MB) |
|--------|--------|--------|------------|-----------|-----|---------|----------|
| `4x16 (contiguous)` | 0.6250 | 0.01% | 1234.05 | 0.0673 | 14,085.1 | 58.18× | 25.83 |
| `8x8 (contiguous)` | 0.9900 | 3.07% | 633.00 | 0.6096 | 1,625.0 | 6.71× | 14.85 |
| `16x4 (contiguous)` | 1.0000 | 64.38% | 1134.23 | 16.6189 | 60.1 | 0.25× | 28.38 |
| `12x8 (sampled, seed=42)` | 0.9950 | 4.45% | 1151.43 | 0.9320 | 1,065.5 | 4.40× | 21.89 |
| `16x8 (sampled, seed=42)` | 1.0000 | 5.83% | 1322.27 | 1.4116 | 703.4 | 2.91× | 28.93 |
| `24x8 (sampled, seed=42)` | 1.0000 | 8.44% | 2037.85 | 1.7418 | 571.2 | 2.36× | 43.02 |
| `16x12 (sampled, seed=42)` | 0.9500 | 0.39% | 3650.73 | 0.1825 | 5,343.2 | 22.07× | 37.30 |
| `32x12 (sampled, seed=42)` | 0.9850 | 0.76% | 7329.33 | 0.4211 | 2,342.8 | 9.68× | 73.82 |

> [!NOTE]
> See `results/benchmark_m2.json` for full `N = 10,000` and `N = 50,000` latency percentiles (`p50`, `p95`, `p99`) and configuration metrics.

---

## Milestone 3 — C++ Core

### C++17 core + pybind11 bindings + fallback wiring ⏳ (source merged, local build pending compiler)
**Merged:** 2026-12-03 (`d051198`)

Files added / modified:
- `cpp/hamming.hpp` — hardware-accelerated 64-bit Hamming distance primitives (`popcount`)
- `cpp/bruteforce_index.hpp` — C++17 `BruteForceIndex` with lexicographical tie-breaking
- `cpp/lsh_index.hpp` — C++17 `LSHIndex` (contiguous & seeded random bit-sampling modes)
- `cpp/bindings.cpp` — `pybind11` module (`pixeltwin._core`) exposing Hamming & index bindings
- `cpp/build_ext.py` & `cpp/CMakeLists.txt` — GCC/Clang/MSVC build script and CMake configuration
- `pixeltwin/hashing.py` & `pixeltwin/index.py` — optional `_core` acceleration with pure-Python fallback (`HAS_CPP_CORE`, `CppBruteForceIndex`, `CppLSHIndex`)
- `tests/test_cpp.py` — fallback contract tests (3) and C++ parity tests (10, gated on `HAS_CPP_CORE`)
- `benchmarks/benchmark_m3.py` — Python vs C++17 comparison benchmark script

**Test result (without compiled `_core`):** 180 passed, 10 skipped (`HAS_CPP_CORE=False`)

> [!NOTE]
> Local compilation (`python cpp/build_ext.py`) and `results/benchmark_m3.json` remain pending until a 64-bit C++17 compiler (MSYS2 UCRT64 GCC or MSVC Build Tools) is installed on this host.

---

## Milestone 4 — Verification

### ORB + RANSAC geometric verification ✅
**Committed:** 2026-12-08

Files added / modified:
- `pixeltwin/verify.py` — `VerificationResult`, `extract_orb_features`, `match_descriptors` (Hamming k-NN + Lowe's ratio test), `verify_features`, `verify_pair`, `is_geometric_match`, and `verify_candidates` (lazy gray-zone verification)
- `tests/test_verify.py` — 32 unit tests across 4 classes (`TestOrbExtraction`, `TestDescriptorMatching`, `TestVerifyPairAndGeometricMatch`, `TestVerifyCandidatesGrayZone`)
- `benchmarks/benchmark_m4.py` — Milestone 4 benchmark comparing strict hash-only, permissive hash-only, and two-stage LSH + ORB/RANSAC verification across 25 structured 256×256 scenes × 26 transforms (`N = 650`)
- `results/benchmark_m4.json` — full JSON benchmark record

**Test result:** 212 passed, 10 skipped in 4.45 s (32 new verification tests; 10 C++ parity tests skipped while `HAS_CPP_CORE=False`)

**Benchmark summary (`N = 650`, LSH `8x8`, gray zone `(4, 16]`, `min_inliers=12`, 533 candidates / 83 gray-zone ORB checks):**

| Pipeline | Precision | Recall | F1 | Mean (ms) |
|----------|-----------|--------|----|-----------|
| Hash-only (`t <= 4`) | 1.0000 | 0.6923 | 0.8172 | 0.27 |
| Hash-only (`t <= 16`) | 0.9982 | 0.8185 | 0.8991 | 0.20 |
| LSH + ORB/RANSAC | 1.0000 | 0.8185 | 0.8999 | 88.45 |

## Milestone 5 — Learned Baseline

### ResNet-50 embeddings + cosine index + M5 benchmark ✅
**Committed:** 2026-12-19

Files added / modified:
- `pixeltwin/embeddings.py` — `ResNet50Embedder` (2048-d penultimate features with lazy PyTorch import and `.npy` caching), `preprocess_image_bgr`, `l2_normalize`, `cosine_similarity`, `save_embeddings`, `load_embeddings`, and pure-NumPy `CosineEmbeddingIndex`
- `tests/test_embeddings.py` — 25 unit tests covering vector math, preprocessing, `.npy` caching, embedder batching/determinism, and cosine index ranking/persistence
- `benchmarks/benchmark_m5.py` — Milestone 5 comparison across 15 structured 256×256 scenes × 26 transforms (`N = 390`)
- `results/benchmark_m5.json` — full JSON benchmark record

**Test result:** 237 passed, 10 skipped (25 new embedding tests; 10 C++ parity tests skipped while `HAS_CPP_CORE=False`)

**Benchmark summary (`N = 390`, CPU ResNet-50 `ResNet50_Weights.DEFAULT`, 3.05 MB cosine index vs 0.13 MB LSH):**

| Pipeline | Precision | Recall | F1 | Mean (ms) |
|----------|-----------|--------|----|-----------|
| `LSH (t <= 16)` | 0.9970 | 0.8154 | 0.8969 | 0.45 |
| `LSH + ORB/RANSAC` | 1.0000 | 0.8154 | 0.8981 | 267.80 |
| `ResNet50 (cosine >= 0.85)` | 0.2150 | 0.3308 | 0.2606 | 0.24 |
| `ResNet50 (cosine >= 0.90)` | 0.3876 | 0.3128 | 0.3140 | 0.19 |
| `ResNet50 (cosine >= 0.95)` | 1.0000 | 0.2051 | 0.3380 | 0.17 |

---

## Milestone 6 — Ship It

### CLI + Docker + Docs ✅  |  Dataset release ⬜  Web UI ⬜  API ⬜  Packaging ⬜  Final benchmark ⬜
**Committed:** 2026-12-19

Files added / modified:
- `pixeltwin/cli.py` — `pixeltwin index`, `pixeltwin query` (with `--verify` ORB+RANSAC and `--json`), and `pixeltwin info`
- `tests/test_cli.py` — 6 CLI integration tests covering LSH/BruteForce indexing, querying, ORB verification, metadata fallback, and error handling
- `README.md` — installation, CLI usage, Docker instructions, and benchmark highlights
- `Dockerfile` — Python 3.12 slim container image with C++17 `_core` compilation and `pixeltwin` entrypoint

**Test result:** 243 passed, 10 skipped in 7.26 s (cumulative: 253 collected, 10 C++ parity tests skipped while `HAS_CPP_CORE=False`)

---

## Open Decisions
| # | Decision | Status |
|---|----------|--------|
| 1 | Dataset (COCO / Open Images / Kaggle) | ⏳ Deferred to C3b |
| 2 | C++ toolchain upgrade (GCC 6 → 13 via MSYS2) | ⏳ Pending host install for local M3 `_core` build & `benchmark_m3.json` |

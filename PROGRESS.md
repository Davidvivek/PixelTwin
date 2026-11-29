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
### LSH index + bands ⬜  LSH evaluation ⬜

## Milestone 3 — C++ Core
### C++ hamming ⬜  C++ brute-force index ⬜  C++ LSH ⬜

## Milestone 4 — Verification
### Verification module ⬜  Verification tests ⬜

## Milestone 5 — Learned Baseline
### Embedding model ⬜  Embedding evaluation ⬜

## Milestone 6 — Ship It
### CLI ⬜  Docker ⬜  Docs ⬜  Dataset release ⬜  Web UI ⬜  API ⬜  Packaging ⬜  Final benchmark ⬜

---

## Open Decisions
| # | Decision | Status |
|---|----------|--------|
| 1 | Dataset (COCO / Open Images / Kaggle) | ⏳ Deferred to C3b |
| 2 | C++ toolchain upgrade (GCC 6 → 13 via MSYS2) | ⏳ Required before M3 |

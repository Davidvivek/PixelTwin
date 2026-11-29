"""
benchmark_m1.py — Milestone 1 benchmark: BruteForceIndex performance.

Generates a synthetic dataset of 100 images, builds a BruteForceIndex,
applies all 26 canonical transforms to produce 2600 transformed images,
runs 100 queries, and reports query-latency, throughput, IR metrics, and
peak memory usage.

Results are saved to results/benchmark_m1.json.

Usage
-----
    python benchmarks/benchmark_m1.py
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

# Ensure the project root is on the path when running the script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixeltwin.seed import set_seed
from pixeltwin.hashing import phash
from pixeltwin.transforms import ALL_SPECS
from pixeltwin.index import BruteForceIndex
from pixeltwin.eval import (
    build_ground_truth,
    evaluate_index,
    measure_memory_mb,
    save_results,
)

# Optional tqdm for progress bars — degrade gracefully if not installed.
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):  # type: ignore[override]
        """Minimal no-op tqdm replacement."""
        return iterable


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_IMAGES = 100
IMAGE_SIZE = 256   # 256×256 BGR
N_SPECS = len(ALL_SPECS)      # 26
QUERY_K = 10
QUERY_THRESHOLD = 10
RESULTS_PATH = PROJECT_ROOT / "results" / "benchmark_m1.json"


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the Milestone 1 benchmark and save results to disk."""

    # ── Reproducibility ────────────────────────────────────────────────────
    set_seed(42)

    total_start = time.perf_counter()

    print("=" * 60)
    print("PixelTwin  — Milestone 1 Benchmark")
    print(f"  Images   : {N_IMAGES}  ({IMAGE_SIZE}×{IMAGE_SIZE} BGR)")
    print(f"  Specs    : {N_SPECS}  transforms per image")
    print(f"  Queries  : {N_IMAGES}")
    print("=" * 60)

    # ── Generate synthetic images ──────────────────────────────────────────
    print("\n[1/4] Generating synthetic images …")
    rng = np.random.default_rng(42)
    images: list[np.ndarray] = []
    image_ids: list[str] = []
    for i in tqdm(range(N_IMAGES), desc="  Generating", unit="img"):
        img = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        images.append(img)
        image_ids.append(f"img_{i:04d}")

    # ── Hash originals and build index ─────────────────────────────────────
    print("\n[2/4] Hashing originals and building BruteForceIndex …")
    tracemalloc.start()

    orig_hashes: list[int] = []
    idx = BruteForceIndex()
    for img, iid in tqdm(zip(images, image_ids), desc="  Indexing",
                         unit="img", total=N_IMAGES):
        h = phash(img)
        orig_hashes.append(h)
        idx.add(h, iid)

    print(f"  Index size: {len(idx)} entries")

    # ── Build ground-truth transforms ──────────────────────────────────────
    print(f"\n[3/4] Applying {N_SPECS} transforms × {N_IMAGES} images "
          f"= {N_SPECS * N_IMAGES} transformed images …")

    all_hashes, all_ids, relevant_map = build_ground_truth(
        images, image_ids, ALL_SPECS, seed=42
    )

    print(f"  Transformed images hashed: {len(all_hashes)}")

    # ── Run queries ────────────────────────────────────────────────────────
    print(f"\n[4/4] Running {N_IMAGES} queries "
          f"(k={QUERY_K}, threshold={QUERY_THRESHOLD}) …")

    # Build query list: (original_hash, set_of_relevant_transformed_ids)
    queries = [
        (orig_hashes[i], set(relevant_map[image_ids[i]]))
        for i in range(N_IMAGES)
    ]

    metrics = evaluate_index(idx, queries, k=QUERY_K, threshold=QUERY_THRESHOLD)

    # ── Memory and timing ─────────────────────────────────────────────────
    peak_memory_mb = measure_memory_mb()
    tracemalloc.stop()

    total_elapsed = time.perf_counter() - total_start

    # ── Print results ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"  Index size (N entries)  : {len(idx)}")
    print(f"  Query latency mean      : {metrics['latency_mean_ms']:.4f} ms")
    print(f"  Query latency p50       : {metrics['latency_p50_ms']:.4f} ms")
    print(f"  Query latency p95       : {metrics['latency_p95_ms']:.4f} ms")
    print(f"  Query latency p99       : {metrics['latency_p99_ms']:.4f} ms")
    print(f"  Throughput              : {metrics['throughput_qps']:.1f} QPS")
    print(f"  Precision               : {metrics['precision']:.4f}")
    print(f"  Recall                  : {metrics['recall']:.4f}")
    print(f"  F1                      : {metrics['f1']:.4f}")
    print(f"  Peak memory             : {peak_memory_mb:.2f} MB")
    print(f"  Total elapsed           : {total_elapsed:.2f} s")
    print("=" * 60)

    # ── Save results ───────────────────────────────────────────────────────
    results_dict = {
        "benchmark": "milestone_1_brute_force",
        "config": {
            "n_images": N_IMAGES,
            "image_size": IMAGE_SIZE,
            "n_specs": N_SPECS,
            "n_queries": N_IMAGES,
            "k": QUERY_K,
            "threshold": QUERY_THRESHOLD,
        },
        "index_size": len(idx),
        "metrics": metrics,
        "peak_memory_mb": peak_memory_mb,
        "total_elapsed_s": total_elapsed,
    }

    save_results(results_dict, RESULTS_PATH)
    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

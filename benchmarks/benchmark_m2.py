"""
benchmark_m2.py — Milestone 2 benchmark: LSHIndex parameter sweep vs BruteForceIndex.

Sweeps contiguous-band and random bit-sampled LSH configurations across
multiple index sizes and compares recall, candidate reduction, build time,
query latency, throughput, and memory usage against BruteForceIndex ground
truth.

Results are saved to results/benchmark_m2.json.

Usage
-----
    python benchmarks/benchmark_m2.py
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

# Ensure the project root is on the path when running the script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixeltwin.eval import evaluate_index, measure_memory_mb, save_results
from pixeltwin.index import BruteForceIndex, LSHIndex
from pixeltwin.seed import set_seed

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INDEX_SIZES: list[int] = [10_000, 50_000]
N_QUERIES: int = 200
QUERY_K: int = 10
QUERY_THRESHOLD: int = 10
PERTURB_DISTANCES: list[int] = [0, 2, 4, 6, 8, 10]

# (num_bands, bits_per_band, seed)
LSH_CONFIGS: list[tuple[int, int, int | None]] = [
    (4, 16, None),
    (8, 8, None),
    (16, 4, None),
    (12, 8, 42),
    (16, 8, 42),
    (24, 8, 42),
    (16, 12, 42),
    (32, 12, 42),
]

RESULTS_PATH: Path = PROJECT_ROOT / "results" / "benchmark_m2.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _generate_dataset_and_queries(
    n_entries: int,
    n_queries: int,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], list[int]]:
    """Create *n_entries* random 64-bit hashes and *n_queries* perturbed queries."""
    rng = np.random.default_rng(seed)
    hashes = rng.integers(0, 2**64, size=n_entries, dtype=np.uint64)
    ids = [f"img_{i:06d}" for i in range(n_entries)]

    chosen = rng.choice(n_entries, size=n_queries, replace=False)
    queries: list[int] = []
    for q_idx, entry_idx in enumerate(chosen):
        dist = PERTURB_DISTANCES[q_idx % len(PERTURB_DISTANCES)]
        q_hash = int(hashes[entry_idx])
        if dist > 0:
            flip_bits = rng.choice(64, size=dist, replace=False)
            for bit in flip_bits:
                q_hash ^= 1 << int(bit)
        queries.append(q_hash)

    return hashes, ids, queries


def _build_ground_truth_queries(
    bf_index: BruteForceIndex,
    raw_queries: list[int],
    k: int,
    threshold: int,
) -> tuple[list[tuple[int, set[str]]], dict[str, Any]]:
    """Run BruteForceIndex as exact ground truth and evaluate its baseline speed."""
    gt_queries: list[tuple[int, set[str]]] = []
    for q_hash in raw_queries:
        res = bf_index.query(q_hash, k=k, threshold=threshold)
        gt_queries.append((q_hash, {img_id for img_id, _ in res}))

    bf_metrics = evaluate_index(bf_index, gt_queries, k=k, threshold=threshold)
    return gt_queries, bf_metrics


def _measure_lsh_config(
    hashes: np.ndarray,
    ids: list[str],
    gt_queries: list[tuple[int, set[str]]],
    num_bands: int,
    bits_per_band: int,
    seed: int | None,
    bf_qps: float,
) -> dict[str, Any]:
    """Build and evaluate one LSHIndex configuration."""
    tracemalloc.start()
    idx = LSHIndex(num_bands=num_bands, bits_per_band=bits_per_band, seed=seed)
    idx.add_batch(hashes, ids)
    idx.build()
    peak_memory_mb = measure_memory_mb()
    tracemalloc.stop()

    build_time_ns = idx.build_time_ns() or 0
    build_time_ms = build_time_ns / 1e6

    metrics = evaluate_index(idx, gt_queries, k=QUERY_K, threshold=QUERY_THRESHOLD)

    candidate_counts: list[int] = []
    for q_hash, _ in gt_queries:
        idx.query(q_hash, k=QUERY_K, threshold=QUERY_THRESHOLD)
        candidate_counts.append(idx.last_candidate_count)

    mean_candidates = float(np.mean(candidate_counts))
    candidate_ratio = mean_candidates / len(hashes)
    speedup = metrics["throughput_qps"] / bf_qps if bf_qps > 0 else 0.0

    mode = "contiguous" if seed is None else f"sampled(seed={seed})"
    return {
        "num_bands": num_bands,
        "bits_per_band": bits_per_band,
        "seed": seed,
        "mode": mode,
        "label": f"{num_bands}x{bits_per_band} ({mode})",
        "build_time_ms": build_time_ms,
        "peak_memory_mb": peak_memory_mb,
        "mean_candidates": mean_candidates,
        "candidate_ratio": candidate_ratio,
        "speedup_vs_bruteforce": speedup,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the Milestone 2 LSH parameter sweep benchmark and save results."""
    set_seed(42)
    total_start = time.perf_counter()

    print("=" * 84)
    print("PixelTwin — Milestone 2 Benchmark (LSHIndex Parameter Sweep vs BruteForceIndex)")
    print(f"  Index sizes : {INDEX_SIZES}")
    print(f"  Queries     : {N_QUERIES} (perturbed at Hamming distances {PERTURB_DISTANCES})")
    print(f"  Params      : k={QUERY_K}, threshold={QUERY_THRESHOLD}")
    print("=" * 84)

    runs: list[dict[str, Any]] = []

    for n_entries in INDEX_SIZES:
        print(f"\n--- Dataset N = {n_entries:,} ---")
        hashes, ids, raw_queries = _generate_dataset_and_queries(
            n_entries=n_entries, n_queries=N_QUERIES, seed=42
        )

        tracemalloc.start()
        bf_idx = BruteForceIndex()
        bf_idx.add_batch(hashes, ids)
        bf_memory_mb = measure_memory_mb()
        tracemalloc.stop()

        gt_queries, bf_metrics = _build_ground_truth_queries(
            bf_idx, raw_queries, k=QUERY_K, threshold=QUERY_THRESHOLD
        )
        bf_qps = bf_metrics["throughput_qps"]
        print(
            f"  BruteForce baseline: mean={bf_metrics['latency_mean_ms']:.4f} ms | "
            f"p95={bf_metrics['latency_p95_ms']:.4f} ms | "
            f"QPS={bf_qps:,.1f} | mem={bf_memory_mb:.2f} MB"
        )

        header = (
            f"  {'Config':<28} {'Recall':>7} {'Cand%':>7} "
            f"{'Build(ms)':>10} {'Mean(ms)':>9} {'QPS':>9} {'Speedup':>8} {'Mem(MB)':>8}"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))

        lsh_results: list[dict[str, Any]] = []
        for num_bands, bits_per_band, seed in LSH_CONFIGS:
            res = _measure_lsh_config(
                hashes=hashes,
                ids=ids,
                gt_queries=gt_queries,
                num_bands=num_bands,
                bits_per_band=bits_per_band,
                seed=seed,
                bf_qps=bf_qps,
            )
            lsh_results.append(res)
            m = res["metrics"]
            print(
                f"  {res['label']:<28} "
                f"{m['recall']:>7.4f} "
                f"{res['candidate_ratio'] * 100:>6.2f}% "
                f"{res['build_time_ms']:>10.2f} "
                f"{m['latency_mean_ms']:>9.4f} "
                f"{m['throughput_qps']:>9,.1f} "
                f"{res['speedup_vs_bruteforce']:>7.2f}x "
                f"{res['peak_memory_mb']:>8.2f}"
            )

        runs.append(
            {
                "n_entries": n_entries,
                "bruteforce": {
                    "metrics": bf_metrics,
                    "peak_memory_mb": bf_memory_mb,
                },
                "lsh_configs": lsh_results,
            }
        )

    total_elapsed = time.perf_counter() - total_start
    print(f"\nTotal benchmark elapsed: {total_elapsed:.2f} s")

    output = {
        "benchmark": "milestone_2_lsh_sweep",
        "config": {
            "index_sizes": INDEX_SIZES,
            "n_queries": N_QUERIES,
            "k": QUERY_K,
            "threshold": QUERY_THRESHOLD,
            "perturb_distances": PERTURB_DISTANCES,
        },
        "runs": runs,
        "total_elapsed_s": total_elapsed,
    }
    save_results(output, RESULTS_PATH)
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

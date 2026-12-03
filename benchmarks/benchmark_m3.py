"""
benchmark_m3.py — Milestone 3 benchmark: Python vs C++17 core performance.

Compares pure-Python / NumPy implementations against the compiled C++17
extension across:
  1. Batch Hamming distance scan (hamming_distances_py vs C++ popcount)
  2. BruteForceIndex vs CppBruteForceIndex
  3. LSHIndex (8x8 and 16x12) vs CppLSHIndex

Results are saved to results/benchmark_m3.json.

Usage
-----
    python cpp/build_ext.py
    python benchmarks/benchmark_m3.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixeltwin.eval import evaluate_index, save_results
from pixeltwin.hashing import HAS_CPP_CORE, hamming_distances, hamming_distances_py
from pixeltwin.index import (
    BruteForceIndex,
    CppBruteForceIndex,
    CppLSHIndex,
    LSHIndex,
)
from pixeltwin.seed import set_seed

N_ENTRIES: int = 50_000
N_QUERIES: int = 200
QUERY_K: int = 10
QUERY_THRESHOLD: int = 10
HAMMING_SCAN_N: int = 1_000_000
HAMMING_SCAN_REPS: int = 20
RESULTS_PATH: Path = PROJECT_ROOT / "results" / "benchmark_m3.json"


def _benchmark_hamming_scan(seed: int = 42) -> dict[str, Any]:
    """Compare NumPy LUT batch Hamming scan vs C++17 hardware popcount."""
    rng = np.random.default_rng(seed)
    hashes = rng.integers(0, 2**64, size=HAMMING_SCAN_N, dtype=np.uint64)
    query = int(rng.integers(0, 2**64))

    # Warm-up
    _ = hamming_distances_py(hashes[:1000], query)
    _ = hamming_distances(hashes[:1000], query)

    t0 = time.perf_counter_ns()
    for _ in range(HAMMING_SCAN_REPS):
        py_res = hamming_distances_py(hashes, query)
    t1 = time.perf_counter_ns()

    t2 = time.perf_counter_ns()
    for _ in range(HAMMING_SCAN_REPS):
        cpp_res = hamming_distances(hashes, query)
    t3 = time.perf_counter_ns()

    np.testing.assert_array_equal(py_res, cpp_res)

    py_ms = (t1 - t0) / 1e6 / HAMMING_SCAN_REPS
    cpp_ms = (t3 - t2) / 1e6 / HAMMING_SCAN_REPS
    return {
        "n_hashes": HAMMING_SCAN_N,
        "repetitions": HAMMING_SCAN_REPS,
        "python_mean_ms": py_ms,
        "cpp_mean_ms": cpp_ms,
        "speedup": py_ms / cpp_ms if cpp_ms > 0 else 0.0,
    }


def _generate_queries(
    n_entries: int,
    n_queries: int,
    seed: int = 42,
) -> tuple[np.ndarray, list[str], list[int]]:
    rng = np.random.default_rng(seed)
    hashes = rng.integers(0, 2**64, size=n_entries, dtype=np.uint64)
    ids = [f"img_{i:06d}" for i in range(n_entries)]
    chosen = rng.choice(n_entries, size=n_queries, replace=False)

    distances = [0, 2, 4, 6, 8, 10]
    queries: list[int] = []
    for i, entry_idx in enumerate(chosen):
        d = distances[i % len(distances)]
        q = int(hashes[entry_idx])
        if d > 0:
            for bit in rng.choice(64, size=d, replace=False):
                q ^= 1 << int(bit)
        queries.append(q)
    return hashes, ids, queries


def main() -> None:
    """Run Milestone 3 Python vs C++ comparison benchmark."""
    if not HAS_CPP_CORE:
        print(
            "C++ extension (_core) is not compiled yet. "
            "Install a C++17 compiler (e.g. MSYS2 UCRT64 GCC) and run:\n"
            "  python cpp/build_ext.py\n"
            "  python benchmarks/benchmark_m3.py"
        )
        sys.exit(1)

    set_seed(42)
    total_start = time.perf_counter()

    print("=" * 76)
    print("PixelTwin — Milestone 3 Benchmark (Python vs C++17 Core)")
    print(f"  Batch Hamming N : {HAMMING_SCAN_N:,} ({HAMMING_SCAN_REPS} reps)")
    print(f"  Index size N    : {N_ENTRIES:,} | Queries: {N_QUERIES}")
    print("=" * 76)

    hamming_stats = _benchmark_hamming_scan()
    print(
        f"\n[1/3] Batch Hamming ({HAMMING_SCAN_N:,} hashes): "
        f"Python={hamming_stats['python_mean_ms']:.3f} ms | "
        f"C++={hamming_stats['cpp_mean_ms']:.3f} ms | "
        f"Speedup={hamming_stats['speedup']:.2f}x"
    )

    hashes, ids, raw_queries = _generate_queries(N_ENTRIES, N_QUERIES, seed=42)

    py_bf = BruteForceIndex()
    py_bf.add_batch(hashes, ids)
    gt_queries = [
        (q, {iid for iid, _ in py_bf.query(q, k=QUERY_K, threshold=QUERY_THRESHOLD)})
        for q in raw_queries
    ]

    py_bf_metrics = evaluate_index(py_bf, gt_queries, k=QUERY_K, threshold=QUERY_THRESHOLD)
    cpp_bf = CppBruteForceIndex()
    cpp_bf.add_batch(hashes, ids)
    cpp_bf_metrics = evaluate_index(cpp_bf, gt_queries, k=QUERY_K, threshold=QUERY_THRESHOLD)

    bf_speedup = (
        cpp_bf_metrics["throughput_qps"] / py_bf_metrics["throughput_qps"]
        if py_bf_metrics["throughput_qps"] > 0
        else 0.0
    )
    print(
        f"\n[2/3] BruteForceIndex (N={N_ENTRIES:,}): "
        f"Python={py_bf_metrics['latency_mean_ms']:.4f} ms ({py_bf_metrics['throughput_qps']:,.1f} QPS) | "
        f"C++={cpp_bf_metrics['latency_mean_ms']:.4f} ms ({cpp_bf_metrics['throughput_qps']:,.1f} QPS) | "
        f"Speedup={bf_speedup:.2f}x"
    )

    lsh_configs = [
        ("8x8 (contiguous)", 8, 8, None),
        ("16x12 (sampled, seed=42)", 16, 12, 42),
    ]
    lsh_comparisons: list[dict[str, Any]] = []
    print("\n[3/3] LSHIndex comparisons:")
    for label, num_bands, bits_per_band, seed in lsh_configs:
        py_lsh = LSHIndex(num_bands=num_bands, bits_per_band=bits_per_band, seed=seed)
        py_lsh.add_batch(hashes, ids)
        py_lsh.build()
        py_m = evaluate_index(py_lsh, gt_queries, k=QUERY_K, threshold=QUERY_THRESHOLD)

        cpp_lsh = CppLSHIndex(num_bands=num_bands, bits_per_band=bits_per_band, seed=seed)
        cpp_lsh.add_batch(hashes, ids)
        cpp_lsh.build()
        cpp_m = evaluate_index(cpp_lsh, gt_queries, k=QUERY_K, threshold=QUERY_THRESHOLD)

        py_build_ms = (py_lsh.build_time_ns() or 0) / 1e6
        cpp_build_ms = (cpp_lsh.build_time_ns() or 0) / 1e6
        qps_speedup = (
            cpp_m["throughput_qps"] / py_m["throughput_qps"]
            if py_m["throughput_qps"] > 0
            else 0.0
        )
        build_speedup = py_build_ms / cpp_build_ms if cpp_build_ms > 0 else 0.0

        print(
            f"  {label:<26} "
            f"Build: {py_build_ms:.1f} -> {cpp_build_ms:.1f} ms ({build_speedup:.2f}x) | "
            f"Query: {py_m['latency_mean_ms']:.4f} -> {cpp_m['latency_mean_ms']:.4f} ms "
            f"({qps_speedup:.2f}x) | Recall={cpp_m['recall']:.4f}"
        )
        lsh_comparisons.append(
            {
                "label": label,
                "num_bands": num_bands,
                "bits_per_band": bits_per_band,
                "seed": seed,
                "python_build_ms": py_build_ms,
                "cpp_build_ms": cpp_build_ms,
                "build_speedup": build_speedup,
                "python_metrics": py_m,
                "cpp_metrics": cpp_m,
                "query_speedup": qps_speedup,
            }
        )

    total_elapsed = time.perf_counter() - total_start
    output = {
        "benchmark": "milestone_3_cpp_core",
        "hamming_scan": hamming_stats,
        "bruteforce": {
            "n_entries": N_ENTRIES,
            "python_metrics": py_bf_metrics,
            "cpp_metrics": cpp_bf_metrics,
            "speedup": bf_speedup,
        },
        "lsh_comparisons": lsh_comparisons,
        "total_elapsed_s": total_elapsed,
    }
    save_results(output, RESULTS_PATH)
    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

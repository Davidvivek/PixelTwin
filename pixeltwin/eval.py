"""
eval.py — evaluation metrics for PixelTwin.

Computes:
  - Precision, Recall, F1 per query (and averaged over a dataset).
  - System metrics: query latency (mean, p50, p95, p99), throughput (QPS),
    index build time, peak memory usage.

Results are written to results/*.json via save_results(); never printed
as bare strings — every number must come from a measurement.
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from pixeltwin.hashing import phash
from pixeltwin.transforms import apply_transform, TransformSpec

__all__ = [
    "precision_recall_f1",
    "evaluate_index",
    "evaluate_transforms",
    "measure_memory_mb",
    "save_results",
    "build_ground_truth",
]


# ---------------------------------------------------------------------------
# Core IR metrics
# ---------------------------------------------------------------------------

def precision_recall_f1(
    retrieved: set[str],
    relevant: set[str],
) -> tuple[float, float, float]:
    """Compute Precision, Recall, and F1 for a single query.

    Standard information-retrieval metrics:
    - Precision = |retrieved ∩ relevant| / |retrieved|
    - Recall    = |retrieved ∩ relevant| / |relevant|
    - F1        = 2 · P · R / (P + R)

    Edge-case handling
    ------------------
    - If *retrieved* is empty: precision = 1.0 (vacuously perfect), recall =
      0.0 when *relevant* is non-empty, else 1.0.
    - If F1 denominator (P + R) is zero: F1 = 0.0.

    Parameters
    ----------
    retrieved:
        Set of image_ids returned by the index.
    relevant:
        Set of image_ids that are ground-truth matches.

    Returns
    -------
    tuple of (precision, recall, f1), all floats in [0.0, 1.0].
    """
    if len(retrieved) == 0:
        # No results returned — precision is vacuously 1.0
        if len(relevant) == 0:
            return 1.0, 1.0, 1.0
        return 1.0, 0.0, 0.0

    if len(relevant) == 0:
        # Returned results, but nothing is relevant
        return 0.0, 1.0, 0.0

    tp = len(retrieved & relevant)
    precision = tp / len(retrieved)
    recall = tp / len(relevant)

    denom = precision + recall
    f1 = (2.0 * precision * recall / denom) if denom > 0.0 else 0.0

    return precision, recall, f1


# ---------------------------------------------------------------------------
# Index evaluation
# ---------------------------------------------------------------------------

def evaluate_index(
    index: Any,
    queries: list[tuple[int, set[str]]],
    k: int = 10,
    threshold: int = 10,
) -> dict[str, Any]:
    """Evaluate an index over a set of queries and return aggregate metrics.

    For each query, calls ``index.query(query_hash, k=k, threshold=threshold)``
    and measures wall-clock latency using ``time.perf_counter_ns()``.

    Parameters
    ----------
    index:
        Any index object exposing a ``query(hash_int, k, threshold)`` method
        that returns a list of ``(image_id, distance)`` tuples.
    queries:
        List of ``(query_hash, relevant_ids_set)`` pairs.
    k:
        Maximum results to request per query (passed to ``index.query``).
    threshold:
        Hamming-distance threshold (passed to ``index.query``).

    Returns
    -------
    dict with keys:
        ``precision``, ``recall``, ``f1``
            Mean metrics across all queries (floats in [0, 1]).
        ``latency_mean_ms``, ``latency_p50_ms``, ``latency_p95_ms``,
        ``latency_p99_ms``
            Latency statistics in milliseconds.
        ``throughput_qps``
            Queries per second (float).
        ``n_queries``
            Number of queries run (int).
    """
    if len(queries) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "latency_mean_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
            "throughput_qps": 0.0,
            "n_queries": 0,
        }

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    latencies_ns: list[int] = []

    total_start = time.perf_counter_ns()

    for query_hash, relevant in queries:
        t0 = time.perf_counter_ns()
        results = index.query(query_hash, k=k, threshold=threshold)
        t1 = time.perf_counter_ns()
        latencies_ns.append(t1 - t0)

        retrieved = {img_id for img_id, _ in results}
        p, r, f = precision_recall_f1(retrieved, relevant)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    total_end = time.perf_counter_ns()
    total_time_s = (total_end - total_start) / 1e9

    lat_arr = np.array(latencies_ns, dtype=np.float64)
    lat_ms = lat_arr / 1e6  # convert ns → ms

    return {
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1s)),
        "latency_mean_ms": float(np.mean(lat_ms)),
        "latency_p50_ms": float(np.percentile(lat_ms, 50)),
        "latency_p95_ms": float(np.percentile(lat_ms, 95)),
        "latency_p99_ms": float(np.percentile(lat_ms, 99)),
        "throughput_qps": float(len(queries) / total_time_s) if total_time_s > 0 else 0.0,
        "n_queries": len(queries),
    }


# ---------------------------------------------------------------------------
# Transform-grouped evaluation
# ---------------------------------------------------------------------------

def evaluate_transforms(
    index: Any,
    source_hashes: dict[str, int],
    image_ids: dict[str, list[str]],
    k: int = 10,
    threshold: int = 10,
) -> dict[str, dict]:
    """Evaluate an index per original image and group results by transform slug.

    Parameters
    ----------
    index:
        Index object with a ``query`` method.
    source_hashes:
        Mapping from original image_id to its query hash (int).
    image_ids:
        Mapping from original image_id to list of relevant ids (the
        transformed variants).
    k:
        Maximum results per query.
    threshold:
        Hamming-distance threshold.

    Returns
    -------
    dict mapping transform_slug -> aggregate metrics dict.
        The key ``"__overall__"`` holds aggregate across all queries.
    """
    # Build per-transform buckets
    transform_queries: dict[str, list[tuple[int, set[str]]]] = {}
    all_queries: list[tuple[int, set[str]]] = []

    for orig_id, query_hash in source_hashes.items():
        relevant = set(image_ids.get(orig_id, []))
        all_queries.append((query_hash, relevant))

        # Group by transform slug embedded in the relevant_id strings
        for rel_id in relevant:
            # ids are formatted as "{orig_id}__{slug}"
            if "__" in rel_id:
                slug = rel_id.split("__", 1)[1]
            else:
                slug = "unknown"
            bucket = transform_queries.setdefault(slug, [])
            # Each slug bucket gets (query_hash, {this one relevant id})
            bucket.append((query_hash, {rel_id}))

    results: dict[str, dict] = {}

    # Overall metrics
    results["__overall__"] = evaluate_index(index, all_queries, k=k, threshold=threshold)

    # Per-transform metrics
    for slug, slug_queries in transform_queries.items():
        results[slug] = evaluate_index(index, slug_queries, k=k, threshold=threshold)

    return results


# ---------------------------------------------------------------------------
# Memory measurement
# ---------------------------------------------------------------------------

def measure_memory_mb() -> float:
    """Return the current traced memory usage in megabytes.

    Uses Python's built-in ``tracemalloc`` module.  If tracing is not
    already active it is started temporarily and stopped after the
    snapshot is taken.

    Returns
    -------
    float
        Current memory usage in MB (megabytes).
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()

    snapshot = tracemalloc.take_snapshot()
    stats = snapshot.statistics("lineno")
    total_bytes = sum(stat.size for stat in stats)

    if not was_tracing:
        tracemalloc.stop()

    return total_bytes / (1024 * 1024)


# ---------------------------------------------------------------------------
# Results persistence
# ---------------------------------------------------------------------------

def save_results(results: dict, path: str | Path) -> None:
    """Write *results* as indented JSON to *path*.

    Parent directories are created automatically if they do not exist.

    Parameters
    ----------
    results:
        A JSON-serialisable dictionary of evaluation results.
    path:
        Destination file path (e.g. ``results/benchmark_m1.json``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


# ---------------------------------------------------------------------------
# Ground-truth builder
# ---------------------------------------------------------------------------

def build_ground_truth(
    images: list[np.ndarray],
    image_ids: list[str],
    specs: list[TransformSpec],
    seed: int = 42,
) -> tuple[np.ndarray, list[str], dict[str, list[str]]]:
    """Apply all *specs* to each image, hash each result with pHash.

    For every (image, spec) pair, the transformed image is hashed and given
    an id of the form ``"{image_id}__{spec.slug()}"``.  This makes the
    transform type recoverable from the id string.

    Parameters
    ----------
    images:
        List of uint8 NumPy arrays (H×W or H×W×3).
    image_ids:
        Parallel list of string identifiers, one per image.
    specs:
        List of ``TransformSpec`` objects to apply to every image.
    seed:
        RNG seed forwarded to stochastic transforms.

    Returns
    -------
    all_hashes : np.ndarray, dtype=uint64, shape (N * len(specs),)
        Hashes of all transformed images, in row-major order
        (all transforms of image 0, then all transforms of image 1, …).
    all_ids : list[str]
        Corresponding ids, formatted as ``"{image_id}__{spec.slug()}"``.
    relevant_map : dict[str, list[str]]
        Maps each original *image_id* to the list of all transformed
        variant ids that came from it.
    """
    all_hashes_list: list[int] = []
    all_ids: list[str] = []
    relevant_map: dict[str, list[str]] = {img_id: [] for img_id in image_ids}

    for img, img_id in zip(images, image_ids):
        for spec in specs:
            transformed = apply_transform(img, spec, seed=seed)
            h = phash(transformed)
            variant_id = f"{img_id}__{spec.slug()}"
            all_hashes_list.append(h)
            all_ids.append(variant_id)
            relevant_map[img_id].append(variant_id)

    all_hashes = np.array(all_hashes_list, dtype=np.uint64)
    return all_hashes, all_ids, relevant_map

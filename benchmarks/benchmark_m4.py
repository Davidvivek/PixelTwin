"""
benchmark_m4.py — Milestone 4 benchmark: Two-stage LSH + ORB/RANSAC verification.

Generates structured synthetic scenes (gradients + geometric shapes so both
pHash and ORB descriptors behave realistically), indexes all 26 canonical
transformed variants per image in an LSHIndex, and compares:
  1. Strict hash-only retrieval (threshold = ACCEPT_THRESHOLD)
  2. Permissive hash-only retrieval (threshold = REJECT_THRESHOLD)
  3. Two-stage LSH + ORB/RANSAC gray-zone verification (verify_candidates)

Results are saved to results/benchmark_m4.json.

Usage
-----
    python benchmarks/benchmark_m4.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixeltwin.eval import precision_recall_f1, save_results
from pixeltwin.hashing import phash
from pixeltwin.index import LSHIndex
from pixeltwin.seed import set_seed
from pixeltwin.transforms import ALL_SPECS, apply_transform
from pixeltwin.verify import verify_candidates

N_IMAGES: int = 25
IMAGE_SIZE: int = 256
QUERY_K: int = 40
ACCEPT_THRESHOLD: int = 4
REJECT_THRESHOLD: int = 16
MIN_INLIERS: int = 12
RESULTS_PATH: Path = PROJECT_ROOT / "results" / "benchmark_m4.json"


def _make_structured_scene(seed: int, size: int = IMAGE_SIZE) -> np.ndarray:
    """Create a deterministic structured BGR scene with gradients and shapes."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, size, dtype=np.float32)
    y = np.linspace(0, 1, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    c0 = rng.uniform(20, 180, size=3)
    c1 = rng.uniform(40, 230, size=3)
    angle = float(rng.uniform(0, np.pi))
    grad = np.cos(angle) * xx + np.sin(angle) * yy
    grad = (grad - grad.min()) / max(float(grad.max() - grad.min()), 1e-6)
    img = (c0 * (1.0 - grad[..., None]) + c1 * grad[..., None]).astype(np.uint8)
    img = np.ascontiguousarray(img)

    for _ in range(70):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        radius = int(rng.integers(6, 26))
        color = tuple(int(c) for c in rng.integers(10, 250, size=3))
        cv2.circle(img, (cx, cy), radius, color, -1)

    for _ in range(30):
        x1, y1 = int(rng.integers(10, size - 30)), int(rng.integers(10, size - 30))
        x2 = int(min(size - 5, x1 + rng.integers(14, 48)))
        y2 = int(min(size - 5, y1 + rng.integers(14, 48)))
        color = tuple(int(c) for c in rng.integers(10, 250, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

    return img


def _summarize_metrics(
    per_query_prf: list[tuple[float, float, float]],
    latencies_ns: list[int],
) -> dict[str, Any]:
    lat_ms = np.array(latencies_ns, dtype=np.float64) / 1e6
    return {
        "precision": float(np.mean([p for p, _, _ in per_query_prf])),
        "recall": float(np.mean([r for _, r, _ in per_query_prf])),
        "f1": float(np.mean([f for _, _, f in per_query_prf])),
        "latency_mean_ms": float(np.mean(lat_ms)),
        "latency_p50_ms": float(np.percentile(lat_ms, 50)),
        "latency_p95_ms": float(np.percentile(lat_ms, 95)),
        "latency_p99_ms": float(np.percentile(lat_ms, 99)),
        "n_queries": len(per_query_prf),
    }


def main() -> None:
    """Run the Milestone 4 verification benchmark and save results."""
    set_seed(42)
    t_start = time.perf_counter()

    print("=" * 68)
    print("PixelTwin — Milestone 4 Benchmark (LSH + ORB/RANSAC Verification)")
    print(f"  Scenes      : {N_IMAGES} ({IMAGE_SIZE}x{IMAGE_SIZE} BGR)")
    print(f"  Transforms  : {len(ALL_SPECS)} per scene ({N_IMAGES * len(ALL_SPECS)} indexed)")
    print(f"  Gray zone   : ({ACCEPT_THRESHOLD}, {REJECT_THRESHOLD}] | min_inliers={MIN_INLIERS}")
    print("=" * 68)

    originals: list[np.ndarray] = []
    orig_ids: list[str] = []
    orig_hashes: list[int] = []
    image_store: dict[str, np.ndarray] = {}
    relevant_map: dict[str, set[str]] = {}

    all_hashes: list[int] = []
    all_ids: list[str] = []

    for i in range(N_IMAGES):
        oid = f"scene_{i:03d}"
        img = _make_structured_scene(seed=1000 + i)
        originals.append(img)
        orig_ids.append(oid)
        orig_hashes.append(phash(img))
        relevant_map[oid] = set()

        for spec in ALL_SPECS:
            vid = f"{oid}__{spec.slug()}"
            variant = apply_transform(img, spec, seed=42)
            image_store[vid] = variant
            all_hashes.append(phash(variant))
            all_ids.append(vid)
            relevant_map[oid].add(vid)

    lsh = LSHIndex(num_bands=8, bits_per_band=8)
    lsh.add_batch(np.array(all_hashes, dtype=np.uint64), all_ids)
    lsh.build()

    strict_prf: list[tuple[float, float, float]] = []
    strict_lat: list[int] = []

    perm_prf: list[tuple[float, float, float]] = []
    perm_lat: list[int] = []

    two_stage_prf: list[tuple[float, float, float]] = []
    two_stage_lat: list[int] = []

    gray_zone_checks = 0
    total_candidates = 0

    for img, oid, qhash in zip(originals, orig_ids, orig_hashes):
        rel = relevant_map[oid]

        t0 = time.perf_counter_ns()
        strict_res = lsh.query(qhash, k=QUERY_K, threshold=ACCEPT_THRESHOLD)
        t1 = time.perf_counter_ns()
        strict_lat.append(t1 - t0)
        strict_prf.append(precision_recall_f1({iid for iid, _ in strict_res}, rel))

        t2 = time.perf_counter_ns()
        perm_res = lsh.query(qhash, k=QUERY_K, threshold=REJECT_THRESHOLD)
        t3 = time.perf_counter_ns()
        perm_lat.append(t3 - t2)
        perm_prf.append(precision_recall_f1({iid for iid, _ in perm_res}, rel))

        total_candidates += len(perm_res)
        gray_zone_checks += sum(
            1 for _, dist in perm_res if ACCEPT_THRESHOLD < dist <= REJECT_THRESHOLD
        )

        t4 = time.perf_counter_ns()
        cands = lsh.query(qhash, k=QUERY_K, threshold=REJECT_THRESHOLD)
        verified_res = verify_candidates(
            img,
            cands,
            image_store,
            accept_threshold=ACCEPT_THRESHOLD,
            reject_threshold=REJECT_THRESHOLD,
            min_inliers=MIN_INLIERS,
        )
        t5 = time.perf_counter_ns()
        two_stage_lat.append(t5 - t4)
        two_stage_prf.append(precision_recall_f1({iid for iid, _ in verified_res}, rel))

    strict_metrics = _summarize_metrics(strict_prf, strict_lat)
    perm_metrics = _summarize_metrics(perm_prf, perm_lat)
    two_stage_metrics = _summarize_metrics(two_stage_prf, two_stage_lat)

    total_elapsed = time.perf_counter() - t_start

    for label, m in [
        (f"Hash-only (t<={ACCEPT_THRESHOLD})", strict_metrics),
        (f"Hash-only (t<={REJECT_THRESHOLD})", perm_metrics),
        ("LSH + ORB/RANSAC", two_stage_metrics),
    ]:
        print(
            f"  {label:<22} P={m['precision']:.4f}  R={m['recall']:.4f}  "
            f"F1={m['f1']:.4f}  Mean={m['latency_mean_ms']:.2f} ms"
        )

    print(
        f"\n  Candidates evaluated: {total_candidates} "
        f"(gray-zone ORB checks: {gray_zone_checks})"
    )

    output = {
        "benchmark": "milestone_4_verification",
        "config": {
            "n_images": N_IMAGES,
            "image_size": IMAGE_SIZE,
            "n_specs": len(ALL_SPECS),
            "indexed_entries": len(all_ids),
            "lsh_bands": 8,
            "lsh_bits_per_band": 8,
            "k": QUERY_K,
            "accept_threshold": ACCEPT_THRESHOLD,
            "reject_threshold": REJECT_THRESHOLD,
            "min_inliers": MIN_INLIERS,
        },
        "total_candidates": total_candidates,
        "gray_zone_checks": gray_zone_checks,
        "hash_only_strict": strict_metrics,
        "hash_only_permissive": perm_metrics,
        "two_stage_verified": two_stage_metrics,
        "total_elapsed_s": total_elapsed,
    }
    save_results(output, RESULTS_PATH)
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

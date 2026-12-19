"""
benchmark_m5.py — Milestone 5 benchmark: Classical pHash/LSH/ORB vs ResNet-50 baseline.

Evaluates the learned ResNet-50 embedding + CosineEmbeddingIndex baseline
against the classical pHash + LSH and two-stage LSH + ORB/RANSAC pipelines
across 15 structured 256x256 scenes x 26 canonical transforms (N = 390).

Results are saved to results/benchmark_m5.json.

Usage
-----
    python benchmarks/benchmark_m5.py
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.benchmark_m4 import _make_structured_scene, _summarize_metrics
from pixeltwin.embeddings import CosineEmbeddingIndex, ResNet50Embedder
from pixeltwin.eval import measure_memory_mb, precision_recall_f1, save_results
from pixeltwin.hashing import phash
from pixeltwin.index import LSHIndex
from pixeltwin.seed import set_seed
from pixeltwin.transforms import ALL_SPECS, apply_transform
from pixeltwin.verify import verify_candidates

N_IMAGES: int = 15
IMAGE_SIZE: int = 256
QUERY_K: int = 40
ACCEPT_THRESHOLD: int = 4
REJECT_THRESHOLD: int = 16
MIN_INLIERS: int = 12
COSINE_THRESHOLDS: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95)
CACHE_DIR: Path = PROJECT_ROOT / "results" / "scratch"
RESULTS_PATH: Path = PROJECT_ROOT / "results" / "benchmark_m5.json"


def _per_transform_recall(
    retrieved_per_query: list[set[str]],
    orig_ids: list[str],
) -> dict[str, float]:
    """Compute recall per transform family across all queries."""
    hits_by_family: dict[str, int] = defaultdict(int)
    totals_by_family: dict[str, int] = defaultdict(int)

    for oid, retrieved in zip(orig_ids, retrieved_per_query):
        for spec in ALL_SPECS:
            vid = f"{oid}__{spec.slug()}"
            totals_by_family[spec.name] += 1
            if vid in retrieved:
                hits_by_family[spec.name] += 1

    return {
        family: hits_by_family[family] / totals_by_family[family]
        for family in sorted(totals_by_family)
    }


def main() -> None:
    """Run the Milestone 5 classical vs ResNet-50 comparison benchmark."""
    set_seed(42)
    t_start = time.perf_counter()

    print("=" * 72)
    print("PixelTwin — Milestone 5 Benchmark (Classical vs ResNet-50 Baseline)")
    print(f"  Scenes      : {N_IMAGES} ({IMAGE_SIZE}x{IMAGE_SIZE} BGR)")
    print(f"  Transforms  : {len(ALL_SPECS)} per scene ({N_IMAGES * len(ALL_SPECS)} indexed)")
    print("=" * 72)

    originals: list[np.ndarray] = []
    orig_ids: list[str] = []
    orig_hashes: list[int] = []
    variant_imgs: list[np.ndarray] = []
    variant_ids: list[str] = []
    variant_hashes: list[int] = []
    image_store: dict[str, np.ndarray] = {}
    relevant_map: dict[str, set[str]] = {}

    for i in range(N_IMAGES):
        oid = f"scene_{i:03d}"
        img = _make_structured_scene(seed=1000 + i, size=IMAGE_SIZE)
        originals.append(img)
        orig_ids.append(oid)
        orig_hashes.append(phash(img))
        relevant_map[oid] = set()

        for spec in ALL_SPECS:
            vid = f"{oid}__{spec.slug()}"
            variant = apply_transform(img, spec, seed=42)
            variant_imgs.append(variant)
            variant_ids.append(vid)
            variant_hashes.append(phash(variant))
            image_store[vid] = variant
            relevant_map[oid].add(vid)

    # ── Classical pipelines ─────────────────────────────────────────────
    tracemalloc.start()
    t_lsh_start = time.perf_counter()
    lsh = LSHIndex(num_bands=8, bits_per_band=8)
    lsh.add_batch(np.array(variant_hashes, dtype=np.uint64), variant_ids)
    lsh.build()
    lsh_build_ms = (time.perf_counter() - t_lsh_start) * 1000.0
    lsh_mem_mb = measure_memory_mb()
    tracemalloc.stop()

    lsh_prf: list[tuple[float, float, float]] = []
    lsh_lat: list[int] = []
    lsh_retrieved: list[set[str]] = []

    orb_prf: list[tuple[float, float, float]] = []
    orb_lat: list[int] = []
    orb_retrieved: list[set[str]] = []

    for img, oid, qhash in zip(originals, orig_ids, orig_hashes):
        rel = relevant_map[oid]

        t0 = time.perf_counter_ns()
        res_lsh = lsh.query(qhash, k=QUERY_K, threshold=REJECT_THRESHOLD)
        t1 = time.perf_counter_ns()
        lsh_lat.append(t1 - t0)
        ret_lsh = {iid for iid, _ in res_lsh}
        lsh_retrieved.append(ret_lsh)
        lsh_prf.append(precision_recall_f1(ret_lsh, rel))

        t2 = time.perf_counter_ns()
        cands = lsh.query(qhash, k=QUERY_K, threshold=REJECT_THRESHOLD)
        res_orb = verify_candidates(
            img,
            cands,
            image_store,
            accept_threshold=ACCEPT_THRESHOLD,
            reject_threshold=REJECT_THRESHOLD,
            min_inliers=MIN_INLIERS,
        )
        t3 = time.perf_counter_ns()
        orb_lat.append(t3 - t2)
        ret_orb = {iid for iid, _ in res_orb}
        orb_retrieved.append(ret_orb)
        orb_prf.append(precision_recall_f1(ret_orb, rel))

    # ── Learned ResNet-50 baseline ──────────────────────────────────────
    embedder = ResNet50Embedder(pretrained=True)

    t_ext0 = time.perf_counter()
    variant_embs, _ = embedder.extract_or_load_cache(
        variant_imgs,
        CACHE_DIR / "m5_variants.npy",
        ids=variant_ids,
        batch_size=32,
        normalize=True,
    )
    query_embs = embedder.extract_batch(originals, batch_size=16, normalize=True)
    extract_elapsed_s = time.perf_counter() - t_ext0
    total_extracted = len(variant_imgs) + len(originals)

    tracemalloc.start()
    t_cos_start = time.perf_counter()
    cos_index = CosineEmbeddingIndex(dim=embedder.embedding_dim)
    cos_index.add_batch(variant_embs, variant_ids)
    cos_build_ms = (time.perf_counter() - t_cos_start) * 1000.0
    cos_mem_mb = measure_memory_mb()
    tracemalloc.stop()

    resnet_results: dict[str, Any] = {}
    for thresh in COSINE_THRESHOLDS:
        cos_prf: list[tuple[float, float, float]] = []
        cos_lat: list[int] = []
        cos_retrieved: list[set[str]] = []

        for oid, qemb in zip(orig_ids, query_embs):
            rel = relevant_map[oid]
            t0 = time.perf_counter_ns()
            res_cos = cos_index.query(qemb, k=QUERY_K, threshold=thresh)
            t1 = time.perf_counter_ns()
            cos_lat.append(t1 - t0)
            ret = {iid for iid, _ in res_cos}
            cos_retrieved.append(ret)
            cos_prf.append(precision_recall_f1(ret, rel))

        summary = _summarize_metrics(cos_prf, cos_lat)
        summary["per_transform_recall"] = _per_transform_recall(cos_retrieved, orig_ids)
        resnet_results[f"cosine>={thresh:.2f}"] = summary

    lsh_summary = _summarize_metrics(lsh_prf, lsh_lat)
    lsh_summary["build_ms"] = lsh_build_ms
    lsh_summary["peak_mem_mb"] = lsh_mem_mb
    lsh_summary["per_transform_recall"] = _per_transform_recall(lsh_retrieved, orig_ids)

    orb_summary = _summarize_metrics(orb_prf, orb_lat)
    orb_summary["per_transform_recall"] = _per_transform_recall(orb_retrieved, orig_ids)

    print(
        f"  {'LSH (t<=16)':<24} P={lsh_summary['precision']:.4f}  "
        f"R={lsh_summary['recall']:.4f}  F1={lsh_summary['f1']:.4f}  "
        f"Mean={lsh_summary['latency_mean_ms']:.2f} ms"
    )
    print(
        f"  {'LSH + ORB/RANSAC':<24} P={orb_summary['precision']:.4f}  "
        f"R={orb_summary['recall']:.4f}  F1={orb_summary['f1']:.4f}  "
        f"Mean={orb_summary['latency_mean_ms']:.2f} ms"
    )
    for label, m in resnet_results.items():
        print(
            f"  {'ResNet50 (' + label + ')':<24} P={m['precision']:.4f}  "
            f"R={m['recall']:.4f}  F1={m['f1']:.4f}  "
            f"Mean={m['latency_mean_ms']:.2f} ms"
        )

    total_elapsed = time.perf_counter() - t_start
    output = {
        "benchmark": "milestone_5_learned_baseline",
        "config": {
            "n_images": N_IMAGES,
            "image_size": IMAGE_SIZE,
            "n_specs": len(ALL_SPECS),
            "indexed_entries": len(variant_ids),
            "k": QUERY_K,
            "lsh_bands": 8,
            "lsh_bits_per_band": 8,
            "accept_threshold": ACCEPT_THRESHOLD,
            "reject_threshold": REJECT_THRESHOLD,
            "min_inliers": MIN_INLIERS,
            "resnet_pretrained": True,
            "resnet_device": embedder.device,
            "cosine_thresholds": list(COSINE_THRESHOLDS),
        },
        "lsh_only": lsh_summary,
        "lsh_orb_ransac": orb_summary,
        "resnet50": {
            "extraction_elapsed_s": extract_elapsed_s,
            "extraction_images_per_s": total_extracted / max(extract_elapsed_s, 1e-6),
            "index_build_ms": cos_build_ms,
            "peak_mem_mb": cos_mem_mb,
            "thresholds": resnet_results,
        },
        "total_elapsed_s": total_elapsed,
    }
    save_results(output, RESULTS_PATH)
    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()

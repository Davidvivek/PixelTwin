"""
cli.py — command-line interface for PixelTwin.

Commands
--------
    pixeltwin index <folder>            Build and save the index for all images in <folder>.
    pixeltwin query <image> --top N     Query the saved index and print the top-N matches.
    pixeltwin info                      Show environment, C++ core, and hash capabilities.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pixeltwin import __version__
from pixeltwin.hashing import HAS_CPP_CORE, ahash, dhash, phash
from pixeltwin.index import BruteForceIndex, LSHIndex
from pixeltwin.transforms import ALL_SPECS
from pixeltwin.verify import verify_candidates

__all__ = [
    "HASH_FUNCTIONS",
    "SUPPORTED_EXTENSIONS",
    "build_parser",
    "main",
]

HASH_FUNCTIONS: dict[str, Callable[[np.ndarray], int]] = {
    "phash": phash,
    "ahash": ahash,
    "dhash": dhash,
}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)


def _normalize_index_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.suffix == ".npz" else p.with_suffix(".npz")


def _meta_path_for(index_path: Path) -> Path:
    return index_path.with_suffix(".meta.json")


def _discover_images(folder: Path, recursive: bool) -> list[Path]:
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    files = [
        p
        for p in iterator
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort(key=lambda p: p.relative_to(folder).as_posix())
    return files


def _load_index_and_meta(index_path: Path) -> tuple[LSHIndex | BruteForceIndex, dict[str, Any]]:
    meta_path = _meta_path_for(index_path)
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    index_type = meta.get("index_type")
    if index_type is None:
        with np.load(str(index_path), allow_pickle=True) as data:
            index_type = "lsh" if "num_bands" in data.files else "bruteforce"

    if index_type == "lsh":
        return LSHIndex.load(index_path), meta
    if index_type == "bruteforce":
        return BruteForceIndex.load(index_path), meta
    raise ValueError(f"Unsupported index_type in metadata: {index_type!r}")


def _cmd_index(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if not folder.exists() or not folder.is_dir():
        print(f"Error: folder does not exist or is not a directory: {folder}", file=sys.stderr)
        return 1

    image_files = _discover_images(folder, recursive=args.recursive)
    if not image_files:
        print(f"Error: no supported images found in {folder}", file=sys.stderr)
        return 1

    hash_fn = HASH_FUNCTIONS[args.hash]
    t0 = time.perf_counter()

    hashes: list[int] = []
    ids: list[str] = []
    paths_map: dict[str, str] = {}
    skipped = 0

    for img_path in image_files:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            skipped += 1
            print(f"Warning: unreadable image skipped: {img_path}", file=sys.stderr)
            continue
        rel_id = img_path.relative_to(folder).as_posix()
        hashes.append(hash_fn(img))
        ids.append(rel_id)
        paths_map[rel_id] = str(img_path.resolve())

    if not ids:
        print(f"Error: failed to decode any images in {folder}", file=sys.stderr)
        return 1

    hash_arr = np.array(hashes, dtype=np.uint64)
    if args.index_type == "lsh":
        index: LSHIndex | BruteForceIndex = LSHIndex(
            num_bands=args.bands,
            bits_per_band=args.bits_per_band,
            seed=args.seed,
        )
        index.add_batch(hash_arr, ids)
        index.build()
    else:
        index = BruteForceIndex()
        index.add_batch(hash_arr, ids)

    out_path = _normalize_index_path(args.out)
    index.save(out_path)

    meta: dict[str, Any] = {
        "version": __version__,
        "index_type": args.index_type,
        "hash_algo": args.hash,
        "count": len(ids),
        "skipped": skipped,
        "folder": str(folder.resolve()),
        "paths": paths_map,
    }
    if args.index_type == "lsh":
        meta["num_bands"] = args.bands
        meta["bits_per_band"] = args.bits_per_band
        meta["seed"] = args.seed

    meta_path = _meta_path_for(out_path)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    summary = {
        "index_path": str(out_path),
        "meta_path": str(meta_path),
        "index_type": args.index_type,
        "hash_algo": args.hash,
        "indexed": len(ids),
        "skipped": skipped,
        "elapsed_ms": round(elapsed_ms, 2),
    }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Indexed {len(ids)} image(s) using {args.hash}/{args.index_type} "
            f"in {elapsed_ms:.1f} ms -> {out_path}"
        )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    query_path = Path(args.image)
    if not query_path.exists() or not query_path.is_file():
        print(f"Error: query image not found: {query_path}", file=sys.stderr)
        return 1

    index_path = _normalize_index_path(args.index)
    if not index_path.exists():
        print(f"Error: index file not found: {index_path}", file=sys.stderr)
        return 1

    query_img = cv2.imread(str(query_path), cv2.IMREAD_COLOR)
    if query_img is None:
        print(f"Error: failed to decode query image: {query_path}", file=sys.stderr)
        return 1

    index, meta = _load_index_and_meta(index_path)
    hash_algo = args.hash or meta.get("hash_algo", "phash")
    if hash_algo not in HASH_FUNCTIONS:
        print(f"Error: unsupported hash algorithm: {hash_algo}", file=sys.stderr)
        return 1

    threshold = args.threshold
    if threshold is None:
        threshold = args.reject_threshold if args.verify else 10

    t0 = time.perf_counter()
    qhash = HASH_FUNCTIONS[hash_algo](query_img)
    candidates = index.query(qhash, k=args.top, threshold=threshold)

    if args.verify and candidates:
        paths_map: dict[str, str] = meta.get("paths", {})

        def _load_candidate(image_id: str) -> np.ndarray:
            cand_path = paths_map.get(image_id)
            if cand_path is None:
                raise FileNotFoundError(
                    f"No file path recorded for {image_id!r} in {_meta_path_for(index_path)}"
                )
            arr = cv2.imread(cand_path, cv2.IMREAD_COLOR)
            if arr is None:
                raise ValueError(f"Failed to decode candidate image: {cand_path}")
            return arr

        try:
            candidates = verify_candidates(
                query_img,
                candidates,
                _load_candidate,
                accept_threshold=args.accept_threshold,
                reject_threshold=args.reject_threshold,
                min_inliers=args.min_inliers,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error during verification: {exc}", file=sys.stderr)
            return 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    paths_map = meta.get("paths", {})
    matches = [
        {
            "rank": rank,
            "image_id": image_id,
            "distance": dist,
            "path": paths_map.get(image_id),
        }
        for rank, (image_id, dist) in enumerate(candidates, start=1)
    ]

    if args.json:
        print(
            json.dumps(
                {
                    "query": str(query_path),
                    "hash_algo": hash_algo,
                    "verified": bool(args.verify),
                    "elapsed_ms": round(elapsed_ms, 3),
                    "matches": matches,
                },
                indent=2,
            )
        )
    else:
        print(
            f"Query: {query_path} ({hash_algo}, {len(matches)} match(es) in {elapsed_ms:.2f} ms)"
        )
        if not matches:
            print("  No matches found within threshold.")
        else:
            for item in matches:
                print(
                    f"  #{item['rank']:<2} dist={item['distance']:<2}  {item['image_id']}"
                )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    payload = {
        "version": __version__,
        "cpp_core_available": HAS_CPP_CORE,
        "torch_available": importlib.util.find_spec("torch") is not None,
        "hash_algorithms": sorted(HASH_FUNCTIONS),
        "canonical_transforms": len(ALL_SPECS),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"PixelTwin v{payload['version']}")
        print(f"  C++ core (_core)    : {payload['cpp_core_available']}")
        print(f"  PyTorch available   : {payload['torch_available']}")
        print(f"  Hash algorithms     : {', '.join(payload['hash_algorithms'])}")
        print(f"  Canonical specs     : {payload['canonical_transforms']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create and return the top-level PixelTwin argument parser."""
    parser = argparse.ArgumentParser(
        prog="pixeltwin",
        description="PixelTwin — near-duplicate image search engine.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── index ───────────────────────────────────────────────────────────
    p_index = subparsers.add_parser(
        "index",
        help="Build and save an index for all images in a folder.",
    )
    p_index.add_argument("folder", help="Directory containing images to index.")
    p_index.add_argument(
        "-o",
        "--out",
        default="pixeltwin_index.npz",
        help="Output .npz index path (default: pixeltwin_index.npz).",
    )
    p_index.add_argument(
        "--index-type",
        choices=("lsh", "bruteforce"),
        default="lsh",
        help="Index implementation to build (default: lsh).",
    )
    p_index.add_argument(
        "--hash",
        choices=tuple(sorted(HASH_FUNCTIONS)),
        default="phash",
        help="64-bit perceptual hash algorithm (default: phash).",
    )
    p_index.add_argument(
        "--bands",
        type=int,
        default=8,
        help="Number of LSH bands (default: 8).",
    )
    p_index.add_argument(
        "--bits-per-band",
        type=int,
        default=8,
        help="Bits per LSH band (default: 8).",
    )
    p_index.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional LSH random bit-sampling seed.",
    )
    p_index.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories for images.",
    )
    p_index.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON output.",
    )
    p_index.set_defaults(func=_cmd_index)

    # ── query ───────────────────────────────────────────────────────────
    p_query = subparsers.add_parser(
        "query",
        help="Query a saved index with an input image.",
    )
    p_query.add_argument("image", help="Path to the query image.")
    p_query.add_argument(
        "-i",
        "--index",
        default="pixeltwin_index.npz",
        help="Path to the saved .npz index (default: pixeltwin_index.npz).",
    )
    p_query.add_argument(
        "--top",
        "-k",
        "-n",
        type=int,
        default=10,
        help="Maximum number of matches to display (default: 10).",
    )
    p_query.add_argument(
        "-t",
        "--threshold",
        type=int,
        default=None,
        help="Maximum Hamming distance (default: 10, or reject-threshold with --verify).",
    )
    p_query.add_argument(
        "--hash",
        choices=tuple(sorted(HASH_FUNCTIONS)),
        default=None,
        help="Override hash algorithm (default: read from index metadata or phash).",
    )
    p_query.add_argument(
        "--verify",
        action="store_true",
        help="Run ORB + RANSAC verification on gray-zone candidates.",
    )
    p_query.add_argument(
        "--accept-threshold",
        type=int,
        default=4,
        help="Hamming distance <= this is auto-accepted before ORB (default: 4).",
    )
    p_query.add_argument(
        "--reject-threshold",
        type=int,
        default=14,
        help="Hamming distance > this is auto-rejected before ORB (default: 14).",
    )
    p_query.add_argument(
        "--min-inliers",
        type=int,
        default=12,
        help="Minimum RANSAC inliers for ORB verification (default: 12).",
    )
    p_query.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON output.",
    )
    p_query.set_defaults(func=_cmd_query)

    # ── info ────────────────────────────────────────────────────────────
    p_info = subparsers.add_parser(
        "info",
        help="Display PixelTwin version and runtime capabilities.",
    )
    p_info.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON output.",
    )
    p_info.set_defaults(func=_cmd_info)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``pixeltwin`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
index.py — image index implementations.

Provides:
  - BruteForceIndex : linear Hamming scan; ground-truth baseline.
  - LSHIndex        : banded LSH over 64-bit pHashes (Milestone 2).

The C++ variants (Milestone 3) are drop-in replacements with the same API.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from pixeltwin.hashing import hamming_distances

__all__ = [
    "HAS_CPP_CORE",
    "BruteForceIndex",
    "LSHIndex",
    "CppBruteForceIndex",
    "CppLSHIndex",
]

try:
    from pixeltwin import _core as _cpp_core

    HAS_CPP_CORE: bool = True
except ImportError:
    _cpp_core = None  # type: ignore[assignment]
    HAS_CPP_CORE = False

_UINT64_MASK = 0xFFFF_FFFF_FFFF_FFFF


def _coerce_uint64(hash_val: int) -> int:
    """Mask an integer hash to the unsigned 64-bit range."""
    return int(hash_val) & _UINT64_MASK


def _validate_batch(hashes: np.ndarray, ids: list[str]) -> np.ndarray:
    """Validate parallel *hashes* and *ids* and return a uint64 1-D array."""
    if len(hashes) != len(ids):
        raise ValueError(
            f"hashes and ids must have the same length; "
            f"got {len(hashes)} hashes and {len(ids)} ids."
        )
    return np.asarray(hashes, dtype=np.uint64)


def _rank_candidates(
    ids: list[str],
    indices: np.ndarray,
    distances: np.ndarray,
    k: int,
    threshold: int,
) -> list[tuple[str, int]]:
    """Filter *distances* by *threshold*, sort by (distance, id), and take *k*."""
    if k <= 0:
        return []
    positions = np.where(distances <= threshold)[0]
    if len(positions) == 0:
        return []
    candidates = [
        (ids[int(indices[pos])], int(distances[pos]))
        for pos in positions
    ]
    candidates.sort(key=lambda x: (x[1], x[0]))
    return candidates[:k]


class BruteForceIndex:
    """Linear Hamming-distance scan index (ground-truth / speed baseline).

    Performs an exhaustive scan over all stored 64-bit hashes to find the
    nearest neighbours of a query hash by Hamming distance.  This is the
    ground-truth reference implementation used to evaluate approximate
    methods such as LSHIndex (Milestone 2).

    Usage
    -----
    idx = BruteForceIndex()
    idx.add(hash_int, image_id)        # add one entry
    idx.add_batch(hashes_array, ids)   # bulk add
    results = idx.query(query_hash, k=10, threshold=10)
    idx.save(path)
    idx2 = BruteForceIndex.load(path)

    Attributes
    ----------
    _hashes : np.ndarray, dtype=uint64, shape (N,)
        Stored perceptual hashes.
    _ids : list[str]
        Parallel image identifiers, one per hash.
    """

    def __init__(self) -> None:
        """Initialise an empty index."""
        self._hashes: np.ndarray = np.empty(0, dtype=np.uint64)
        self._ids: list[str] = []

    # ------------------------------------------------------------------
    # Size
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of entries in the index."""
        return len(self._ids)

    # ------------------------------------------------------------------
    # Insertion
    # ------------------------------------------------------------------

    def add(self, hash_val: int, image_id: str) -> None:
        """Append a single (hash, id) entry to the index.

        Parameters
        ----------
        hash_val:
            64-bit perceptual hash as a Python int.
        image_id:
            Unique string identifier for this image.
        """
        new_hash = np.array([_coerce_uint64(hash_val)], dtype=np.uint64)
        self._hashes = np.concatenate([self._hashes, new_hash])
        self._ids.append(image_id)

    def add_batch(self, hashes: np.ndarray, ids: list[str]) -> None:
        """Bulk-append multiple entries to the index.

        Parameters
        ----------
        hashes:
            1-D array of dtype uint64, shape (M,).  Each element is a
            64-bit perceptual hash.
        ids:
            List of M string image identifiers, parallel to *hashes*.

        Raises
        ------
        ValueError
            If the lengths of *hashes* and *ids* differ.
        """
        arr = _validate_batch(hashes, ids)
        if len(arr) == 0:
            return  # nothing to add
        self._hashes = np.concatenate([self._hashes, arr])
        self._ids.extend(list(ids))

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        query_hash: int,
        k: int = 10,
        threshold: int = 10,
    ) -> list[tuple[str, int]]:
        """Return the k nearest neighbours within Hamming distance *threshold*.

        Uses ``hamming_distances`` for vectorised batch comparison.  Results
        are sorted ascending by distance; ties are broken lexicographically
        by image_id.

        Parameters
        ----------
        query_hash:
            64-bit integer hash of the query image.
        k:
            Maximum number of results to return.
        threshold:
            Maximum Hamming distance (inclusive) to include in results.
            Entries with distance > threshold are excluded.

        Returns
        -------
        list of (image_id, distance)
            Up to *k* entries, sorted by (distance ASC, image_id ASC).
        """
        if len(self._hashes) == 0 or k <= 0:
            return []

        distances = hamming_distances(self._hashes, query_hash)
        all_indices = np.arange(len(self._hashes), dtype=np.intp)
        return _rank_candidates(self._ids, all_indices, distances, k, threshold)

    # ------------------------------------------------------------------
    # API compatibility shim
    # ------------------------------------------------------------------

    def build_time_ns(self) -> Optional[int]:
        """Return build time in nanoseconds.

        Always returns ``None`` for BruteForceIndex because there is no
        separate build step — entries are ready to query immediately after
        ``add`` / ``add_batch``.  This method exists for API compatibility
        with LSHIndex, which requires an explicit build phase.

        Returns
        -------
        None
        """
        return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the index to disk using compressed NumPy format.

        The file is a ``.npz`` archive containing:
        - ``hashes``: the uint64 hash array.
        - ``ids``: a single-element string array holding a JSON list of ids.

        Parameters
        ----------
        path:
            Destination file path.  The ``.npz`` extension is appended
            by ``np.savez_compressed`` if not already present.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ids_json = json.dumps(self._ids)
        np.savez_compressed(
            str(path),
            hashes=self._hashes,
            ids=np.array([ids_json], dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> BruteForceIndex:
        """Reconstruct a BruteForceIndex from a saved ``.npz`` file.

        Parameters
        ----------
        path:
            Path to a file previously written by ``save()``.  If the
            path lacks the ``.npz`` extension, NumPy will find the file
            automatically.

        Returns
        -------
        BruteForceIndex
            Fully populated index ready to query.
        """
        path = Path(path)
        data = np.load(str(path), allow_pickle=True)
        idx = cls()
        idx._hashes = data["hashes"].astype(np.uint64)
        ids_json = str(data["ids"][0])
        idx._ids = json.loads(ids_json)
        return idx

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Reset the index to empty, discarding all stored hashes and ids."""
        self._hashes = np.empty(0, dtype=np.uint64)
        self._ids = []


class LSHIndex:
    """Banded / bit-sampled Locality-Sensitive Hashing index over 64-bit hashes.

    Partitions or samples 64-bit hashes into ``num_bands`` bands of
    ``bits_per_band`` bits each and indexes entries into per-band hash
    tables.  At query time, only candidates sharing at least one band key
    with the query are evaluated with exact Hamming distance.

    Modes
    -----
    - **Contiguous band partitioning** (``seed=None``, default):
      Splits the 64-bit hash into disjoint contiguous slices of
      ``bits_per_band`` bits.  Requires ``num_bands * bits_per_band <= 64``.
      When ``num_bands * bits_per_band == 64``, any hash within Hamming
      distance ``< num_bands`` is guaranteed to collide in at least one band
      (pigeonhole principle).
    - **Random bit-sampling** (``seed`` is an int):
      Draws ``bits_per_band`` distinct bit positions from ``0..63`` per band
      using a seeded RNG, allowing arbitrary ``num_bands`` and overlapping
      projections.

    Usage
    -----
    idx = LSHIndex(num_bands=8, bits_per_band=8)
    idx.add_batch(hashes_array, ids)
    idx.build()
    results = idx.query(query_hash, k=10, threshold=10)
    """

    def __init__(
        self,
        num_bands: int = 8,
        bits_per_band: int = 8,
        seed: Optional[int] = None,
    ) -> None:
        """Initialise an empty LSHIndex.

        Parameters
        ----------
        num_bands:
            Number of hash tables / bands (must be >= 1).
        bits_per_band:
            Number of bits per band key, in [1, 64].
        seed:
            Optional RNG seed.  When ``None``, contiguous non-overlapping
            bit slices are used; when provided, random bit positions are
            sampled per band.

        Raises
        ------
        ValueError
            If parameters are out of range or contiguous bands exceed 64 bits.
        """
        if num_bands < 1:
            raise ValueError(f"num_bands must be >= 1, got {num_bands}")
        if not (1 <= bits_per_band <= 64):
            raise ValueError(f"bits_per_band must be in [1, 64], got {bits_per_band}")
        if seed is None and num_bands * bits_per_band > 64:
            raise ValueError(
                f"Contiguous bands require num_bands * bits_per_band <= 64 "
                f"(got {num_bands} * {bits_per_band} = {num_bands * bits_per_band}). "
                f"Pass an integer seed to enable random bit-sampling."
            )

        self._num_bands: int = int(num_bands)
        self._bits_per_band: int = int(bits_per_band)
        self._seed: Optional[int] = int(seed) if seed is not None else None

        self._hashes: np.ndarray = np.empty(0, dtype=np.uint64)
        self._ids: list[str] = []
        self._tables: list[dict[int, list[int]]] = [{} for _ in range(self._num_bands)]
        self._dirty: bool = False
        self._build_time_ns: Optional[int] = None
        self._last_candidate_count: int = 0

        self._bit_mask: int = (1 << self._bits_per_band) - 1
        self._band_positions: Optional[list[tuple[int, ...]]] = None
        if self._seed is not None:
            rng = np.random.default_rng(self._seed)
            self._band_positions = [
                tuple(int(b) for b in sorted(rng.choice(64, size=self._bits_per_band, replace=False)))
                for _ in range(self._num_bands)
            ]

    # ------------------------------------------------------------------
    # Properties & size
    # ------------------------------------------------------------------

    @property
    def num_bands(self) -> int:
        """Number of LSH band tables."""
        return self._num_bands

    @property
    def bits_per_band(self) -> int:
        """Bit width of each band key."""
        return self._bits_per_band

    @property
    def seed(self) -> Optional[int]:
        """RNG seed for bit-sampling, or None for contiguous bands."""
        return self._seed

    @property
    def last_candidate_count(self) -> int:
        """Number of unique candidate entries evaluated in the last query."""
        return self._last_candidate_count

    def __len__(self) -> int:
        """Return the number of entries in the index."""
        return len(self._ids)

    # ------------------------------------------------------------------
    # Band key extraction
    # ------------------------------------------------------------------

    def _extract_keys_batch(self, band_idx: int) -> list[int]:
        """Compute band keys for all stored hashes for a single band."""
        if self._band_positions is None:
            shift = np.uint64(band_idx * self._bits_per_band)
            mask = np.uint64(self._bit_mask)
            keys = (self._hashes >> shift) & mask
            return keys.tolist()

        positions = self._band_positions[band_idx]
        keys = np.zeros(len(self._hashes), dtype=np.uint64)
        one = np.uint64(1)
        for out_bit, src_bit in enumerate(positions):
            keys |= ((self._hashes >> np.uint64(src_bit)) & one) << np.uint64(out_bit)
        return keys.tolist()

    def _extract_key_scalar(self, query_int: int, band_idx: int) -> int:
        """Compute the band key of *query_int* for a single band."""
        if self._band_positions is None:
            return (query_int >> (band_idx * self._bits_per_band)) & self._bit_mask

        key = 0
        for out_bit, src_bit in enumerate(self._band_positions[band_idx]):
            if (query_int >> src_bit) & 1:
                key |= 1 << out_bit
        return key

    # ------------------------------------------------------------------
    # Insertion & build
    # ------------------------------------------------------------------

    def add(self, hash_val: int, image_id: str) -> None:
        """Append a single (hash, id) entry and mark the tables for rebuild.

        Parameters
        ----------
        hash_val:
            64-bit perceptual hash as a Python int.
        image_id:
            Unique string identifier for this image.
        """
        new_hash = np.array([_coerce_uint64(hash_val)], dtype=np.uint64)
        self._hashes = np.concatenate([self._hashes, new_hash])
        self._ids.append(image_id)
        self._dirty = True

    def add_batch(self, hashes: np.ndarray, ids: list[str]) -> None:
        """Bulk-append multiple entries and mark the tables for rebuild.

        Parameters
        ----------
        hashes:
            1-D array of dtype uint64, shape (M,).
        ids:
            List of M string image identifiers, parallel to *hashes*.

        Raises
        ------
        ValueError
            If the lengths of *hashes* and *ids* differ.
        """
        arr = _validate_batch(hashes, ids)
        if len(arr) == 0:
            return
        self._hashes = np.concatenate([self._hashes, arr])
        self._ids.extend(list(ids))
        self._dirty = True

    def build(self) -> None:
        """Build (or rebuild) all band hash tables from stored entries."""
        t0 = time.perf_counter_ns()
        tables: list[dict[int, list[int]]] = [{} for _ in range(self._num_bands)]

        if len(self._hashes) > 0:
            for band_idx in range(self._num_bands):
                table = tables[band_idx]
                keys = self._extract_keys_batch(band_idx)
                for entry_idx, key in enumerate(keys):
                    bucket = table.get(key)
                    if bucket is None:
                        table[key] = [entry_idx]
                    else:
                        bucket.append(entry_idx)

        self._tables = tables
        self._dirty = False
        self._build_time_ns = time.perf_counter_ns() - t0

    def build_time_ns(self) -> Optional[int]:
        """Return the duration of the most recent ``build()`` in nanoseconds.

        Returns ``None`` if ``build()`` has not yet run (or after ``clear()``).
        """
        return self._build_time_ns

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        query_hash: int,
        k: int = 10,
        threshold: int = 10,
    ) -> list[tuple[str, int]]:
        """Return up to *k* candidate matches within Hamming *threshold*.

        Automatically builds the band tables if entries were added since the
        last ``build()``.  Candidate indices from all matching band buckets are
        deduplicated and scored with exact ``hamming_distances``.

        Parameters
        ----------
        query_hash:
            64-bit integer hash of the query image.
        k:
            Maximum number of results to return.
        threshold:
            Maximum Hamming distance (inclusive) to include in results.

        Returns
        -------
        list of (image_id, distance)
            Up to *k* entries, sorted by (distance ASC, image_id ASC).
        """
        if len(self._hashes) == 0 or k <= 0:
            self._last_candidate_count = 0
            return []

        if self._dirty:
            self.build()

        q_int = _coerce_uint64(query_hash)
        candidate_set: set[int] = set()
        for band_idx in range(self._num_bands):
            key = self._extract_key_scalar(q_int, band_idx)
            bucket = self._tables[band_idx].get(key)
            if bucket is not None:
                candidate_set.update(bucket)

        self._last_candidate_count = len(candidate_set)
        if not candidate_set:
            return []

        cand_indices = np.fromiter(candidate_set, dtype=np.intp, count=len(candidate_set))
        cand_hashes = self._hashes[cand_indices]
        distances = hamming_distances(cand_hashes, q_int)
        return _rank_candidates(self._ids, cand_indices, distances, k, threshold)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the index configuration, hashes, and ids to ``.npz``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        config_json = json.dumps(
            {
                "num_bands": self._num_bands,
                "bits_per_band": self._bits_per_band,
                "seed": self._seed,
            }
        )
        ids_json = json.dumps(self._ids)
        np.savez_compressed(
            str(path),
            hashes=self._hashes,
            ids=np.array([ids_json], dtype=object),
            config=np.array([config_json], dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> LSHIndex:
        """Reconstruct an LSHIndex from a saved ``.npz`` file and build tables."""
        path = Path(path)
        data = np.load(str(path), allow_pickle=True)
        config = json.loads(str(data["config"][0]))
        idx = cls(
            num_bands=config["num_bands"],
            bits_per_band=config["bits_per_band"],
            seed=config["seed"],
        )
        idx._hashes = data["hashes"].astype(np.uint64)
        idx._ids = json.loads(str(data["ids"][0]))
        if len(idx._hashes) > 0:
            idx.build()
        return idx

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Reset the index to empty, discarding hashes, ids, and band tables."""
        self._hashes = np.empty(0, dtype=np.uint64)
        self._ids = []
        self._tables = [{} for _ in range(self._num_bands)]
        self._dirty = False
        self._build_time_ns = None
        self._last_candidate_count = 0


def _require_cpp_core() -> object:
    """Return the compiled C++ extension module or raise a helpful ImportError."""
    if not HAS_CPP_CORE or _cpp_core is None:
        raise ImportError(
            "PixelTwin C++ extension (_core) is not compiled. "
            "Run `python cpp/build_ext.py` after installing a C++17 compiler."
        )
    return _cpp_core


class CppBruteForceIndex:
    """C++17-accelerated drop-in replacement for ``BruteForceIndex``."""

    def __init__(self) -> None:
        core = _require_cpp_core()
        self._impl = core.BruteForceIndex()

    def __len__(self) -> int:
        return len(self._impl)

    @property
    def _hashes(self) -> np.ndarray:
        return self._impl._hashes

    @property
    def _ids(self) -> list[str]:
        return self._impl._ids

    def add(self, hash_val: int, image_id: str) -> None:
        self._impl.add(_coerce_uint64(hash_val), image_id)

    def add_batch(self, hashes: np.ndarray, ids: list[str]) -> None:
        arr = _validate_batch(hashes, ids)
        if len(arr) == 0:
            return
        self._impl.add_batch(arr, list(ids))

    def query(
        self,
        query_hash: int,
        k: int = 10,
        threshold: int = 10,
    ) -> list[tuple[str, int]]:
        return self._impl.query(_coerce_uint64(query_hash), int(k), int(threshold))

    def build_time_ns(self) -> Optional[int]:
        return self._impl.build_time_ns()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            hashes=self._impl._hashes,
            ids=np.array([json.dumps(self._impl._ids)], dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> CppBruteForceIndex:
        data = np.load(str(Path(path)), allow_pickle=True)
        idx = cls()
        idx.add_batch(data["hashes"].astype(np.uint64), json.loads(str(data["ids"][0])))
        return idx

    def clear(self) -> None:
        self._impl.clear()


class CppLSHIndex:
    """C++17-accelerated drop-in replacement for ``LSHIndex``."""

    def __init__(
        self,
        num_bands: int = 8,
        bits_per_band: int = 8,
        seed: Optional[int] = None,
    ) -> None:
        core = _require_cpp_core()
        self._impl = core.LSHIndex(
            int(num_bands),
            int(bits_per_band),
            int(seed) if seed is not None else None,
        )

    @property
    def num_bands(self) -> int:
        return int(self._impl.num_bands)

    @property
    def bits_per_band(self) -> int:
        return int(self._impl.bits_per_band)

    @property
    def seed(self) -> Optional[int]:
        return self._impl.seed

    @property
    def last_candidate_count(self) -> int:
        return int(self._impl.last_candidate_count)

    @property
    def _hashes(self) -> np.ndarray:
        return self._impl._hashes

    @property
    def _ids(self) -> list[str]:
        return self._impl._ids

    def __len__(self) -> int:
        return len(self._impl)

    def add(self, hash_val: int, image_id: str) -> None:
        self._impl.add(_coerce_uint64(hash_val), image_id)

    def add_batch(self, hashes: np.ndarray, ids: list[str]) -> None:
        arr = _validate_batch(hashes, ids)
        if len(arr) == 0:
            return
        self._impl.add_batch(arr, list(ids))

    def build(self) -> None:
        self._impl.build()

    def build_time_ns(self) -> Optional[int]:
        return self._impl.build_time_ns()

    def query(
        self,
        query_hash: int,
        k: int = 10,
        threshold: int = 10,
    ) -> list[tuple[str, int]]:
        return self._impl.query(_coerce_uint64(query_hash), int(k), int(threshold))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        config_json = json.dumps(
            {
                "num_bands": self.num_bands,
                "bits_per_band": self.bits_per_band,
                "seed": self.seed,
            }
        )
        np.savez_compressed(
            str(path),
            hashes=self._impl._hashes,
            ids=np.array([json.dumps(self._impl._ids)], dtype=object),
            config=np.array([config_json], dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path) -> CppLSHIndex:
        data = np.load(str(Path(path)), allow_pickle=True)
        config = json.loads(str(data["config"][0]))
        idx = cls(
            num_bands=config["num_bands"],
            bits_per_band=config["bits_per_band"],
            seed=config["seed"],
        )
        hashes = data["hashes"].astype(np.uint64)
        ids = json.loads(str(data["ids"][0]))
        if len(hashes) > 0:
            idx.add_batch(hashes, ids)
            idx.build()
        return idx

    def clear(self) -> None:
        self._impl.clear()

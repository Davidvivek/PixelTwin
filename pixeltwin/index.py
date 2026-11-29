"""
index.py — image index implementations.

Provides:
  - BruteForceIndex : linear Hamming scan; ground-truth baseline.
  - LSHIndex        : banded LSH over 64-bit pHashes (Milestone 2).

The C++ variants (Milestone 3) are drop-in replacements with the same API.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from pixeltwin.hashing import hamming_distances

__all__ = ["BruteForceIndex"]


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
        new_hash = np.array([int(hash_val) & 0xFFFF_FFFF_FFFF_FFFF], dtype=np.uint64)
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
        if len(hashes) != len(ids):
            raise ValueError(
                f"hashes and ids must have the same length; "
                f"got {len(hashes)} hashes and {len(ids)} ids."
            )
        if len(hashes) == 0:
            return  # nothing to add
        arr = np.asarray(hashes, dtype=np.uint64)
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
        if len(self._hashes) == 0:
            return []

        distances = hamming_distances(self._hashes, query_hash)

        # Filter by threshold
        mask = distances <= threshold
        filtered_indices = np.where(mask)[0]

        if len(filtered_indices) == 0:
            return []

        # Build (image_id, distance) pairs and sort
        candidates = [
            (self._ids[i], int(distances[i]))
            for i in filtered_indices
        ]
        # Sort by distance ascending, then by id lexicographically for ties
        candidates.sort(key=lambda x: (x[1], x[0]))

        return candidates[:k]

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

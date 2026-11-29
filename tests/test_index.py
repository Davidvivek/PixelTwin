"""
test_index.py — comprehensive tests for BruteForceIndex.

Covers: basic CRUD, query semantics (k-limiting, threshold, tie-breaking),
persistence (save/load round-trip), edge cases, and correctness with
known Hamming distances.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from pixeltwin.index import BruteForceIndex
from pixeltwin.hashing import phash, hamming_distance


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_index(*pairs: tuple[int, str]) -> BruteForceIndex:
    """Return a BruteForceIndex populated with the given (hash, id) pairs."""
    idx = BruteForceIndex()
    for h, iid in pairs:
        idx.add(h, iid)
    return idx


def _bit_flip(hash_val: int, n_bits: int) -> int:
    """Flip the lowest *n_bits* bits of *hash_val* to get a known distance."""
    mask = (1 << n_bits) - 1
    return hash_val ^ mask


# ---------------------------------------------------------------------------
# TestBruteForceIndexBasic
# ---------------------------------------------------------------------------

class TestBruteForceIndexBasic:
    """Tests for initialisation, add, add_batch, __len__, and clear."""

    def test_empty_index_len(self):
        """A freshly created index should have length 0."""
        idx = BruteForceIndex()
        assert len(idx) == 0

    def test_empty_index_query_returns_empty(self):
        """Querying an empty index should return an empty list."""
        idx = BruteForceIndex()
        assert idx.query(12345, k=10, threshold=10) == []

    def test_add_increments_len(self):
        """Adding one entry increments len to 1."""
        idx = BruteForceIndex()
        idx.add(0, "img0")
        assert len(idx) == 1

    def test_add_multiple_increments_len(self):
        """Adding N entries gives len == N."""
        idx = BruteForceIndex()
        for i in range(5):
            idx.add(i, f"img{i}")
        assert len(idx) == 5

    def test_add_batch_correct_len(self):
        """add_batch should extend the index by the batch size."""
        idx = BruteForceIndex()
        hashes = np.array([1, 2, 3, 4], dtype=np.uint64)
        ids = ["a", "b", "c", "d"]
        idx.add_batch(hashes, ids)
        assert len(idx) == 4

    def test_add_batch_single_element(self):
        """add_batch with a single element should work correctly."""
        idx = BruteForceIndex()
        idx.add_batch(np.array([999], dtype=np.uint64), ["solo"])
        assert len(idx) == 1

    def test_add_batch_empty_no_error(self):
        """add_batch with empty arrays should not raise and leave len == 0."""
        idx = BruteForceIndex()
        idx.add_batch(np.array([], dtype=np.uint64), [])
        assert len(idx) == 0

    def test_add_batch_mismatched_lengths_raises(self):
        """add_batch should raise ValueError when hashes and ids differ in length."""
        idx = BruteForceIndex()
        with pytest.raises(ValueError, match="same length"):
            idx.add_batch(np.array([1, 2], dtype=np.uint64), ["only_one"])

    def test_add_then_add_batch_len(self):
        """Mixing add and add_batch should give the correct total length."""
        idx = BruteForceIndex()
        idx.add(1, "first")
        idx.add_batch(np.array([2, 3], dtype=np.uint64), ["second", "third"])
        assert len(idx) == 3

    def test_clear_resets_len(self):
        """clear() should reset the index to length 0."""
        idx = _make_index((0, "a"), (1, "b"))
        idx.clear()
        assert len(idx) == 0

    def test_clear_query_returns_empty(self):
        """After clear(), queries should return []."""
        idx = _make_index((0, "a"))
        idx.clear()
        assert idx.query(0, k=5, threshold=10) == []

    def test_build_time_ns_returns_none(self):
        """build_time_ns must always return None for BruteForceIndex."""
        idx = BruteForceIndex()
        assert idx.build_time_ns() is None

    def test_hashes_dtype_is_uint64(self):
        """Internal _hashes array must have dtype uint64."""
        idx = BruteForceIndex()
        idx.add(42, "x")
        assert idx._hashes.dtype == np.uint64

    def test_add_batch_dtype_coercion(self):
        """add_batch should accept integer lists/arrays and store as uint64."""
        idx = BruteForceIndex()
        idx.add_batch(np.array([10, 20, 30], dtype=np.int64), ["a", "b", "c"])
        assert idx._hashes.dtype == np.uint64


# ---------------------------------------------------------------------------
# TestBruteForceIndexQuery
# ---------------------------------------------------------------------------

class TestBruteForceIndexQuery:
    """Tests for query semantics: exact match, threshold, k-limiting, tie-breaking."""

    def test_exact_match_distance_zero(self):
        """An exact hash match must be returned with distance 0."""
        base = 0xDEADBEEF_DEADBEEF
        idx = _make_index((base, "exact"))
        results = idx.query(base, k=5, threshold=0)
        assert len(results) == 1
        assert results[0] == ("exact", 0)

    def test_above_threshold_excluded(self):
        """Entries with distance > threshold should not appear in results."""
        base = 0
        far = _bit_flip(base, 11)   # distance 11 > threshold 10
        idx = _make_index((far, "far"))
        results = idx.query(base, k=10, threshold=10)
        assert results == []

    def test_at_threshold_included(self):
        """Entries at exactly the threshold should be included."""
        base = 0
        at_thresh = _bit_flip(base, 10)   # distance == 10
        idx = _make_index((at_thresh, "at10"))
        results = idx.query(base, k=10, threshold=10)
        assert len(results) == 1
        assert results[0][1] == 10

    def test_k_limits_results(self):
        """When more than k entries match, only k are returned."""
        base = 0
        idx = BruteForceIndex()
        for i in range(5):
            idx.add(_bit_flip(base, i), f"img{i}")
        results = idx.query(base, k=3, threshold=10)
        assert len(results) == 3

    def test_sorted_by_distance_ascending(self):
        """Results must be sorted by Hamming distance (ascending)."""
        base = 0
        idx = BruteForceIndex()
        # Add in reverse distance order
        for dist in [5, 2, 8, 1, 3]:
            idx.add(_bit_flip(base, dist), f"d{dist}")
        results = idx.query(base, k=10, threshold=64)
        distances = [r[1] for r in results]
        assert distances == sorted(distances)

    def test_tie_breaking_by_id_lexicographic(self):
        """When two entries have the same distance, sort by id lexicographically."""
        base = 0
        # Both have distance 1 from base
        h1 = _bit_flip(base, 1)   # flips bit 0 → distance 1
        # Create another distance-1 hash by flipping a different single bit
        h2 = base ^ (1 << 1)       # flips bit 1 → also distance 1
        idx = _make_index((h1, "zebra"), (h2, "apple"))
        results = idx.query(base, k=10, threshold=5)
        # Both have distance 1; "apple" < "zebra" lexicographically
        ids = [r[0] for r in results]
        assert ids == sorted(ids)

    def test_query_with_no_matches_in_threshold(self):
        """When nothing is within threshold, return []."""
        idx = _make_index((0xFFFF_FFFF_FFFF_FFFF, "far"))
        results = idx.query(0, k=10, threshold=5)
        assert results == []

    def test_large_index_query_correctness(self):
        """Index of 100 entries: query finds the correct nearest neighbour."""
        rng = np.random.default_rng(0)
        base = int(rng.integers(0, 2**63))
        idx = BruteForceIndex()
        expected_closest = None
        expected_dist = 999
        for i in range(100):
            h = int(rng.integers(0, 2**63))
            idx.add(h, f"img{i:03d}")
            d = hamming_distance(h, base)
            if d < expected_dist:
                expected_dist = d
                expected_closest = f"img{i:03d}"
        results = idx.query(base, k=1, threshold=64)
        assert len(results) == 1
        assert results[0][0] == expected_closest
        assert results[0][1] == expected_dist

    def test_hash_boundary_zero(self):
        """Hash value 0 should be stored and queried without error."""
        idx = _make_index((0, "zero_hash"))
        results = idx.query(0, k=10, threshold=0)
        assert results == [("zero_hash", 0)]

    def test_hash_boundary_max_uint64(self):
        """Hash value 2**64-1 (all bits set) should be handled correctly."""
        max_hash = (1 << 64) - 1
        idx = _make_index((max_hash, "max_hash"))
        results = idx.query(max_hash, k=10, threshold=0)
        assert results == [("max_hash", 0)]

    def test_query_returns_tuples(self):
        """Each result element should be a tuple (str, int)."""
        idx = _make_index((0, "img0"))
        results = idx.query(0, k=5, threshold=10)
        assert isinstance(results[0], tuple)
        img_id, dist = results[0]
        assert isinstance(img_id, str)
        assert isinstance(dist, int)

    def test_hamming_distances_vectorised_correctness(self):
        """Verify that the vectorised hamming_distances gives correct distances."""
        # Known pairs: 0 vs 0 → 0; 0 vs 1 → 1; 0 vs 3 → 2; 0 vs 7 → 3
        hashes = np.array([0, 1, 3, 7], dtype=np.uint64)
        idx = BruteForceIndex()
        idx.add_batch(hashes, ["d0", "d1", "d2", "d3"])
        results = idx.query(0, k=10, threshold=64)
        dist_map = {r[0]: r[1] for r in results}
        assert dist_map["d0"] == 0
        assert dist_map["d1"] == 1
        assert dist_map["d2"] == 2
        assert dist_map["d3"] == 3

    def test_realistic_phash_query(self, tiny_color_image):
        """Add 10 real pHash values and query finds the right image."""
        rng = np.random.default_rng(1)
        images = [
            rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            for _ in range(10)
        ]
        hashes = [phash(img) for img in images]
        idx = BruteForceIndex()
        for i, (h, img) in enumerate(zip(hashes, images)):
            idx.add(h, f"img{i}")
        # Query with the hash of image 0 — it should come back with distance 0
        results = idx.query(hashes[0], k=5, threshold=0)
        assert any(r[0] == "img0" and r[1] == 0 for r in results)


# ---------------------------------------------------------------------------
# TestBruteForceIndexPersistence
# ---------------------------------------------------------------------------

class TestBruteForceIndexPersistence:
    """Tests for save/load round-trip."""

    def test_save_load_roundtrip_len(self, tmp_path):
        """Loaded index should have the same length as the saved one."""
        idx = _make_index((0xAB, "a"), (0xCD, "b"), (0xEF, "c"))
        path = tmp_path / "index.npz"
        idx.save(path)
        loaded = BruteForceIndex.load(path)
        assert len(loaded) == 3

    def test_save_load_roundtrip_hashes(self, tmp_path):
        """Loaded hashes array must equal the original."""
        hashes = np.array([111, 222, 333], dtype=np.uint64)
        idx = BruteForceIndex()
        idx.add_batch(hashes, ["x", "y", "z"])
        path = tmp_path / "idx.npz"
        idx.save(path)
        loaded = BruteForceIndex.load(path)
        np.testing.assert_array_equal(loaded._hashes, hashes)

    def test_save_load_roundtrip_ids(self, tmp_path):
        """Loaded ids list must equal the original."""
        idx = _make_index((1, "alice"), (2, "bob"))
        path = tmp_path / "idx.npz"
        idx.save(path)
        loaded = BruteForceIndex.load(path)
        assert loaded._ids == ["alice", "bob"]

    def test_save_load_query_gives_same_results(self, tmp_path):
        """Query results should be identical before and after save/load."""
        base = 0
        idx = BruteForceIndex()
        for i in range(5):
            idx.add(_bit_flip(base, i), f"img{i}")
        query_before = idx.query(base, k=10, threshold=64)
        path = tmp_path / "idx.npz"
        idx.save(path)
        loaded = BruteForceIndex.load(path)
        query_after = loaded.query(base, k=10, threshold=64)
        assert query_before == query_after

    def test_save_creates_parent_dirs(self, tmp_path):
        """save() should create missing parent directories."""
        idx = _make_index((42, "x"))
        deep_path = tmp_path / "a" / "b" / "c" / "index.npz"
        idx.save(deep_path)
        assert Path(str(deep_path) + ".npz").exists() or deep_path.exists()

    def test_save_load_empty_index(self, tmp_path):
        """Saving and loading an empty index should produce an empty index."""
        idx = BruteForceIndex()
        path = tmp_path / "empty.npz"
        idx.save(path)
        loaded = BruteForceIndex.load(path)
        assert len(loaded) == 0
        assert loaded.query(0, k=5, threshold=10) == []


# ---------------------------------------------------------------------------
# TestBruteForceIndexEdgeCases
# ---------------------------------------------------------------------------

class TestBruteForceIndexEdgeCases:
    """Tests for unusual or boundary inputs."""

    def test_add_same_hash_twice(self):
        """Adding the same hash twice should create two separate entries."""
        idx = BruteForceIndex()
        idx.add(42, "first")
        idx.add(42, "second")
        assert len(idx) == 2

    def test_add_same_id_twice(self):
        """The index does not enforce unique ids — duplicates are allowed."""
        idx = BruteForceIndex()
        idx.add(1, "dup")
        idx.add(2, "dup")
        assert len(idx) == 2

    def test_query_k_zero_returns_empty(self):
        """k=0 should return an empty list even if matches exist."""
        idx = _make_index((0, "x"))
        results = idx.query(0, k=0, threshold=10)
        assert results == []

    def test_query_threshold_zero_exact_only(self):
        """threshold=0 returns only exact matches (distance == 0)."""
        base = 0x1234
        idx = _make_index((base, "exact"), (_bit_flip(base, 1), "off_by_one"))
        results = idx.query(base, k=10, threshold=0)
        assert len(results) == 1
        assert results[0][0] == "exact"

    def test_add_batch_preserves_order(self):
        """Entries added via add_batch retain their original order."""
        hashes = np.array([10, 20, 30], dtype=np.uint64)
        ids = ["first", "second", "third"]
        idx = BruteForceIndex()
        idx.add_batch(hashes, ids)
        assert idx._ids == ids

    def test_multiple_clears_safe(self):
        """Calling clear() multiple times should not raise."""
        idx = _make_index((1, "a"))
        idx.clear()
        idx.clear()
        assert len(idx) == 0

    def test_add_after_clear(self):
        """Index should be fully usable after a clear."""
        idx = _make_index((999, "old"))
        idx.clear()
        idx.add(123, "new")
        assert len(idx) == 1
        results = idx.query(123, k=5, threshold=0)
        assert results == [("new", 0)]

    def test_query_many_equal_distance(self):
        """When many entries share the same distance, k still limits results."""
        base = 0
        idx = BruteForceIndex()
        # 20 entries all at distance 1 (flip different single bits)
        for bit in range(20):
            idx.add(base ^ (1 << bit), f"bit{bit:02d}")
        results = idx.query(base, k=5, threshold=64)
        assert len(results) == 5
        # All results should have distance 1
        assert all(d == 1 for _, d in results)

    def test_int_hash_stored_as_uint64(self):
        """Python int hashes should be coerced to uint64 without truncation errors."""
        large_hash = (1 << 63) + 1  # > INT64_MAX but valid uint64
        idx = BruteForceIndex()
        idx.add(large_hash, "large")
        assert idx._hashes[0] == np.uint64(large_hash)

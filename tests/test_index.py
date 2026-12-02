"""
test_index.py — comprehensive tests for BruteForceIndex and LSHIndex.

Covers: basic CRUD, query semantics (k-limiting, threshold, tie-breaking),
band partitioning and bit-sampling modes, persistence (save/load round-trip),
edge cases, and correctness with known Hamming distances.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from pixeltwin.index import BruteForceIndex, LSHIndex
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


# ---------------------------------------------------------------------------
# LSHIndex Helpers
# ---------------------------------------------------------------------------

def _make_lsh_index(
    *pairs: tuple[int, str],
    num_bands: int = 8,
    bits_per_band: int = 8,
    seed: int | None = None,
) -> LSHIndex:
    """Return a built LSHIndex populated with the given (hash, id) pairs."""
    idx = LSHIndex(num_bands=num_bands, bits_per_band=bits_per_band, seed=seed)
    for h, iid in pairs:
        idx.add(h, iid)
    idx.build()
    return idx


# ---------------------------------------------------------------------------
# TestLSHIndexBasic
# ---------------------------------------------------------------------------

class TestLSHIndexBasic:
    """Tests for LSHIndex initialisation, validation, insertion, build, clear."""

    def test_empty_index_len(self):
        """A freshly created LSHIndex should have length 0."""
        idx = LSHIndex()
        assert len(idx) == 0

    def test_empty_index_query_returns_empty(self):
        """Querying an empty LSHIndex should return an empty list."""
        idx = LSHIndex()
        assert idx.query(12345, k=10, threshold=10) == []

    def test_config_properties(self):
        """num_bands, bits_per_band, and seed properties reflect constructor args."""
        idx = LSHIndex(num_bands=16, bits_per_band=6, seed=99)
        assert idx.num_bands == 16
        assert idx.bits_per_band == 6
        assert idx.seed == 99

    def test_invalid_num_bands_raises(self):
        """num_bands < 1 should raise ValueError."""
        with pytest.raises(ValueError, match="num_bands"):
            LSHIndex(num_bands=0, bits_per_band=8)

    @pytest.mark.parametrize("bits", [0, -1, 65])
    def test_invalid_bits_per_band_raises(self, bits):
        """bits_per_band outside [1, 64] should raise ValueError."""
        with pytest.raises(ValueError, match="bits_per_band"):
            LSHIndex(num_bands=4, bits_per_band=bits)

    def test_contiguous_overflow_raises_without_seed(self):
        """Contiguous bands exceeding 64 total bits must raise without a seed."""
        with pytest.raises(ValueError, match="<= 64"):
            LSHIndex(num_bands=9, bits_per_band=8, seed=None)

    def test_seed_allows_overlapping_bands(self):
        """Passing a seed allows num_bands * bits_per_band > 64."""
        idx = LSHIndex(num_bands=16, bits_per_band=8, seed=42)
        assert idx.num_bands == 16
        assert idx.bits_per_band == 8

    def test_add_and_add_batch(self):
        """add and add_batch should extend length accurately."""
        idx = LSHIndex()
        idx.add(1, "first")
        idx.add_batch(np.array([2, 3], dtype=np.uint64), ["second", "third"])
        assert len(idx) == 3

    def test_add_batch_empty_no_error(self):
        """add_batch with empty inputs should be a safe no-op."""
        idx = LSHIndex()
        idx.add_batch(np.array([], dtype=np.uint64), [])
        assert len(idx) == 0

    def test_add_batch_mismatched_lengths_raises(self):
        """add_batch should raise ValueError on length mismatch."""
        idx = LSHIndex()
        with pytest.raises(ValueError, match="same length"):
            idx.add_batch(np.array([1, 2], dtype=np.uint64), ["only_one"])

    def test_build_time_ns_lifecycle(self):
        """build_time_ns is None before build(), non-negative int after build()."""
        idx = LSHIndex()
        idx.add(0xABCD, "a")
        assert idx.build_time_ns() is None
        idx.build()
        bt = idx.build_time_ns()
        assert isinstance(bt, int)
        assert bt >= 0

    def test_clear_resets_state(self):
        """clear() should reset entries, build_time_ns, and candidate count."""
        idx = _make_lsh_index((0, "a"), (1, "b"))
        idx.query(0, k=5, threshold=5)
        idx.clear()
        assert len(idx) == 0
        assert idx.build_time_ns() is None
        assert idx.last_candidate_count == 0
        assert idx.query(0, k=5, threshold=5) == []


# ---------------------------------------------------------------------------
# TestLSHIndexQuery
# ---------------------------------------------------------------------------

class TestLSHIndexQuery:
    """Tests for LSHIndex retrieval, guarantees, tie-breaking, and bit-sampling."""

    def test_exact_match_after_explicit_build(self):
        """Exact match should be returned with distance 0."""
        base = 0xCAFEBABE_12345678
        idx = _make_lsh_index((base, "exact"))
        assert idx.query(base, k=5, threshold=0) == [("exact", 0)]

    def test_lazy_auto_build_on_query(self):
        """Querying without an explicit build() should build lazily and return results."""
        idx = LSHIndex()
        idx.add(42, "auto")
        assert idx.build_time_ns() is None
        results = idx.query(42, k=5, threshold=0)
        assert results == [("auto", 0)]
        assert idx.build_time_ns() is not None

    def test_add_after_build_triggers_rebuild(self):
        """Adding entries after build() should be reflected in subsequent queries."""
        idx = _make_lsh_index((100, "first"))
        assert idx.query(200, k=5, threshold=0) == []
        idx.add(200, "second")
        assert idx.query(200, k=5, threshold=0) == [("second", 0)]

    def test_pigeonhole_guarantee_8x8_bands(self):
        """With 8x8 contiguous bands, any hash at Hamming dist <= 7 must be recalled."""
        rng = np.random.default_rng(7)
        base = int(rng.integers(0, 2**63))
        idx = LSHIndex(num_bands=8, bits_per_band=8)

        expected_ids: set[str] = set()
        for trial in range(7):
            # Flip (trial + 1) distinct bits spread across different bands
            bit_positions = rng.choice(64, size=trial + 1, replace=False)
            h = base
            for pos in bit_positions:
                h ^= 1 << int(pos)
            iid = f"near_{trial}"
            idx.add(h, iid)
            expected_ids.add(iid)

        idx.build()
        results = idx.query(base, k=20, threshold=7)
        retrieved_ids = {iid for iid, _ in results}
        assert retrieved_ids == expected_ids

    def test_threshold_and_k_limit(self):
        """LSHIndex should honour both threshold exclusion and k limiting."""
        base = 0
        idx = LSHIndex(num_bands=8, bits_per_band=8)
        # Distance 0, 1, 2, 11 (all share at least 5 high bands with base=0)
        idx.add(base, "d0")
        idx.add(_bit_flip(base, 1), "d1")
        idx.add(_bit_flip(base, 2), "d2")
        idx.add(_bit_flip(base, 11), "d11")
        idx.build()

        results = idx.query(base, k=2, threshold=10)
        assert results == [("d0", 0), ("d1", 1)]

    def test_tie_breaking_by_id_lexicographic(self):
        """Ties at identical Hamming distance must be sorted lexicographically."""
        base = 0
        idx = _make_lsh_index((base ^ 1, "zebra"), (base ^ 2, "apple"))
        results = idx.query(base, k=10, threshold=5)
        assert results == [("apple", 1), ("zebra", 1)]

    def test_k_zero_returns_empty(self):
        """k=0 should return [] and scan zero candidates."""
        idx = _make_lsh_index((0, "x"))
        assert idx.query(0, k=0, threshold=10) == []
        assert idx.last_candidate_count == 0

    def test_bit_sampling_mode_deterministic_and_accurate(self):
        """Two seeded bit-sampled LSHIndex instances should yield identical results."""
        rng = np.random.default_rng(123)
        hashes = rng.integers(0, 2**64, size=100, dtype=np.uint64)
        ids = [f"img_{i:03d}" for i in range(100)]

        idx1 = LSHIndex(num_bands=16, bits_per_band=8, seed=42)
        idx2 = LSHIndex(num_bands=16, bits_per_band=8, seed=42)
        idx1.add_batch(hashes, ids)
        idx2.add_batch(hashes, ids)
        idx1.build()
        idx2.build()

        query_h = int(hashes[5]) ^ 0b101  # distance 2 from img_005
        res1 = idx1.query(query_h, k=5, threshold=5)
        res2 = idx2.query(query_h, k=5, threshold=5)
        assert res1 == res2
        assert any(iid == "img_005" and dist == 2 for iid, dist in res1)

    def test_candidate_reduction_on_random_hashes(self):
        """With 4x16 bands over 500 random hashes, candidate count should be << N."""
        rng = np.random.default_rng(999)
        hashes = rng.integers(0, 2**64, size=500, dtype=np.uint64)
        ids = [f"h_{i:03d}" for i in range(500)]
        idx = LSHIndex(num_bands=4, bits_per_band=16)
        idx.add_batch(hashes, ids)
        idx.build()

        idx.query(int(hashes[0]), k=10, threshold=10)
        assert 1 <= idx.last_candidate_count < 50

    def test_boundary_hashes_zero_and_max_uint64(self):
        """0 and 2**64-1 boundary hashes should be indexed and queried cleanly."""
        max_hash = (1 << 64) - 1
        idx = _make_lsh_index((0, "zero"), (max_hash, "max"))
        assert idx.query(0, k=5, threshold=0) == [("zero", 0)]
        assert idx.query(max_hash, k=5, threshold=0) == [("max", 0)]

    def test_parity_with_bruteforce_planted_duplicates(self):
        """LSHIndex (8x8) should match BruteForceIndex on planted near-duplicates (dist <= 6)."""
        rng = np.random.default_rng(2026)
        n_bg = 200
        hashes = rng.integers(0, 2**64, size=n_bg, dtype=np.uint64)
        ids = [f"bg_{i:03d}" for i in range(n_bg)]

        bf = BruteForceIndex()
        lsh = LSHIndex(num_bands=8, bits_per_band=8)
        bf.add_batch(hashes, ids)
        lsh.add_batch(hashes, ids)

        # Plant a distance-4 near-duplicate of hashes[10]
        target = int(hashes[10]) ^ 0b1111
        lsh.build()

        bf_res = bf.query(target, k=5, threshold=6)
        lsh_res = lsh.query(target, k=5, threshold=6)
        assert lsh_res == bf_res
        assert lsh_res[0] == ("bg_010", 4)


# ---------------------------------------------------------------------------
# TestLSHIndexPersistence
# ---------------------------------------------------------------------------

class TestLSHIndexPersistence:
    """Tests for LSHIndex save/load round-trip."""

    @pytest.mark.parametrize("seed", [None, 42])
    def test_save_load_roundtrip_preserves_config_and_queries(self, tmp_path, seed):
        """Loaded LSHIndex preserves config, entries, and query output."""
        rng = np.random.default_rng(11)
        hashes = rng.integers(0, 2**64, size=30, dtype=np.uint64)
        ids = [f"item_{i:02d}" for i in range(30)]

        idx = LSHIndex(num_bands=8, bits_per_band=8, seed=seed)
        idx.add_batch(hashes, ids)
        idx.build()

        query_h = int(hashes[3]) ^ 0b11
        before = idx.query(query_h, k=5, threshold=5)

        path = tmp_path / "nested" / "lsh_index.npz"
        idx.save(path)
        loaded = LSHIndex.load(path)

        assert len(loaded) == len(idx)
        assert loaded.num_bands == 8
        assert loaded.bits_per_band == 8
        assert loaded.seed == seed
        np.testing.assert_array_equal(loaded._hashes, hashes)
        assert loaded._ids == ids
        assert loaded.query(query_h, k=5, threshold=5) == before

    def test_save_load_empty_index(self, tmp_path):
        """Saving and loading an empty LSHIndex produces a valid empty index."""
        idx = LSHIndex(num_bands=4, bits_per_band=16)
        path = tmp_path / "empty_lsh.npz"
        idx.save(path)
        loaded = LSHIndex.load(path)
        assert len(loaded) == 0
        assert loaded.num_bands == 4
        assert loaded.bits_per_band == 16
        assert loaded.query(0, k=5, threshold=10) == []

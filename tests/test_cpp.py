"""
test_cpp.py — parity and integration tests for the C++17 core extension.

Always verifies pure-Python fallback exports.  When the compiled C++
extension (pixeltwin._core) is present, verifies exact parity against the
pure-Python Hamming distance, BruteForceIndex, and LSHIndex implementations.
"""

from __future__ import annotations

import numpy as np
import pytest

from pixeltwin.hashing import (
    HAS_CPP_CORE,
    hamming_distance,
    hamming_distance_py,
    hamming_distances,
    hamming_distances_py,
)
from pixeltwin.index import (
    BruteForceIndex,
    CppBruteForceIndex,
    CppLSHIndex,
    LSHIndex,
)

requires_cpp = pytest.mark.skipif(
    not HAS_CPP_CORE,
    reason="C++ extension (_core) is not compiled yet",
)


# ---------------------------------------------------------------------------
# Fallback & availability tests (always run)
# ---------------------------------------------------------------------------

class TestCppFallbackContract:
    """Verify fallback contract regardless of whether _core is compiled."""

    def test_has_cpp_core_is_bool(self):
        assert isinstance(HAS_CPP_CORE, bool)

    def test_py_hamming_exports_match_public_api(self):
        rng = np.random.default_rng(10)
        hashes = rng.integers(0, 2**64, size=50, dtype=np.uint64)
        q = int(hashes[0]) ^ 0xFF
        assert hamming_distance_py(int(hashes[0]), q) == hamming_distance(int(hashes[0]), q)
        np.testing.assert_array_equal(
            hamming_distances_py(hashes, q),
            hamming_distances(hashes, q),
        )

    @pytest.mark.skipif(HAS_CPP_CORE, reason="C++ extension is already compiled")
    def test_cpp_wrappers_raise_helpful_importerror_when_unbuilt(self):
        with pytest.raises(ImportError, match="build_ext.py"):
            CppBruteForceIndex()
        with pytest.raises(ImportError, match="build_ext.py"):
            CppLSHIndex()


# ---------------------------------------------------------------------------
# C++ Hamming distance parity
# ---------------------------------------------------------------------------

@requires_cpp
class TestCppHammingParity:
    """Verify C++ popcount Hamming distance matches pure Python."""

    @pytest.mark.parametrize(
        "a,b",
        [
            (0, 0),
            (0, (1 << 64) - 1),
            ((1 << 64) - 1, (1 << 64) - 1),
            (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
        ],
    )
    def test_scalar_parity_boundary_values(self, a, b):
        assert hamming_distance(a, b) == hamming_distance_py(a, b)

    def test_batch_parity_random_and_empty(self):
        empty = np.empty(0, dtype=np.uint64)
        np.testing.assert_array_equal(
            hamming_distances(empty, 42),
            hamming_distances_py(empty, 42),
        )

        rng = np.random.default_rng(77)
        hashes = rng.integers(0, 2**64, size=1000, dtype=np.uint64)
        q = int(rng.integers(0, 2**64))
        np.testing.assert_array_equal(
            hamming_distances(hashes, q),
            hamming_distances_py(hashes, q),
        )


# ---------------------------------------------------------------------------
# C++ BruteForceIndex parity
# ---------------------------------------------------------------------------

@requires_cpp
class TestCppBruteForceParity:
    """Verify CppBruteForceIndex matches Python BruteForceIndex."""

    def test_query_parity_k_threshold_and_tie_breaking(self):
        rng = np.random.default_rng(1234)
        hashes = rng.integers(0, 2**64, size=300, dtype=np.uint64)
        ids = [f"img_{i:04d}" for i in range(300)]

        py_idx = BruteForceIndex()
        cpp_idx = CppBruteForceIndex()
        py_idx.add_batch(hashes, ids)
        cpp_idx.add_batch(hashes, ids)

        # Add tied distance-1 entries to check lexicographical tie-breaking
        base = int(hashes[5])
        py_idx.add(base ^ 1, "tie_b")
        py_idx.add(base ^ 2, "tie_a")
        cpp_idx.add(base ^ 1, "tie_b")
        cpp_idx.add(base ^ 2, "tie_a")

        assert len(cpp_idx) == len(py_idx)
        assert cpp_idx.build_time_ns() is None
        assert cpp_idx.query(base, k=10, threshold=10) == py_idx.query(base, k=10, threshold=10)

    def test_save_load_and_clear(self, tmp_path):
        idx = CppBruteForceIndex()
        idx.add(0xDEAD_BEEF, "a")
        idx.add(0xDEAD_BEE0, "b")
        path = tmp_path / "cpp_bf.npz"
        idx.save(path)

        loaded = CppBruteForceIndex.load(path)
        assert len(loaded) == 2
        assert loaded.query(0xDEAD_BEEF, k=5, threshold=5) == idx.query(0xDEAD_BEEF, k=5, threshold=5)

        loaded.clear()
        assert len(loaded) == 0
        assert loaded.query(0xDEAD_BEEF, k=5, threshold=5) == []


# ---------------------------------------------------------------------------
# C++ LSHIndex parity
# ---------------------------------------------------------------------------

@requires_cpp
class TestCppLSHParity:
    """Verify CppLSHIndex behaviour, persistence, and parity with Python LSHIndex."""

    def test_contiguous_lsh_matches_python_lsh(self):
        rng = np.random.default_rng(2026)
        hashes = rng.integers(0, 2**64, size=500, dtype=np.uint64)
        ids = [f"item_{i:04d}" for i in range(500)]

        py_lsh = LSHIndex(num_bands=8, bits_per_band=8)
        cpp_lsh = CppLSHIndex(num_bands=8, bits_per_band=8)
        py_lsh.add_batch(hashes, ids)
        cpp_lsh.add_batch(hashes, ids)
        py_lsh.build()
        cpp_lsh.build()

        assert isinstance(cpp_lsh.build_time_ns(), int)
        assert cpp_lsh.build_time_ns() >= 0

        q = int(hashes[42]) ^ 0b101101  # distance 4
        assert cpp_lsh.query(q, k=10, threshold=10) == py_lsh.query(q, k=10, threshold=10)
        assert cpp_lsh.last_candidate_count == py_lsh.last_candidate_count

    def test_sampled_lsh_finds_planted_near_duplicates(self):
        rng = np.random.default_rng(99)
        hashes = rng.integers(0, 2**64, size=300, dtype=np.uint64)
        ids = [f"s_{i:04d}" for i in range(300)]

        idx = CppLSHIndex(num_bands=16, bits_per_band=8, seed=42)
        idx.add_batch(hashes, ids)
        # Lazy auto-build on first query
        q = int(hashes[7]) ^ 0b111
        res = idx.query(q, k=5, threshold=5)
        assert any(iid == "s_0007" and dist == 3 for iid, dist in res)
        assert idx.build_time_ns() is not None

    def test_save_load_and_clear(self, tmp_path):
        rng = np.random.default_rng(55)
        hashes = rng.integers(0, 2**64, size=50, dtype=np.uint64)
        ids = [f"p_{i:02d}" for i in range(50)]

        idx = CppLSHIndex(num_bands=8, bits_per_band=8, seed=7)
        idx.add_batch(hashes, ids)
        idx.build()
        q = int(hashes[1]) ^ 1
        expected = idx.query(q, k=5, threshold=5)

        path = tmp_path / "cpp_lsh.npz"
        idx.save(path)
        loaded = CppLSHIndex.load(path)
        assert len(loaded) == 50
        assert loaded.num_bands == 8
        assert loaded.bits_per_band == 8
        assert loaded.seed == 7
        assert loaded.query(q, k=5, threshold=5) == expected

        loaded.clear()
        assert len(loaded) == 0
        assert loaded.build_time_ns() is None

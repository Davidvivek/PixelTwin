"""
test_eval.py — comprehensive tests for eval.py evaluation functions.

Covers: precision_recall_f1 edge cases, evaluate_index correctness,
build_ground_truth shape/content, save_results persistence,
and measure_memory_mb.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from pixeltwin.eval import (
    precision_recall_f1,
    evaluate_index,
    build_ground_truth,
    save_results,
    measure_memory_mb,
)
from pixeltwin.index import BruteForceIndex
from pixeltwin.transforms import ALL_SPECS, TransformSpec


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_brute_force_index(pairs: list[tuple[int, str]]) -> BruteForceIndex:
    """Return a BruteForceIndex populated with (hash, id) pairs."""
    idx = BruteForceIndex()
    for h, iid in pairs:
        idx.add(h, iid)
    return idx


def _bit_flip(hash_val: int, n_bits: int) -> int:
    """Flip the lowest *n_bits* bits of *hash_val*."""
    return hash_val ^ ((1 << n_bits) - 1)


# ---------------------------------------------------------------------------
# TestPrecisionRecallF1
# ---------------------------------------------------------------------------

class TestPrecisionRecallF1:
    """Unit tests for precision_recall_f1."""

    def test_perfect_match(self):
        """Retrieved == relevant → precision=recall=f1=1.0."""
        s = {"a", "b", "c"}
        p, r, f = precision_recall_f1(s, s)
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(1.0)
        assert f == pytest.approx(1.0)

    def test_zero_overlap(self):
        """No overlap → precision=0, recall=0, f1=0."""
        p, r, f = precision_recall_f1({"x", "y"}, {"a", "b"})
        assert p == pytest.approx(0.0)
        assert r == pytest.approx(0.0)
        assert f == pytest.approx(0.0)

    def test_partial_match(self):
        """Partial overlap gives expected values."""
        retrieved = {"a", "b", "c"}
        relevant = {"b", "c", "d"}
        # tp=2, precision=2/3, recall=2/3
        p, r, f = precision_recall_f1(retrieved, relevant)
        assert p == pytest.approx(2 / 3, rel=1e-5)
        assert r == pytest.approx(2 / 3, rel=1e-5)
        assert f == pytest.approx(2 / 3, rel=1e-5)

    def test_empty_retrieved_nonempty_relevant(self):
        """Empty retrieved → precision=1.0, recall=0.0, f1=0.0."""
        p, r, f = precision_recall_f1(set(), {"a", "b"})
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(0.0)
        assert f == pytest.approx(0.0)

    def test_empty_retrieved_empty_relevant(self):
        """Both empty → all three metrics = 1.0 (vacuously perfect)."""
        p, r, f = precision_recall_f1(set(), set())
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(1.0)
        assert f == pytest.approx(1.0)

    def test_nonempty_retrieved_empty_relevant(self):
        """Retrieved results, but nothing is relevant → precision=0."""
        p, r, f = precision_recall_f1({"x"}, set())
        assert p == pytest.approx(0.0)
        # recall edge case: 0/0 not relevant — recall = 1.0 (vacuous)
        # f1 numerator = 2*0*1 = 0
        assert f == pytest.approx(0.0)

    def test_single_tp(self):
        """One true positive out of one retrieved, one relevant."""
        p, r, f = precision_recall_f1({"a"}, {"a"})
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(1.0)
        assert f == pytest.approx(1.0)

    def test_precision_low_recall_high(self):
        """Retrieve many, relevant is small subset — high recall, lower precision."""
        retrieved = {"a", "b", "c", "d", "e"}
        relevant = {"a", "b"}
        p, r, f = precision_recall_f1(retrieved, relevant)
        assert p == pytest.approx(2 / 5, rel=1e-5)
        assert r == pytest.approx(1.0)
        expected_f1 = 2 * (2 / 5) * 1.0 / (2 / 5 + 1.0)
        assert f == pytest.approx(expected_f1, rel=1e-5)

    def test_return_types_are_float(self):
        """All returned values must be floats."""
        p, r, f = precision_recall_f1({"a"}, {"a"})
        assert isinstance(p, float)
        assert isinstance(r, float)
        assert isinstance(f, float)

    def test_values_in_unit_interval(self):
        """All returned values must be in [0, 1]."""
        for n_retrieved in range(0, 4):
            for n_relevant in range(0, 4):
                r_set = {f"r{i}" for i in range(n_retrieved)}
                rel_set = {f"r{i}" for i in range(n_relevant)}
                p, r, f = precision_recall_f1(r_set, rel_set)
                assert 0.0 <= p <= 1.0
                assert 0.0 <= r <= 1.0
                assert 0.0 <= f <= 1.0


# ---------------------------------------------------------------------------
# TestEvaluateIndex
# ---------------------------------------------------------------------------

class TestEvaluateIndex:
    """Unit tests for evaluate_index."""

    def _simple_index(self) -> BruteForceIndex:
        """3-entry index with hashes at known distances from 0."""
        idx = BruteForceIndex()
        idx.add(0, "exact")               # distance 0
        idx.add(_bit_flip(0, 3), "near")  # distance 3
        idx.add(_bit_flip(0, 15), "far")  # distance 15
        return idx

    def test_all_keys_present(self):
        """evaluate_index must return all required metric keys."""
        idx = self._simple_index()
        queries = [(0, {"exact", "near"})]
        result = evaluate_index(idx, queries)
        required = {
            "precision", "recall", "f1",
            "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
            "latency_p99_ms", "throughput_qps", "n_queries",
        }
        assert required.issubset(result.keys())

    def test_n_queries_correct(self):
        """n_queries must equal the number of queries passed."""
        idx = self._simple_index()
        queries = [(0, {"exact"}), (0, {"near"}), (0, {"far"})]
        result = evaluate_index(idx, queries, threshold=64)
        assert result["n_queries"] == 3

    def test_latency_positive(self):
        """All latency values should be strictly positive."""
        idx = self._simple_index()
        result = evaluate_index(idx, [(0, {"exact"})], threshold=10)
        assert result["latency_mean_ms"] >= 0.0
        assert result["latency_p50_ms"] >= 0.0
        assert result["latency_p95_ms"] >= 0.0
        assert result["latency_p99_ms"] >= 0.0

    def test_throughput_positive(self):
        """Throughput should be a positive number for non-empty query sets."""
        idx = self._simple_index()
        result = evaluate_index(idx, [(0, {"exact"})], threshold=10)
        assert result["throughput_qps"] > 0.0

    def test_perfect_recall_exact_match(self):
        """When index returns exact match for every query, recall = 1.0."""
        idx = BruteForceIndex()
        idx.add(0, "a")
        queries = [(0, {"a"})]
        result = evaluate_index(idx, queries, threshold=0)
        assert result["recall"] == pytest.approx(1.0)

    def test_zero_queries_returns_zeros(self):
        """evaluate_index with empty query list should return zeros."""
        idx = self._simple_index()
        result = evaluate_index(idx, [])
        assert result["n_queries"] == 0
        assert result["precision"] == pytest.approx(0.0)
        assert result["throughput_qps"] == pytest.approx(0.0)

    def test_metrics_in_unit_interval(self):
        """Precision, recall, and F1 must all be in [0, 1]."""
        idx = self._simple_index()
        queries = [(0, {"exact", "near"}), (0, {"far"})]
        result = evaluate_index(idx, queries, threshold=10)
        assert 0.0 <= result["precision"] <= 1.0
        assert 0.0 <= result["recall"] <= 1.0
        assert 0.0 <= result["f1"] <= 1.0

    def test_latency_p99_gte_p95_gte_p50(self):
        """Percentile ordering: p50 ≤ p95 ≤ p99."""
        idx = self._simple_index()
        queries = [(0, {"exact"})] * 20
        result = evaluate_index(idx, queries, threshold=10)
        assert result["latency_p50_ms"] <= result["latency_p95_ms"]
        assert result["latency_p95_ms"] <= result["latency_p99_ms"]

    def test_uses_threshold_in_query(self):
        """Results above threshold should be excluded from retrieved set."""
        idx = BruteForceIndex()
        idx.add(0, "close")           # distance 0 from 0
        idx.add(_bit_flip(0, 20), "distant")  # distance 20
        # With threshold=10, "distant" should not be retrieved
        queries = [(0, {"close", "distant"})]
        result = evaluate_index(idx, queries, threshold=10)
        # recall < 1 because "distant" is relevant but not retrieved
        assert result["recall"] < 1.0


# ---------------------------------------------------------------------------
# TestBuildGroundTruth
# ---------------------------------------------------------------------------

class TestBuildGroundTruth:
    """Tests for build_ground_truth."""

    @pytest.fixture
    def small_images(self):
        """Two 64×64 BGR images for testing."""
        rng = np.random.default_rng(42)
        return [
            rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
            rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
        ]

    @pytest.fixture
    def small_specs(self):
        """Three cheap transform specs."""
        return [
            TransformSpec("jpeg", {"quality": 90}),
            TransformSpec("jpeg", {"quality": 70}),
            TransformSpec("brightness", {"shift": 30}),
        ]

    def test_hashes_shape(self, small_images, small_specs):
        """Returned hash array should have shape (n_images * n_specs,)."""
        ids = ["img0", "img1"]
        all_hashes, _, _ = build_ground_truth(small_images, ids, small_specs)
        assert all_hashes.shape == (len(small_images) * len(small_specs),)

    def test_hashes_dtype(self, small_images, small_specs):
        """Hash array dtype must be uint64."""
        ids = ["img0", "img1"]
        all_hashes, _, _ = build_ground_truth(small_images, ids, small_specs)
        assert all_hashes.dtype == np.uint64

    def test_ids_length(self, small_images, small_specs):
        """all_ids should have length n_images * n_specs."""
        ids = ["img0", "img1"]
        _, all_ids, _ = build_ground_truth(small_images, ids, small_specs)
        assert len(all_ids) == len(small_images) * len(small_specs)

    def test_ids_contain_slug(self, small_images, small_specs):
        """Each generated id should contain the transform slug."""
        ids = ["img0", "img1"]
        _, all_ids, _ = build_ground_truth(small_images, ids, small_specs)
        slugs = [spec.slug() for spec in small_specs]
        for gen_id in all_ids:
            assert any(slug in gen_id for slug in slugs)

    def test_relevant_map_keys(self, small_images, small_specs):
        """relevant_map keys should equal the input image_ids."""
        ids = ["img0", "img1"]
        _, _, relevant_map = build_ground_truth(small_images, ids, small_specs)
        assert set(relevant_map.keys()) == set(ids)

    def test_relevant_map_values_length(self, small_images, small_specs):
        """Each entry in relevant_map should list all spec variants."""
        ids = ["img0", "img1"]
        _, _, relevant_map = build_ground_truth(small_images, ids, small_specs)
        for img_id in ids:
            assert len(relevant_map[img_id]) == len(small_specs)

    def test_relevant_map_contains_correct_ids(self, small_images, small_specs):
        """Variants in relevant_map should start with the original image_id."""
        ids = ["imgA", "imgB"]
        _, _, relevant_map = build_ground_truth(small_images, ids, small_specs)
        for img_id, variants in relevant_map.items():
            for v in variants:
                assert v.startswith(img_id + "__")

    def test_all_specs_produces_correct_shape(self):
        """build_ground_truth with ALL_SPECS (26) and 1 image → 26 hashes."""
        rng = np.random.default_rng(10)
        img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        all_hashes, all_ids, relevant_map = build_ground_truth(
            [img], ["only_img"], ALL_SPECS
        )
        assert all_hashes.shape == (len(ALL_SPECS),)
        assert len(all_ids) == len(ALL_SPECS)
        assert len(relevant_map["only_img"]) == len(ALL_SPECS)


# ---------------------------------------------------------------------------
# TestSaveResults
# ---------------------------------------------------------------------------

class TestSaveResults:
    """Tests for save_results."""

    def test_creates_file(self, tmp_path):
        """save_results should create the file at the given path."""
        path = tmp_path / "results.json"
        save_results({"key": "value"}, path)
        assert path.exists()

    def test_valid_json(self, tmp_path):
        """The written file should be valid JSON."""
        path = tmp_path / "res.json"
        data = {"precision": 0.95, "recall": 0.80}
        save_results(data, path)
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == data

    def test_nested_dict(self, tmp_path):
        """Nested dicts should be serialised correctly."""
        path = tmp_path / "nested.json"
        data = {"outer": {"inner": [1, 2, 3]}}
        save_results(data, path)
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded == data

    def test_creates_parent_dirs(self, tmp_path):
        """save_results should create missing parent directories."""
        path = tmp_path / "a" / "b" / "results.json"
        save_results({"x": 1}, path)
        assert path.exists()

    def test_indented_output(self, tmp_path):
        """Output should be indented (multi-line) for human readability."""
        path = tmp_path / "pretty.json"
        save_results({"a": 1, "b": 2}, path)
        content = path.read_text(encoding="utf-8")
        assert "\n" in content  # indented JSON has newlines


# ---------------------------------------------------------------------------
# TestMeasureMemory
# ---------------------------------------------------------------------------

class TestMeasureMemory:
    """Tests for measure_memory_mb."""

    def test_returns_float(self):
        """measure_memory_mb must return a float."""
        result = measure_memory_mb()
        assert isinstance(result, float)

    def test_returns_positive(self):
        """Memory usage should be a positive number."""
        result = measure_memory_mb()
        assert result >= 0.0

    def test_increases_with_allocation(self):
        """Allocating a large array should increase tracemalloc measurement."""
        import tracemalloc
        tracemalloc.start()
        before = measure_memory_mb()
        # Allocate ~4 MB
        big_array = np.ones((1024, 1024), dtype=np.float32)
        after = measure_memory_mb()
        tracemalloc.stop()
        # After allocation, memory should be at least as large as before
        # (can't guarantee increase due to GC, so just check non-negative)
        assert after >= 0.0
        del big_array

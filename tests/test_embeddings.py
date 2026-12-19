"""
test_embeddings.py — unit tests for ResNet-50 embeddings and cosine index (embeddings.py).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from pixeltwin.embeddings import (
    EMBEDDING_DIM,
    CosineEmbeddingIndex,
    ResNet50Embedder,
    cosine_similarity,
    l2_normalize,
    load_embeddings,
    preprocess_image_bgr,
    save_embeddings,
)


class _StubBackbone(nn.Module):
    """Deterministic lightweight backbone mapping (B, 3, 224, 224) -> (B, D)."""

    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.calls = 0
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(3, out_dim, bias=False)
        with torch.no_grad():
            weight = torch.arange(out_dim * 3, dtype=torch.float32).reshape(out_dim, 3) + 1.0
            self.proj.weight.copy_(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        pooled = self.pool(x).flatten(1)
        return self.proj(pooled)


# ---------------------------------------------------------------------------
# Vector math
# ---------------------------------------------------------------------------


class TestVectorMath:
    """Tests for l2_normalize and cosine_similarity."""

    def test_l2_normalize_1d_and_2d(self):
        v = np.array([3.0, 4.0], dtype=np.float32)
        normed = l2_normalize(v)
        assert normed.dtype == np.float32
        assert np.allclose(normed, [0.6, 0.8], atol=1e-6)

        mat = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
        norm_mat = l2_normalize(mat, axis=1)
        assert norm_mat.dtype == np.float32
        assert np.isclose(np.linalg.norm(norm_mat[0]), 1.0, atol=1e-6)
        assert np.allclose(norm_mat[1], [0.0, 0.0])
        assert np.isclose(np.linalg.norm(norm_mat[2]), 1.0, atol=1e-6)

    def test_l2_normalize_empty(self):
        empty = np.empty((0, 8), dtype=np.float32)
        out = l2_normalize(empty, axis=1)
        assert out.shape == (0, 8)
        assert out.dtype == np.float32

    def test_cosine_similarity_cases(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([2.0, 4.0, 6.0], dtype=np.float32)
        orth = np.array([0.0, 3.0, -2.0], dtype=np.float32)
        zero = np.zeros(3, dtype=np.float32)

        assert np.isclose(cosine_similarity(a, b), 1.0, atol=1e-6)
        assert np.isclose(cosine_similarity(a, -a), -1.0, atol=1e-6)
        assert np.isclose(cosine_similarity(a, orth), 0.0, atol=1e-6)
        assert cosine_similarity(a, zero) == 0.0

    def test_cosine_similarity_validation(self):
        with pytest.raises(ValueError):
            cosine_similarity(np.ones(3), np.ones(4))
        with pytest.raises(ValueError):
            cosine_similarity(np.empty(0), np.empty(0))


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


class TestPreprocessing:
    """Tests for preprocess_image_bgr."""

    def test_accepts_gray_bgr_bgra_and_single_channel(self, tiny_color_image):
        gray = cv2.cvtColor(tiny_color_image, cv2.COLOR_BGR2GRAY)
        bgra = cv2.cvtColor(tiny_color_image, cv2.COLOR_BGR2BGRA)
        single = gray[:, :, np.newaxis]

        t_bgr = preprocess_image_bgr(tiny_color_image)
        t_bgra = preprocess_image_bgr(bgra)
        t_gray = preprocess_image_bgr(gray)
        t_single = preprocess_image_bgr(single)

        for tensor in (t_bgr, t_bgra, t_gray, t_single):
            assert tensor.shape == (3, 224, 224)
            assert tensor.dtype == np.float32
        assert np.allclose(t_bgr, t_bgra)
        assert np.allclose(t_gray, t_single)

    def test_handles_rectangular_images(self):
        wide = np.full((120, 320, 3), 100, dtype=np.uint8)
        tall = np.full((320, 120, 3), 100, dtype=np.uint8)
        assert preprocess_image_bgr(wide).shape == (3, 224, 224)
        assert preprocess_image_bgr(tall).shape == (3, 224, 224)

    @pytest.mark.parametrize(
        "bad_img",
        [
            "not_an_array",
            np.zeros((64, 64, 3), dtype=np.float32),
            np.zeros((64,), dtype=np.uint8),
            np.zeros((1, 64, 64, 3), dtype=np.uint8),
            np.zeros((0, 64, 3), dtype=np.uint8),
            np.zeros((64, 64, 2), dtype=np.uint8),
        ],
    )
    def test_invalid_images_raise_value_error(self, bad_img):
        with pytest.raises(ValueError):
            preprocess_image_bgr(bad_img)  # type: ignore[arg-type]

    def test_invalid_crop_or_resize_raises_value_error(self, tiny_color_image):
        with pytest.raises(ValueError):
            preprocess_image_bgr(tiny_color_image, crop_size=0)
        with pytest.raises(ValueError):
            preprocess_image_bgr(tiny_color_image, resize_size=128, crop_size=224)


# ---------------------------------------------------------------------------
# Embedding cache persistence
# ---------------------------------------------------------------------------


class TestEmbeddingCachePersistence:
    """Tests for save_embeddings and load_embeddings."""

    def test_save_and_load_with_and_without_ids(self, tmp_path):
        emb = np.arange(24, dtype=np.float32).reshape(3, 8)
        ids = ["img_0", "img_1", "img_2"]

        p_with_ids = save_embeddings(tmp_path / "feats", emb, ids=ids)
        assert p_with_ids.suffix == ".npy"
        loaded_emb, loaded_ids = load_embeddings(tmp_path / "feats")
        assert np.allclose(loaded_emb, emb)
        assert loaded_ids == ids

        p_no_ids = save_embeddings(tmp_path / "no_ids.npy", emb)
        loaded_emb2, loaded_ids2 = load_embeddings(p_no_ids)
        assert np.allclose(loaded_emb2, emb)
        assert loaded_ids2 is None

    def test_save_embeddings_validation(self, tmp_path):
        with pytest.raises(ValueError):
            save_embeddings(tmp_path / "bad.npy", np.ones(8, dtype=np.float32))
        with pytest.raises(ValueError):
            save_embeddings(
                tmp_path / "bad2.npy",
                np.ones((2, 8), dtype=np.float32),
                ids=["only_one"],
            )


# ---------------------------------------------------------------------------
# ResNet50Embedder
# ---------------------------------------------------------------------------


class TestResNet50Embedder:
    """Tests for ResNet50Embedder extraction, batching, and caching."""

    def test_extract_single_and_batch_determinism(self, tiny_color_image, tiny_gray_image):
        backbone = _StubBackbone(out_dim=16)
        embedder = ResNet50Embedder(
            pretrained=False,
            device="cpu",
            model=backbone,
            embedding_dim=16,
        )

        vec1 = embedder.extract(tiny_color_image)
        vec2 = embedder.extract(tiny_color_image)
        assert vec1.shape == (16,)
        assert vec1.dtype == np.float32
        assert np.isclose(np.linalg.norm(vec1), 1.0, atol=1e-5)
        assert np.allclose(vec1, vec2)

        batch = embedder.extract_batch(
            [tiny_color_image, tiny_gray_image],
            batch_size=1,
            normalize=True,
        )
        assert batch.shape == (2, 16)
        assert np.allclose(batch[0], vec1, atol=1e-6)
        assert np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5)

        unnorm = embedder.extract(tiny_color_image, normalize=False)
        assert not np.isclose(np.linalg.norm(unnorm), 1.0, atol=1e-3)

    def test_extract_batch_empty(self):
        backbone = _StubBackbone(out_dim=16)
        embedder = ResNet50Embedder(
            pretrained=False,
            device="cpu",
            model=backbone,
            embedding_dim=16,
        )
        empty = embedder.extract_batch([])
        assert empty.shape == (0, 16)
        assert empty.dtype == np.float32
        assert backbone.calls == 0

    def test_extract_or_load_cache_avoids_recomputation(self, tmp_path, tiny_color_image):
        backbone = _StubBackbone(out_dim=16)
        embedder = ResNet50Embedder(
            pretrained=False,
            device="cpu",
            model=backbone,
            embedding_dim=16,
        )
        imgs = [tiny_color_image, cv2.bitwise_not(tiny_color_image)]
        ids = ["a", "b"]
        cache_path = tmp_path / "resnet_cache.npy"

        feats1, ids1 = embedder.extract_or_load_cache(
            imgs, cache_path, ids=ids, batch_size=2
        )
        assert backbone.calls == 1
        assert ids1 == ids
        assert cache_path.exists()

        # Second call loads from .npy without invoking model
        feats2, ids2 = embedder.extract_or_load_cache(imgs, cache_path, ids=ids)
        assert backbone.calls == 1
        assert np.allclose(feats1, feats2)
        assert ids2 == ids

        # force=True recomputes
        feats3, _ = embedder.extract_or_load_cache(
            imgs, cache_path, ids=ids, force=True
        )
        assert backbone.calls == 2
        assert np.allclose(feats1, feats3)

    def test_validation_errors(self, tiny_color_image):
        with pytest.raises(ValueError):
            ResNet50Embedder(pretrained=False, device="cpu", embedding_dim=0)

        backbone = _StubBackbone(out_dim=16)
        embedder = ResNet50Embedder(
            pretrained=False,
            device="cpu",
            model=backbone,
            embedding_dim=32,
        )
        with pytest.raises(ValueError):
            embedder.extract(tiny_color_image)

        with pytest.raises(ValueError):
            embedder.extract_batch([tiny_color_image], batch_size=0)

    def test_resnet50_architecture_unpretrained_smoke(self, tiny_color_image):
        embedder = ResNet50Embedder(pretrained=False, device="cpu")
        vec = embedder.extract(tiny_color_image)
        assert vec.shape == (EMBEDDING_DIM,)
        assert vec.dtype == np.float32
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# CosineEmbeddingIndex
# ---------------------------------------------------------------------------


class TestCosineEmbeddingIndex:
    """Tests for CosineEmbeddingIndex insertion, querying, and persistence."""

    def test_empty_index_behaviour(self):
        idx = CosineEmbeddingIndex()
        assert len(idx) == 0
        assert idx.dim is None
        assert idx.build_time_ns() is None
        assert idx.query(np.ones(4, dtype=np.float32)) == []

    def test_add_query_ranking_and_tie_breaking(self):
        idx = CosineEmbeddingIndex()
        idx.add(np.array([1.0, 0.0, 0.0], dtype=np.float32), "zebra")
        idx.add(np.array([1.0, 0.0, 0.0], dtype=np.float32), "apple")
        idx.add(np.array([0.8, 0.6, 0.0], dtype=np.float32), "near")
        idx.add(np.array([0.0, 1.0, 0.0], dtype=np.float32), "orth")
        idx.add(np.array([-1.0, 0.0, 0.0], dtype=np.float32), "opp")
        assert len(idx) == 5
        assert idx.dim == 3

        res = idx.query(np.array([2.0, 0.0, 0.0], dtype=np.float32), k=4, threshold=0.5)
        assert [item[0] for item in res] == ["apple", "zebra", "near"]
        assert np.isclose(res[0][1], 1.0, atol=1e-6)
        assert np.isclose(res[2][1], 0.8, atol=1e-6)

        assert idx.query(np.array([1.0, 0.0, 0.0]), k=0) == []
        assert idx.query(np.zeros(3, dtype=np.float32)) == []

    def test_add_batch_and_clear(self):
        idx = CosineEmbeddingIndex(dim=4)
        mat = np.eye(4, dtype=np.float32) * 5.0
        ids = ["e0", "e1", "e2", "e3"]
        idx.add_batch(mat, ids)
        assert len(idx) == 4

        res = idx.query(np.array([0.0, 1.0, 0.0, 0.0]), k=2, threshold=0.9)
        assert len(res) == 1
        assert res[0][0] == "e1"
        assert np.isclose(res[0][1], 1.0, atol=1e-6)

        idx.clear()
        assert len(idx) == 0
        assert idx.dim == 4

    def test_save_and_load_round_trip(self, tmp_path):
        idx = CosineEmbeddingIndex()
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(10, 16)).astype(np.float32)
        ids = [f"item_{i:02d}" for i in range(10)]
        idx.add_batch(vecs, ids)

        save_path = tmp_path / "cos_index.npz"
        idx.save(save_path)
        loaded = CosineEmbeddingIndex.load(save_path)

        assert len(loaded) == len(idx)
        assert loaded.dim == idx.dim
        q = vecs[3]
        assert loaded.query(q, k=5, threshold=-1.0) == idx.query(q, k=5, threshold=-1.0)

        # Also works without explicit .npz suffix
        idx.save(tmp_path / "cos_stem")
        loaded2 = CosineEmbeddingIndex.load(tmp_path / "cos_stem")
        assert loaded2.query(q, k=3, threshold=-1.0) == idx.query(q, k=3, threshold=-1.0)

    def test_validation_errors(self):
        with pytest.raises(ValueError):
            CosineEmbeddingIndex(dim=0)

        idx = CosineEmbeddingIndex(dim=4)
        with pytest.raises(ValueError):
            idx.add(np.ones((2, 4), dtype=np.float32), "bad_ndim")
        with pytest.raises(ValueError):
            idx.add(np.ones(3, dtype=np.float32), "bad_dim")
        with pytest.raises(ValueError):
            idx.add_batch(np.ones((2, 4), dtype=np.float32), ["only_one"])
        with pytest.raises(ValueError):
            idx.add_batch(np.ones(4, dtype=np.float32), ["a"])
        with pytest.raises(ValueError):
            idx.add_batch(np.ones((1, 5), dtype=np.float32), ["a"])

        idx.add(np.ones(4, dtype=np.float32), "ok")
        with pytest.raises(ValueError):
            idx.query(np.ones(5, dtype=np.float32))

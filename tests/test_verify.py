"""
test_verify.py — unit tests for ORB + RANSAC geometric verification (verify.py).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from pixeltwin.transforms import (
    adjust_brightness,
    adjust_contrast,
    center_crop,
    jpeg_compress,
    resize_image,
    rotate_image,
)
from pixeltwin.verify import (
    VerificationResult,
    extract_orb_features,
    is_geometric_match,
    match_descriptors,
    verify_candidates,
    verify_pair,
)


def _make_textured_image(seed: int = 42, size: int = 256) -> np.ndarray:
    """Create a deterministic BGR image rich in corner/edge features for ORB."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    # Draw varied geometric primitives so ORB finds distinct local patches
    for _ in range(90):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        radius = int(rng.integers(6, 22))
        color = tuple(int(c) for c in rng.integers(30, 255, size=3))
        cv2.circle(img, (cx, cy), radius, color, -1)
    for _ in range(40):
        x1, y1 = int(rng.integers(10, size - 30)), int(rng.integers(10, size - 30))
        x2 = int(min(size - 5, x1 + rng.integers(12, 40)))
        y2 = int(min(size - 5, y1 + rng.integers(12, 40)))
        color = tuple(int(c) for c in rng.integers(30, 255, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    return img


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


class TestOrbExtraction:
    """Tests for extract_orb_features and input validation."""

    def test_extracts_keypoints_and_uint8_descriptors(self):
        img = _make_textured_image(seed=1)
        kps, desc = extract_orb_features(img, n_features=300)
        assert len(kps) > 50
        assert desc is not None
        assert desc.dtype == np.uint8
        assert desc.shape == (len(kps), 32)

    def test_accepts_grayscale_bgra_and_single_channel(self):
        bgr = _make_textured_image(seed=2)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        single = gray[:, :, np.newaxis]

        kps_bgr, _ = extract_orb_features(bgr)
        kps_gray, _ = extract_orb_features(gray)
        kps_bgra, _ = extract_orb_features(bgra)
        kps_single, _ = extract_orb_features(single)

        assert len(kps_gray) == len(kps_bgr)
        assert len(kps_bgra) == len(kps_bgr)
        assert len(kps_single) == len(kps_bgr)

    def test_blank_image_returns_empty_features(self):
        blank = np.full((128, 128, 3), 128, dtype=np.uint8)
        kps, desc = extract_orb_features(blank)
        assert kps == ()
        assert desc is None

    @pytest.mark.parametrize(
        "bad_img",
        [
            "not_an_array",
            np.zeros((64, 64), dtype=np.float32),
            np.zeros((64,), dtype=np.uint8),
            np.zeros((1, 64, 64, 3), dtype=np.uint8),
            np.zeros((0, 64, 3), dtype=np.uint8),
            np.zeros((64, 64, 2), dtype=np.uint8),
        ],
    )
    def test_invalid_image_raises_value_error(self, bad_img):
        with pytest.raises(ValueError):
            extract_orb_features(bad_img)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_features": 0},
            {"edge_threshold": 0},
            {"patch_size": 1},
        ],
    )
    def test_invalid_orb_params_raise_value_error(self, kwargs):
        img = _make_textured_image(seed=3)
        with pytest.raises(ValueError):
            extract_orb_features(img, **kwargs)


# ---------------------------------------------------------------------------
# Descriptor matching
# ---------------------------------------------------------------------------


class TestDescriptorMatching:
    """Tests for match_descriptors and Lowe's ratio test."""

    def test_none_or_insufficient_descriptors_return_empty(self):
        img = _make_textured_image(seed=4)
        _, desc = extract_orb_features(img)
        assert desc is not None

        assert match_descriptors(None, desc) == []
        assert match_descriptors(desc, None) == []
        assert match_descriptors(desc[:0], desc) == []
        assert match_descriptors(desc, desc[:1]) == []

    def test_invalid_ratio_thresh_raises(self):
        img = _make_textured_image(seed=5)
        _, desc = extract_orb_features(img)
        with pytest.raises(ValueError, match="ratio_thresh"):
            match_descriptors(desc, desc, ratio_thresh=0.0)
        with pytest.raises(ValueError, match="ratio_thresh"):
            match_descriptors(desc, desc, ratio_thresh=1.2)

    def test_stricter_ratio_produces_subset_count(self):
        img = _make_textured_image(seed=6)
        rot = rotate_image(img, 15)
        _, d1 = extract_orb_features(img)
        _, d2 = extract_orb_features(rot)

        loose = match_descriptors(d1, d2, ratio_thresh=0.85)
        strict = match_descriptors(d1, d2, ratio_thresh=0.60)
        assert len(strict) <= len(loose)


# ---------------------------------------------------------------------------
# Pairwise verification
# ---------------------------------------------------------------------------


class TestVerifyPairAndGeometricMatch:
    """Tests for verify_pair and is_geometric_match."""

    def test_identical_image_passes_with_identity_homography(self):
        img = _make_textured_image(seed=42)
        res = verify_pair(img, img.copy())

        assert isinstance(res, VerificationResult)
        assert res.verified is True
        assert res.inliers >= 100
        assert res.inlier_ratio > 0.9
        assert res.homography is not None
        assert res.homography.shape == (3, 3)
        np.testing.assert_allclose(res.homography, np.eye(3), atol=1e-3)
        assert is_geometric_match(img, img.copy()) is True

    @pytest.mark.parametrize(
        "transform_fn",
        [
            lambda im: jpeg_compress(im, 30),
            lambda im: rotate_image(im, 45),
            lambda im: center_crop(im, 0.7),
            lambda im: resize_image(im, 0.5),
            lambda im: adjust_brightness(im, 40),
            lambda im: adjust_contrast(im, 1.3),
        ],
    )
    def test_transformed_near_duplicates_verified(self, transform_fn):
        img = _make_textured_image(seed=42)
        variant = transform_fn(img)

        res = verify_pair(img, variant, min_inliers=12)
        assert res.verified is True
        assert res.inliers >= 12
        assert res.homography is not None
        assert is_geometric_match(img, variant, min_inliers=12) is True

    def test_unrelated_images_rejected(self):
        img_a = _make_textured_image(seed=101)
        img_b = _make_textured_image(seed=202)

        res = verify_pair(img_a, img_b, min_inliers=12)
        assert res.verified is False
        assert res.inliers < 12
        assert is_geometric_match(img_a, img_b, min_inliers=12) is False

    def test_blank_image_fails_gracefully(self):
        img = _make_textured_image(seed=7)
        blank = np.zeros_like(img)

        res = verify_pair(img, blank)
        assert res.verified is False
        assert res.inliers == 0
        assert res.total_matches == 0
        assert res.inlier_ratio == 0.0
        assert res.homography is None

    def test_min_inliers_and_min_inlier_ratio_thresholds(self):
        img = _make_textured_image(seed=42)
        rot = rotate_image(img, 15)

        base = verify_pair(img, rot, min_inliers=12)
        assert base.verified is True

        too_high_inliers = verify_pair(img, rot, min_inliers=base.inliers + 10)
        assert too_high_inliers.verified is False

        too_high_ratio = verify_pair(
            img,
            rot,
            min_inliers=12,
            min_inlier_ratio=min(1.0, base.inlier_ratio + 0.05),
        )
        if base.inlier_ratio < 0.95:
            assert too_high_ratio.verified is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_inliers": 3},
            {"ransac_reproj_thresh": 0.0},
            {"min_inlier_ratio": -0.1},
            {"min_inlier_ratio": 1.1},
        ],
    )
    def test_invalid_ransac_params_raise(self, kwargs):
        img = _make_textured_image(seed=8)
        with pytest.raises(ValueError):
            verify_pair(img, img, **kwargs)


# ---------------------------------------------------------------------------
# Gray-zone candidate filtering
# ---------------------------------------------------------------------------


class TestVerifyCandidatesGrayZone:
    """Tests for verify_candidates two-stage gray-zone verification."""

    def test_gray_zone_skips_auto_accept_and_reject_loads(self):
        query = _make_textured_image(seed=42)
        true_variant = rotate_image(query, 45)
        false_distractor = _make_textured_image(seed=999)

        store = {
            "auto_ok": false_distractor,  # should be accepted by hash without loading
            "gz_match": true_variant,     # gray zone -> verified by ORB+RANSAC
            "gz_false": false_distractor, # gray zone -> rejected by ORB+RANSAC
            "too_far": true_variant,      # > reject_threshold -> rejected without loading
        }
        loaded_ids: list[str] = []

        def spy_loader(image_id: str) -> np.ndarray:
            loaded_ids.append(image_id)
            return store[image_id]

        candidates = [
            ("auto_ok", 2),
            ("gz_match", 8),
            ("gz_false", 10),
            ("too_far", 16),
        ]
        verified = verify_candidates(
            query,
            candidates,
            spy_loader,
            accept_threshold=4,
            reject_threshold=14,
            min_inliers=12,
        )

        assert verified == [("auto_ok", 2), ("gz_match", 8)]
        assert loaded_ids == ["gz_match", "gz_false"]

    def test_accepts_mapping_directly_and_handles_no_gray_zone(self):
        query = _make_textured_image(seed=42)
        store = {"a": _make_textured_image(seed=11)}
        candidates = [("a", 3), ("b", 20)]

        verified = verify_candidates(
            query,
            candidates,
            store,
            accept_threshold=4,
            reject_threshold=14,
        )
        assert verified == [("a", 3)]

    def test_invalid_threshold_bounds_raise(self):
        query = _make_textured_image(seed=42)
        with pytest.raises(ValueError, match="accept_threshold"):
            verify_candidates(query, [], {}, accept_threshold=-1, reject_threshold=10)
        with pytest.raises(ValueError, match="reject_threshold"):
            verify_candidates(query, [], {}, accept_threshold=10, reject_threshold=5)

"""
verify.py — geometric verification via ORB + RANSAC.

Used in the query path for borderline LSH candidates whose Hamming distance
falls within a configurable gray zone (``accept_threshold < dist <= reject_threshold``).
Extracts ORB keypoints and binary descriptors, filters matches using Lowe's
ratio test, and estimates a 2-D homography with RANSAC.  A pair is confirmed
when at least ``min_inliers`` geometrically consistent matches survive.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = [
    "VerificationResult",
    "extract_orb_features",
    "match_descriptors",
    "verify_features",
    "verify_pair",
    "is_geometric_match",
    "verify_candidates",
]


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of ORB + RANSAC geometric verification between two images.

    Attributes
    ----------
    verified:
        ``True`` if a valid homography was found with at least
        ``min_inliers`` inliers (and satisfying ``min_inlier_ratio``).
    inliers:
        Number of matched keypoint pairs consistent with the RANSAC homography.
    total_matches:
        Number of good descriptor matches surviving Lowe's ratio test.
    inlier_ratio:
        ``inliers / total_matches`` (``0.0`` when ``total_matches == 0``).
    keypoints_query:
        Number of ORB keypoints detected in the query image.
    keypoints_candidate:
        Number of ORB keypoints detected in the candidate image.
    homography:
        Estimated 3×3 ``float64`` homography matrix, or ``None`` if no valid
        homography could be estimated.
    """

    verified: bool
    inliers: int
    total_matches: int
    inlier_ratio: float
    keypoints_query: int
    keypoints_candidate: int
    homography: np.ndarray | None = None


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Validate *image* and convert to a 2-D uint8 grayscale array."""
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Expected a numpy.ndarray image, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array, got dtype={image.dtype}")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"Expected a 2-D (H×W) or 3-D (H×W×C) image array, got shape {image.shape}"
        )
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"Image must be non-empty, got shape {image.shape}")

    if image.ndim == 2:
        return image
    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(
        f"Expected 1, 3 (BGR), or 4 (BGRA) channels, got shape {image.shape}"
    )


def _validate_orb_params(
    n_features: int,
    edge_threshold: int,
    patch_size: int,
) -> None:
    if n_features < 1:
        raise ValueError(f"n_features must be >= 1, got {n_features}")
    if edge_threshold < 1:
        raise ValueError(f"edge_threshold must be >= 1, got {edge_threshold}")
    if patch_size < 2:
        raise ValueError(f"patch_size must be >= 2, got {patch_size}")


def _validate_ransac_params(
    ratio_thresh: float,
    ransac_reproj_thresh: float,
    min_inliers: int,
    min_inlier_ratio: float,
) -> None:
    if not (0.0 < ratio_thresh <= 1.0):
        raise ValueError(f"ratio_thresh must be in (0, 1], got {ratio_thresh}")
    if ransac_reproj_thresh <= 0.0:
        raise ValueError(
            f"ransac_reproj_thresh must be > 0, got {ransac_reproj_thresh}"
        )
    if min_inliers < 4:
        raise ValueError(
            f"min_inliers must be >= 4 (minimum points for homography), got {min_inliers}"
        )
    if not (0.0 <= min_inlier_ratio <= 1.0):
        raise ValueError(
            f"min_inlier_ratio must be in [0, 1], got {min_inlier_ratio}"
        )


def extract_orb_features(
    image: np.ndarray,
    *,
    n_features: int = 500,
    edge_threshold: int = 31,
    patch_size: int = 31,
) -> tuple[tuple[cv2.KeyPoint, ...], np.ndarray | None]:
    """Detect ORB keypoints and compute 256-bit binary descriptors.

    Parameters
    ----------
    image:
        Input ``uint8`` image array, shape ``(H, W)`` or ``(H, W, 3)`` [BGR].
    n_features:
        Maximum number of ORB keypoints to retain.
    edge_threshold:
        Border margin (in pixels) where features are not detected.
    patch_size:
        Size of the patch used by the oriented BRIEF descriptor.

    Returns
    -------
    keypoints : tuple of cv2.KeyPoint
        Detected keypoints (empty tuple if none found).
    descriptors : np.ndarray or None
        ``uint8`` descriptor matrix of shape ``(K, 32)``, or ``None`` if no
        keypoints were detected.
    """
    _validate_orb_params(n_features, edge_threshold, patch_size)
    gray = _to_gray_uint8(image)
    orb = cv2.ORB_create(
        nfeatures=n_features,
        edgeThreshold=edge_threshold,
        patchSize=patch_size,
    )
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if not keypoints or descriptors is None or len(descriptors) == 0:
        return (), None
    return tuple(keypoints), descriptors


def match_descriptors(
    desc_query: np.ndarray | None,
    desc_candidate: np.ndarray | None,
    *,
    ratio_thresh: float = 0.75,
) -> list[cv2.DMatch]:
    """Match binary ORB descriptors using Hamming k-NN and Lowe's ratio test.

    Parameters
    ----------
    desc_query:
        Query descriptor array of shape ``(N1, 32)``, or ``None``.
    desc_candidate:
        Candidate descriptor array of shape ``(N2, 32)``, or ``None``.
    ratio_thresh:
        Lowe's ratio threshold in ``(0, 1]``.  A match is retained when
        ``best.distance < ratio_thresh * second_best.distance``.

    Returns
    -------
    list of cv2.DMatch
        Filtered matches passing Lowe's ratio test.
    """
    if not (0.0 < ratio_thresh <= 1.0):
        raise ValueError(f"ratio_thresh must be in (0, 1], got {ratio_thresh}")
    if (
        desc_query is None
        or desc_candidate is None
        or len(desc_query) == 0
        or len(desc_candidate) < 2
    ):
        return []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = matcher.knnMatch(desc_query, desc_candidate, k=2)
    return [
        pair[0]
        for pair in knn_matches
        if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance
    ]


def verify_features(
    kp_query: tuple[cv2.KeyPoint, ...] | list[cv2.KeyPoint],
    desc_query: np.ndarray | None,
    kp_candidate: tuple[cv2.KeyPoint, ...] | list[cv2.KeyPoint],
    desc_candidate: np.ndarray | None,
    *,
    ratio_thresh: float = 0.75,
    ransac_reproj_thresh: float = 5.0,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.0,
) -> VerificationResult:
    """Verify geometric consistency from precomputed ORB keypoints and descriptors."""
    _validate_ransac_params(
        ratio_thresh, ransac_reproj_thresh, min_inliers, min_inlier_ratio
    )
    n_kp_q = len(kp_query)
    n_kp_c = len(kp_candidate)

    good_matches = match_descriptors(
        desc_query, desc_candidate, ratio_thresh=ratio_thresh
    )
    total_matches = len(good_matches)
    if total_matches < 4:
        return VerificationResult(
            verified=False,
            inliers=0,
            total_matches=total_matches,
            inlier_ratio=0.0,
            keypoints_query=n_kp_q,
            keypoints_candidate=n_kp_c,
            homography=None,
        )

    src_pts = np.float32([kp_query[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_candidate[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    homography, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        ransacReprojThreshold=ransac_reproj_thresh,
    )
    if (
        homography is None
        or mask is None
        or abs(float(np.linalg.det(homography))) < 1e-9
    ):
        return VerificationResult(
            verified=False,
            inliers=0,
            total_matches=total_matches,
            inlier_ratio=0.0,
            keypoints_query=n_kp_q,
            keypoints_candidate=n_kp_c,
            homography=None,
        )

    inliers = int(mask.ravel().sum())
    inlier_ratio = inliers / total_matches
    verified = inliers >= min_inliers and inlier_ratio >= min_inlier_ratio

    return VerificationResult(
        verified=verified,
        inliers=inliers,
        total_matches=total_matches,
        inlier_ratio=inlier_ratio,
        keypoints_query=n_kp_q,
        keypoints_candidate=n_kp_c,
        homography=homography,
    )


def verify_pair(
    query_image: np.ndarray,
    candidate_image: np.ndarray,
    *,
    n_features: int = 500,
    edge_threshold: int = 31,
    patch_size: int = 31,
    ratio_thresh: float = 0.75,
    ransac_reproj_thresh: float = 5.0,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.0,
) -> VerificationResult:
    """Verify whether *query_image* and *candidate_image* share a 2-D homography.

    Parameters
    ----------
    query_image:
        Query ``uint8`` image array, shape ``(H, W)`` or ``(H, W, 3)`` [BGR].
    candidate_image:
        Candidate ``uint8`` image array, shape ``(H, W)`` or ``(H, W, 3)`` [BGR].
    n_features:
        Maximum ORB keypoints per image.
    edge_threshold:
        ORB border margin in pixels.
    patch_size:
        ORB descriptor patch size in pixels.
    ratio_thresh:
        Lowe's ratio test threshold in ``(0, 1]``.
    ransac_reproj_thresh:
        RANSAC reprojection error threshold in pixels.
    min_inliers:
        Minimum RANSAC inlier count required to confirm a match (``>= 4``).
    min_inlier_ratio:
        Minimum ``inliers / total_matches`` fraction required (default ``0.0``).

    Returns
    -------
    VerificationResult
        Detailed verification statistics and optional 3×3 homography matrix.
    """
    _validate_ransac_params(
        ratio_thresh, ransac_reproj_thresh, min_inliers, min_inlier_ratio
    )
    kp_q, desc_q = extract_orb_features(
        query_image,
        n_features=n_features,
        edge_threshold=edge_threshold,
        patch_size=patch_size,
    )
    kp_c, desc_c = extract_orb_features(
        candidate_image,
        n_features=n_features,
        edge_threshold=edge_threshold,
        patch_size=patch_size,
    )
    return verify_features(
        kp_q,
        desc_q,
        kp_c,
        desc_c,
        ratio_thresh=ratio_thresh,
        ransac_reproj_thresh=ransac_reproj_thresh,
        min_inliers=min_inliers,
        min_inlier_ratio=min_inlier_ratio,
    )


def is_geometric_match(
    query_image: np.ndarray,
    candidate_image: np.ndarray,
    *,
    n_features: int = 500,
    edge_threshold: int = 31,
    patch_size: int = 31,
    ratio_thresh: float = 0.75,
    ransac_reproj_thresh: float = 5.0,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.0,
) -> bool:
    """Return ``True`` iff *query_image* and *candidate_image* pass ORB + RANSAC."""
    return verify_pair(
        query_image,
        candidate_image,
        n_features=n_features,
        edge_threshold=edge_threshold,
        patch_size=patch_size,
        ratio_thresh=ratio_thresh,
        ransac_reproj_thresh=ransac_reproj_thresh,
        min_inliers=min_inliers,
        min_inlier_ratio=min_inlier_ratio,
    ).verified


def verify_candidates(
    query_image: np.ndarray,
    candidates: Iterable[tuple[str, int]],
    images: Mapping[str, np.ndarray] | Callable[[str], np.ndarray],
    *,
    accept_threshold: int = 4,
    reject_threshold: int = 14,
    n_features: int = 500,
    edge_threshold: int = 31,
    patch_size: int = 31,
    ratio_thresh: float = 0.75,
    ransac_reproj_thresh: float = 5.0,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.0,
) -> list[tuple[str, int]]:
    """Filter candidate ``(image_id, distance)`` pairs using a Hamming gray zone.

    Decision rule per candidate with Hamming distance ``d``:
    - ``d <= accept_threshold``: accepted immediately without ORB verification.
    - ``d > reject_threshold``: rejected immediately without loading the image.
    - ``accept_threshold < d <= reject_threshold`` (gray zone): loads the
      candidate image and keeps it only if ORB + RANSAC verification succeeds.

    Query ORB features are extracted lazily at most once, only if at least one
    candidate falls inside the gray zone.
    """
    if accept_threshold < 0:
        raise ValueError(f"accept_threshold must be >= 0, got {accept_threshold}")
    if reject_threshold < accept_threshold:
        raise ValueError(
            f"reject_threshold ({reject_threshold}) must be >= "
            f"accept_threshold ({accept_threshold})"
        )
    _validate_orb_params(n_features, edge_threshold, patch_size)
    _validate_ransac_params(
        ratio_thresh, ransac_reproj_thresh, min_inliers, min_inlier_ratio
    )
    _to_gray_uint8(query_image)

    loader: Callable[[str], np.ndarray] = (
        images.__getitem__ if isinstance(images, Mapping) else images
    )

    cached_query_features: tuple[tuple[cv2.KeyPoint, ...], np.ndarray | None] | None = None
    verified_results: list[tuple[str, int]] = []

    for image_id, dist in candidates:
        if dist <= accept_threshold:
            verified_results.append((image_id, dist))
            continue
        if dist > reject_threshold:
            continue

        if cached_query_features is None:
            cached_query_features = extract_orb_features(
                query_image,
                n_features=n_features,
                edge_threshold=edge_threshold,
                patch_size=patch_size,
            )
        kp_q, desc_q = cached_query_features
        candidate_img = loader(image_id)
        kp_c, desc_c = extract_orb_features(
            candidate_img,
            n_features=n_features,
            edge_threshold=edge_threshold,
            patch_size=patch_size,
        )
        result = verify_features(
            kp_q,
            desc_q,
            kp_c,
            desc_c,
            ratio_thresh=ratio_thresh,
            ransac_reproj_thresh=ransac_reproj_thresh,
            min_inliers=min_inliers,
            min_inlier_ratio=min_inlier_ratio,
        )
        if result.verified:
            verified_results.append((image_id, dist))

    return verified_results

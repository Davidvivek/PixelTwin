"""
embeddings.py — ResNet-50 embedding extractor (learned baseline).

Extracts 2048-d penultimate-layer features from a pretrained ResNet-50.
Features can be cached to a ``.npy`` file so extraction only runs once.
Implements ``CosineEmbeddingIndex``, a pure-NumPy cosine-similarity index
for brute-force nearest-neighbour search without FAISS.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

__all__ = [
    "EMBEDDING_DIM",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "l2_normalize",
    "cosine_similarity",
    "preprocess_image_bgr",
    "save_embeddings",
    "load_embeddings",
    "ResNet50Embedder",
    "CosineEmbeddingIndex",
]

EMBEDDING_DIM: int = 2048
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Vector math helpers
# ---------------------------------------------------------------------------


def l2_normalize(
    vectors: np.ndarray,
    axis: int = -1,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return L2-normalized ``float32`` copy of *vectors* along *axis*.

    Zero-norm vectors remain zero rather than producing ``NaN``.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    norms = np.linalg.norm(arr, axis=axis, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0).astype(np.float32)
    normalized = arr / safe_norms
    return np.where(norms > eps, normalized, np.float32(0.0)).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two 1-D vectors."""
    va = np.asarray(a, dtype=np.float32).ravel()
    vb = np.asarray(b, dtype=np.float32).ravel()
    if va.shape != vb.shape:
        raise ValueError(
            f"Vector shape mismatch: {va.shape} vs {vb.shape}."
        )
    if va.size == 0:
        raise ValueError("Cannot compute cosine similarity of empty vectors.")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = float(np.dot(va, vb) / (na * nb))
    return float(np.clip(sim, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------


def _to_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Validate *image* and convert grayscale/BGR/BGRA uint8 array to RGB."""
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
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    channels = image.shape[2]
    if channels == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    raise ValueError(
        f"Expected 1, 3 (BGR), or 4 (BGRA) channels, got shape {image.shape}"
    )


def preprocess_image_bgr(
    image: np.ndarray,
    *,
    resize_size: int = 256,
    crop_size: int = 224,
) -> np.ndarray:
    """Preprocess an OpenCV image into a ResNet-50 ``(3, H, W)`` float32 tensor.

    Applies shortest-side resize to *resize_size*, center-crop to
    ``crop_size × crop_size``, ``[0, 1]`` scaling, ImageNet mean/std
    normalization, and HWC-to-CHW transposition.
    """
    if crop_size < 1:
        raise ValueError(f"crop_size must be >= 1, got {crop_size}")
    if resize_size < crop_size:
        raise ValueError(
            f"resize_size ({resize_size}) must be >= crop_size ({crop_size})"
        )

    rgb = _to_rgb_uint8(image)
    h, w = rgb.shape[:2]
    if h <= w:
        new_h = resize_size
        new_w = max(crop_size, int(round(w * (resize_size / h))))
    else:
        new_w = resize_size
        new_h = max(crop_size, int(round(h * (resize_size / w))))

    interp = cv2.INTER_AREA if (new_h < h or new_w < w) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    top = (new_h - crop_size) // 2
    left = (new_w - crop_size) // 2
    cropped = resized[top : top + crop_size, left : left + crop_size]

    arr = cropped.astype(np.float32) / np.float32(255.0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    normalized = (arr - mean) / std
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)), dtype=np.float32)


# ---------------------------------------------------------------------------
# Embedding cache persistence
# ---------------------------------------------------------------------------


def _ids_sidecar_path(npy_path: Path) -> Path:
    return npy_path.with_name(f"{npy_path.stem}.ids.json")


def save_embeddings(
    path: str | Path,
    embeddings: np.ndarray,
    *,
    ids: list[str] | None = None,
) -> Path:
    """Save 2-D ``float32`` embeddings to a ``.npy`` file (and optional IDs sidecar)."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D embeddings array, got shape {arr.shape}")
    if ids is not None and len(ids) != arr.shape[0]:
        raise ValueError(
            f"ids length ({len(ids)}) must match embeddings rows ({arr.shape[0]})"
        )

    out_path = Path(path)
    if out_path.suffix != ".npy":
        out_path = out_path.with_suffix(".npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), arr)

    if ids is not None:
        _ids_sidecar_path(out_path).write_text(json.dumps(list(ids)), encoding="utf-8")

    return out_path


def load_embeddings(path: str | Path) -> tuple[np.ndarray, list[str] | None]:
    """Load embeddings from a ``.npy`` file and optional ``.ids.json`` sidecar."""
    in_path = Path(path)
    if in_path.suffix != ".npy" and not in_path.exists():
        in_path = in_path.with_suffix(".npy")
    arr = np.load(str(in_path), allow_pickle=False).astype(np.float32)

    sidecar = _ids_sidecar_path(in_path)
    ids: list[str] | None = None
    if sidecar.exists():
        ids = json.loads(sidecar.read_text(encoding="utf-8"))
    return arr, ids


# ---------------------------------------------------------------------------
# ResNet-50 feature extractor
# ---------------------------------------------------------------------------


def _import_torch() -> tuple[Any, Any]:
    """Lazily import PyTorch and torchvision so pure-NumPy paths stay lightweight."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for ResNet50Embedder. "
            "Install optional dependencies with: pip install pixeltwin[dl]"
        ) from exc
    return torch, nn


class ResNet50Embedder:
    """Extract 2048-d penultimate-layer embeddings from ResNet-50.

    Parameters
    ----------
    pretrained:
        Load ImageNet pretrained weights (``ResNet50_Weights.DEFAULT``) when
        *model* is not supplied.  Set ``False`` for offline/random-init tests.
    device:
        Target torch device string (e.g. ``"cpu"`` or ``"cuda"``).  Defaults
        to ``"cuda"`` if available, otherwise ``"cpu"``.
    model:
        Optional custom ``torch.nn.Module`` mapping ``(B, 3, H, W)`` tensors
        to ``(B, embedding_dim)`` vectors (useful for testing/injection).
    embedding_dim:
        Expected feature vector dimension (default ``2048``).
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        device: str | None = None,
        model: Any | None = None,
        embedding_dim: int = EMBEDDING_DIM,
    ) -> None:
        if embedding_dim < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {embedding_dim}")

        torch, nn = _import_torch()
        self._torch = torch
        self.embedding_dim = embedding_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if model is not None:
            backbone = model
        else:
            from torchvision.models import ResNet50_Weights, resnet50

            weights = ResNet50_Weights.DEFAULT if pretrained else None
            backbone = resnet50(weights=weights)
            backbone.fc = nn.Identity()

        if hasattr(backbone, "to"):
            backbone = backbone.to(self.device)
        if hasattr(backbone, "eval"):
            backbone.eval()
        self._model = backbone

    def extract(self, image: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        """Extract a single 1-D ``float32`` embedding for *image*."""
        batch = self.extract_batch([image], batch_size=1, normalize=normalize)
        return batch[0]

    def extract_batch(
        self,
        images: Sequence[np.ndarray],
        *,
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Extract a 2-D ``(N, D)`` ``float32`` embedding matrix for *images*."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if len(images) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        torch = self._torch
        chunks: list[np.ndarray] = []

        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch_imgs = images[start : start + batch_size]
                tensors = np.stack(
                    [preprocess_image_bgr(img) for img in batch_imgs],
                    axis=0,
                )
                inp = torch.from_numpy(tensors).to(self.device)
                feats = self._model(inp)
                if hasattr(feats, "detach"):
                    feats = feats.detach()
                if hasattr(feats, "cpu"):
                    feats = feats.cpu()
                arr = np.asarray(feats.numpy(), dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[np.newaxis, :]
                chunks.append(arr)

        result = np.concatenate(chunks, axis=0).astype(np.float32)
        if result.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Model returned embedding dim {result.shape[1]}, "
                f"expected {self.embedding_dim}."
            )
        return l2_normalize(result, axis=1) if normalize else result

    def extract_or_load_cache(
        self,
        images: Sequence[np.ndarray],
        cache_path: str | Path,
        *,
        ids: list[str] | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        force: bool = False,
    ) -> tuple[np.ndarray, list[str] | None]:
        """Load cached embeddings from *cache_path*, or extract and save them."""
        path = Path(cache_path)
        if path.suffix != ".npy":
            path = path.with_suffix(".npy")

        if not force and path.exists():
            cached, cached_ids = load_embeddings(path)
            if cached.shape == (len(images), self.embedding_dim):
                if normalize:
                    cached = l2_normalize(cached, axis=1)
                return cached, cached_ids if cached_ids is not None else ids

        embeddings = self.extract_batch(
            images,
            batch_size=batch_size,
            normalize=normalize,
        )
        save_embeddings(path, embeddings, ids=ids)
        return embeddings, ids


# ---------------------------------------------------------------------------
# Pure-NumPy cosine similarity index
# ---------------------------------------------------------------------------


class CosineEmbeddingIndex:
    """Brute-force L2-normalized cosine-similarity index over float32 vectors.

    Stores unit-norm ``float32`` embeddings in memory so queries reduce to a
    single matrix-vector dot product ``E @ q``.
    """

    def __init__(self, dim: int | None = None) -> None:
        if dim is not None and dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self._dim: int | None = dim
        self._embeddings: np.ndarray = np.empty((0, dim or 0), dtype=np.float32)
        self._ids: list[str] = []

    @property
    def dim(self) -> int | None:
        """Return embedding dimensionality, or ``None`` if not yet determined."""
        return self._dim

    def __len__(self) -> int:
        """Return the number of indexed embeddings."""
        return len(self._ids)

    def _ensure_dim(self, width: int) -> None:
        if width < 1:
            raise ValueError(f"Embedding dimension must be >= 1, got {width}")
        if self._dim is None:
            self._dim = width
            self._embeddings = np.empty((0, width), dtype=np.float32)
        elif width != self._dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._dim}, got {width}."
            )

    def add(self, embedding: np.ndarray, image_id: str) -> None:
        """Append a single 1-D embedding vector and its *image_id*."""
        vec = np.asarray(embedding, dtype=np.float32)
        if vec.ndim != 1:
            raise ValueError(f"Expected 1-D embedding vector, got shape {vec.shape}")
        self._ensure_dim(vec.shape[0])
        normed = l2_normalize(vec[np.newaxis, :], axis=1)
        self._embeddings = np.concatenate([self._embeddings, normed], axis=0)
        self._ids.append(image_id)

    def add_batch(self, embeddings: np.ndarray, ids: list[str]) -> None:
        """Bulk-append a 2-D matrix of embeddings and parallel *ids*."""
        if len(embeddings) != len(ids):
            raise ValueError(
                f"embeddings and ids must have the same length; "
                f"got {len(embeddings)} embeddings and {len(ids)} ids."
            )
        if len(ids) == 0:
            return
        mat = np.asarray(embeddings, dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError(f"Expected 2-D embeddings matrix, got shape {mat.shape}")
        self._ensure_dim(mat.shape[1])
        normed = l2_normalize(mat, axis=1)
        self._embeddings = np.concatenate([self._embeddings, normed], axis=0)
        self._ids.extend(list(ids))

    def query(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        threshold: float = 0.0,
    ) -> list[tuple[str, float]]:
        """Return up to *k* entries with cosine similarity ``>= threshold``.

        Results are sorted descending by similarity, with ties broken
        lexicographically ascending by ``image_id``.
        """
        if len(self._ids) == 0 or k <= 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).ravel()
        if self._dim is not None and q.shape[0] != self._dim:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self._dim}, got {q.shape[0]}."
            )
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return []
        q_unit = (q / np.float32(q_norm)).astype(np.float32)

        sims = np.clip(self._embeddings @ q_unit, -1.0, 1.0)
        positions = np.where(sims >= threshold)[0]
        if len(positions) == 0:
            return []

        candidates = [(self._ids[int(pos)], float(sims[pos])) for pos in positions]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        return candidates[:k]

    def build_time_ns(self) -> Optional[int]:
        """Return ``None`` (brute-force cosine index requires no separate build step)."""
        return None

    def save(self, path: str | Path) -> None:
        """Persist the cosine index to compressed NumPy ``.npz`` format."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dim_val = -1 if self._dim is None else self._dim
        np.savez_compressed(
            str(out_path),
            embeddings=self._embeddings,
            ids=np.array([json.dumps(self._ids)], dtype=object),
            dim=np.array([dim_val], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | Path) -> CosineEmbeddingIndex:
        """Load a saved ``CosineEmbeddingIndex`` from a ``.npz`` file."""
        in_path = Path(path)
        if in_path.suffix != ".npz" and not in_path.exists():
            in_path = in_path.with_suffix(".npz")
        data = np.load(str(in_path), allow_pickle=True)
        dim_val = int(data["dim"][0])
        idx = cls(dim=None if dim_val < 0 else dim_val)
        idx._embeddings = data["embeddings"].astype(np.float32)
        idx._ids = json.loads(str(data["ids"][0]))
        return idx

    def clear(self) -> None:
        """Reset the index to empty, discarding stored embeddings and IDs."""
        width = self._dim or 0
        self._embeddings = np.empty((0, width), dtype=np.float32)
        self._ids = []

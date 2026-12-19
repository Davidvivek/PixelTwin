"""
test_cli.py — unit tests for the PixelTwin CLI (pixeltwin/cli.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pixeltwin.cli import main
from pixeltwin.transforms import adjust_brightness, jpeg_compress


def _make_textured_scene(seed: int, size: int = 256) -> np.ndarray:
    """Create a deterministic structured BGR image rich in ORB keypoints."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 24, dtype=np.uint8)
    for _ in range(80):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        radius = int(rng.integers(6, 22))
        color = tuple(int(c) for c in rng.integers(40, 250, size=3))
        cv2.circle(img, (cx, cy), radius, color, -1)
    for _ in range(30):
        x1, y1 = int(rng.integers(10, size - 30)), int(rng.integers(10, size - 30))
        x2 = int(min(size - 5, x1 + rng.integers(14, 42)))
        y2 = int(min(size - 5, y1 + rng.integers(14, 42)))
        color = tuple(int(c) for c in rng.integers(40, 250, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    return img


class TestCliInfo:
    """Tests for `pixeltwin info`."""

    def test_info_text_and_json(self, capsys):
        rc = main(["info"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "PixelTwin v" in out
        assert "phash" in out

        rc_json = main(["info", "--json"])
        assert rc_json == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["canonical_transforms"] == 26
        assert "phash" in payload["hash_algorithms"]


class TestCliIndexAndQuery:
    """Tests for `pixeltwin index` and `pixeltwin query`."""

    def test_index_and_query_lsh_round_trip(self, tmp_path: Path, capsys):
        img_dir = tmp_path / "gallery"
        sub_dir = img_dir / "nested"
        sub_dir.mkdir(parents=True)

        scene_a = _make_textured_scene(seed=10)
        scene_b = _make_textured_scene(seed=99)
        cv2.imwrite(str(img_dir / "a.png"), scene_a)
        cv2.imwrite(str(sub_dir / "b.png"), scene_b)

        index_path = tmp_path / "idx"  # verify auto .npz suffix

        # Non-recursive skips nested/b.png
        rc = main(["index", str(img_dir), "--out", str(index_path), "--json"])
        assert rc == 0
        idx_summary = json.loads(capsys.readouterr().out)
        assert idx_summary["indexed"] == 1
        assert Path(idx_summary["index_path"]).exists()
        assert Path(idx_summary["meta_path"]).exists()

        # Recursive indexes both a.png and nested/b.png
        rc_rec = main(["index", str(img_dir), "--out", str(index_path), "-r", "--json"])
        assert rc_rec == 0
        rec_summary = json.loads(capsys.readouterr().out)
        assert rec_summary["indexed"] == 2

        # Query with a near-duplicate (JPEG compressed) copy of scene_a
        query_file = tmp_path / "query_a.jpg"
        cv2.imwrite(str(query_file), jpeg_compress(scene_a, quality=70))

        rc_q = main([
            "query",
            str(query_file),
            "--index",
            str(index_path),
            "--top",
            "5",
            "--threshold",
            "16",
            "--json",
        ])
        assert rc_q == 0
        q_payload = json.loads(capsys.readouterr().out)
        assert q_payload["matches"][0]["image_id"] == "a.png"
        assert q_payload["matches"][0]["distance"] <= 16

    def test_bruteforce_dhash_and_text_output(self, tmp_path: Path, capsys):
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        scene = _make_textured_scene(seed=21)
        cv2.imwrite(str(img_dir / "target.png"), scene)

        index_path = tmp_path / "bf.npz"
        rc = main([
            "index",
            str(img_dir),
            "--out",
            str(index_path),
            "--index-type",
            "bruteforce",
            "--hash",
            "dhash",
        ])
        assert rc == 0
        assert "bruteforce" in capsys.readouterr().out

        query_file = tmp_path / "bright.png"
        cv2.imwrite(str(query_file), adjust_brightness(scene, 25))
        rc_q = main(["query", str(query_file), "-i", str(index_path), "--top", "3"])
        assert rc_q == 0
        out = capsys.readouterr().out
        assert "target.png" in out

    def test_query_with_orb_verification(self, tmp_path: Path, capsys):
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        scene = _make_textured_scene(seed=33)
        cv2.imwrite(str(img_dir / "scene.png"), scene)

        index_path = tmp_path / "lsh_verify.npz"
        assert main(["index", str(img_dir), "-o", str(index_path)]) == 0
        capsys.readouterr()

        query_file = tmp_path / "q.jpg"
        cv2.imwrite(str(query_file), jpeg_compress(scene, quality=50))
        rc = main([
            "query",
            str(query_file),
            "-i",
            str(index_path),
            "--verify",
            "--accept-threshold",
            "0",
            "--reject-threshold",
            "20",
            "--min-inliers",
            "10",
            "--json",
        ])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["verified"] is True
        assert payload["matches"][0]["image_id"] == "scene.png"

    def test_query_without_metadata_sidecar(self, tmp_path: Path, capsys):
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        scene = _make_textured_scene(seed=55)
        cv2.imwrite(str(img_dir / "only.png"), scene)

        index_path = tmp_path / "nometa.npz"
        assert main(["index", str(img_dir), "-o", str(index_path)]) == 0
        capsys.readouterr()
        (tmp_path / "nometa.meta.json").unlink()

        query_file = tmp_path / "q.png"
        cv2.imwrite(str(query_file), scene)
        assert main(["query", str(query_file), "-i", str(index_path), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["matches"][0]["image_id"] == "only.png"


class TestCliErrorHandling:
    """Tests for clean non-zero exits on invalid user inputs."""

    def test_missing_or_empty_folder_and_bad_files(self, tmp_path: Path, capsys):
        assert main(["index", str(tmp_path / "missing")]) == 1

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        assert main(["index", str(empty_dir)]) == 1

        bad_img_dir = tmp_path / "bad_imgs"
        bad_img_dir.mkdir()
        (bad_img_dir / "corrupt.png").write_bytes(b"not-a-png")
        assert main(["index", str(bad_img_dir)]) == 1

        valid_dir = tmp_path / "valid"
        valid_dir.mkdir()
        cv2.imwrite(str(valid_dir / "ok.png"), _make_textured_scene(seed=1))
        assert main(["index", str(valid_dir), "--bands", "0", "-o", str(tmp_path / "x.npz")]) == 1

        assert main(["query", str(tmp_path / "missing.png")]) == 1

        corrupt_q = tmp_path / "bad_q.png"
        corrupt_q.write_bytes(b"bad")
        idx_file = tmp_path / "ok.npz"
        assert main(["index", str(valid_dir), "-o", str(idx_file)]) == 0
        assert main(["query", str(corrupt_q), "-i", str(idx_file)]) == 1
        assert main(["query", str(valid_dir / "ok.png"), "-i", str(tmp_path / "no_idx.npz")]) == 1
        capsys.readouterr()

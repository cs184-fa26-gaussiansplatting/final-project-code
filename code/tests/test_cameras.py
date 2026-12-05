import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cameras import estimate_background, load_cameras, transform_viewmat_to_supersplat
from io_utils import transform_obj_to_blender, transform_obj_to_supersplat


class CameraTests(unittest.TestCase):
    def test_background_estimate_ignores_center_foreground(self):
        image = np.full((40, 40, 3), [20, 40, 60], dtype=np.float32)
        image[10:30, 10:30] = [200, 180, 160]
        np.testing.assert_array_equal(
            estimate_background(image), np.array([20, 40, 60], dtype=np.float32)
        )

    def test_obj_axis_conversion_matches_blender_import_and_camera_pose(self):
        basis = np.eye(3, dtype=np.float32)
        expected_blender = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(transform_obj_to_blender(basis), expected_blender)

        viewmat = np.array(
            [
                [0.0, -1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, -2.0],
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        obj_points = np.array(
            [[0.3, -0.8, 1.2], [-1.0, 0.5, 0.25]], dtype=np.float32
        )
        blender_points = transform_obj_to_blender(obj_points)
        supersplat_points = transform_obj_to_supersplat(obj_points)
        blender_homogeneous = np.concatenate(
            [blender_points, np.ones((len(obj_points), 1), dtype=np.float32)], axis=1
        )
        supersplat_homogeneous = np.concatenate(
            [supersplat_points, np.ones((len(obj_points), 1), dtype=np.float32)], axis=1
        )
        np.testing.assert_allclose(
            (viewmat @ blender_homogeneous.T).T,
            (transform_viewmat_to_supersplat(viewmat) @ supersplat_homogeneous.T).T,
        )

    def test_load_cameras_uses_blender_exported_pose_and_intrinsics(self):
        viewmat = np.array(
            [
                [0.0, -1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, -2.0],
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        intrinsics = np.array(
            [[800.0, 0.0, 2.0], [0.0, 810.0, 1.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            renders = root / "renders"
            renders.mkdir()
            Image.new("RGB", (4, 3), (64, 128, 192)).save(renders / "cam.png")
            cameras_path = root / "cameras.json"
            cameras_path.write_text(
                json.dumps(
                    {
                        "camera_format": 2,
                        "cameras": [
                            {
                                "image": "cam.png",
                                "viewmat": viewmat.tolist(),
                                "K": intrinsics.tolist(),
                            }
                        ],
                    }
                )
            )

            with self.assertWarnsRegex(RuntimeWarning, "no per-pixel background plates"):
                cameras = load_cameras(
                    str(cameras_path), str(renders), device="cpu"
                )

        np.testing.assert_allclose(
            cameras["viewmats"][0], transform_viewmat_to_supersplat(viewmat)
        )
        np.testing.assert_allclose(cameras["Ks"][0], intrinsics)
        self.assertEqual(cameras["images"].shape, (1, 3, 4, 3))
        expected_background = np.broadcast_to(
            np.array([64, 128, 192], dtype=np.float32) / 255.0,
            (3, 4, 3),
        )
        np.testing.assert_allclose(cameras["backgrounds"][0], expected_background, atol=1e-6)

    def test_load_cameras_reads_spatial_background_plate(self):
        viewmat = np.eye(4, dtype=np.float32)
        intrinsics = np.eye(3, dtype=np.float32)
        background = np.arange(36, dtype=np.uint8).reshape((3, 4, 3))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            renders = root / "renders"
            background_dir = renders / "backgrounds"
            background_dir.mkdir(parents=True)
            Image.new("RGB", (4, 3), (0, 0, 0)).save(renders / "cam.png")
            Image.fromarray(background).save(background_dir / "cam_background.png")
            cameras_path = root / "cameras.json"
            cameras_path.write_text(
                json.dumps(
                    {
                        "camera_format": 3,
                        "cameras": [
                            {
                                "image": "cam.png",
                                "background": "backgrounds/cam_background.png",
                                "viewmat": viewmat.tolist(),
                                "K": intrinsics.tolist(),
                            }
                        ],
                    }
                )
            )

            cameras = load_cameras(str(cameras_path), str(renders), device="cpu")

        self.assertEqual(cameras["backgrounds"].shape, (1, 3, 4, 3))
        np.testing.assert_allclose(cameras["backgrounds"][0], background / 255.0)

    def test_load_cameras_rejects_legacy_pose_only_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            renders = root / "renders"
            renders.mkdir()
            Image.new("RGB", (4, 3)).save(renders / "cam.png")
            cameras_path = root / "cameras.json"
            cameras_path.write_text(
                json.dumps(
                    {
                        "cameras": [
                            {
                                "image": "cam.png",
                                "location": [0.0, 0.0, 2.0],
                                "look_at": [0.0, 0.0, 0.0],
                            }
                        ]
                    }
                )
            )

            with self.assertRaisesRegex(ValueError, "Regenerate cameras.json"):
                load_cameras(str(cameras_path), str(renders), device="cpu")


if __name__ == "__main__":
    unittest.main()

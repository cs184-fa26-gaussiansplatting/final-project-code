import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cameras import load_cameras, transform_viewmat_to_supersplat


class CameraTests(unittest.TestCase):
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

            cameras = load_cameras(str(cameras_path), str(renders), device="cpu")

        np.testing.assert_allclose(
            cameras["viewmats"][0], transform_viewmat_to_supersplat(viewmat)
        )
        np.testing.assert_allclose(cameras["Ks"][0], intrinsics)
        self.assertEqual(cameras["images"].shape, (1, 3, 4, 3))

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

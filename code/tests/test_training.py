import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from gsplat.strategy import DefaultStrategy
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from io_utils import estimate_scale, initialize_gaussians, read_ply, write_ply
from convert import write_ply as write_converted_ply
from train import (
    build_optimizers,
    build_parameters,
    load_checkpoint,
    save_checkpoint,
    evaluate,
    parse_args,
    render_view,
    scheduled_sh_degree,
)
import evaluate as evaluation_script


class TrainingTests(unittest.TestCase):
    def test_scale_estimation_uses_nearest_neighbor_spacing(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=np.float32)
        self.assertAlmostEqual(estimate_scale(points, max_samples=3, seed=0), 1.0)

    def test_initialization_allocates_progressive_sh_coefficients(self):
        points = np.zeros((2, 3), dtype=np.float32)
        colors = np.array([[0.2, 0.4, 0.6], [0.8, 0.5, 0.3]], dtype=np.float32)
        params = initialize_gaussians(points, colors, sh_degree=3)
        self.assertEqual(params["sh"].shape, (2, 16, 3))
        np.testing.assert_array_equal(params["sh"][:, 1:, :], 0.0)
        self.assertTrue(np.isfinite(params["opacities"]).all())
        self.assertTrue(np.all(1.0 / (1.0 + np.exp(-params["opacities"])) > 0.99999))

    def test_training_cli_defaults_initial_opacity_to_one(self):
        with patch("sys.argv", ["train.py"]):
            self.assertEqual(parse_args().init_opacity, 1.0)

    def test_converter_default_opacity_one_is_exported_finitely(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "opaque.ply")
            write_converted_ply(
                path,
                np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
                np.array([[0.5, 0.5, 0.5]], dtype=np.float32),
            )
            result = read_ply(path)

        self.assertTrue(np.isfinite(result["opacities"]).all())
        self.assertGreater(float(result["opacities"][0, 0]), 0.99999)
        self.assertLess(float(result["opacities"][0, 0]), 1.0)

    def test_sh_degree_schedule_increases_at_configured_intervals(self):
        self.assertEqual(scheduled_sh_degree(1, max_degree=3, interval=100), 0)
        self.assertEqual(scheduled_sh_degree(101, max_degree=3, interval=100), 1)
        self.assertEqual(scheduled_sh_degree(1000, max_degree=2, interval=100), 2)

    def test_ply_round_trip_preserves_all_sh_coefficients(self):
        params = {
            "means": np.array([[1, 2, 3]], dtype=np.float32),
            "sh": np.arange(48, dtype=np.float32).reshape(1, 16, 3) / 100.0,
            "scales": np.full((1, 3), 0.001, dtype=np.float32),
            "quats": np.array([[1, 0, 0, 0]], dtype=np.float32),
            "opacities": np.array([[0.95]], dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "sh_degree_3.ply")
            write_ply(path, params)
            loaded = read_ply(path)

        np.testing.assert_allclose(loaded["sh"], params["sh"], atol=1e-6)
        np.testing.assert_allclose(loaded["means"], params["means"], atol=1e-6)
        np.testing.assert_allclose(loaded["scales"], params["scales"], rtol=1e-6)
        np.testing.assert_allclose(loaded["opacities"], params["opacities"], atol=1e-6)

    def test_ply_reader_rejects_malformed_binary_body(self):
        params = {
            "means": np.zeros((1, 3), dtype=np.float32),
            "sh": np.zeros((1, 1, 3), dtype=np.float32),
            "scales": np.full((1, 3), 0.001, dtype=np.float32),
            "quats": np.array([[1, 0, 0, 0]], dtype=np.float32),
            "opacities": np.array([[0.95]], dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.ply"
            write_ply(str(path), params)
            with path.open("ab") as ply_file:
                ply_file.write(b"\x00")

            with self.assertRaisesRegex(ValueError, "data size mismatch"):
                read_ply(str(path))

    def test_ply_reader_rejects_non_finite_properties(self):
        params = {
            "means": np.array([[np.nan, 0, 0]], dtype=np.float32),
            "sh": np.zeros((1, 1, 3), dtype=np.float32),
            "scales": np.full((1, 3), 0.001, dtype=np.float32),
            "quats": np.array([[1, 0, 0, 0]], dtype=np.float32),
            "opacities": np.array([[0.95]], dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "non_finite.ply")
            write_ply(path, params)

            with self.assertRaisesRegex(ValueError, "non-finite values"):
                read_ply(path)

    def test_evaluate_saves_side_by_side_images(self):
        cams = {
            "viewmats": torch.eye(4).unsqueeze(0),
            "Ks": torch.eye(3).unsqueeze(0),
            "images": torch.full((1, 2, 3, 3), 0.5),
            "width": 3,
            "height": 2,
        }
        rendered = torch.zeros((2, 3, 3))
        with tempfile.TemporaryDirectory() as directory:
            with patch("train.render_view", return_value=rendered):
                evaluate({}, cams, sh_degree=0, image_dir=directory)

            with Image.open(Path(directory) / "compare_00.png") as image:
                pixels = np.asarray(image)

        self.assertEqual(pixels.shape, (2, 6, 3))
        np.testing.assert_array_equal(pixels[:, :3], 128)
        np.testing.assert_array_equal(pixels[:, 3:], 0)

    def test_render_view_composites_spatial_background_from_alpha(self):
        params = {
            "means": torch.zeros((1, 3)),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "scales": torch.zeros((1, 3)),
            "opacities": torch.zeros((1, 1)),
            "sh": torch.zeros((1, 1, 3)),
        }
        rendered = torch.full((1, 2, 2, 3), 0.2)
        alphas = torch.full((1, 2, 2, 1), 0.25)
        background = torch.arange(12, dtype=torch.float32).reshape((2, 2, 3)) / 10.0
        with patch("train.rasterization") as rasterizer:
            rasterizer.return_value = (rendered, alphas, {})
            image = render_view(
                params,
                torch.eye(4),
                torch.eye(3),
                width=2,
                height=2,
                background=background,
            )

        self.assertIsNone(rasterizer.call_args.kwargs["backgrounds"])
        torch.testing.assert_close(image, rendered[0] + (1.0 - alphas[0]) * background)

    def test_unpacked_render_view_composites_background_plate(self):
        params = {
            "means": torch.zeros((1, 3)),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "scales": torch.zeros((1, 3)),
            "opacities": torch.zeros((1, 1)),
            "sh": torch.zeros((1, 1, 3)),
        }
        rendered = torch.full((1, 2, 2, 3), 0.1)
        alphas = torch.full((1, 2, 2, 1), 0.5)
        background = torch.full((2, 2, 3), 0.8)
        with patch("train.rasterization") as rasterizer:
            rasterizer.return_value = (rendered, alphas, {"test": True})
            image, info = render_view(
                params,
                torch.eye(4),
                torch.eye(3),
                width=2,
                height=2,
                return_info=True,
                background=background,
            )

        self.assertFalse(rasterizer.call_args.kwargs["packed"])
        self.assertIsNone(rasterizer.call_args.kwargs["backgrounds"])
        self.assertEqual(info, {"test": True})
        torch.testing.assert_close(image, torch.full((2, 2, 3), 0.5))

    def test_standalone_evaluation_composites_spatial_background(self):
        params = {
            "means": torch.zeros((1, 3)),
            "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "scales": torch.zeros((1, 3)),
            "opacities": torch.zeros((1, 1)),
            "sh": torch.zeros((1, 1, 3)),
        }
        rendered = torch.full((1, 2, 2, 3), 0.3)
        alphas = torch.full((1, 2, 2, 1), 0.4)
        background = torch.full((2, 2, 3), 0.5)
        with patch(
            "evaluate.rasterization", return_value=(rendered, alphas, {})
        ) as rasterizer:
            image = evaluation_script.render_view(
                params,
                torch.eye(4),
                torch.eye(3),
                width=2,
                height=2,
                sh_degree=0,
                background=background,
            )

        self.assertTrue(rasterizer.call_args.kwargs["packed"])
        self.assertIsNone(rasterizer.call_args.kwargs["backgrounds"])
        torch.testing.assert_close(image, torch.full((2, 2, 3), 0.6))

    def test_refinement_duplicates_high_gradient_small_gaussians(self):
        init = initialize_gaussians(
            np.zeros((2, 3), dtype=np.float32),
            np.full((2, 3), 0.5, dtype=np.float32),
            sh_degree=0,
        )
        params = build_parameters(init, "cpu")
        args = argparse.Namespace(
            lr_means=1e-3,
            lr_sh=2.5e-3,
            lr_scales=5e-3,
            lr_quats=1e-3,
            lr_opacities=5e-2,
        )
        optimizers = build_optimizers(params, args)
        strategy = DefaultStrategy(
            refine_start_iter=0,
            refine_stop_iter=2,
            refine_every=1,
            reset_every=10,
            grow_grad2d=1e-4,
        )
        state = strategy.initialize_state(scene_scale=1.0)
        means2d = torch.zeros((1, 2, 2), requires_grad=True)
        info = {
            "means2d": means2d,
            "radii": torch.ones((1, 2, 2)),
            "gaussian_ids": torch.arange(2),
            "width": 100,
            "height": 100,
            "n_cameras": 1,
        }

        strategy.step_pre_backward(params, optimizers, state, 1, info)
        loss = means2d.sum() + sum(value.square().sum() * 0.0 for value in params.values())
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, 1, info, packed=False)

        self.assertEqual(len(params["means"]), 4)

    def test_checkpoint_round_trip_restores_dynamic_gaussians(self):
        init = initialize_gaussians(
            np.zeros((2, 3), dtype=np.float32),
            np.full((2, 3), 0.5, dtype=np.float32),
            sh_degree=0,
        )
        params = build_parameters(init, "cpu")
        args = argparse.Namespace(
            lr_means=1e-3,
            lr_sh=2.5e-3,
            lr_scales=5e-3,
            lr_quats=1e-3,
            lr_opacities=5e-2,
            max_sh_degree=0,
            sh_degree_interval=1000,
            init_scale=0.001,
            auto_init_scale=False,
            init_opacity=1.0,
            refine_start_iter=0,
            refine_every=1,
            prune_opacity=0.005,
            grow_grad2d=0.0001,
            opacity_reset_every=3000,
        )
        optimizers = build_optimizers(params, args)
        strategy = DefaultStrategy(
            refine_start_iter=args.refine_start_iter,
            refine_stop_iter=2,
            refine_every=args.refine_every,
            reset_every=args.opacity_reset_every,
            grow_grad2d=args.grow_grad2d,
        )
        state = strategy.initialize_state(scene_scale=1.0)
        means2d = torch.zeros((1, 2, 2), requires_grad=True)
        info = {
            "means2d": means2d,
            "radii": torch.ones((1, 2, 2)),
            "gaussian_ids": torch.arange(2),
            "width": 100,
            "height": 100,
            "n_cameras": 1,
        }
        strategy.step_pre_backward(params, optimizers, state, 1, info)
        (means2d.sum() + sum(p.sum() * 0.0 for p in params.values())).backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, 1, info, packed=False)
        self.assertEqual(len(params["means"]), 4)

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "training.ckpt")
            save_checkpoint(path, 1, params, optimizers, state, args)
            checkpoint, restored_params, restored_state = load_checkpoint(
                path, torch.device("cpu"), args
            )
            restored_optimizers = build_optimizers(restored_params, args)
            for name, optimizer in restored_optimizers.items():
                optimizer.load_state_dict(checkpoint["optimizers"][name])

        self.assertEqual(checkpoint["step"], 1)
        self.assertEqual(len(restored_params["means"]), 4)
        self.assertEqual(restored_state["grad2d"].shape, (4,))
        self.assertEqual(
            restored_optimizers["means"]
            .state[restored_params["means"]]["exp_avg"]
            .shape,
            restored_params["means"].shape,
        )


if __name__ == "__main__":
    unittest.main()

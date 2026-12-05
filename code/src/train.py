import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat.strategy import DefaultStrategy

from cameras import load_cameras
from gsplat_quiet import import_rasterization
from io_utils import (
    estimate_scale,
    initialize_gaussians,
    load_points,
    transform_obj_to_supersplat,
    write_ply,
)
from metrics import psnr, ssim

rasterization = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optimize Gaussian splats against Blender reference renders."
    )
    parser.add_argument(
        "--points",
        default="output/monkey.npy",
        help="Initial point cloud (.npy); must match the rendered mesh",
    )
    parser.add_argument("--cameras", default="output/cameras.json", help="Camera metadata")
    parser.add_argument("--renders", default="output/renders", help="Reference render directory")
    parser.add_argument("-o", "--out", default="output/trained.ply", help="Output Gaussian PLY")
    parser.add_argument("--iterations", type=int, default=2000, help="Training iterations")
    parser.add_argument(
        "--init-scale",
        type=float,
        default=0.001,
        help="Initial Gaussian scale (default 0.001, matching convert.py)",
    )
    parser.add_argument(
        "--auto-init-scale",
        action="store_true",
        help="Estimate initial scale from nearest-neighbor point spacing",
    )
    parser.add_argument("--init-opacity", type=float, default=0.95, help="Initial opacity")
    parser.add_argument("--ssim-weight", type=float, default=0.2, help="Weight for (1 - SSIM)")
    parser.add_argument(
        "--max-sh-degree", type=int, default=3, help="Maximum SH degree (0-3)"
    )
    parser.add_argument(
        "--sh-degree-interval",
        type=int,
        default=1000,
        help="Iterations between SH degree increases",
    )
    parser.add_argument("--lr-means", type=float, default=1e-3)
    parser.add_argument("--lr-scales", type=float, default=5e-3)
    parser.add_argument("--lr-quats", type=float, default=1e-3)
    parser.add_argument("--lr-opacities", type=float, default=5e-2)
    parser.add_argument("--lr-sh", type=float, default=2.5e-3)
    parser.add_argument("--lr-final", type=float, default=0.01, help="Fraction of LR at the end")
    parser.add_argument("--refine-start-iter", type=int, default=500)
    parser.add_argument("--refine-every", type=int, default=100)
    parser.add_argument("--prune-opacity", type=float, default=0.005)
    parser.add_argument("--grow-grad2d", type=float, default=0.0002)
    parser.add_argument("--opacity-reset-every", type=int, default=3000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument(
        "--eval-outdir",
        default="output/train_eval",
        help="Directory for side-by-side images saved at each evaluation",
    )
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--checkpoint-path", default="output/training.ckpt")
    parser.add_argument("--resume", help="Resume from a training checkpoint")
    parser.add_argument("--quiet", action="store_true", help="Only print evaluation and final results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def build_parameters(init, device):
    return {
        name: torch.nn.Parameter(
            torch.as_tensor(value, device=device).detach().clone(),
            requires_grad=True,
        )
        for name, value in init.items()
    }


def build_optimizers(params, args):
    learning_rates = {
        "means": args.lr_means,
        "sh": args.lr_sh,
        "scales": args.lr_scales,
        "quats": args.lr_quats,
        "opacities": args.lr_opacities,
    }
    return {
        name: torch.optim.Adam([params[name]], lr=learning_rate)
        for name, learning_rate in learning_rates.items()
    }


def render_view(
    params, viewmat, K, width, height, sh_degree=0, return_info=False,
    background=None,
):
    packed = not return_info
    if background is None:
        backgrounds = None
    elif packed:
        backgrounds = background
    else:
        backgrounds = background[None]

    colors, _, info = rasterization(
        means=params["means"],
        quats=F.normalize(params["quats"], dim=-1),
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]).squeeze(-1),
        colors=params["sh"],
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=sh_degree,
        near_plane=0.01,
        far_plane=1e3,
        packed=packed,
        backgrounds=backgrounds,
    )
    return (colors[0], info) if return_info else colors[0]


@torch.no_grad()
def evaluate(params, cams, sh_degree, image_dir=None):
    if image_dir is not None:
        os.makedirs(image_dir, exist_ok=True)
    psnr_values = []
    ssim_values = []
    for i in range(cams["viewmats"].shape[0]):
        image = render_view(
            params, cams["viewmats"][i], cams["Ks"][i], cams["width"], cams["height"],
            sh_degree=sh_degree,
            background=(
                cams["backgrounds"][i] if "backgrounds" in cams else None
            ),
        ).clamp(0.0, 1.0)
        target = cams["images"][i]
        psnr_values.append(psnr(image, target))
        ssim_values.append(ssim(image, target).item())
        if image_dir is not None:
            comparison = torch.cat([target, image], dim=1)
            pixels = (
                comparison.detach().cpu().numpy() * 255.0
            ).round().astype(np.uint8)
            Image.fromarray(pixels).save(
                os.path.join(image_dir, "compare_%02d.png" % i)
            )
    return float(np.mean(psnr_values)), float(np.mean(ssim_values))


def scheduled_sh_degree(step, max_degree, interval):
    return min((step - 1) // interval, max_degree)


def activated(params):
    return {
        "means": params["means"].detach().cpu().numpy(),
        "sh": params["sh"].detach().cpu().numpy(),
        "scales": torch.exp(params["scales"]).detach().cpu().numpy(),
        "quats": F.normalize(params["quats"], dim=-1).detach().cpu().numpy(),
        "opacities": torch.sigmoid(params["opacities"]).detach().cpu().numpy(),
    }


def save_checkpoint(path, step, params, optimizers, strategy_state, args):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    temporary_path = path + ".tmp"
    torch.save(
        {
            "step": step,
            "max_sh_degree": args.max_sh_degree,
            "sh_degree_interval": args.sh_degree_interval,
            "init_scale": args.init_scale,
            "auto_init_scale": args.auto_init_scale,
            "init_opacity": args.init_opacity,
            "refine_start_iter": args.refine_start_iter,
            "refine_every": args.refine_every,
            "prune_opacity": args.prune_opacity,
            "grow_grad2d": args.grow_grad2d,
            "opacity_reset_every": args.opacity_reset_every,
            "params": {name: value.detach().cpu() for name, value in params.items()},
            "optimizers": {
                name: optimizer.state_dict()
                for name, optimizer in optimizers.items()
            },
            "strategy_state": {
                name: value.detach().cpu() if torch.is_tensor(value) else value
                for name, value in strategy_state.items()
            },
            "torch_rng_state": torch.get_rng_state().cpu(),
            "cuda_rng_states": [
                state.cpu() for state in torch.cuda.get_rng_state_all()
            ] if torch.cuda.is_available() else [],
        },
        temporary_path,
    )
    os.replace(temporary_path, path)


def load_checkpoint(path, device, args):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("max_sh_degree") != args.max_sh_degree:
        raise ValueError("Checkpoint max SH degree does not match --max-sh-degree")
    if checkpoint.get("sh_degree_interval") != args.sh_degree_interval:
        raise ValueError("Checkpoint SH schedule does not match --sh-degree-interval")
    if checkpoint.get("auto_init_scale") != args.auto_init_scale:
        raise ValueError("Checkpoint scale initialization mode does not match")
    if not args.auto_init_scale and checkpoint.get("init_scale") != args.init_scale:
        raise ValueError("Checkpoint initial scale does not match --init-scale")
    if checkpoint.get("init_opacity") != args.init_opacity:
        raise ValueError("Checkpoint initial opacity does not match --init-opacity")
    for name in (
        "refine_start_iter",
        "refine_every",
        "prune_opacity",
        "grow_grad2d",
        "opacity_reset_every",
    ):
        if checkpoint.get(name) != getattr(args, name):
            raise ValueError("Checkpoint refinement settings do not match --%s" % name.replace("_", "-"))

    params = build_parameters(checkpoint["params"], device)
    strategy_state = {
        name: value.to(device) if torch.is_tensor(value) else value
        for name, value in checkpoint["strategy_state"].items()
    }
    return checkpoint, params, strategy_state


def main():
    global rasterization

    args = parse_args()
    if args.iterations < 1:
        raise ValueError("--iterations must be at least 1")
    if not 0 <= args.max_sh_degree <= 3:
        raise ValueError("--max-sh-degree must be between 0 and 3")
    if args.sh_degree_interval < 1:
        raise ValueError("--sh-degree-interval must be at least 1")
    if args.init_scale <= 0.0:
        raise ValueError("--init-scale must be greater than zero")
    if not 0.0 < args.init_opacity < 1.0:
        raise ValueError("--init-opacity must be between zero and one")
    if args.refine_start_iter < 0 or args.refine_every < 1:
        raise ValueError("Refinement start must be non-negative and interval positive")
    if args.opacity_reset_every < 1:
        raise ValueError("--opacity-reset-every must be at least 1")
    if not 0.0 <= args.prune_opacity < 1.0:
        raise ValueError("--prune-opacity must be in [0, 1)")
    if args.grow_grad2d <= 0.0:
        raise ValueError("--grow-grad2d must be greater than zero")
    if not 0.0 < args.lr_final <= 1.0:
        raise ValueError("--lr-final must be in (0, 1]")
    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be non-negative")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for gsplat rasterization. Run on a GPU (e.g. Colab) "
            "or pass --device cpu only if a CPU rasterizer is available."
        )
    device = torch.device(args.device)
    rasterization = import_rasterization()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.perf_counter()
    points, colors, normals = load_points(args.points)
    points = transform_obj_to_supersplat(points)
    if normals is not None:
        normals = transform_obj_to_supersplat(normals)
    if args.auto_init_scale:
        init_scale = estimate_scale(points, seed=args.seed)
        print("estimated initial scale: %.5f" % init_scale)
    else:
        init_scale = args.init_scale
    if init_scale <= 0.0:
        raise ValueError("Estimated initial scale must be greater than zero")

    scene_scale = float(np.linalg.norm(np.ptp(points, axis=0)))
    if not np.isfinite(scene_scale) or scene_scale <= 0.0:
        raise ValueError("Input points must span a non-zero finite scene")

    checkpoint = None
    if args.resume:
        checkpoint, params, strategy_state = load_checkpoint(
            args.resume, device, args
        )
        if checkpoint["step"] > args.iterations:
            raise ValueError("Checkpoint step exceeds --iterations")
    else:
        init = initialize_gaussians(
            points,
            colors,
            normals,
            init_scale,
            args.init_opacity,
            sh_degree=args.max_sh_degree,
        )
        params = build_parameters(init, device)

    cams = load_cameras(args.cameras, args.renders, device=device)
    cams["viewmats"] = torch.tensor(cams["viewmats"], device=device)
    cams["Ks"] = torch.tensor(cams["Ks"], device=device)
    cams["images"] = torch.tensor(cams["images"], device=device)
    cams["backgrounds"] = torch.tensor(cams["backgrounds"], device=device)

    print(
        "loaded %d Gaussians, %d cameras at %dx%d"
        % (params["means"].shape[0], cams["viewmats"].shape[0], cams["width"], cams["height"])
    )

    optimizers = build_optimizers(params, args)
    if checkpoint is not None:
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])

    strategy = DefaultStrategy(
        prune_opa=args.prune_opacity,
        grow_grad2d=args.grow_grad2d,
        refine_start_iter=args.refine_start_iter,
        refine_stop_iter=args.iterations,
        refine_every=args.refine_every,
        reset_every=args.opacity_reset_every,
        verbose=not args.quiet,
    )
    strategy.check_sanity(params, optimizers)
    if checkpoint is None:
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)
        start_step = 1
    else:
        start_step = checkpoint["step"] + 1
        if torch.cuda.is_available() and checkpoint["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        torch.set_rng_state(checkpoint["torch_rng_state"])

    base_lrs = {
        "means": args.lr_means,
        "sh": args.lr_sh,
        "scales": args.lr_scales,
        "quats": args.lr_quats,
        "opacities": args.lr_opacities,
    }
    n_cams = cams["viewmats"].shape[0]

    for step in range(start_step, args.iterations + 1):
        cam_idx = int(torch.randint(0, n_cams, (1,), device=device).item())
        sh_degree = scheduled_sh_degree(
            step, args.max_sh_degree, args.sh_degree_interval
        )
        image, info = render_view(
            params, cams["viewmats"][cam_idx], cams["Ks"][cam_idx],
            cams["width"], cams["height"], sh_degree=sh_degree, return_info=True,
            background=cams["backgrounds"][cam_idx],
        )
        target = cams["images"][cam_idx]
        l1 = (image - target).abs().mean()
        ssim_loss = 1.0 - ssim(image, target)
        loss = l1 + args.ssim_weight * ssim_loss

        strategy.step_pre_backward(params, optimizers, strategy_state, step, info)
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        strategy.step_post_backward(
            params, optimizers, strategy_state, step, info, packed=False
        )

        with torch.no_grad():
            params["quats"].div_(params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-8))

        decay = args.lr_final ** (step / args.iterations)
        for name, optimizer in optimizers.items():
            optimizer.param_groups[0]["lr"] = base_lrs[name] * decay

        if not args.quiet and (step % args.log_every == 0 or step == 1):
            print(
                "step %d/%d gaussians=%d sh=%d loss=%.5f l1=%.5f ssim=%.4f"
                % (
                    step, args.iterations, len(params["means"]), sh_degree,
                    loss.item(), l1.item(), 1.0 - ssim_loss.item(),
                )
            )

        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save_checkpoint(
                args.checkpoint_path, step, params, optimizers, strategy_state, args
            )

        if args.eval_every > 0 and step % args.eval_every == 0:
            image_dir = os.path.join(args.eval_outdir, "step_%06d" % step)
            mean_psnr, mean_ssim = evaluate(
                params, cams, sh_degree, image_dir=image_dir
            )
            print("  eval PSNR=%.2f SSIM=%.4f" % (mean_psnr, mean_ssim))
            print("  evaluation images -> %s" % image_dir)

    final_image_dir = os.path.join(args.eval_outdir, "final")
    mean_psnr, mean_ssim = evaluate(
        params, cams, args.max_sh_degree, image_dir=final_image_dir
    )
    print("final PSNR=%.2f SSIM=%.4f" % (mean_psnr, mean_ssim))
    print("final evaluation images -> %s" % final_image_dir)

    save_checkpoint(
        args.checkpoint_path, max(args.iterations, start_step - 1),
        params, optimizers, strategy_state, args,
    )
    write_ply(args.out, activated(params))
    elapsed = time.perf_counter() - t0
    print("wrote %d Gaussians -> %s in %.2fs" % (params["means"].shape[0], args.out, elapsed))


if __name__ == "__main__":
    main()

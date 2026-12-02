import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from cameras import load_cameras
from gsplat_quiet import import_rasterization
from io_utils import estimate_scale, initialize_gaussians, load_points, write_ply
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
        default=None,
        help="Initial Gaussian scale (default: estimate from point spacing)",
    )
    parser.add_argument("--init-opacity", type=float, default=0.95, help="Initial opacity")
    parser.add_argument("--ssim-weight", type=float, default=0.2, help="Weight for (1 - SSIM)")
    parser.add_argument("--lr-means", type=float, default=1e-3)
    parser.add_argument("--lr-scales", type=float, default=5e-3)
    parser.add_argument("--lr-quats", type=float, default=1e-3)
    parser.add_argument("--lr-opacities", type=float, default=5e-2)
    parser.add_argument("--lr-sh", type=float, default=2.5e-3)
    parser.add_argument("--lr-final", type=float, default=0.01, help="Fraction of LR at the end")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--quiet", action="store_true", help="Only print evaluation and final results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def build_parameters(init, device):
    return {
        "means": torch.tensor(init["means"], device=device, requires_grad=True),
        "sh": torch.tensor(init["sh"], device=device, requires_grad=True),
        "scales": torch.tensor(init["scales"], device=device, requires_grad=True),
        "quats": torch.tensor(init["quats"], device=device, requires_grad=True),
        "opacities": torch.tensor(init["opacities"], device=device, requires_grad=True),
    }


def render_view(params, viewmat, K, width, height):
    colors, _, _ = rasterization(
        means=params["means"],
        quats=F.normalize(params["quats"], dim=-1),
        scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]).squeeze(-1),
        colors=params["sh"],
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=0,
        near_plane=0.01,
        far_plane=1e3,
    )
    return colors[0]


@torch.no_grad()
def evaluate(params, cams):
    psnr_values = []
    ssim_values = []
    for i in range(cams["viewmats"].shape[0]):
        image = render_view(
            params, cams["viewmats"][i], cams["Ks"][i], cams["width"], cams["height"]
        ).clamp(0.0, 1.0)
        target = cams["images"][i]
        psnr_values.append(psnr(image, target))
        ssim_values.append(ssim(image, target).item())
    return float(np.mean(psnr_values)), float(np.mean(ssim_values))


def activated(params):
    return {
        "means": params["means"].detach().cpu().numpy(),
        "sh": params["sh"].detach().cpu().numpy(),
        "scales": torch.exp(params["scales"]).detach().cpu().numpy(),
        "quats": F.normalize(params["quats"], dim=-1).detach().cpu().numpy(),
        "opacities": torch.sigmoid(params["opacities"]).detach().cpu().numpy(),
    }


def main():
    global rasterization

    args = parse_args()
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
    init_scale = args.init_scale
    if init_scale is None:
        init_scale = estimate_scale(points, seed=args.seed)
        print("estimated initial scale: %.5f" % init_scale)
    init = initialize_gaussians(
        points, colors, normals, init_scale, args.init_opacity
    )
    params = build_parameters(init, device)
    cams = load_cameras(args.cameras, args.renders, device=device)
    cams["viewmats"] = torch.tensor(cams["viewmats"], device=device)
    cams["Ks"] = torch.tensor(cams["Ks"], device=device)
    cams["images"] = torch.tensor(cams["images"], device=device)

    print(
        "loaded %d Gaussians, %d cameras at %dx%d"
        % (params["means"].shape[0], cams["viewmats"].shape[0], cams["width"], cams["height"])
    )

    optimizer = torch.optim.Adam(
        [
            {"params": [params["means"]], "lr": args.lr_means},
            {"params": [params["sh"]], "lr": args.lr_sh},
            {"params": [params["scales"]], "lr": args.lr_scales},
            {"params": [params["quats"]], "lr": args.lr_quats},
            {"params": [params["opacities"]], "lr": args.lr_opacities},
        ]
    )
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    n_cams = cams["viewmats"].shape[0]

    for step in range(1, args.iterations + 1):
        cam_idx = int(torch.randint(0, n_cams, (1,), device=device).item())
        image = render_view(
            params, cams["viewmats"][cam_idx], cams["Ks"][cam_idx],
            cams["width"], cams["height"],
        )
        target = cams["images"][cam_idx]
        l1 = (image - target).abs().mean()
        ssim_loss = 1.0 - ssim(image, target)
        loss = l1 + args.ssim_weight * ssim_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            params["quats"].div_(params["quats"].norm(dim=-1, keepdim=True).clamp_min(1e-8))

        decay = args.lr_final ** (step / args.iterations)
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * decay

        if not args.quiet and (step % args.log_every == 0 or step == 1):
            print(
                "step %d/%d loss=%.5f l1=%.5f ssim=%.4f"
                % (step, args.iterations, loss.item(), l1.item(), 1.0 - ssim_loss.item())
            )

        if args.eval_every > 0 and step % args.eval_every == 0:
            mean_psnr, mean_ssim = evaluate(params, cams)
            print("  eval PSNR=%.2f SSIM=%.4f" % (mean_psnr, mean_ssim))

    mean_psnr, mean_ssim = evaluate(params, cams)
    print("final PSNR=%.2f SSIM=%.4f" % (mean_psnr, mean_ssim))

    write_ply(args.out, activated(params))
    elapsed = time.perf_counter() - t0
    print("wrote %d Gaussians -> %s in %.2fs" % (params["means"].shape[0], args.out, elapsed))


if __name__ == "__main__":
    main()

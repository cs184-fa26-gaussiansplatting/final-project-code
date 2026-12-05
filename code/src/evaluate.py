import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cameras import load_cameras
from gsplat_quiet import import_rasterization
from io_utils import read_ply
from metrics import psnr, ssim

rasterization = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render a trained Gaussian PLY and compare against reference renders."
    )
    parser.add_argument("--ply", default="output/trained.ply", help="Trained Gaussian PLY")
    parser.add_argument("--cameras", default="output/cameras.json", help="Camera metadata")
    parser.add_argument("--renders", default="output/renders", help="Reference render directory")
    parser.add_argument("--outdir", default="output/eval", help="Comparison image output directory")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def render_view(params, viewmat, K, width, height, sh_degree, background=None):
    backgrounds = None
    if background is not None:
        backgrounds = background.view(1, 1, 1, 3).expand(
            1, height, width, 3
        ).contiguous()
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
        sh_degree=sh_degree,
        near_plane=0.01,
        far_plane=1e3,
        backgrounds=backgrounds,
    )
    return colors[0]


def main():
    global rasterization

    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for gsplat rasterization.")
    device = torch.device(args.device)
    rasterization = import_rasterization()

    data = read_ply(args.ply)
    coefficient_count = data["sh"].shape[1]
    sh_degree = int(np.sqrt(coefficient_count)) - 1
    if (sh_degree + 1) ** 2 != coefficient_count:
        raise ValueError("PLY SH coefficient count must be a perfect square")
    params = {
        "means": torch.tensor(data["means"], device=device),
        "sh": torch.tensor(data["sh"], device=device),
        "scales": torch.log(torch.tensor(data["scales"], device=device).clamp_min(1e-12)),
        "quats": torch.tensor(data["quats"], device=device),
        "opacities": torch.logit(
            torch.tensor(data["opacities"], device=device).clamp(1e-6, 1.0 - 1e-6)
        ),
    }
    cams = load_cameras(args.cameras, args.renders, device=device)
    viewmats = torch.tensor(cams["viewmats"], device=device)
    Ks = torch.tensor(cams["Ks"], device=device)
    images = torch.tensor(cams["images"], device=device)
    backgrounds = torch.tensor(cams["backgrounds"], device=device)

    os.makedirs(args.outdir, exist_ok=True)
    psnr_values = []
    ssim_values = []
    with torch.no_grad():
        for i in range(viewmats.shape[0]):
            render = render_view(
                params, viewmats[i], Ks[i], cams["width"], cams["height"], sh_degree,
                background=backgrounds[i],
            ).clamp(0.0, 1.0)
            target = images[i]
            p = psnr(render, target)
            s = ssim(render, target).item()
            psnr_values.append(p)
            ssim_values.append(s)
            print("cam %02d PSNR=%.2f SSIM=%.4f" % (i, p, s))

            pair = torch.cat([target, render], dim=1)
            Image.fromarray((pair.cpu().numpy() * 255.0).round().astype(np.uint8)).save(
                os.path.join(args.outdir, "compare_%02d.png" % i)
            )

    print(
        "mean PSNR=%.2f SSIM=%.4f"
        % (float(np.mean(psnr_values)), float(np.mean(ssim_values)))
    )
    print("comparison images -> %s" % args.outdir)


if __name__ == "__main__":
    main()

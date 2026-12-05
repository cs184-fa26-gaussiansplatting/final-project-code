import json
import os

import numpy as np
from PIL import Image

from io_utils import BLENDER_TO_SUPERSPLAT

def intrinsics_for(cam):
    """Return the Blender-exported 3x3 intrinsic matrix in pixels."""
    intrinsics = np.asarray(cam["K"], dtype=np.float32)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("Camera K must be a finite 3x3 matrix")
    return intrinsics


def estimate_background(image):
    """Estimate a constant background color from the outer 5% of an image."""
    height, width = image.shape[:2]
    border = max(1, int(min(height, width) * 0.05))
    pixels = np.concatenate(
        [
            image[:border].reshape(-1, 3),
            image[-border:].reshape(-1, 3),
            image[:, :border].reshape(-1, 3),
            image[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(pixels, axis=0).astype(np.float32)


def transform_viewmat_to_supersplat(viewmat):
    world_transform = np.eye(4, dtype=np.float32)
    world_transform[:3, :3] = BLENDER_TO_SUPERSPLAT
    return np.asarray(viewmat, dtype=np.float32) @ np.linalg.inv(world_transform)


def load_cameras(cameras_json, renders_dir, device="cuda"):
    """Load camera poses, intrinsics, and reference images.

    Returns a dict with ``viewmats`` in SuperSplat coordinates (C,4,4),
    ``Ks`` (C,3,3), ``images`` (C,H,W,3) in [0,1], plus ``width`` and
    ``backgrounds`` (C,3), ``width``, and ``height``. Background colors are
    estimated from the outer image border to match the Blender HDRI backdrop.
    """
    with open(cameras_json, "r") as f:
        data = json.load(f)
    entries = data["cameras"] if isinstance(data, dict) else data
    if any("viewmat" not in cam or "K" not in cam for cam in entries):
        raise ValueError(
            "Camera metadata is missing Blender-exported viewmat/K calibration. "
            "Regenerate cameras.json and renders with setup_scene.py before training or evaluation."
        )

    viewmats = []
    intrinsics = []
    images = []
    backgrounds = []
    width = height = None

    for cam in entries:
        image_name = cam.get("image")
        if image_name is None:
            raise ValueError("Camera entry is missing an 'image' field")
        image_path = image_name
        if not os.path.isabs(image_path):
            image_path = os.path.join(renders_dir, image_name)
        if not os.path.exists(image_path):
            raise FileNotFoundError("Reference image not found: %s" % image_path)

        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        h, w = rgb.shape[:2]
        if width is None:
            width, height = w, h
        elif (w, h) != (width, height):
            raise ValueError(
                "All reference images must share a resolution; got %dx%d and %dx%d"
                % (width, height, w, h)
            )

        viewmat = np.asarray(cam["viewmat"], dtype=np.float32)
        if viewmat.shape != (4, 4) or not np.isfinite(viewmat).all():
            raise ValueError("Camera viewmat must be a finite 4x4 matrix")
        viewmats.append(transform_viewmat_to_supersplat(viewmat))
        intrinsics.append(intrinsics_for(cam))
        images.append(rgb)
        backgrounds.append(estimate_background(rgb))

    if not images:
        raise ValueError("No cameras found in %s" % cameras_json)

    return {
        "viewmats": np.stack(viewmats),
        "Ks": np.stack(intrinsics),
        "images": np.stack(images),
        "backgrounds": np.stack(backgrounds),
        "width": width,
        "height": height,
    }

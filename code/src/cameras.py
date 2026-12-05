import json
import os
import warnings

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
    ``Ks`` (C,3,3), ``images`` and per-camera ``backgrounds`` (C,H,W,3) in
    [0,1], ``width``, and ``height``. Older metadata without background plates
    falls back to a constant border color with a warning.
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
    missing_backgrounds = 0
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
        background_name = cam.get("background")
        if background_name is None:
            background = np.broadcast_to(
                estimate_background(rgb), (h, w, 3)
            ).copy()
            missing_backgrounds += 1
        else:
            background_path = background_name
            if not os.path.isabs(background_path):
                background_path = os.path.join(renders_dir, background_name)
            if not os.path.exists(background_path):
                raise FileNotFoundError(
                    "Background plate not found: %s" % background_path
                )
            with Image.open(background_path) as background_image:
                background = (
                    np.asarray(background_image.convert("RGB"), dtype=np.float32)
                    / 255.0
                )
            if background.shape != rgb.shape:
                raise ValueError(
                    "Background plate %s has shape %s; expected %s"
                    % (background_path, background.shape, rgb.shape)
                )
        backgrounds.append(background)

    if not images:
        raise ValueError("No cameras found in %s" % cameras_json)
    if missing_backgrounds:
        warnings.warn(
            "%d camera(s) have no per-pixel background plates; using a constant "
            "border color. Regenerate cameras and renders with setup_scene.py "
            "to match an HDRI background." % missing_backgrounds,
            RuntimeWarning,
            stacklevel=2,
        )

    return {
        "viewmats": np.stack(viewmats),
        "Ks": np.stack(intrinsics),
        "images": np.stack(images),
        "backgrounds": np.stack(backgrounds),
        "width": width,
        "height": height,
    }

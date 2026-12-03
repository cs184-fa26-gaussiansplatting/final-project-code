import json
import os

import numpy as np
from PIL import Image

from io_utils import BLENDER_TO_SUPERSPLAT

# Blender creates cameras with these defaults; setup_scene.py never overrides them.
BLENDER_LENS_MM = 50.0
BLENDER_SENSOR_WIDTH_MM = 36.0


def _normalize(v):
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return v
    return v / norm


def look_at_viewmat(location, look_at):
    """Build an OpenCV-style world-to-camera matrix from a Blender look-at pose.

    OpenCV cameras look down +Z with +X right and +Y down. Blender cameras look
    down -Z with +Y up, so the rotation basis is converted accordingly.
    """
    eye = np.asarray(location, dtype=np.float64)
    target = np.asarray(look_at, dtype=np.float64)

    forward = _normalize(target - eye)
    z_blender = -forward

    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_blender = np.cross(up, z_blender)
    if np.linalg.norm(x_blender) < 1e-8:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_blender = np.cross(up, z_blender)
    x_blender = _normalize(x_blender)
    y_blender = np.cross(z_blender, x_blender)

    # OpenCV columns are [right, down, forward].
    rotation = np.stack([x_blender, -y_blender, forward], axis=1)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rotation
    c2w[:3, 3] = eye

    viewmat = np.linalg.inv(c2w)
    return viewmat.astype(np.float32)


def intrinsics_for(cam, width, height):
    """Return a 3x3 intrinsic matrix in pixels.

    Uses explicit values from cameras.json when present, otherwise derives a
    pinhole model from Blender's default 50 mm lens / 36 mm sensor.
    """
    if "K" in cam:
        return np.asarray(cam["K"], dtype=np.float32).reshape(3, 3)

    focal = BLENDER_LENS_MM / BLENDER_SENSOR_WIDTH_MM
    fx = cam.get("fx")
    fy = cam.get("fy")
    if fx is None:
        fx = width * focal
    if fy is None:
        fy = fx
    cx = cam.get("cx", width / 2.0)
    cy = cam.get("cy", height / 2.0)

    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32
    )


def transform_viewmat_to_supersplat(viewmat):
    world_transform = np.eye(4, dtype=np.float32)
    world_transform[:3, :3] = BLENDER_TO_SUPERSPLAT
    return np.asarray(viewmat, dtype=np.float32) @ np.linalg.inv(world_transform)


def load_cameras(cameras_json, renders_dir, device="cuda"):
    """Load camera poses, intrinsics, and reference images.

    Returns a dict with ``viewmats`` in SuperSplat coordinates (C,4,4),
    ``Ks`` (C,3,3), ``images`` (C,H,W,3) in [0,1], plus ``width`` and
    ``height``.
    """
    with open(cameras_json, "r") as f:
        data = json.load(f)
    entries = data["cameras"] if isinstance(data, dict) else data

    viewmats = []
    intrinsics = []
    images = []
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

        viewmat = look_at_viewmat(cam["location"], cam["look_at"])
        viewmats.append(transform_viewmat_to_supersplat(viewmat))
        intrinsics.append(intrinsics_for(cam, w, h))
        images.append(rgb)

    if not images:
        raise ValueError("No cameras found in %s" % cameras_json)

    return {
        "viewmats": np.stack(viewmats),
        "Ks": np.stack(intrinsics),
        "images": np.stack(images),
        "width": width,
        "height": height,
    }

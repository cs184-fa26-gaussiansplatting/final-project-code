import os
import struct

import numpy as np

SH_C0 = 0.28209479177387814
OPACITY_EPSILON = 1e-6
BLENDER_TO_SUPERSPLAT = np.diag([-1.0, -1.0, -1.0]).astype(np.float32)
OBJ_TO_BLENDER = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float32,
)


def transform_obj_to_blender(coordinates):
    """Convert default Blender-imported Y-up OBJ coordinates to Blender Z-up."""
    return np.asarray(coordinates, dtype=np.float32) @ OBJ_TO_BLENDER.T


def transform_to_supersplat(coordinates):
    return np.asarray(coordinates, dtype=np.float32) @ BLENDER_TO_SUPERSPLAT.T


def transform_obj_to_supersplat(coordinates):
    return transform_to_supersplat(transform_obj_to_blender(coordinates))


def opacity_to_logit(opacity):
    opacity = np.asarray(opacity, dtype=np.float32)
    opacity = np.clip(opacity, OPACITY_EPSILON, 1.0 - OPACITY_EPSILON)
    return np.log(opacity) - np.log1p(-opacity)


def load_points(path):
    """Load a points.npy produced by sample.py."""
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.dtype == object:
        data = data.item()
    if not isinstance(data, dict) or "points" not in data:
        raise ValueError("%s does not contain a 'points' array" % path)

    points = np.asarray(data["points"], dtype=np.float32)
    colors = data.get("colors")
    normals = data.get("normals")
    if colors is None:
        colors = np.full_like(points, 0.5)
    colors = np.asarray(colors, dtype=np.float32)
    if colors.max() > 1.0:
        colors = colors / 255.0
    colors = np.clip(colors, 0.0, 1.0)
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32)
    return points, colors, normals


def quats_from_normals(normals):
    """Quaternions (w, x, y, z) that rotate +Z onto each normal."""
    n = np.asarray(normals, dtype=np.float32)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    n = n / norms

    z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    v = np.cross(np.broadcast_to(z, n.shape), n)
    s = n @ z

    q = np.concatenate([v, (1.0 + s)[:, None]], axis=1)  # (x, y, z, w)
    antiparallel = s < -0.99999
    q[antiparallel] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return np.concatenate([q[:, 3:4], q[:, :3]], axis=1).astype(np.float32)


def estimate_scale(points, max_samples=1000, seed=0):
    """Estimate a reasonable initial Gaussian scale from point spacing."""
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]
    if n < 2:
        raise ValueError("At least two points are required to estimate scale")

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(max_samples, n), replace=False)
    sub = points[idx]
    nearest_squared = np.empty(len(idx), dtype=np.float32)
    chunk_size = max(1, min(64, 2_000_000 // n))
    for start in range(0, len(idx), chunk_size):
        end = min(start + chunk_size, len(idx))
        delta = sub[start:end, None, :] - points[None, :, :]
        distances_squared = np.sum(delta * delta, axis=-1)
        distances_squared[np.arange(end - start), idx[start:end]] = np.inf
        nearest_squared[start:end] = distances_squared.min(axis=1)

    nearest = np.sqrt(nearest_squared)
    scale = float(np.median(nearest))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Could not estimate a positive scale from point spacing")
    return scale


def initialize_gaussians(
    points, colors, normals=None, init_scale=0.001, init_opacity=1.0, sh_degree=0
):
    """Build the initial trainable Gaussian parameters from a point cloud."""
    n = points.shape[0]
    if sh_degree < 0:
        raise ValueError("SH degree must be non-negative")
    if not np.isfinite(init_opacity) or not 0.0 < init_opacity <= 1.0:
        raise ValueError("Initial opacity must be in (0, 1]")
    if normals is None:
        quats = np.zeros((n, 4), dtype=np.float32)
        quats[:, 0] = 1.0
    else:
        quats = quats_from_normals(normals)

    sh = np.zeros((n, (sh_degree + 1) ** 2, 3), dtype=np.float32)
    sh[:, 0, :] = (np.asarray(colors, dtype=np.float32) - 0.5) / SH_C0
    return {
        "means": np.asarray(points, dtype=np.float32),
        "sh": sh,
        "scales": np.full((n, 3), np.log(init_scale), dtype=np.float32),
        "quats": quats,
        "opacities": np.full((n, 1), opacity_to_logit(init_opacity), dtype=np.float32),
    }


PLY_TYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def write_ply(path, params):
    """Write Gaussian parameters to a canonical 3DGS / gsplat binary PLY.

    ``scales`` and ``opacities`` must be raw values (not log / logit); they are
    transformed here so the file loads correctly in gsplat and SuperSplat.
    SH coefficients are stored in degree-major order after the DC properties.
    """
    means = np.asarray(params["means"], dtype=np.float32)
    sh = np.asarray(params["sh"], dtype=np.float32)
    if sh.ndim == 2:
        sh = sh[:, None, :]
    if sh.ndim != 3 or sh.shape[0] != len(means) or sh.shape[2] != 3:
        raise ValueError("SH coefficients must have shape (N, K, 3)")
    sh_degree = int(np.sqrt(sh.shape[1])) - 1
    if (sh_degree + 1) ** 2 != sh.shape[1]:
        raise ValueError("SH coefficient count must be a perfect square")

    scales = np.log(np.clip(np.asarray(params["scales"], dtype=np.float32), 1e-12, None))
    quats = np.asarray(params["quats"], dtype=np.float32)
    quats = quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12, None)
    opacities = opacity_to_logit(
        np.asarray(params["opacities"], dtype=np.float32).reshape(-1)
    )

    n = means.shape[0]
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "element vertex %d" % n,
        "property float x",
        "property float y",
        "property float z",
        "property float f_dc_0",
        "property float f_dc_1",
        "property float f_dc_2",
    ]
    header_lines.extend(
        "property float f_rest_%d" % i for i in range((sh.shape[1] - 1) * 3)
    )
    header_lines.extend(
        [
            "property float opacity",
            "property float scale_0",
            "property float scale_1",
            "property float scale_2",
            "property float rot_0",
            "property float rot_1",
            "property float rot_2",
            "property float rot_3",
            "end_header",
        ]
    )
    header = "\n".join(header_lines) + "\n"

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for i in range(n):
            row = [
                means[i, 0], means[i, 1], means[i, 2],
                sh[i, 0, 0], sh[i, 0, 1], sh[i, 0, 2],
            ]
            row.extend(sh[i, 1:, :].reshape(-1))
            row.extend(
                [
                    opacities[i],
                    scales[i, 0], scales[i, 1], scales[i, 2],
                    quats[i, 0], quats[i, 1], quats[i, 2], quats[i, 3],
                ]
            )
            f.write(
                struct.pack("<%df" % len(row), *row)
            )


def read_ply(path):
    """Read a binary/ASCII 3DGS PLY and return activated Gaussian parameters."""
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Unexpected end of PLY header")
            header_lines.append(line)
            if line.strip() == b"end_header":
                break
        body = f.read()

    header = b"".join(header_lines).decode("ascii")
    lines = [line.strip() for line in header.splitlines() if line.strip()]
    fmt = lines[1].split()[1]
    n_vertices = None
    properties = []
    for line in lines[2:]:
        parts = line.split()
        if parts[0] == "element" and parts[1] == "vertex":
            n_vertices = int(parts[2])
        elif parts[0] == "property":
            properties.append((parts[1], parts[2]))
    if n_vertices is None:
        raise ValueError("PLY has no vertex element")

    if fmt == "ascii":
        values = np.array(body.split(), dtype=np.float64).reshape(n_vertices, len(properties))
        columns = {name: values[:, i] for i, (_, name) in enumerate(properties)}
    else:
        endian = "<" if "little" in fmt else ">"
        dtype = [(name, endian + PLY_TYPE_MAP[ptype]) for ptype, name in properties]
        expected_size = n_vertices * np.dtype(dtype).itemsize
        if len(body) != expected_size:
            raise ValueError(
                "Binary PLY vertex data size mismatch: expected %d bytes, found %d"
                % (expected_size, len(body))
            )
        data = np.frombuffer(body, dtype=dtype, count=n_vertices)
        columns = {name: data[name].astype(np.float64) for name in data.dtype.names}

    nonfinite = [
        name for name, values in columns.items() if not np.isfinite(values).all()
    ]
    if nonfinite:
        raise ValueError(
            "PLY contains non-finite values in: %s" % ", ".join(nonfinite)
        )

    def stack(names):
        return np.stack([columns[name] for name in names], axis=1)

    means = stack(["x", "y", "z"]).astype(np.float32)
    sh_dc = stack(["f_dc_0", "f_dc_1", "f_dc_2"]).astype(np.float32)[:, None, :]
    rest_names = sorted(
        (name for name in columns if name.startswith("f_rest_")),
        key=lambda name: int(name[len("f_rest_"):]),
    )
    if rest_names:
        rest_indices = [int(name[len("f_rest_"):]) for name in rest_names]
        if rest_indices != list(range(len(rest_names))) or len(rest_names) % 3:
            raise ValueError("PLY SH rest properties must be contiguous groups of 3")
        rest = stack(rest_names).astype(np.float32).reshape(n_vertices, -1, 3)
        sh = np.concatenate([sh_dc, rest], axis=1)
        degree = int(np.sqrt(sh.shape[1])) - 1
        if (degree + 1) ** 2 != sh.shape[1]:
            raise ValueError("PLY SH coefficient count must be a perfect square")
    else:
        sh = sh_dc
    scales = np.exp(stack(["scale_0", "scale_1", "scale_2"]).astype(np.float32))
    opacities = 1.0 / (1.0 + np.exp(-stack(["opacity"]).astype(np.float32).reshape(-1, 1)))
    quats = stack(["rot_0", "rot_1", "rot_2", "rot_3"]).astype(np.float32)
    quats = quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12, None)

    return {
        "means": means,
        "sh": sh,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
    }

import os
import struct

import numpy as np

SH_C0 = 0.28209479177387814
BLENDER_TO_SUPERSPLAT = np.diag([-1.0, -1.0, -1.0]).astype(np.float32)


def transform_to_supersplat(coordinates):
    return np.asarray(coordinates, dtype=np.float32) @ BLENDER_TO_SUPERSPLAT.T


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
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(max_samples, n), replace=False)
    sub = points[idx]
    d2 = ((sub[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1)
    d2[np.arange(len(idx)), idx] = np.inf
    nearest = np.sqrt(d2.min(axis=1))
    return float(np.median(nearest))


def initialize_gaussians(points, colors, normals=None, init_scale=0.001, init_opacity=0.95):
    """Build the initial trainable Gaussian parameters from a point cloud."""
    n = points.shape[0]
    if normals is None:
        quats = np.zeros((n, 4), dtype=np.float32)
        quats[:, 0] = 1.0
    else:
        quats = quats_from_normals(normals)

    return {
        "means": np.asarray(points, dtype=np.float32),
        "sh": ((np.asarray(colors, dtype=np.float32) - 0.5) / SH_C0)[:, None, :],
        "scales": np.full((n, 3), np.log(init_scale), dtype=np.float32),
        "quats": quats,
        "opacities": np.full((n, 1), np.log(init_opacity / (1.0 - init_opacity)), dtype=np.float32),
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
    """
    means = np.asarray(params["means"], dtype=np.float32)
    sh = np.asarray(params["sh"], dtype=np.float32)
    if sh.ndim == 3:
        sh = sh[:, 0, :]
    scales = np.log(np.clip(np.asarray(params["scales"], dtype=np.float32), 1e-12, None))
    quats = np.asarray(params["quats"], dtype=np.float32)
    quats = quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12, None)
    opacities = np.asarray(params["opacities"], dtype=np.float32).reshape(-1)
    opacities = np.log(np.clip(opacities, 1e-6, 1.0 - 1e-6)) - np.log(
        np.clip(1.0 - opacities, 1e-6, 1.0)
    )

    n = means.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex %d\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    ) % n

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for i in range(n):
            f.write(
                struct.pack(
                    "<ffffffffffffff",
                    means[i, 0], means[i, 1], means[i, 2],
                    sh[i, 0], sh[i, 1], sh[i, 2],
                    opacities[i],
                    scales[i, 0], scales[i, 1], scales[i, 2],
                    quats[i, 0], quats[i, 1], quats[i, 2], quats[i, 3],
                )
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
        data = np.frombuffer(body, dtype=dtype, count=n_vertices)
        columns = {name: data[name].astype(np.float64) for name in data.dtype.names}

    def stack(names):
        return np.stack([columns[name] for name in names], axis=1)

    means = stack(["x", "y", "z"]).astype(np.float32)
    sh = stack(["f_dc_0", "f_dc_1", "f_dc_2"]).astype(np.float32)[:, None, :]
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

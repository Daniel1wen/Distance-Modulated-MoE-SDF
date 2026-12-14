"""Coarse-to-fine zero-set extraction with exact checks on sign-changing edges."""

import igl
import numpy as np
import torch
from torch.nn import functional as F

GRID = 257
HALF = 0.65


def infer(net, points, batch=16384):
    return torch.cat([net(chunk).flatten() for chunk in points.split(batch)])


@torch.inference_mode()
def field(net, device):
    # Sample the entire cube at 65^3. Re-evaluate the band around the estimated
    # zero set at 257^3, with exact endpoint checks on every sign-changing edge.
    axis = torch.linspace(-HALF, HALF, 65, device=device)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    coarse = infer(net, torch.stack((x, y, z), -1).view(-1, 3)).view(1, 1, 65, 65, 65)
    sdf = F.interpolate(coarse, size=(GRID,)*3, mode="trilinear", align_corners=True)[0, 0]
    mask = sdf.abs() <= 0.04
    exact = torch.zeros_like(mask)
    for _ in range(8):
        idx = mask.nonzero()
        xyz = idx.flip(1).float() * (2 * HALF / (GRID-1)) - HALF
        sdf[mask] = infer(net, xyz)
        exact |= mask
        sign = sdf < 0
        marked = torch.zeros_like(mask)
        for dim in range(3):
            a, b = sign.narrow(dim, 0, GRID-1), sign.narrow(dim, 1, GRID-1)
            change = (a != b)
            marked.narrow(dim, 0, GRID-1).logical_or_(change)
            marked.narrow(dim, 1, GRID-1).logical_or_(change)
        mask = marked & ~exact
        if not bool(mask.any()):
            break
    else:
        raise ValueError("Incomplete sign-changing edge refinement")
    return sdf.cpu().numpy(), int(exact.sum().item())


def extract(sdf):
    if not np.isfinite(sdf).all() or not sdf.min() < 0 < sdf.max():
        raise ValueError("Invalid volume")
    # Trim empty margins only. libigl expects x fastest.
    slices = []
    for i in range(3):
        neg = np.flatnonzero((sdf < 0).any(axis=tuple(j for j in range(3) if i != j)))
        slices.append(slice(max(0, neg[0]-1), min(GRID, neg[-1]+2)))
    volume = sdf[tuple(slices)]
    axis = np.linspace(-HALF, HALF, GRID)
    z, y, x = np.meshgrid(*(axis[s] for s in slices), indexing="ij", sparse=True)
    xyz = np.empty(volume.shape + (3,), dtype=np.float64)
    xyz[..., 0], xyz[..., 1], xyz[..., 2] = x, y, z
    v, f, _ = igl.marching_cubes(volume.ravel().astype(float), xyz.reshape(-1, 3),
                                 *volume.shape[::-1], 0.0)
    if not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Invalid surface")
    if np.einsum("ij,ij->", np.cross(v[f[:, 0]], v[f[:, 1]]), v[f[:, 2]]) < 0:
        f = f[:, ::-1]
    return v.astype("f4"), f.astype("i4")


def save_mesh(path, v, f):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    faces = np.empty(len(f), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    faces["count"], faces["indices"] = 3, f
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        stream.write(header.encode("ascii"))
        v.astype("<f4").tofile(stream)
        faces.tofile(stream)
    tmp.replace(path)

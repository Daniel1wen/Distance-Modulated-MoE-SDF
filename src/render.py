"""Render the reconstructed meshes and paired errors in the reference camera."""

from pathlib import Path

import igl
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import uniform_filter

from .experiment import ROOT, METHODS, load_model
from .surfaces import extract, field, save_mesh

VIEWS = {"37384": (32, 16), "76947": (105, 15), "69930": (28, 33),
         "55039": (36, 17), "200081": (34, 25), "135059": (32, 30)}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def camera(category, key):
    if category in ("gear", "bowl"):
        return fixed_camera(category)
    az,el = np.deg2rad(VIEWS[key])
    look = np.array([np.sin(az)*np.cos(el),-np.cos(az)*np.cos(el),np.sin(el)])
    right = unit(np.cross([0,0,1.],look))
    return np.stack([right,np.cross(look,right),look],axis=1).astype("f4")


def fixed_camera(cat):
    # Columns of the local frame are camera right, up, and towards the eye.
    angle, elevation = {"gear": (26, 41), "bowl": (35, 28)}[cat]
    a, e = np.deg2rad([angle, elevation])
    if cat == "gear":
        horiz, up = np.array([np.sin(a), -np.cos(a), 0]), np.array([0, 0, 1])
    else:
        horiz, up = np.array([np.cos(a), 0, np.sin(a)]), np.array([0, 1, 0])
    view = np.cos(e)*horiz + np.sin(e)*up
    right = unit(np.cross(up, view))
    return np.stack([right, np.cross(view, right), view], axis=1).astype("f4")


def make_rays(vertices, frame, width, height):
    uv = (vertices @ frame)[:, :2]
    center = (uv.min(0) + uv.max(0)) * .5
    pitch = max(np.ptp(uv, axis=0) / [width, height]) * 1.105
    y, x = np.mgrid[0:height, 0:width].astype("f4") + .5
    rays = np.empty((height, width, 6), dtype="f4")
    rays[..., :3] = (((x - width/2)*pitch + center[0])[..., None]*frame[:, 0] +
                     ((height/2 - y)*pitch + center[1])[..., None]*frame[:, 1] + 2*frame[:, 2])
    rays[..., 3:] = -frame[:, 2]
    return rays, pitch


def make_tile(mask, values):
    rgb = np.full(mask.shape+(3,), 255, dtype="u1")
    rgb[mask] = np.clip(values+.5, 0, 255).astype("u1")
    return Image.fromarray(rgb)


def project(mesh, v, f, frame, rays, pitch):
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    result = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
    d = result["t_hit"].numpy()
    mask = np.isfinite(d)
    faces = result["primitive_ids"].numpy()[mask]
    uv = result["primitive_uvs"].numpy()[mask]
    bary = np.column_stack((1-uv.sum(1), uv))
    cn = igl.per_corner_normals(v, f, 30.).reshape(-1, 3, 3).astype("f4")
    normals = np.einsum("ij,ijk->ik", bary, cn[faces])
    bad = (~np.isfinite(normals).all(1)) | (np.linalg.norm(normals, axis=1) < 1e-6)
    normals[bad] = result["primitive_normals"].numpy()[mask][bad]
    n = unit(normals @ frame)
    n[n[:, 2] < 0] *= -1
    z = np.where(mask, 2-d, 0.).astype("f4")
    cavity = np.zeros(mask.sum(), dtype="f4")
    for size in (11, 37, 111):
        local = uniform_filter(z, size)[mask] / np.maximum(uniform_filter(mask.astype("f4"), size)[mask], 1e-5)
        cavity += np.clip((local-z[mask])/(size*pitch), 0, .42)
    key = unit(np.array([-.56, .72, .43], dtype="f4"))
    diffuse = np.clip((n @ key + .18)/1.18, 0, 1)
    specular = np.clip(n @ unit(key + [0, 0, 1]), 0, 1)**30
    fill = np.clip(n @ unit(np.array([.82, .4, -.32])), 0, 1)
    brightness = (.32 + .57*diffuse + .12*fill + .08*n[:, 1]) * np.exp(-.52*cavity)
    rgb = (brightness[:, None]*[167, 193, 203] + [18, 36, 51] +
           specular[:, None]*[36, 29, 21] + (1-n[:, 2:3])**4 * [25, 31, 36])
    points = rays[..., :3][mask] + d[mask][:, None]*rays[..., 3:][mask]
    return scene, make_tile(mask, rgb), (mask, points, .86+.14*diffuse)


def color_map(mask, values, delta=False):
    name = "delta-scale.png" if delta else "absolute-scale.png"
    with Image.open(ROOT / "figures" / name) as bar:
        palette = np.asarray(bar.convert("RGB"))[0]
    t = (values + 0.2) / 0.4 if delta else values / 0.6
    index = np.rint(np.clip(t, 0, 1) * (len(palette) - 1)).astype(int)
    return make_tile(mask, palette[index].astype(float))


def render(item, work, device):
    obj = item["object_id"]
    folder = work / "views" / obj
    folder.mkdir(parents=True, exist_ok=True)
    frame = camera(item["category"], obj)
    with np.load(work / "samples" / (obj + ".npz"), allow_pickle=False) as samples:
        vertices, faces = samples["vertices"], samples["faces"]
    length = np.ptp(vertices, axis=0).max()
    rays, pitch = make_rays(vertices, frame, 984, 816)
    distances = {}
    for key in ("GT", *METHODS):
        if key == "GT":
            v, f = vertices, faces
        else:
            path = work / "runs" / obj / key / "checkpoint.pt"
            net = load_model(path, key, device)
            sdf, _ = field(net, device)
            v, f = extract(sdf)
        save_mesh(work / "meshes" / obj / (key + ".ply"), v, f)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
        scene, tile, info = project(mesh, v.astype(float), f.astype("i8"), frame, rays, pitch)
        tile.save(folder / (key + ".png"))
        if key == "GT":
            mask, points, _ = info
            queries = o3d.core.Tensor(points)
        else:
            distance = scene.compute_distance(queries, nthreads=4).numpy()
            if not np.isfinite(distance).all():
                raise ValueError(key)
            distances[key] = distance.astype(float) * (100 / length)
            color_map(mask, distances[key]).save(folder / (key + "-distance.png"))
    color_map(mask, distances["C2"] - distances["C1"], delta=True).save(folder / "delta.png")

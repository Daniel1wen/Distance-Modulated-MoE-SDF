"""Generate reusable SDF samples for one closed triangle mesh."""

import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import open3d as o3d


DOMAIN_HALF_EXTENT = 0.65
SURFACE_NOISE = 0.015
SIGN_RAYS = 5


def make_scene(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def signed_distance(scene, points):
    queries = o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32)
    return scene.compute_signed_distance(queries, nsamples=SIGN_RAYS).numpy()


def check_sphere():
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1, resolution=100)
    direction = np.array([1.0, 2.0, 3.0])
    direction /= np.linalg.norm(direction)
    radii = np.array([0.0, 0.6, 0.9, 1.0, 1.1, 1.32])
    measured = signed_distance(make_scene(mesh), radii[:, None] * direction)
    expected = radii - 1.0
    np.testing.assert_allclose(measured, expected, rtol=0, atol=5e-4)
    if not (np.all(measured[:3] < 0) and np.all(measured[4:] > 0)):
        raise ValueError("Sphere check failed the inside-negative sign convention.")
    return float(np.max(np.abs(measured - expected)))


def read_normalized_mesh(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty() or not mesh.has_triangles():
        raise ValueError(f"No triangles found in {path}")
    mesh.remove_duplicated_vertices()
    if not mesh.is_watertight():
        raise ValueError(f"Geometry must be a watertight mesh: {path}")

    vertices = np.asarray(mesh.vertices)
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    center = (lower + upper) * 0.5
    length = float((upper - lower).max())
    if not np.isfinite(length) or length <= 0:
        raise ValueError(f"Invalid bounding box in {path}")
    # Use exactly the float32 geometry that is fed to RaycastingScene.
    normalized = ((vertices - center) / length).astype(np.float32)
    mesh.vertices = o3d.utility.Vector3dVector(normalized)
    if not mesh.is_watertight():
        raise ValueError(f"Mesh is not watertight after float32 normalization: {path}")
    return mesh, normalized, center, length


def sample_surface(triangles, probabilities, count, rng):
    face_ids = rng.choice(len(triangles), size=count, p=probabilities)
    faces = triangles[face_ids]
    uv = rng.random((count, 2))
    reflected = uv.sum(axis=1) > 1.0
    uv[reflected] = 1.0 - uv[reflected]
    surface = (
        faces[:, 0]
        + uv[:, :1] * (faces[:, 1] - faces[:, 0])
        + uv[:, 1:] * (faces[:, 2] - faces[:, 0])
    )
    return surface, face_ids


def draw_queries(triangles, probabilities, count, rng, perturbed_fraction=None):
    surface_count = count // 2 if perturbed_fraction is None else round(count * perturbed_fraction)
    surface, _ = sample_surface(triangles, probabilities, surface_count, rng)
    near = surface + rng.normal(0, SURFACE_NOISE, size=surface.shape)
    uniform = rng.uniform(
        -DOMAIN_HALF_EXTENT, DOMAIN_HALF_EXTENT, size=(count - surface_count, 3)
    )
    is_perturbed_surface = np.arange(count) < surface_count
    order = rng.permutation(count)
    return np.concatenate((near, uniform))[order].astype(np.float32), is_perturbed_surface[order]


def sample_anchors(vertices, faces, count, seed):
    triangles = vertices[faces].astype(np.float64)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_areas = np.linalg.norm(cross, axis=1)
    if np.any(double_areas <= 0) or not np.isfinite(double_areas).all():
        raise ValueError("Anchor sampling requires positive finite triangle areas.")
    probabilities = double_areas / double_areas.sum()
    anchors, face_ids = sample_surface(triangles, probabilities, count, np.random.default_rng(seed))
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces)
    )
    scene = make_scene(mesh)
    # Use the same inside/outside convention as the fixed SDF samples.
    normals = cross[face_ids] / double_areas[face_ids, None]
    offset = 1e-5 * normals
    positive, negative = signed_distance(
        scene, np.concatenate((anchors + offset, anchors - offset))
    ).reshape(2, count)
    outward = (positive > 0) & (negative < 0)
    inward = (positive < 0) & (negative > 0)
    if not np.all(outward | inward):
        raise ValueError("Could not determine the outward normal at every sampled anchor.")
    normals[inward] *= -1
    return anchors.astype(np.float32), normals.astype(np.float32), face_ids


def prepare(mesh_path, output, counts, seed):
    if output.exists():
        raise FileExistsError(output)
    sphere_error = check_sphere()
    mesh, vertices, center, length = read_normalized_mesh(mesh_path)
    faces = np.asarray(mesh.triangles).copy()
    triangles = vertices[faces].astype(np.float64)
    areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    ) * 0.5
    if np.any(areas <= 0) or not np.isfinite(areas).all():
        raise ValueError(f"Invalid triangle area in {mesh_path}")

    scene = make_scene(mesh)
    splits = ("train", "val", "test")
    random_streams = np.random.SeedSequence(seed).spawn(len(splits))
    arrays = {"vertices": vertices, "faces": faces}
    split_stats = {}
    for split, count, stream in zip(splits, counts, random_streams):
        points, is_perturbed_surface = draw_queries(
            triangles, areas / areas.sum(), count, np.random.default_rng(stream),
        )
        sdf = signed_distance(scene, points)
        if not np.isfinite(sdf).all() or not (np.any(sdf < 0) and np.any(sdf > 0)):
            raise ValueError(f"Invalid signed distances in the {split} split of {mesh_path}")
        arrays[f"{split}_xyz"] = points
        arrays[f"{split}_sdf"] = sdf
        arrays[f"{split}_perturbed_surface"] = is_perturbed_surface
        split_stats[split] = {
            "count": count,
            "inside_count": int(np.count_nonzero(sdf < 0)),
            "perturbed_surface_count": int(is_perturbed_surface.sum()),
        }

    metadata = {
        "object_id": mesh_path.stem,
        "source_mesh": str(mesh_path),
        "mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        "face_count": len(faces),
        "normalized_xyz": "(original_xyz - bbox_center) / longest_bbox_side",
        "bbox_center": center.tolist(),
        "longest_bbox_side": length,
        "domain_half_extent": DOMAIN_HALF_EXTENT,
        "surface_noise_sigma": SURFACE_NOISE,
        "seed": seed,
        "sign_convention": "negative inside, positive outside",
        "signed_distance_backend": f"Open3D {o3d.__version__}, {SIGN_RAYS} sign rays",
        "sphere_check_max_absolute_error": sphere_error,
        "splits": split_stats,
    }
    arrays["metadata"] = np.array(json.dumps(metadata))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as staged:
        temporary_path = Path(staged.name)
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.link(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"{mesh_path.stem}: {split_stats}; sphere max error={sphere_error:.3g}", flush=True)
    print(f"Prepared {output}", flush=True)



def read_geometry(path):
    vertices, faces = [], []
    for line in path.read_bytes().splitlines():
        fields = line.split()
        if fields[:1] == [b"v"]:
            vertices.append([float(x) for x in fields[1:4]])
        elif fields[:1] == [b"f"]:
            if len(fields) != 4:
                raise ValueError("Expected triangular OBJ faces")
            ids = [int(x.split(b"/")[0]) for x in fields[1:]]
            if 0 in ids:
                raise ValueError("OBJ vertex indices are one-based")
            faces.append([i-1 if i > 0 else len(vertices)+i for i in ids])
    vertices, faces = np.asarray(vertices), np.asarray(faces, dtype=np.int32)
    if not len(faces) or not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid OBJ geometry")
    # UV seams and materials can reference duplicate positions; the SDF uses geometry only.
    used, inverse = np.unique(vertices[faces].reshape(-1, 3), axis=0, return_inverse=True)
    return used, inverse.reshape(-1, 3).astype(np.int32)


def mesh_of(vertices, faces):
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))


def geometry(path, corner_order):
    """Reproduce the exact corner order used by the area sampler on each bowl."""
    vertices, faces = read_geometry(path)
    _, ids = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(ids)]
    # Native orientation traversals can cyclically rotate the same triangle.
    # A rotation changes how a fixed pair of random numbers maps to the face.
    if len(corner_order) == 1:
        corner_order *= len(faces)
    if len(corner_order) != len(faces):
        raise ValueError("Unexpected face count after OBJ deduplication")
    orders = np.asarray(list(permutations(range(3))))
    order = orders[[int(i) for i in corner_order]]
    return vertices, np.take_along_axis(faces, order, axis=1)


def generate(record, raw, dest):
    """Canonicalize ShapeNet bowls and run the original five-ray query sampler."""

    key = record["object_id"]
    source = raw / (key + ".stl" if record["dataset"] == "Thingi10K" else record["source"])
    if hashlib.sha256(source.read_bytes()).hexdigest() != record["raw_sha256"]:
        raise ValueError(f"Check input checksum for {source}")
    out = dest / "samples" / (key + ".npz")
    if out.exists():
        raise FileExistsError(out)
    if record["category"] == "bowl":
        v, f = geometry(source, record["corner_order"])
        source = dest / "canonical" / (key + ".ply")
        source.parent.mkdir(exist_ok=True, parents=True)
        if not o3d.io.write_triangle_mesh(str(source), mesh_of(v, f)):
            raise OSError(source)
    prepare(source, out, (65536, 8192, 16384), 2026)
    check_samples(record, out)


def check_samples(record, path):
    import igl

    with np.load(path, allow_pickle=False) as pool:
        meta = json.loads(pool["metadata"].item())
        if meta["object_id"] != record["object_id"] or meta["seed"] != 2026:
            raise ValueError(f"Unexpected identity in {path}")
        vertices, faces = pool["vertices"], pool["faces"]
        anchors, normals, _ = sample_anchors(vertices, faces, 16, 2026)
        checksum = hashlib.sha256(anchors.tobytes() + normals.tobytes()).hexdigest()
        if checksum != record["anchors_normals_sha256"]:
            raise ValueError(f"Anchor layout differs from the original experiment for {path}")
        for split, n in zip(("train", "val", "test"), (65536, 8192, 16384)):
            if (pool[split + "_xyz"].shape != (n, 3) or pool[split + "_sdf"].shape != (n,)
                    or pool[split + "_perturbed_surface"].sum() != n // 2):
                raise ValueError(f"Invalid {split} split in {path}")
        ids = np.flatnonzero(~pool["test_perturbed_surface"])[:2048]
        queries = pool["test_xyz"][ids].astype(float)
        inside = np.abs(igl.winding_number(vertices.astype(float), faces, queries)) > 0.5
        np.testing.assert_array_equal(inside, pool["test_sdf"][ids] < 0)

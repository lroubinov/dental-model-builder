"""Prepare, position and attach a library crown to a printable model."""

from io import BytesIO
from base64 import b64encode, b64decode
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .printable_edit import find_printable_holes, flat_fill_cut_rim
from experiments.approved_base_hollow import verify_exported_opening
from experiments.widened_base_example import as_manifold


def load_crown(path):
    mesh = trimesh.load_mesh(path)
    rings, unresolved = find_printable_holes(mesh)
    if unresolved or len(rings) != 1:
        raise ValueError("The library crown must have one clean opening at its base.")
    rim = mesh.vertices[rings[0]]
    center = rim.mean(axis=0)
    _, _, basis = np.linalg.svd(rim - center, full_matrices=False)
    if np.median((mesh.vertices - center) @ basis[2]) < 0:
        basis[2] *= -1
    basis[1] = np.cross(basis[2], basis[0])
    crown = flat_fill_cut_rim(mesh, rings[0])
    crown.vertices = (crown.vertices - center) @ basis.T
    crown.fix_normals()
    if not crown.is_volume or crown.body_count != 1:
        raise ValueError("The crown could not be closed as one volume.")
    return crown


def position_crown(crown, anchors, scale, angles, offset, *, flip=False, mirror=False):
    left, right, gum = np.asarray(anchors, dtype=float)
    tangent = right - left
    tangent[2] = 0
    width = np.linalg.norm(tangent)
    if width < 0.5:
        raise ValueError("Choose two distinct points on either side of the gap.")
    tangent /= width
    up = np.array([0., 0., 1.])
    frame = np.array([tangent, np.cross(up, tangent), up])
    tooth = crown.copy()
    local = np.asarray(crown.vertices) * scale
    if mirror:
        local[:, 0] *= -1
        tooth.invert()
    if flip:
        local[:, :2] *= -1
    tooth.vertices = (Rotation.from_euler("xyz", angles, degrees=True).apply(local)
                      + offset) @ frame + gum
    return tooth


def attach_crown(base, crown):
    crown = trimesh.load_mesh(BytesIO(crown.export(file_type="stl")), file_type="stl")
    model, tooth = as_manifold(base), as_manifold(crown)
    intersection = model ^ tooth
    if intersection.is_empty() or intersection.volume() < 0.05:
        raise ValueError("The crown needs to overlap the gum slightly. Lower it or adjust its position.")
    merged = (model + tooth).to_mesh64()
    result = trimesh.Trimesh(merged.vert_properties[:, :3], merged.tri_verts, process=False)
    result = trimesh.load_mesh(BytesIO(result.export(file_type="stl")), file_type="stl")
    if not result.is_volume or result.body_count != 1 or result.bounds[0, 2] < base.bounds[0, 2] - 1e-5:
        raise ValueError("The attachment must leave one closed model with a flat base.")
    if base.metadata.get("model_type") == "Hollow":
        verify_exported_opening(result)
    result.metadata.update(base.metadata)
    from .model_color import crown_mask, pack_crowns

    points = result.vertices
    old_teeth = (crown_mask(points, base.metadata)
                 if base.metadata.get("color_crown_cells") or len(base.metadata.get("engraving_tooth_columns", ()))
                 else np.zeros(len(points), dtype=bool))
    from scipy.spatial import cKDTree

    added = cKDTree(crown.vertices).query(points, distance_upper_bound=0.06)[0] < 0.06
    result.metadata["color_crown_cells"] = pack_crowns(points[old_teeth | added])
    payload = b64encode(zlib.compress(crown.export(file_type="stl"))).decode("ascii")
    result.metadata["attached_crowns"] = [*base.metadata.get("attached_crowns", ()), payload]
    from manifold3d import Manifold

    low, high = crown.bounds + np.array([[-1.0], [1.0]])
    overlap = (model ^ Manifold.cube(high - low).translate(low)).to_mesh64()
    buffer = BytesIO()
    np.savez_compressed(buffer, vertices=overlap.vert_properties[:, :3], faces=overlap.tri_verts)
    restorations = base.metadata.get("crown_overlaps", [None] * len(base.metadata.get("attached_crowns", ())))
    result.metadata["crown_overlaps"] = [*restorations, b64encode(buffer.getvalue()).decode("ascii")]
    return result


def stored_crown(payload):
    return trimesh.load_mesh(BytesIO(zlib.decompress(b64decode(payload))), file_type="stl")


def remove_crown(base, index):
    teeth = list(base.metadata["attached_crowns"])
    overlaps = list(base.metadata["crown_overlaps"])
    crown = stored_crown(teeth[index])
    with np.load(BytesIO(b64decode(overlaps[index]))) as patch:
        overlap = trimesh.Trimesh(patch["vertices"], patch["faces"], process=False)
    from manifold3d import Manifold

    low, high = crown.bounds + np.array([[-0.30], [0.30]])
    for other_index, payload in enumerate(teeth):
        if index == other_index:
            continue
        other = stored_crown(payload)
        if np.all(other.bounds[0] < high) and np.all(other.bounds[1] > low):
            raise ValueError("Another added tooth overlaps this repair area. Undo the newer attachment first.")
    solid = (as_manifold(base) - Manifold.cube(high - low).translate(low)) + as_manifold(overlap)
    raw = solid.simplify(1e-5).to_mesh64()
    result = trimesh.Trimesh(raw.vert_properties[:, :3].astype(np.float32), raw.tri_verts)
    if not result.is_volume or result.body_count != 1 or not np.isclose(result.bounds[0, 2], base.bounds[0, 2], atol=1e-5):
        raise ValueError("The tooth could not be removed while restoring the original gum surface.")
    if base.metadata.get("model_type") == "Hollow":
        verify_exported_opening(result)
    result.metadata.update(base.metadata)
    del teeth[index], overlaps[index]
    result.metadata.update(attached_crowns=teeth, crown_overlaps=overlaps)
    return result


def restore_crowns(base, crowns):
    for payload in crowns:
        base = attach_crown(base, stored_crown(payload))
    return base

"""Display-only dental materials derived from MakeHuman's CC0 teeth.png atlas."""

import base64
from functools import cache
from pathlib import Path
import zlib

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def pack_crowns(points):
    # Keep a compact recognition map independent of STL vertex ordering.
    cells = np.unique(np.rint(points * 4).astype("<i4"), axis=0)
    return base64.b64encode(zlib.compress(cells.tobytes())).decode("ascii")


def crown_mask(points, metadata):
    packed = metadata.get("color_crown_cells")
    if packed:
        cells = np.frombuffer(zlib.decompress(base64.b64decode(packed)), dtype="<i4").reshape(-1, 3)
        distances, _ = cKDTree(cells * 0.25).query(points, distance_upper_bound=0.27)
        mask = np.isfinite(distances)
    else:
        # Earlier batch models store the gingival extent of each crown column.
        columns = np.asarray(metadata.get("engraving_tooth_columns", ()))
        mask = np.zeros(len(points), dtype=bool)
        if len(columns):
            distances, indices = cKDTree(columns[:, :2]).query(np.floor(points[:, :2] * 2))
            mask = (distances == 0) & (points[:, 2] >= columns[indices, 2] - 0.05)
    if restored := metadata.get("color_restored_crown_points"):
        restored = _unpack_restored(restored)
        mask |= np.isfinite(cKDTree(restored).query(points, distance_upper_bound=0.04)[0])
    return mask


def _unpack_restored(packed):
    return np.frombuffer(zlib.decompress(base64.b64decode(packed)), dtype="<f4").reshape(-1, 3)


def inherit_patch_enamel(source, result, rims):
    """Give newly generated caps the material of a predominantly enamel rim."""
    metadata = source.metadata
    if not (metadata.get("color_crown_cells") or len(metadata.get("engraving_tooth_columns", ()))):
        return
    restored = []
    points = np.asarray(result.vertices)
    for rim in rims:
        border = source.vertices[rim]
        labels = crown_mask(border, metadata)
        if labels.mean() < 0.75:
            continue
        lo, hi = border.min(axis=0) - 0.65, border.max(axis=0) + 0.65
        local = points[((points >= lo) & (points <= hi)).all(axis=1)]
        if not len(local):
            continue
        source_local = source.vertices[((source.vertices >= lo - 0.12) & (source.vertices <= hi + 0.12)).all(axis=1)]
        nearest = cKDTree(source_local).query(local, distance_upper_bound=1e-5)[0]
        new = local[~np.isfinite(nearest)]
        if len(new):
            neighbors = cKDTree(border).query(new, k=min(5, len(border)))[1]
            restored.append(new[labels[neighbors].mean(axis=1) >= 0.6])
    if not restored or not any(map(len, restored)):
        return
    if previous := metadata.get("color_restored_crown_points"):
        restored.insert(0, _unpack_restored(previous))
    data = np.unique(np.vstack(restored).astype("<f4"), axis=0)
    result.metadata["color_restored_crown_points"] = base64.b64encode(zlib.compress(data.tobytes())).decode("ascii")


@cache
def material_tiles():
    with Image.open(Path(__file__).with_name("dental-materials.png")) as image:
        return np.array_split(np.asarray(image, dtype=float) / 255 - 0.5, 2, axis=1)


def _surface_distance(points, reference, limit):
    if not len(points) or not len(reference):
        return np.full(len(points), limit)
    # A coarse, even sampling keeps color independent of triangle density.
    step = 0.24
    cells = np.unique(np.rint(reference / step).astype(np.int32), axis=0)
    distance = cKDTree(cells * step).query(points, distance_upper_bound=limit)[0]
    return np.minimum(distance, limit)


def _blend(left, right, fraction):
    weight = np.clip(fraction, 0, 1)[:, None]
    weight = weight**2 * (3 - 2 * weight)
    return np.asarray(left) * (1 - weight) + np.asarray(right) * weight


def dental_rgb(points, teeth, metadata=None):
    metadata = metadata or {}
    colors = np.empty((len(points), 3), dtype=np.uint8)
    guide = np.asarray(metadata.get("engraving_wall", []))
    enamel, gingiva = points[teeth], points[~teeth]

    # The cervical transition, the enamel body and the free surface have
    # different hues, even under the same camera light.
    from_gum = _surface_distance(enamel, gingiva, 3.8)
    tooth = _blend((219., 191., 156.), (246., 235., 215.), (from_gum - 0.1) / 1.6)
    tooth = _blend(tooth, (244., 241., 232.), 0.68 * (from_gum - 1.55) / 2.25)

    from_tooth = _surface_distance(gingiva, enamel, 1.8)
    gum = _blend((159., 77., 94.), (213., 131., 143.), (from_tooth + 0.22) / 1.45)
    # The generated printing base has a neutral material below the cut line.
    if len(gingiva) and guide.ndim == 2 and guide.shape[1] == 3 and len(guide) >= 3:
        _, nearest = cKDTree(guide[:, :2]).query(gingiva[:, :2])
        heights = np.asarray(metadata.get("engraving_gingival_heights", []))
        seam = heights[nearest] if heights.shape == (len(guide),) else guide[nearest, 2]
        gum = _blend((157., 142., 134.), gum, (gingiva[:, 2] - seam + 0.22) / 0.62)
    for mask, tile, tint, strength in zip(
        (~teeth, teeth), material_tiles(), (gum, tooth), (13., 9.), strict=True
    ):
        # Mirror texture coordinates to avoid a repeating seam on curved scans.
        x, y, z = points[mask].T
        uv = np.floor(np.column_stack((x + 0.68*y, z - 0.48*y)) * 14).astype(int) % 128
        u, v = np.minimum(uv, 127 - uv).T
        colors[mask] = np.clip(tint + strength * tile[v, u, None], 0, 255)
    return colors

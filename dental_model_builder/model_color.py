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
        return np.isfinite(distances)
    # Earlier batch models store the gingival extent of each crown column.
    columns = np.asarray(metadata["engraving_tooth_columns"])
    distances, indices = cKDTree(columns[:, :2]).query(np.floor(points[:, :2] * 2))
    return (distances == 0) & (points[:, 2] >= columns[indices, 2] - 0.05)


@cache
def material_tiles():
    with Image.open(Path(__file__).with_name("dental-materials.png")) as image:
        return np.array_split(np.asarray(image, dtype=float) / 255 - 0.5, 2, axis=1)


def dental_rgb(points, teeth):
    colors = np.empty((len(points), 3), dtype=np.uint8)
    for mask, tile, tint, strength in zip(
        (~teeth, teeth), material_tiles(), ((211, 133, 140), (235, 223, 195)), (18., 8.), strict=True
    ):
        # Mirror texture coordinates to avoid a repeating seam on curved scans.
        x, y, z = points[mask].T
        uv = np.floor(np.column_stack((x + 0.68*y, z - 0.48*y)) * 14).astype(int) % 128
        u, v = np.minimum(uv, 127 - uv).T
        colors[mask] = np.clip(tint + strength * tile[v, u, None], 0, 255)
    return colors

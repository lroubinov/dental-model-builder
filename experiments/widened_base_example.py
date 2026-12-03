"""Build a solid STL example of the widened base on the upper-jaw trial."""

from io import BytesIO
from pathlib import Path

from manifold3d import Manifold, Mesh64
import numpy as np
from shapely import constrained_delaunay_triangles, get_parts, make_valid, shortest_line, union_all
from shapely.geometry import Polygon, box
import trimesh

from dental_model_builder.pipeline import _boundary_loops


def as_manifold(mesh):
    solid = Manifold(Mesh64(
        vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float64),
        tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint64),
    ))
    if solid.is_empty():
        raise ValueError(f"Could not construct a volume: {solid.status()}")
    return solid


def base_volume(outline, bottom, join_height, drop):
    # Subdivide the top in Y so the variable-height attachment surface is
    # represented by short triangles in the direction of its height ramp.
    x0, y0, x1, y1 = outline.bounds
    cuts = np.r_[y0 - 1, np.arange(np.ceil(y0), y1, 1), y1 + 1]
    triangle_xy = []
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        strip = outline.intersection(box(x0 - 1, lo, x1 + 1, hi))
        for region in get_parts(strip):
            if region.geom_type != "Polygon" or region.area <= 1e-10:
                continue
            for triangle in constrained_delaunay_triangles(region).geoms:
                triangle_xy.extend(list(triangle.exterior.coords)[:3])
    xy, indices = np.unique(np.round(triangle_xy, 9), axis=0, return_inverse=True)
    surface = indices.reshape((-1, 3))
    count = len(xy)
    edges = surface[:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2))
    unique, usages = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    a, b = unique[usages == 1].T
    sides = np.vstack((np.c_[a, b, a + count], np.c_[b, b + count, a + count]))
    lower = np.c_[xy, np.full(count, bottom)]
    upper = np.c_[xy, join_height - drop(xy) + 0.12]
    mesh = trimesh.Trimesh(
        np.vstack((lower, upper)), np.vstack((surface, surface + count, sides)), process=False
    )
    mesh.fix_normals()
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("The widened base is not a single closed volume.")
    return mesh


def main():
    folder = Path("make_solid_trial")
    source = trimesh.load_mesh(folder / "UpperJaw_335_staging.ply")
    bottom = float(source.bounds[0, 2])
    vertices = np.asarray(source.vertices)
    crowns = vertices[vertices[:, 2] >= np.quantile(vertices[:, 2], 0.80)]
    q1, ml, mr, q3 = np.quantile(crowns[:, 0], [0.25, 0.35, 0.65, 0.75])
    middle = crowns[(crowns[:, 0] >= ml) & (crowns[:, 0] <= mr)]
    ends = crowns[(crowns[:, 0] <= q1) | (crowns[:, 0] >= q3)]
    if np.median(middle[:, 1]) > np.median(ends[:, 1]):
        source.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
        crowns[:, :2] *= -1
    front, rear = np.quantile(crowns[:, 1], [0.05, 0.95])
    start = front + (rear - front) * 0.26
    ramp = max(8, (rear - front) * 0.42)

    def drop(xy):
        t = np.clip((xy[:, 1] - start) / ramp, 0, 1)
        return 3.75 * t * t * (3 - 2 * t)

    join_height = bottom + 7.4
    flattened = source.copy()
    flattened.vertices[:, 2] += drop(flattened.vertices[:, :2])
    cut = flattened.slice_plane([0, 0, join_height], [0, 0, 1], cap=False)
    cut.merge_vertices(digits_vertex=7)
    cut = max(cut.split(only_watertight=False, repair=False), key=lambda part: len(part.faces))
    contours = sorted(
        (Polygon(cut.vertices[r, :2]) for r in _boundary_loops(cut)),
        key=lambda p: p.area, reverse=True,
    )
    if len(contours) != 4:
        raise ValueError(f"Expected four attachment contours; found {len(contours)}.")
    outline = max(
        (p for p in get_parts(make_valid(contours[0])) if p.geom_type == "Polygon"),
        key=lambda p: p.area,
    )
    additions = [loop.buffer(0.38) for loop in contours[1:]]
    bridges = [shortest_line(outline, loop).buffer(0.4) for loop in contours[1:] if not outline.intersects(loop)]
    widened = union_all([outline, *additions, *bridges]).buffer(0.12).simplify(0.02)
    if widened.geom_type != "Polygon" or not all(widened.covers(loop) for loop in contours[1:]):
        raise ValueError("The widened base does not cover all three loops.")
    print(f"All three loops covered; base footprint adds {widened.area - outline.area:.2f} mm2.", flush=True)

    base = base_volume(widened, bottom, join_height, drop)
    volume = as_manifold(source) + as_manifold(base)
    for tolerance in (0.001, 0.003, 0.006):
        raw = volume.simplify(tolerance).to_mesh64()
        model = trimesh.Trimesh(raw.vert_properties, raw.tri_verts, process=False)
        payload = model.export(file_type="stl")
        check = trimesh.load_mesh(BytesIO(payload), file_type="stl")
        if check.is_volume and check.body_count == 1:
            output = folder / "UpperJaw_335_wider_base_example.stl"
            output.write_bytes(payload)
            print(f"Round-trip STL: one closed solid. {output.resolve()}", flush=True)
            return
    raise ValueError("The exported demo did not pass the closed-volume check.")


if __name__ == "__main__":
    main()

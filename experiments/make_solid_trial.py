from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh
from scipy.ndimage import gaussian_filter

from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings, _boundary_edges


def extrude_selected_surface(source: trimesh.Trimesh, distance_mm: float) -> trimesh.Trimesh:
    mesh = source.copy()
    mesh.merge_vertices(digits_vertex=7)
    mesh.remove_unreferenced_vertices()
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertex_count = len(vertices)
    translated = vertices.copy()
    translated[:, 2] -= float(distance_mm)

    edge_counts: dict[tuple[int, int], int] = {}
    directed_boundary: dict[tuple[int, int], tuple[int, int]] = {}
    for face in faces:
        for index in range(3):
            first = int(face[index])
            second = int(face[(index + 1) % 3])
            key = (min(first, second), max(first, second))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            directed_boundary[key] = (first, second)

    sides: list[list[int]] = []
    for key, count in edge_counts.items():
        if count != 1:
            continue
        first, second = directed_boundary[key]
        lower_first = first + vertex_count
        lower_second = second + vertex_count
        sides.extend([[first, lower_first, second], [second, lower_first, lower_second]])

    extruded = trimesh.Trimesh(
        vertices=np.vstack([vertices, translated]),
        faces=np.vstack([faces, faces[:, ::-1] + vertex_count, np.asarray(sides, dtype=np.int64)]),
        process=False,
    )
    extruded.merge_vertices(digits_vertex=7)
    extruded.update_faces(extruded.nondegenerate_faces(height=1e-9))
    extruded.update_faces(extruded.unique_faces())
    extruded.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(extruded, multibody=True)
    return extruded


def make_solid(source: trimesh.Trimesh, pitch_mm: float, bottom_level: float) -> trimesh.Trimesh:
    packed = np.column_stack([np.full(len(source.faces), 3, dtype=np.int64), source.faces]).ravel()
    surface = pv.PolyData(np.asarray(source.vertices), packed).triangulate()
    mask = surface.voxelize_binary_mask(
        spacing=(pitch_mm, pitch_mm, pitch_mm), foreground_value=1, background_value=0
    )
    values = np.asarray(mask.point_data.active_scalars).reshape(mask.dimensions, order="F")
    z_coordinates = mask.origin[2] + np.arange(mask.dimensions[2]) * mask.spacing[2]
    values[:, :, z_coordinates < bottom_level] = 0
    # Keep the extracted surface away from the image boundary on every side.
    values = np.pad(values, 2, mode="constant", constant_values=0)
    padded = pv.ImageData(
        dimensions=values.shape,
        spacing=mask.spacing,
        origin=tuple(np.asarray(mask.origin) - np.asarray(mask.spacing) * 2.0),
    )
    smooth_values = gaussian_filter(values.astype(np.float32), sigma=0.65)
    padded.point_data["solid"] = smooth_values.ravel(order="F")
    surface = padded.contour([0.5], scalars="solid").triangulate()
    packed_faces = np.asarray(surface.faces, dtype=np.int64).reshape((-1, 4))
    solid = trimesh.Trimesh(
        vertices=np.asarray(surface.points, dtype=float), faces=packed_faces[:, 1:4], process=False
    )
    solid.merge_vertices(digits_vertex=7)
    solid.update_faces(solid.nondegenerate_faces(height=1e-9))
    solid.update_faces(solid.unique_faces())
    solid.remove_unreferenced_vertices()
    parts = solid.split(only_watertight=False)
    if parts:
        solid = max(parts, key=lambda part: len(part.faces))
        solid.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(solid, multibody=True)
    return solid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pitch", type=float, default=0.30)
    parser.add_argument("--extrude", type=float, default=14.0)
    parser.add_argument("--base-height", type=float, default=4.0)
    args = parser.parse_args()

    pipeline = DentalModelPipeline()
    settings = ModelSettings(smart_cleanup=False)
    loaded = pipeline.load(args.input)
    cleaned = pipeline.clean(loaded, settings)
    oriented = pipeline.orient(cleaned)
    trimmed, trim_height = pipeline.automatic_trim(oriented, settings)
    print(f"Inspector before: faces={len(trimmed.faces)}, components={len(trimmed.split(only_watertight=False))}, open_edges={len(_boundary_edges(trimmed))}", flush=True)
    construction = trimmed
    if len(trimmed.faces) > 300_000:
        packed = np.column_stack(
            [np.full(len(trimmed.faces), 3, dtype=np.int64), trimmed.faces]
        ).ravel()
        poly = pv.PolyData(np.asarray(trimmed.vertices), packed).triangulate()
        proxy = poly.decimate_pro(
            1.0 - 300_000.0 / len(trimmed.faces),
            preserve_topology=True,
            boundary_vertex_deletion=False,
        ).triangulate()
        proxy_faces = np.asarray(proxy.faces, dtype=np.int64).reshape((-1, 4))
        construction = trimesh.Trimesh(
            vertices=np.asarray(proxy.points, dtype=float),
            faces=proxy_faces[:, 1:4],
            process=False,
        )
        print(f"Construction proxy: faces={len(construction.faces)}", flush=True)
    extruded = extrude_selected_surface(construction, args.extrude)
    temporary_bottom = float(trim_height - args.base_height - 1.0)
    print(f"Extruded: faces={len(extruded.faces)}, watertight={extruded.is_watertight}, open_edges={len(_boundary_edges(extruded))}", flush=True)
    solid = make_solid(extruded, args.pitch, temporary_bottom)
    print(f"Inspector after Make Solid: faces={len(solid.faces)}, components={len(solid.split(only_watertight=False))}, watertight={solid.is_watertight}, winding={solid.is_winding_consistent}, open_edges={len(_boundary_edges(solid))}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    solid.export(args.output)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
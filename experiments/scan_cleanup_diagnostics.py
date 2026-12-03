"""Generate read-only previews of posterior trimming and a failed base seam."""

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy.ndimage import binary_dilation, binary_opening
from shapely.geometry import Polygon
from shapely.validation import explain_validity
import trimesh

from dental_model_builder.pipeline import _boundary_loops
from experiments.designed_base_preview import surface


FOLDER = Path("make_solid_trial")


def posterior_candidates(mesh):
    points = np.asarray(mesh.vertices)
    xy = points[:, :2]
    pitch = 0.35
    origin = xy.min(axis=0) - 3
    cells = np.floor((xy - origin) / pitch).astype(int)
    shape = tuple(cells.max(axis=0) + 10)
    elevated = np.zeros(shape, dtype=bool)
    # Work with broad high surfaces and discount thin elevated scan sheets.
    high = points[:, 2] >= np.quantile(points[:, 2], 0.995) - 5.5
    elevated[tuple(cells[high].T)] = True
    elevated = binary_dilation(elevated)
    kernel = np.arange(-7, 8) * pitch
    disk = kernel[:, None] ** 2 + kernel[None, :] ** 2 <= 2.2 ** 2
    broad = binary_opening(elevated, structure=disk)
    core = origin + (np.argwhere(broad) + 0.5) * pitch
    front = np.median(core[core[:, 1] <= np.quantile(core[:, 1], 0.15)], axis=0)
    centers = np.asarray(mesh.triangles_center)
    masks, review_bands, views = [], [], []
    for side in (-1, 1):
        arm = core[side * (core[:, 0] - front[0]) > 2]
        distance = np.linalg.norm(arm - front, axis=1)
        end = np.median(arm[distance >= np.quantile(distance, 0.82)], axis=0)
        direction = end - front
        direction /= np.linalg.norm(direction)
        sample = arm @ direction
        beyond_core = centers[:, :2] @ direction - np.max(sample)
        on_side = side * (centers[:, 0] - front[0]) > 2
        mask = on_side & (beyond_core > 3.0)
        review_bands.append(on_side & (beyond_core > 1.8) & (beyond_core <= 3.0))
        masks.append(mask)
        views.append((side, end))
        print(f"Side {side:+}: {mask.sum()} marked faces; crown-core endpoint {end.round(2)}.", flush=True)
    return masks, review_bands, views


def testscan1():
    mesh = trimesh.load_mesh(FOLDER / "TestScan1_adaptive_test_preview.stl")
    masks, review_bands, views = posterior_candidates(mesh)
    plot = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1300, 650))
    poly = surface(mesh)
    rgb = np.tile(np.array([190, 189, 182], dtype=np.uint8), (len(mesh.faces), 1))
    rgb[np.logical_or.reduce(review_bands)] = [239, 164, 53]
    rgb[np.logical_or.reduce(masks)] = [225, 55, 52]
    poly.cell_data["review"] = rgb
    for col, (side, end) in enumerate(views):
        plot.subplot(0, col)
        plot.set_background("#e9edf1")
        plot.add_mesh(poly, scalars="review", rgb=True, smooth_shading=True)
        title = "Posterior A | candidate in red" if col == 0 else "Posterior B | candidate in red"
        plot.add_text(title, color="#233444", font_size=13)
        focus = np.array([end[0], end[1], mesh.bounds[0, 2] + 7.5])
        plot.camera_position = (focus + [38 * side, 34, 23], focus, [0, 0, 1])
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 17
        plot.reset_camera_clipping_range()
    plot.screenshot(FOLDER / "TestScan1_posterior_candidates.png")
    plot.close()


def testsacn():
    mesh = trimesh.load_mesh(FOLDER / "Test_sacn_adaptive_test_staging.ply")
    bottom = mesh.bounds[0, 2]
    points = np.asarray(mesh.vertices)
    crowns = points[points[:, 2] >= np.quantile(points[:, 2], 0.8)]
    a, left, right, d = np.quantile(crowns[:, 0], [0.25, 0.35, 0.65, 0.75])
    middle = crowns[(crowns[:, 0] >= left) & (crowns[:, 0] <= right)]
    ends = crowns[(crowns[:, 0] <= a) | (crowns[:, 0] >= d)]
    if np.median(middle[:, 1]) > np.median(ends[:, 1]):
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1]))
        crowns[:, :2] *= -1
    front, rear = np.quantile(crowns[:, 1], [0.05, 0.95])
    start = front + (rear - front) * 0.26
    t = np.clip((mesh.vertices[:, 1] - start) / max(8, (rear - front) * 0.42), 0, 1)
    mesh.vertices[:, 2] += 3.75 * t * t * (3 - 2 * t)
    upper = mesh.slice_plane([0, 0, bottom + 7.4], [0, 0, 1], cap=False)
    upper.merge_vertices(digits_vertex=7)
    upper = max(upper.split(only_watertight=False, repair=False), key=lambda part: len(part.faces))
    curves = sorted(
        (Polygon(upper.vertices[loop, :2]) for loop in _boundary_loops(upper)),
        key=lambda polygon: polygon.area,
        reverse=True,
    )
    reason = explain_validity(curves[0])
    match = re.search(r"\[([^]]+)\]", reason)
    if curves[0].is_valid or not match:
        raise ValueError(f"Could not reproduce a seam crossing: {reason}")
    crossing = np.array([float(value) for value in match.group(1).split()])
    print(f"{reason}; secondary loop areas {[round(c.area, 4) for c in curves[1:]]}.", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    for ax in axes:
        ax.plot(*curves[0].exterior.xy, color="#284d70", lw=1.35, label="Main seam")
        for index, curve in enumerate(curves[1:]):
            ax.plot(*curve.exterior.xy, color="#d3830e", lw=2.1,
                    label="Secondary loop" if index == 0 else None)
        ax.scatter(*crossing, facecolors="none", edgecolors="#d12e42", s=170,
                   lw=2, zorder=5, label="Self-intersection")
        ax.set_aspect("equal")
        ax.set(xlabel="X (mm)", ylabel="Y (mm)")
        ax.grid(alpha=0.24)
    axes[0].set_title("Test_sacn | attachment contour")
    axes[0].legend(loc="lower left")
    axes[1].set_title("Close-up | self-intersection")
    axes[1].set_xlim(crossing[0] - 0.18, crossing[0] + 0.18)
    axes[1].set_ylim(crossing[1] - 0.18, crossing[1] + 0.18)
    fig.savefig(FOLDER / "Test_sacn_seam_diagnosis.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    testscan1()
    testsacn()

"""Build a printable model from a DentalModelSeg gingival-margin cut."""

from dataclasses import dataclass, field
from hashlib import blake2b, sha256
from io import BytesIO
import os
from pathlib import Path
from shutil import copyfileobj
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
import trimesh

from dental_model_builder.automatic_gingival_trim import AutomaticTrim, automatic_trim
from dental_model_builder.crown_coverage import supported_tooth_labels, suspected_crown_mask
from dental_model_builder.pipeline import (
    DEFAULT_TOOTH_FACE_LIMIT, MAX_GPU_TOOTH_FACE_LIMIT, ModelBuildError, _boundary_edges, _boundary_loops,
    _loop_perimeter,
)
from dental_model_builder.gpu_detect import gpu_failure, mark_gpu_failed
from dental_model_builder.tooth_gpu_batch import GpuWorkerUnavailable
from experiments.aligned_silhouette_base import verify_protected_surface
from experiments.approved_base_hollow import HollowOpeningError, build_hollow, verify_exported_opening
from experiments.build_trimmed_scan_base import prepare_solid_base
from experiments.crown_cut_line_preview import face_front
from experiments.dentalmodelseg_surface_margin import DisconnectedTrimError, gingival_distance, transfer_labels, trim_surface
from experiments.designed_base_preview import surface
from experiments.level_upper_jaw_example import partial_rotation


def bridge_tooth_islands(scan, score, field, threshold, *, width=4.5, max_gap=35.0):
    """Keep the gum across a gap left by a missing tooth.

    The cut keeps surface within the gingival margin of each crown. Where a
    tooth is missing, the band around an isolated crown can separate from the
    rest of the arch. Keep a band of `width` mm around the shortest surface
    path that joins every isolated crown region to the main region.
    Returns the field, the number of bridged regions and the bridge vertices.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    keep = field <= threshold
    crown = score >= 0.5
    edges = scan.edges_unique
    a, b = edges.T
    inside = keep[a] & keep[b]
    count = len(keep)
    graph = coo_matrix((np.ones(int(inside.sum()), dtype=np.uint8), (a[inside], b[inside])), shape=(count, count))
    _, regions = connected_components(graph, directed=False)
    crowned = np.unique(regions[keep & crown])
    if len(crowned) < 2:
        return field, 0, None
    sizes = np.bincount(regions[keep & crown], minlength=regions.max() + 1)
    main = int(np.argmax(sizes))
    length = np.linalg.norm(scan.vertices[a] - scan.vertices[b], axis=1)
    surface_graph = coo_matrix((np.r_[length, length], (np.r_[a, b], np.r_[b, a])), shape=(count, count)).tocsr()
    field = field.copy()
    bridged = 0
    path_vertices = []
    joined = regions == main
    for island in crowned:
        if island == main:
            continue
        # Ignore specks: they are handled as ordinary detached scan islands.
        if np.count_nonzero((regions == island) & crown) < 50:
            continue
        sources = np.flatnonzero(joined & keep)
        distance, predecessors, _ = dijkstra(surface_graph, directed=False, indices=sources, limit=max_gap,
                                             min_only=True, return_predecessors=True)
        targets = np.flatnonzero((regions == island) & keep)
        reach = distance[targets]
        if not np.isfinite(reach).any():
            continue
        node = int(targets[np.argmin(reach)])
        path = []
        while node >= 0:
            path.append(node)
            node = int(predecessors[node])
        path = np.asarray(path)
        tube = dijkstra(surface_graph, directed=False, indices=path, min_only=True, limit=width + 3.0)
        tube[~np.isfinite(tube)] = width + 3.0
        field = np.minimum(field, threshold + tube - width)
        joined |= regions == island
        bridged += 1
        path_vertices.append(path)
    if not bridged:
        return field, 0, None
    return field, bridged, np.concatenate(path_vertices)


def saved_prediction(scan, use_gpu, progress, *, face_limit=DEFAULT_TOOTH_FACE_LIMIT, gpu_worker=None,
                     cache_only=False):
    from .recognition_setup import ensure_runtime, runtime_root
    root = runtime_root()
    runtime = root / "DentalModelSeg"
    python = runtime / "Scripts" / "python.exe"
    model = runtime / "dentalmodelseg-official.pt"
    worker = Path(__file__).with_name("_tooth_inference.py")
    runner = worker.with_name("_tooth_gpu_inference.py") if use_gpu else worker
    gpu_source = root / "pytorch3d-pascal-src" / "pytorch3d-0.7.9"
    if not cache_only:
        ensure_runtime(root, progress)
    elif not model.is_file():
        raise ModelBuildError("No saved tooth recognition is available for this installation.")

    cache = root / "tooth-predictions"
    model_stat = model.stat()
    key = sha256(worker.read_bytes())
    key.update(f"proxy-{face_limit}-v1:{model_stat.st_size}:{model_stat.st_mtime_ns}:{use_gpu}".encode())
    for array in (scan.vertices, scan.faces):
        data = np.ascontiguousarray(array)
        key.update(str(data.shape).encode())
        key.update(data)
    # Older entries were moved from a private worker directory. Windows can
    # retain that directory's ACL on a move, even when the cache is readable.
    legacy = cache / f"{key.hexdigest()}.vtk"
    target = cache / f"{key.hexdigest()}.shared.vtk"
    read_error = None
    for saved in (target, legacy):
        if not saved.is_file():
            continue
        try:
            with saved.open("rb") as stream:
                if not stream.read(1):
                    raise ValueError("Empty recognition file.")
            prediction = pv.read(saved).triangulate()
            progress("Loading saved tooth recognition", 46)
            score = transfer_labels(scan, prediction)
        except (KeyError, OSError, ValueError, RuntimeError) as error:
            read_error = error
            continue
        progress(f"Using saved tooth recognition ({prediction.n_cells:,} triangles)", 48)
        return prediction, score

    if cache_only:
        if read_error is not None:
            raise ModelBuildError(f"The saved tooth recognition could not be read ({read_error}). "
                                  "Turn off Reuse saved tooth recognition to try fresh recognition.") from read_error
        raise ModelBuildError(
            "No saved tooth recognition matches the original scan and recognition settings. "
            "Turn off Reuse saved tooth recognition to run fresh recognition."
        )
    if not python.is_file():
        raise ModelBuildError("DentalModelSeg is not configured for this installation. Choose a plane cut or configure the local recognition environment.")
    cache.mkdir(parents=True, exist_ok=True)

    if use_gpu and gpu_failure() is not None:
        return _cpu_fallback(scan, progress, gpu_failure())
    try:
        device = "cuda:0" if use_gpu else "cpu"
        if read_error is not None:
            progress("Saved tooth recognition is unreadable. Running fresh recognition.", 38)
        progress(f"Recognizing teeth on {'GPU' if use_gpu else 'CPU'}", 39)
        with TemporaryDirectory(dir=cache) as folder:
            proxy = surface(scan)
            if proxy.n_cells > face_limit:
                proxy = proxy.decimate_pro(
                    1 - face_limit / proxy.n_cells, preserve_topology=True, boundary_vertex_deletion=False
                )
            progress(f"Recognizing teeth on {'GPU' if use_gpu else 'CPU'} ({proxy.n_cells:,} triangles)", 40)
            input_path = Path(folder) / "scan.stl"
            proxy.save(input_path)
            env = dict(os.environ, MPLCONFIGDIR=str(cache), MLFLOW_DISABLE_AGENT_HINT="1")
            env.pop("PYTHONPATH", None)
            if use_gpu and any((gpu_source / "pytorch3d").glob("_C*.pyd")):
                env["PYTHONPATH"] = str(gpu_source)
            command = [
                str(python), str(runner), "--surf", str(input_path), "--model", str(model),
                "--out", folder, "--device", device, "--num_workers", "0" if use_gpu else "1",
                "--array_name", "DentalModelSegLabel",
            ]
            shared_worker_used = False
            if use_gpu and gpu_worker is not None:
                try:
                    gpu_worker.predict(command, env)
                except GpuWorkerUnavailable:
                    progress("Shared GPU worker unavailable. Trying single-scan GPU recognition.", 42)
                else:
                    shared_worker_used = True
            done = None
            if not shared_worker_used:
                done = subprocess.run(command, env=env, capture_output=True, text=True, errors="replace",
                                      timeout=1200, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            candidate = Path(folder) / "scan_pred.vtk"
            if (done is not None and done.returncode != 0) or not candidate.is_file():
                detail = "The GPU worker did not produce a result." if done is None else (
                    "\n".join((done.stderr or done.stdout).strip().splitlines()[-3:])
                )
                raise ModelBuildError(f"Tooth recognition failed on {device}.\n{detail}")
            try:
                prediction = pv.read(candidate).triangulate()
                score = transfer_labels(scan, prediction)
            except (KeyError, OSError, ValueError, RuntimeError) as error:
                raise ModelBuildError(f"Could not read the new tooth recognition from {device}: {error}") from error
            # Create the published file in the cache itself to inherit its permissions.
            with NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as staging:
                staging_path = Path(staging.name)
            try:
                with candidate.open("rb") as source, staging_path.open("wb") as output:
                    copyfileobj(source, output)
                staging_path.replace(target)
            finally:
                staging_path.unlink(missing_ok=True)
            progress(f"Tooth recognition completed on {'GPU' if use_gpu else 'CPU'} ({proxy.n_cells:,} triangles)", 48)
            return prediction, score
    except (ModelBuildError, subprocess.TimeoutExpired) as error:
        if not use_gpu or "cancelled" in str(error).lower():
            raise
        return _cpu_fallback(scan, progress, str(error))


def _cpu_fallback(scan, progress, reason):
    """The graphics card could not run recognition: continue this and later scans on the CPU."""
    mark_gpu_failed(reason)
    progress("GPU tooth recognition failed. Continuing on the CPU (slower).", 39)
    return saved_prediction(scan, False, progress)


def _complete_standard_arch(prediction):
    labels = supported_tooth_labels(np.asarray(prediction.point_data["DentalModelSegLabel"]).ravel())
    # Universal numbering, excluding the third molars on either arch.
    return np.array_equal(labels, np.arange(2, 16)) or np.array_equal(labels, np.arange(18, 32))


def check_crown_coverage(scan, recognition, use_gpu, progress, *, face_limit=DEFAULT_TOOTH_FACE_LIMIT,
                         gpu_worker=None, cache_only=False, batch_review_exceptions_only=False):
    prediction, score = recognition
    try:
        alignment = face_front(scan) @ partial_rotation(scan)[0]
    except ValueError:
        return recognition, None, []

    def suspect(mesh):
        return suspected_crown_mask(
            trimesh.transform_points(mesh.points, alignment),
            mesh.faces.reshape(-1, 4)[:, 1:],
            np.asarray(mesh.point_data["DentalModelSegLabel"]).ravel(),
        )

    missing = suspect(prediction)
    if not missing.any():
        return recognition, None, []
    extra_crown_note = (
        "All 14 standard teeth in one arch were recognized. An extra crown-like region was detected "
        "and recorded as a Batch concern."
    )
    if batch_review_exceptions_only and _complete_standard_arch(prediction):
        return recognition, None, [extra_crown_note]

    # The estimator sees a different orientation. The resulting scores retain
    # the input vertex indices, so they can be checked on the same scan.
    half_turn = np.diag([-1.0, -1.0, 1.0, 1.0])
    turned = scan.copy()
    turned.apply_transform(half_turn)
    indices = cKDTree(scan.vertices).query(prediction.points[missing])[1]
    known = score >= 0.5
    attempts = [(turned, half_turn, "Rotated scan", face_limit)]
    higher_limit = min(face_limit * 3 // 2, MAX_GPU_TOOTH_FACE_LIMIT)
    if use_gpu and face_limit < higher_limit and len(scan.faces) > max(face_limit, prediction.n_cells):
        attempts.insert(0, (scan, None, "Higher-detail GPU scan", higher_limit))
    best = (recognition, missing, ["Review the highlighted possible unmarked tooth after recognition retries."])
    worker_options = {"gpu_worker": gpu_worker} if gpu_worker is not None else {}
    if cache_only:
        worker_options["cache_only"] = True
    for input_scan, undo, label, limit in attempts:
        progress(f"Possible unmarked tooth · {label}", 49)
        try:
            candidate, retry_score = saved_prediction(
                input_scan, use_gpu, lambda message, _: progress(f"{label} · {message}", 49),
                face_limit=limit, **worker_options,
            )
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired):
            continue
        retained = np.count_nonzero(known & (retry_score >= 0.5)) / max(np.count_nonzero(known), 1)
        recovered = np.mean(retry_score[indices] >= 0.5)
        if retained < 0.94 or recovered < 0.75:
            continue
        if undo is not None:
            candidate.transform(undo, inplace=True)
        remaining = suspect(candidate)
        combined = np.maximum(score, retry_score)
        if not remaining.any():
            return (candidate, combined), None, [f"{label} recognition filled a gap in tooth coverage."]
        if batch_review_exceptions_only and _complete_standard_arch(candidate):
            return (candidate, combined), None, [extra_crown_note]
        if remaining.mean() < best[1].mean():
            best = ((candidate, combined), remaining, [
                f"{label} recognition improved coverage. Review the remaining possible unmarked tooth."
            ])
    return best


def recognize_tooth_scan(scan, settings, progress, *, gpu_worker=None, cache_only=False):
    options = {"face_limit": settings.tooth_face_limit}
    if gpu_worker is not None:
        options["gpu_worker"] = gpu_worker
    if cache_only:
        options["cache_only"] = True
    recognition = saved_prediction(scan, settings.tooth_gpu, progress, **options)
    batch_review = getattr(settings, "batch_review_exceptions_only", False)
    if settings.gingival_margin_auto or getattr(settings, "auto_approve_verified_cut", False) or batch_review:
        if batch_review:
            options["batch_review_exceptions_only"] = True
        return check_crown_coverage(scan, recognition, settings.tooth_gpu, progress, **options)
    return recognition, None, []


def reuse_recognition_after_face_deletion(original, edited, retained_faces, settings, progress):
    """Apply a cached prediction to the unchanged faces of a manually trimmed scan."""
    if retained_faces.all() and np.array_equal(edited.faces, original.faces) and np.array_equal(edited.vertices, original.vertices):
        return recognize_tooth_scan(original, settings, progress, cache_only=True)
    (prediction, score), missing, notices = recognize_tooth_scan(
        original, settings, progress, cache_only=True,
    )
    faces = np.asarray(original.faces)
    retained_indices, mapped_faces = np.unique(faces[retained_faces], return_inverse=True)
    if (not np.array_equal(edited.vertices, original.vertices[retained_indices])
            or not np.array_equal(edited.faces, mapped_faces.reshape(-1, 3))):
        raise ModelBuildError("The edited scan no longer matches the saved tooth recognition.")
    removed = faces[~retained_faces]
    retained_score = score[retained_indices]
    if (np.count_nonzero(retained_score >= 0.5) != np.count_nonzero(score >= 0.5)
            or np.any(np.count_nonzero(score[removed] >= 0.5, axis=1) >= 2)):
        raise ModelBuildError(
            "The manual edit removed part of the recognized tooth surface. "
            "Undo that deletion or turn off Reuse saved tooth recognition."
        )
    progress("Reusing saved tooth recognition on the edited scan", 49)
    return (prediction, retained_score), missing, notices


def keep_enclosed_areas_in_field(scan, field, threshold, *, max_area=60.0):
    """Keep small areas beyond the margin that are surrounded by kept surface.

    Their distance to the gum line is long only along the surface, as in a pocket the scanner created inside a crown.
    Cutting them would punch a hole in the model. Areas that reach the outer edge of the scan are still removed.
    Returns the field and the number of kept areas.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    beyond = field > threshold
    a, b = scan.edges_unique[beyond[scan.edges_unique].all(axis=1)].T
    count = len(beyond)
    _, regions = connected_components(
        coo_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(count, count)), directed=False)
    loops = _boundary_loops(scan)
    outer = max(loops, key=lambda loop: _loop_perimeter(scan.vertices[loop])) if loops else []
    reaches_edge = np.zeros(regions.max() + 1, dtype=bool)
    if len(outer):
        reaches_edge[regions[outer][beyond[outer]]] = True
    area = np.zeros(len(reaches_edge))
    touched = beyond[scan.faces]
    np.add.at(area, regions[scan.faces[:, 0]][touched.all(axis=1)], scan.area_faces[touched.all(axis=1)])
    enclosed = beyond & ~reaches_edge[regions] & (area[regions] <= max_area)
    if not enclosed.any():
        return field, 0
    field = field.copy()
    field[enclosed] = threshold - 0.05
    return field, len(np.unique(regions[enclosed]))


@dataclass
class ToothTrimCache:
    """Reusable preparation for margin attempts on the same scaled scan."""

    alignment: tuple[np.ndarray, bool] | None = None
    distance: np.ndarray | None = None
    distance_margin: float = 0.0
    automatic_margin: AutomaticTrim | None = None
    suspect: np.ndarray | None = None
    guard: np.ndarray | None = None
    crown_projection: tuple[np.ndarray, int] | None = None
    hard_review: bool = False
    flagged_gum_vertices: np.ndarray | None = None
    supported_crowns: int = 0
    disconnected_fields: dict[tuple, DisconnectedTrimError] = field(default_factory=dict)
    bridged_gaps: int = 0


def trim_by_teeth(
    scan, settings, progress, *, preview=None, recognition=None, missing_crowns=None,
    protect_possible_tooth=True, trim_cache=None, local_seam_center=None,
    strong_seam_repair=False, keep_enclosed_areas=False,
):
    if trim_cache is None:
        trim_cache = ToothTrimCache()
    if recognition is None:
        prediction, score = saved_prediction(
            scan, settings.tooth_gpu, progress, face_limit=settings.tooth_face_limit,
        )
    else:
        prediction, score = recognition
        prediction = prediction.copy()
    oriented = scan.copy()
    scale = settings.model_scale_percent / 100
    oriented.apply_scale(scale)
    prediction.scale([scale] * 3, inplace=True)
    suspect_vertices = None
    suspect = None
    if missing_crowns is not None and protect_possible_tooth:
        if trim_cache.suspect is None:
            nearby = cKDTree(prediction.points[missing_crowns]).query(oriented.vertices, distance_upper_bound=0.55)[0]
            trim_cache.suspect = np.isfinite(nearby)
        # Protect the suspect surface during clipping. Its preview remains a
        # review marker rather than a recognized tooth label.
        suspect = trim_cache.suspect
        suspect_vertices = np.asarray(oriented.vertices)[suspect]
    margin = settings.gingival_margin_mm if settings.gingival_margin_mm is not None else 5.0

    notices = []
    if trim_cache.alignment is None:
        try:
            trim_cache.alignment = face_front(oriented) @ partial_rotation(oriented)[0], True
        except ValueError:
            trim_cache.alignment = np.eye(4), False
    rotation, orientation_known = trim_cache.alignment
    if not orientation_known:
        notices.append("Automatic leveling could not locate enough crown points. Used the scan orientation.")
    analysis_rotation = rotation
    for angle, axis in ((settings.rotation_x_deg, [1, 0, 0]), (settings.rotation_y_deg, [0, 1, 0])):
        if angle:
            center = trimesh.transform_points([oriented.centroid], rotation)[0]
            rotation = trimesh.transformations.rotation_matrix(np.radians(angle), axis, center) @ rotation

    tooth_edits = settings.local_tooth_edits
    if tooth_edits:
        recognition_labels = prediction.point_data["DentalModelSegLabel"].copy()
        score = score.copy()
        aligned = trimesh.transform_points(oriented.vertices, rotation)
        aligned_proxy = trimesh.transform_points(prediction.points, rotation)
        for x, y, z, radius, is_tooth in tooth_edits:
            patch = np.linalg.norm(aligned - (x, y, z), axis=1) <= radius
            score[patch] = float(is_tooth)
            if not is_tooth:
                recognition_labels[np.linalg.norm(aligned_proxy - (x, y, z), axis=1) <= radius] = 33
            if suspect is not None:
                suspect = suspect & ~patch
        prediction.point_data["DentalModelSegLabel"] = recognition_labels
        suspect_vertices = np.asarray(oriented.vertices)[suspect] if suspect is not None else None
    validation_score = np.where(suspect, 1.0, score) if suspect is not None else score
    preview_mesh = None
    if preview is not None:
        preview_mesh = prediction.transform(rotation, inplace=False)
        labels = np.asarray(prediction.point_data["DentalModelSegLabel"]).ravel()
        marked = (labels >= 1) & (labels <= 32)
        review_marks = missing_crowns
        if tooth_edits:
            marked = marked.copy()
            if missing_crowns is not None:
                review_marks = missing_crowns.copy()
            for x, y, z, radius, is_tooth in tooth_edits:
                patch = np.linalg.norm(preview_mesh.points - (x, y, z), axis=1) <= radius
                marked[patch] = is_tooth
                if review_marks is not None:
                    review_marks[patch] = False
        publish_tooth_preview(preview, "Detected teeth", preview_mesh, marked,
                              marked_color=(29, 149, 202), review=review_marks)

    horizon = 6.0 if settings.gingival_margin_auto else margin
    if trim_cache.distance is None or trim_cache.distance_margin < horizon:
        progress("Calculating the gingival margin", 56)
        trim_cache.distance = gingival_distance(oriented, score, horizon)
        trim_cache.distance_margin = horizon
    else:
        progress("Reusing the gingival distance field", 56)
    # The previous, shorter searches saturated at their own search limit.
    distance = (trim_cache.distance if trim_cache.distance_margin == horizon
                else np.minimum(trim_cache.distance, horizon + 3.0))
    guard = None
    if suspect is not None and suspect.any():
        # A possible tooth needs a short protective collar. Treating it as
        # a confirmed crown would pull a full gingival band around artifacts.
        if trim_cache.guard is None:
            trim_cache.guard = gingival_distance(oriented, suspect.astype(np.float32), 1.25) - 1.25
        guard = trim_cache.guard
    review = review_marks if preview_mesh is not None else missing_crowns
    review_required = missing_crowns is not None and (
        not tooth_edits or suspect is None or np.any(suspect)
    )

    def repair_field(field, threshold):
        nonlocal review
        if local_seam_center is None:
            return field
        progress("Shortening the gingival margin locally near the failed cut edge", 60)
        centers = np.atleast_2d(local_seam_center)[:, :2]
        aligned_xy = trimesh.transform_points(oriented.vertices, rotation)[:, :2]
        # The strong repair is the last resort for loose tissue scanned against a tooth.
        radius, limit, floor = (6.0, 4.0, 1.0) if strong_seam_repair else (4.5, 2.2, 3.35)
        radial = cKDTree(centers).query(aligned_xy)[0] / radius
        room = limit if settings.gingival_margin_auto else max(0.0, threshold - floor)
        reduction = min(limit, room) * np.maximum(0, 1 - radial**2) ** 2
        reduction[validation_score >= 0.5] = 0
        if preview_mesh is not None:
            labels = np.asarray(prediction.point_data["DentalModelSegLabel"]).ravel()
            in_region = cKDTree(centers).query(preview_mesh.points[:, :2])[0] < radius
            in_region &= (labels < 1) | (labels > 32)
            review = in_region if review is None else review | in_region
        return field + reduction

    def show_cut(outline):
        _, indices = cKDTree(oriented.vertices).query(prediction.points)
        if outline.n_points:
            outline.transform(rotation, inplace=True)
        publish_tooth_preview(preview, "Cut comparison", preview_mesh, distance[indices] > margin,
                              marked_color=(199, 70, 54), outline=outline, review=review)

    def checked_trim(field, threshold, callback):
        nonlocal distance, margin
        edits = getattr(settings, "local_margin_edits", ())
        strokes = settings.local_cut_strokes
        if edits or strokes:
            points = trimesh.transform_points(oriented.vertices, rotation)
            displacement = np.zeros(len(points))
            for x, y, z, delta in edits:
                radial = np.linalg.norm(points - (x, y, z), axis=1) / 6.0
                displacement += delta * np.maximum(0, 1 - radial**2)**2
            for stroke in strokes:
                knots = np.asarray(stroke)
                distances, index = cKDTree(knots[:, :3]).query(points)
                displacement += knots[index, 3] * np.maximum(0, 1 - (distances / 5.)**2)**2
            displacement[validation_score >= 0.5] = 0
            field = field + np.clip(displacement, -3, 3)
        if guard is not None:
            field, threshold = np.minimum(field - threshold, guard), 0.0
        field, bridged, _ = bridge_tooth_islands(oriented, validation_score, field, threshold)
        if bridged:
            trim_cache.bridged_gaps = max(trim_cache.bridged_gaps, bridged)
        if keep_enclosed_areas:
            field, _ = keep_enclosed_areas_in_field(oriented, field, threshold)
        distance, margin = field, threshold
        digest = blake2b(np.ascontiguousarray(field), digest_size=16)
        digest.update(np.ascontiguousarray(validation_score >= 0.5))
        key = (threshold, digest.digest())
        if previous_failure := trim_cache.disconnected_fields.get(key):
            raise previous_failure
        try:
            result = trim_surface(
                oriented, prediction, validation_score, field, threshold, preview_outline=callback,
                crown_projection=trim_cache.crown_projection,
            )
        except DisconnectedTrimError as error:
            trim_cache.disconnected_fields[key] = error
            raise
        trim_cache.crown_projection = result[2], result[3]
        return result

    callback = show_cut if preview_mesh is not None else None
    labels = np.asarray(prediction.point_data["DentalModelSegLabel"]).ravel()
    auto_approve = getattr(settings, "auto_approve_verified_cut", False)
    if auto_approve or getattr(settings, "batch_review_exceptions_only", False):
        trim_cache.supported_crowns = len(supported_tooth_labels(labels))
    if auto_approve:
        trim_cache.hard_review |= not orientation_known
    if settings.gingival_margin_auto:
        progress("Selecting local margins and checking the ends of the arch", 58)
        raw_distance = distance
        if orientation_known:
            if trim_cache.automatic_margin is None:
                trim_cache.automatic_margin = automatic_trim(
                    trimesh.transform_points(oriented.vertices, analysis_rotation),
                    trimesh.transform_points(prediction.points, analysis_rotation),
                    labels, distance,
                )
            auto = trim_cache.automatic_margin
        else:
            auto = AutomaticTrim(
                np.minimum(distance, 8.0) - 5, (labels < 1) | (labels > 32),
                ["Review the 5 mm cut because the arch direction could not be confirmed."], True, True,
            )
        if auto_approve and auto.review_required:
            trim_cache.hard_review |= auto.hard_review or not auto.review_points.any()
            if not trim_cache.hard_review:
                ids = cKDTree(oriented.vertices).query(prediction.points[auto.review_points])[1]
                trim_cache.flagged_gum_vertices = trimesh.transform_points(oriented.vertices[np.unique(ids)], rotation)
        distance, margin, review = auto.field.copy(), 0.0, auto.review_points.copy()
        if missing_crowns is not None:
            review |= missing_crowns
            distance[score >= 0.5] = np.minimum(distance[score >= 0.5], -0.02)
        try:
            trimmed, _, protected, _ = checked_trim(repair_field(distance, margin), margin, callback)
        except ValueError as automatic_error:
            if local_seam_center is not None:
                raise
            for margin in (5.0, 6.0, 4.5):
                distance = np.minimum(raw_distance, margin + 3.0)
                if not review.any():
                    review = np.ones(len(labels), dtype=bool)
                try:
                    trimmed, _, protected, _ = checked_trim(distance, margin, callback)
                except ValueError:
                    continue
                notices.append(f"A validated fixed {margin:g} mm cut was used after the Auto attempt.")
                trimmed.metadata["tooth_trim_fixed_fallback_mm"] = margin
                review_required = True
                break
            else:
                raise automatic_error
        else:
            notices.extend(auto.notices)
            review_required |= auto.review_required
    else:
        trimmed, _, protected, _ = checked_trim(repair_field(distance, margin), margin, callback)

    if trim_cache.bridged_gaps:
        notices.append(
            f"Kept the gum across {trim_cache.bridged_gaps} gap(s) between teeth, such as a missing tooth, "
            "so the arch stays in one piece. Review the cut there."
        )
        review_required = True
    if removed_islands := trimmed.metadata.get("trim_removed_islands"):
        notices.append(f"Removed {removed_islands} small detached scan islands and verified the protected teeth.")
    if review_required:
        trimmed.metadata["automatic_trim_review_required"] = True
    if suspect_vertices is not None:
        protected = np.vstack((protected, suspect_vertices))
    oriented.apply_transform(rotation)
    trimmed.apply_transform(rotation)
    from .model_color import pack_crowns
    trimmed.metadata["color_crown_cells"] = pack_crowns(oriented.vertices[score >= 0.5])
    molars = []
    # DentalModelSeg uses Universal numbering unless FDI is requested.
    for label in (3, 14, 19, 30):
        crown = prediction.points[labels == label]
        if len(crown) >= 40:
            aligned = trimesh.transform_points(crown, rotation)
            molars.append([*np.median(aligned[:, :2], axis=0), np.quantile(aligned[:, 2], 0.05) - 0.35])
    if molars:
        trimmed.metadata["engraving_molar_targets"] = molars
    trimmed.metadata["diagnostic_source_transform"] = rotation @ np.diag([scale, scale, scale, 1.0])
    return oriented, trimmed, trimesh.transform_points(protected, rotation), notices


def publish_tooth_preview(preview, name, proxy, marked, *, marked_color, outline=None, review=None):
    preview(name, tooth_preview_surface(proxy, marked, marked_color=marked_color, review=review), outline)


def tooth_preview_surface(proxy, marked, *, marked_color, review=None):
    display = proxy.copy()
    triangles = display.faces.reshape(-1, 4)[:, 1:]
    colors = np.full((len(triangles), 3), (210, 205, 191), dtype=np.uint8)
    colors[marked[triangles].sum(axis=1) >= 2] = marked_color
    if review is not None:
        colors[review[triangles].sum(axis=1) >= 2] = (171, 80, 200)
    display.cell_data["Process colors"] = colors
    return display


def finish_tooth_model(trimmed, protected, settings, progress, *, close_holes_near_teeth=False):
    progress("Building flat base from the gingival outline", 70)
    build = prepare_solid_base(trimmed, base_height=settings.base_height_mm,
                               model_height=settings.model_height_mm, protected_surface=protected,
                               close_holes_near_teeth=close_holes_near_teeth)

    def build_base(padding=0.0):
        solid = build(padding)
        if settings.model_type == "Hollow":
            verify_protected_surface(protected, solid)
        return solid

    solid = build_base()
    final = solid
    height_adjusted = solid.metadata.get("model_height_adjusted", False)
    review_openings = solid.metadata.get("scan_openings_for_review", ())
    engraving_wall = solid.metadata.get("engraving_wall")
    gingival_heights = solid.metadata.get("engraving_gingival_heights")
    notices = []
    if settings.model_type == "Hollow":
        requested_wall = settings.wall_thickness_mm
        walls = [requested_wall]
        if requested_wall > 3 and settings.allow_thinner_wall:
            walls.append(3)
        wider_solid = None
        padding = 0.4
        for wall in walls:
            progress(f"Building the open Hollow cavity ({wall:g} mm wall)", 82)
            try:
                final = build_hollow(solid, thickness=wall)
            except HollowOpeningError as error:
                if error.can_widen_base:
                    progress("Widening the lower base slightly to connect the Hollow opening", 85)
                    if wider_solid is None:
                        wider_solid = build_base(padding)
                    progress(f"Checking the wider base with a {wall:g} mm wall", 89)
                    try:
                        final = build_hollow(wider_solid, thickness=wall)
                    except HollowOpeningError as retry_error:
                        error = retry_error
                    else:
                        error = None
                        height_adjusted = wider_solid.metadata.get("model_height_adjusted", False)
                        review_openings = wider_solid.metadata.get("scan_openings_for_review", ())
                        engraving_wall = wider_solid.metadata.get("engraving_wall")
                        gingival_heights = wider_solid.metadata.get("engraving_gingival_heights")
                        notices.append(f"The base was widened by {padding:g} mm per side to preserve a continuous Hollow opening.")
                if error is not None:
                    if wall != walls[-1]:
                        continue
                    hint = " Try a different gingival margin or choose Full Base."
                    if wall > 3:
                        hint = " Enable the 3 mm option or choose a thinner wall." + hint
                    raise ModelBuildError(f"{error}{hint}") from error
            if wall != requested_wall:
                notices.append(f"The {requested_wall:g} mm wall did not produce one open cavity. Used 3 mm, as enabled.")
            break

    progress("Validating printable mesh", 94)
    final = trimesh.load_mesh(BytesIO(final.export(file_type="stl")), file_type="stl")
    if final.body_count != 1 or not final.is_volume or len(_boundary_edges(final)):
        raise ModelBuildError("The printable STL failed closure validation.")
    if settings.model_type == "Hollow":
        verify_exported_opening(final)
        final.metadata["hollow_effective_wall_thickness_mm"] = wall
    verify_protected_surface(protected, final)
    if "color_crown_cells" in trimmed.metadata:
        final.metadata["color_crown_cells"] = trimmed.metadata["color_crown_cells"]
    if len(protected):
        # The lowest protected point in each 0.5 mm column remains available
        # when an exported model is reopened from the batch or catalog.
        cells, inverse = np.unique(np.floor(protected[:, :2] * 2).astype(int), axis=0, return_inverse=True)
        lowest = np.full(len(cells), np.inf)
        np.minimum.at(lowest, inverse, protected[:, 2])
        final.metadata["engraving_tooth_columns"] = np.column_stack((cells, lowest)).tolist()
    if engraving_wall is not None:
        final.metadata["engraving_wall"] = engraving_wall
    if gingival_heights is not None:
        final.metadata["engraving_gingival_heights"] = gingival_heights
    if "engraving_molar_targets" in trimmed.metadata:
        final.metadata["engraving_molar_targets"] = trimmed.metadata["engraving_molar_targets"]
    if review_openings:
        final.metadata["scan_openings_for_review"] = review_openings
        notices.extend(
            f"Review a locally filled scan opening ({perimeter:.2f} mm perimeter, {area:.2f} mm² projected area)."
            for perimeter, area in review_openings
        )
    if height_adjusted:
        notices.append(
            f"Requested height: {settings.model_height_mm:g} mm. "
            f"Built at {final.extents[2]:.2f} mm, the minimum height that fits the flat base."
        )
    return final, notices
from hashlib import blake2b
from dataclasses import dataclass, field
from hashlib import blake2b

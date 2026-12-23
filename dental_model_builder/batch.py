"""Prepare multiple STL models without making decisions on flagged geometry."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
import json
import logging
import os
from pathlib import Path
from shutil import copy2, copyfileobj, rmtree
from tempfile import NamedTemporaryFile
from threading import RLock
from time import perf_counter, time
from uuid import uuid4

from .catalog import file_arrival_date, scan_details, validate_final_stl
from .diagnostics import format_recognition_triangles, recognition_triangle_counts
from .engraving import engraving_geometry
from .pipeline import DentalModelPipeline, ModelBuildError, ModelSettings
from .tooth_gpu_batch import GpuBatchWorker


@dataclass
class BatchItem:
    source: str
    artifact: str | None = None
    review: bool = False
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    exported: str | None = None
    model_type: str | None = None
    elapsed_seconds: float | None = None
    steps: list[dict] = field(default_factory=list)
    catalog_id: int | None = None
    catalog_error: str | None = None
    watch_root: str | None = None
    diagnostics: list[str] = field(default_factory=list)
    approved: bool = False
    failure_preview: str | None = None
    failure_points: list = field(default_factory=list)
    failure_location_reason: str | None = None
    failure_source_points: list = field(default_factory=list)
    failure_tooth: int | None = None
    recognition_triangles: list[int] | None = None
    engraving_geometry: dict = field(default_factory=dict)
    arrival_date: str | None = None
    engraving_base: str | None = None
    auto_approved: bool = False
    open_edit_draft: bool = False
    origin_report: str | None = None  # the Batch report this model came from, set when Batches are merged

    @property
    def stage_totals(self):
        totals = {}
        for step in self.steps:
            stage = step["stage"].lower()
            if "engraving" in stage:
                group = "Engraving"
            elif "recognition" in stage or "recognizing" in stage or "unmarked tooth" in stage:
                group = "Recognition"
            elif "hollow" in stage or "cavity" in stage:
                group = "Hollow"
            elif "base" in stage:
                group = "Base"
            elif any(word in stage for word in ("margin", "trim", "cut", "dental region")):
                group = "Cut"
            else:
                group = "Other"
            totals[group] = totals.get(group, 0.0) + step["seconds"]
        return totals

    @property
    def completed_recognition_triangles(self):
        if self.recognition_triangles is not None:
            return self.recognition_triangles
        return recognition_triangle_counts(self.steps, include_legacy=True)


@dataclass
class BatchRun:
    folder: Path
    items: list[BatchItem]
    settings: dict | None = None
    elapsed_seconds: float | None = None
    export_directory: Path | None = None
    started_at: float | None = None
    planned_sources: list[str] = field(default_factory=list)
    name: str | None = None  # optional nickname, set when Batches are merged
    lock: RLock = field(default_factory=RLock, init=False, repr=False)
    kept_runs: list = field(default_factory=list, init=False, repr=False)

    @classmethod
    def from_report(cls, report):
        report = Path(report).resolve()
        folder = report.parent
        rows = json.loads(report.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("The Batch report must contain a list of models.")
        items = [BatchItem(**row) for row in rows]
        if any(relative and not (folder / relative).resolve().is_relative_to(folder)
               for item in items for relative in (item.artifact, item.failure_preview, item.engraving_base)):
            raise ValueError("The report points to an STL outside its staging folder.")
        for row, item in zip(rows, items, strict=True):
            if ("approved" not in row and item.artifact and not item.review
                    and Path(item.artifact).parts[0] == "review"):
                item.approved = True
        summary_path = folder / "batch_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        if not isinstance(summary, dict):
            raise ValueError("The Batch summary must contain an object.")
        export_directory = summary.get("export_directory")
        return cls(folder, items, settings=summary.get("settings"),
                   elapsed_seconds=summary.get("elapsed_seconds"),
                   export_directory=Path(export_directory) if export_directory else None,
                   started_at=summary.get("started_at"), planned_sources=summary.get("planned_sources") or [],
                   name=summary.get("name") or None)

    @property
    def pending_sources(self):
        completed = {item.source for item in self.items}
        return [source for source in self.planned_sources if source not in completed]

    @property
    def prepared_items(self):
        with self.lock:
            return [item for item in self.items if item.artifact and not item.error]

    @property
    def browsable_items(self):
        with self.lock:
            return [item for item in self.items if item.artifact or item.error]

    def save_report(self):
        with self.lock:
            path = self.folder / "batch_report.json"
            temporary = path.with_suffix(".tmp")
            target = self.folder / "batch_report.txt"
            text_temporary = target.with_suffix(".txt.tmp")
            try:
                temporary.write_text(json.dumps([asdict(item) for item in self.items], ensure_ascii=False, indent=2),
                                     encoding="utf-8")
                text_temporary.write_text(self.report_text(), encoding="utf-8")
                text_temporary.replace(target)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
                text_temporary.unlink(missing_ok=True)

    def overview(self):
        with self.lock:
            from .diagnostics import ISSUES

            counts = {}
            issues = {}
            times = {}
            for item in self.items:
                status = ("Failed" if item.error else "Review" if item.review else
                          "Auto-approved" if item.auto_approved else "Approved" if item.approved else
                          "Ready" if item.artifact else "Pending")
                counts[status] = counts.get(status, 0) + 1
                if item.error or item.review:
                    detail = (item.error or ' '.join(item.notes)).lower()
                    categories = [name for name, words in ISSUES.items() if any(w in detail for w in words)]
                    for category in categories or ['other']:
                        issues[category] = issues.get(category, 0) + 1
                for group, seconds in item.stage_totals.items():
                    times[group] = times.get(group, 0.0) + seconds
            return {"counts": counts, "exception_issues": issues, "stage_seconds": dict(sorted(times.items(), key=lambda pair: -pair[1]))}

    def overview_text(self):
        overview = self.overview()
        return "\n".join([
            " ֲ· ".join(f"{name}: {count}" for name, count in overview["counts"].items()),
            "Exception reasons: " + (", ".join(f"{name} ({count})" for name, count in overview["exception_issues"].items()) or "ג€”"),
            "Recorded processing time (includes parallel work):",
            " ֲ· ".join(f"{name}: {seconds:.1f} s" for name, seconds in overview["stage_seconds"].items()),
        ])

    def report_text(self):
        with self.lock:
            text = [
                f"Batch: {self.name + ' ג€” ' if self.name else ''}{self.folder.name}", self.overview_text(),
                f"Export folder: {self.export_directory or self.folder.parent}",
            ]
            if self.elapsed_seconds is not None:
                text.append(f"Batch time: {self.elapsed_seconds:g} s")
            for item in self.items:
                status = (
                    "Failed" if item.error else "Review" if item.review else "Auto-approved" if item.auto_approved
                    else "Approved" if item.approved else "Ready"
                )
                text.extend(["", f"{Path(item.source).name} ג€” {status}", item.error or "\n".join(item.notes)])
                if item.completed_recognition_triangles:
                    text.append(f"Tooth recognition triangles: {format_recognition_triangles(item.completed_recognition_triangles)}")
                if item.elapsed_seconds is not None:
                    text.append(f"Total: {item.elapsed_seconds:g} s")
                if item.origin_report:
                    text.append(f"  Merged from: {item.origin_report}")
                text.extend(f"  Retry: {outcome}" for outcome in item.diagnostics)
                text.extend(f"  {step['stage']}: {step['seconds']:g} s" for step in item.steps)
            return "\n".join(text) + "\n"

    def append(self, item):
        with self.lock:
            self.items.append(item)
            self.save_report()

    def share_report(self):
        from .diagnostics import shareable_item

        with self.lock:
            return {
                "batch_elapsed_seconds": self.elapsed_seconds,
                "overview": self.overview(),
                "settings": {
                    name: value for name, value in (self.settings or {}).items()
                    if name in ModelSettings.__dataclass_fields__ and isinstance(value, (int, float, bool))
                },
                "models": [shareable_item(index, item) for index, item in enumerate(self.items, 1)],
            }

    def set_export_directory(self, folder):
        folder = Path(folder).resolve()
        if not folder.is_dir() or folder.is_relative_to(self.folder.resolve()):
            raise ValueError("Choose an existing export folder outside the Batch report folder.")
        with self.lock:
            previous = self.export_directory
            self.export_directory = folder
            try:
                save_batch_summary(self)
            except OSError:
                self.export_directory = previous
                raise
            self.save_report()

    def export_ready(self, name_for=None, include_exported=False):
        """Publish ready models beside the staging folder without replacing files."""
        count = 0
        errors = []
        with self.lock:
            items = list(self.items)
            destination = self.export_directory or self.folder.parent
        for item in items:
            if item.review or item.error or (item.exported and not include_exported) or not item.artifact:
                continue
            source = self.folder / item.artifact
            started = perf_counter()
            try:
                target = copy_unique(source, destination, name_for(item) if name_for else None)
            except OSError as exc:
                errors.append(f"{Path(item.source).name}: {exc}")
                continue
            with self.lock:
                item.exported = str(target)
                item.steps.append({"stage": "Exporting approved STL", "seconds": round(perf_counter() - started, 3)})
            count += 1
        self.save_report()
        return count, errors


def _link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)  # same volume: no extra disk space, and deleting one Batch keeps the other
    except OSError:
        copy2(source, target)


def merge_batches(runs, destination_root=None, *, name=None, absorb=True):
    """Combine saved Batch runs into one new run without changing the originals.

    Every model keeps its status, notes, timings and error. Its prepared STL, failure preview and
    engraving base are linked or copied into the new folder under a sub-folder named after the original
    run, and `origin_report` points at the original report so it stays reachable.
    With `absorb` the original runs are deleted once the merged run is safely saved, so only one run remains;
    a run that cannot be deleted safely is kept and listed in `merged.kept_runs`.
    """
    runs = list(runs)
    if len(runs) < 2:
        raise ValueError("Choose at least two Batch runs to merge.")
    if len({run.folder.resolve() for run in runs}) != len(runs):
        raise ValueError("The same Batch was selected more than once.")
    root = Path(destination_root) if destination_root is not None else reports_folder()
    folder = root / f"DentalBatch_{uuid4().hex[:16]}"
    folder.mkdir()
    try:
        items = []
        for run in runs:
            prefix = Path("from-" + run.folder.name)
            with run.lock:
                source_items = list(run.items)
            for item in source_items:
                moved = {}
                for field_name in ("artifact", "failure_preview", "engraving_base"):
                    relative = getattr(item, field_name)
                    if not relative:
                        continue
                    source = (run.folder / relative).resolve()
                    if not source.is_relative_to(run.folder.resolve()):
                        raise ValueError("A report points to a file outside its staging folder.")
                    if source.is_file():
                        _link_or_copy(source, folder / prefix / relative)
                        moved[field_name] = (prefix / relative).as_posix()
                    else:
                        moved[field_name] = None  # the file is gone: keep the status, drop the dead link
                items.append(replace(
                    item, **moved, steps=list(item.steps), notes=list(item.notes), diagnostics=list(item.diagnostics),
                    origin_report=item.origin_report or str(run.folder / "batch_report.json"),
                ))
        settings = [run.settings for run in runs if run.settings]
        directories = {run.export_directory for run in runs if run.export_directory}
        starts = [run.started_at for run in runs if isinstance(run.started_at, (int, float))]
        planned = list(dict.fromkeys([item.source for item in items] + [source for run in runs for source in run.pending_sources]))
        merged = BatchRun(
            folder, items, settings=settings[0] if settings and all(entry == settings[0] for entry in settings) else None,
            export_directory=next(iter(directories)) if len(directories) == 1 else None,
            started_at=min(starts) if starts else time(), planned_sources=planned, name=(name or "").strip() or None,
            elapsed_seconds=(round(sum(run.elapsed_seconds or 0 for run in runs), 3)
                             if all(run.elapsed_seconds is not None for run in runs) else None),
        )
        save_batch_summary(merged)
        merged.save_report()
    except BaseException:
        rmtree(folder, ignore_errors=True)
        raise
    merged.kept_runs = []
    if absorb:
        for run in runs:
            try:
                delete_saved_batch(run.folder / "batch_report.json")
            except (OSError, ValueError) as error:
                merged.kept_runs.append((run.folder.name, str(error)))
    return merged


def copy_unique(source, destination, stem=None):
    stem = stem or source.stem
    with source.open("rb") as original:
        for number in range(1, 10000):
            name = f"{stem}{source.suffix}" if number == 1 else f"{stem}_{number}{source.suffix}"
            output = destination / name
            try:
                target = output.open("xb")
            except FileExistsError:
                continue
            try:
                with target:
                    copyfileobj(original, target)
            except OSError:
                output.unlink(missing_ok=True)
                raise
            return output
    raise OSError(f"No unused export name for {source.name}.")


def legacy_reports_folder():
    return Path(__file__).resolve().parents[1] / "Batch reports"


def reports_folder(*, create=True):
    from .catalog import data_root

    root = data_root() / "Batch reports"
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def saved_batches(root, *, last_report=None, recent_reports=(), drafts=False, skipped=None, additional_roots=()):
    """Discover saved runs and known older report folders, newest run first."""
    prefix = "EngravingDraft_" if drafts else "DentalBatch_"
    paths = sorted(root.glob(f"{prefix}*/batch_report.json"))
    for extra in additional_roots:
        paths.extend(sorted(extra.glob(f"{prefix}*/batch_report.json")))
    known = [Path(path) for path in recent_reports]
    if last_report:
        known.append(Path(last_report))
    for parent in {path.parent.parent for path in known if path.parent.name.startswith(prefix)} - {root}:
        paths.extend(sorted(parent.glob(f"{prefix}*/batch_report.json")))
    paths.extend(known)
    entries = []
    seen = set()
    for path in paths:
        try:
            report = path.resolve()
            if report in seen:
                continue
            seen.add(report)
            updated = report.stat().st_mtime
            run = BatchRun.from_report(report)
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            if skipped is not None:
                skipped[path] = error
            continue
        if (run.items or run.pending_sources) and (not drafts or (run.items and run.items[0].review)):
            if isinstance(run.started_at, (float, int)) and 0 < run.started_at < 1e11:
                date = run.started_at
            else:
                try:
                    date = (report.parent / "batch_summary.json").stat().st_mtime
                except OSError:
                    date = updated
            entries.append((report, date, run))
    return sorted(entries, key=lambda entry: entry[1], reverse=True)


def delete_saved_batch(report):
    """Remove one dedicated staging folder after validating its absolute target."""
    report = Path(report).absolute()
    folder = report.parent
    if (report.name != "batch_report.json" or not folder.name.startswith("DentalBatch_")
            or folder.is_symlink() or report.is_symlink()):
        raise ValueError("Only a dedicated DentalBatch staging folder can be deleted here.")
    target = folder.resolve(strict=True)
    if target != folder.parent.resolve(strict=True) / folder.name or report.resolve(strict=True).parent != target:
        raise ValueError("The selected Batch folder points to another location.")
    run = BatchRun.from_report(report)
    sources = [Path(item.source).resolve() for item in run.items]
    if any(path.is_relative_to(target) for path in sources):
        raise ValueError("This Batch folder also contains an original scan. Move the original before deleting the Batch.")
    if run.export_directory is not None and run.export_directory.resolve().is_relative_to(target):
        raise ValueError("This Batch folder also contains the export destination. Move the exports before deleting the Batch.")
    rmtree(target)


def save_engraving_base(folder, mesh):
    directory = folder / "engraving-bases"
    directory.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".stl", delete=False) as handle:
        target = Path(handle.name)
    try:
        DentalModelPipeline.export(mesh, target)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return target.relative_to(folder).as_posix()


def discard_engraving_base(folder, relative):
    if relative:
        base = (folder / relative).resolve()
        if base.parent == folder.resolve() / "engraving-bases" and base.suffix == ".stl":
            base.unlink(missing_ok=True)


def stage_engraving_draft(run, item, mesh, baseline, *, notes=None, reuse_base=False, allow_open=False):
    """Publish a pending model and its reversible baseline before changing the report."""
    directory = run.folder / "engraving-edits"
    directory.mkdir(exist_ok=True)
    destination = directory / f"Edit_{uuid4().hex[:16]}"
    destination.mkdir()
    filename = Path(item.artifact).name if item.artifact else f"{Path(item.source).stem}_printable.stl"
    target = destination / filename
    with run.lock:
        previous = item.__dict__.copy()
        base = None
        try:
            if allow_open and mesh.metadata.get("printable_open_draft"):
                mesh.export(target, file_type="stl")
            else:
                DentalModelPipeline.export(mesh, target)
            item.open_edit_draft = bool(allow_open and mesh.metadata.get("printable_open_draft"))
            if reuse_base and item.engraving_base and (run.folder / item.engraving_base).is_file():
                base = item.engraving_base
            elif baseline is not None:
                base = save_engraving_base(run.folder, baseline)
            item.engraving_base = base
            item.artifact = target.relative_to(run.folder).as_posix()
            item.engraving_geometry = engraving_geometry(mesh)
            item.model_type = mesh.metadata.get("model_type", item.model_type)
            item.approved = False
            item.auto_approved = False
            item.exported = None
            item.catalog_id = None
            item.catalog_error = None
            item.review = True
            if notes is not None:
                item.notes = list(notes)
            run.save_report()
        except Exception:
            item.__dict__.update(previous)
            target.unlink(missing_ok=True)
            if base != previous["engraving_base"]:
                discard_engraving_base(run.folder, base)
            destination.rmdir()
            raise
        try:
            if base != previous["engraving_base"]:
                discard_engraving_base(run.folder, previous["engraving_base"])
            if previous["artifact"]:
                old = (run.folder / previous["artifact"]).resolve()
                if old.parent.parent == directory.resolve() and old.parent.name.startswith("Edit_"):
                    old.unlink(missing_ok=True)
                    old.parent.rmdir()
        except OSError as error:
            logging.getLogger(__name__).warning("Could not remove previous engraving draft: %s", error)


def remove_old_batch_reports(root, *, keep=(), now=None, retention_days=14):
    """Expire reports only. Staged, diagnostic, and exported STL files are separate."""
    root = Path(root).resolve()
    if retention_days <= 0 or not root.is_dir():
        return 0
    cutoff = (time() if now is None else now) - retention_days * 24 * 60 * 60
    protected = {Path(folder).resolve() for folder in keep}
    names = ("batch_report.txt", "batch_report.json", "batch_diagnostics.json", "batch_summary.json")
    removed = 0
    for folder in root.glob("DentalBatch_*"):
        if folder.is_symlink() or not folder.is_dir() or folder.resolve().parent != root or folder.resolve() in protected:
            continue
        summary = folder / "batch_summary.json"
        if not summary.is_file() or summary.is_symlink():
            continue
        try:
            data = json.loads(summary.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("elapsed_seconds") is None:
                continue
            files = [folder / name for name in names if (folder / name).is_file()]
            if any(path.is_symlink() or path.stat().st_mtime >= cutoff for path in files):
                continue
            for path in files:
                path.unlink(missing_ok=True)
                removed += 1
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).warning("Could not expire Batch reports in %s: %s", folder, error)
    return removed


def save_failure_preview(folder, index, item, error, mesh):
    preview_dir = folder / "failed"
    preview_dir.mkdir(exist_ok=True)
    preview = preview_dir / f"{index + 1:03d}_last_cut.stl"
    temporary = preview.with_name(f".{preview.stem}.tmp.stl")
    try:
        mesh.export(temporary, file_type="stl")
        temporary.replace(preview)
    finally:
        temporary.unlink(missing_ok=True)
    item.failure_preview = preview.relative_to(folder).as_posix()
    points = getattr(error, "diagnostic_points", None)
    item.failure_points = points.tolist() if points is not None else []
    item.failure_location_reason = getattr(error, "diagnostic_reason", None)
    item.failure_tooth = getattr(error, "diagnostic_tooth", None)
    item.failure_source_points = []
    alignment = mesh.metadata.get("diagnostic_source_transform")
    if points is not None and alignment is not None:
        import numpy as np
        import trimesh

        item.failure_source_points = trimesh.transform_points(points, np.linalg.inv(alignment)).tolist()


class StageTimes:
    def __init__(self):
        self.steps = []
        self.started = perf_counter()
        self.active = None
        self.ended = None

    def mark(self, title, _percent=0):
        now = perf_counter()
        if self.active is not None:
            previous, began = self.active
            self.steps.append({"stage": previous, "seconds": round(now - began, 3)})
        self.active = (title, now) if title else None
        self.ended = now if title is None else None

    @property
    def elapsed_seconds(self):
        return round((self.ended if self.ended is not None else perf_counter()) - self.started, 3)


def prepare_batch(sources, destination, settings: ModelSettings, progress, cancelled=lambda: False,
                  *, changed=lambda _run: None, archive=None, watch_root=None, staging_root=None,
                  arrival_dates=None, resume=None):
    started = perf_counter()
    sources = list(dict.fromkeys(Path(path).resolve() for path in sources))
    if not sources:
        raise ModelBuildError("Choose at least one STL file.")
    watched_dates = arrival_dates or {}
    dates = {path: watched_dates.get(str(path)) or file_arrival_date(path) for path in sources}
    settings = replace(settings, source_is_oriented=False)
    settings.validate()
    # Windows creates tempfile directories with a private ACL. Reports need
    # to inherit access from their parent for the desktop and watcher.
    if resume is None:
        folder = (Path(staging_root) if staging_root is not None else reports_folder()) / f"DentalBatch_{uuid4().hex[:16]}"
        folder.mkdir()
        result = BatchRun(folder, [], settings=asdict(settings), export_directory=Path(destination).resolve(),
                          started_at=time(), planned_sources=list(map(str, sources)))
    else:
        result = resume
        result.elapsed_seconds = None
    save_batch_summary(result)
    result.save_report()
    changed(result)
    use_gpu = settings.tooth_gpu and (
        settings.gingival_margin_auto or settings.gingival_margin_mm is not None
    )
    with ExitStack() as resources:
        gpu_worker = GpuBatchWorker(cancelled) if use_gpu else None
        if gpu_worker is not None:
            resources.callback(gpu_worker.close)
        executor = (
            resources.enter_context(ThreadPoolExecutor(max_workers=1)) if use_gpu and len(sources) > 1 else None
        )
        _build_batch(sources, settings, result, progress, cancelled, gpu_worker, executor, changed, archive, watch_root, dates)
    if not result.pending_sources:
        result.elapsed_seconds = round(sum(item.elapsed_seconds or 0 for item in result.items), 3) if resume else round(perf_counter() - started, 3)
    save_batch_summary(result)
    result.save_report()
    return result


def _keep_failure_case(result, item, settings):
    """Copy a failed model into the local failure-cases folder (failures only) and note where it went."""
    from . import failure_cases
    from .failure_cases import failure_reason, save_failure_case

    if not failure_cases.AUTO_SAVE or failure_reason(item) is None or any(line.startswith("Saved for diagnosis:") for line in item.diagnostics):
        return
    folder = save_failure_case(item, result.folder, settings)
    if folder is not None:
        item.diagnostics.append(f"Saved for diagnosis: {folder}")
        result.save_report()


def save_batch_summary(result):
    with result.lock:
        path = result.folder / "batch_summary.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "elapsed_seconds": result.elapsed_seconds, "settings": result.settings,
            "started_at": result.started_at, "name": result.name,
            "planned_sources": result.planned_sources,
            "export_directory": str(result.export_directory) if result.export_directory else None,
        }, indent=2), encoding="utf-8")
        temporary.replace(path)


def _prepare_gpu_scan(path, pipeline, settings, gpu_worker, cancelled):
    from .tooth_based import recognize_tooth_scan

    if cancelled():
        raise ModelBuildError("Batch cancelled.")
    source = pipeline.load(path)
    prepared = pipeline.prepare_scan(source, settings)
    if cancelled():
        raise ModelBuildError("Batch cancelled.")
    recognition = recognize_tooth_scan(prepared[1], settings, pipeline.progress, gpu_worker=gpu_worker)
    return source, prepared, recognition


def _prepare_prefetch(path, settings, gpu_worker, cancelled):
    timer = StageTimes()
    timer.mark("Loading scan")
    try:
        prepared = _prepare_gpu_scan(path, DentalModelPipeline(timer.mark), settings, gpu_worker, cancelled)
        return prepared, timer, None
    except Exception as error:
        return None, timer, error
    finally:
        timer.mark(None)


def _build_batch(sources, settings, result, progress, cancelled, gpu_worker, executor, changed, archive, watch_root, dates):
    folder = result.folder
    suffix = {"Full Base": "solid", "Hollow": "hollow", "Horseshoe": "horseshoe"}[settings.model_type]
    pending = None
    completed_count = len(result.items)
    for index, path in enumerate(sources):
        if cancelled():
            break
        timer = StageTimes()
        prefetched = []
        started = timer.started

        def update(message, percent):
            timer.mark(message)
            progress(f"{index + 1}/{len(sources)} ֲ· {path.name} ֲ· {message}",
                     (100 * index + percent) // len(sources))
        item = BatchItem(str(path), model_type=settings.model_type, watch_root=str(watch_root) if watch_root else None,
                         arrival_date=dates[path])
        model = None
        try:
            build_settings = replace(settings, engraving_text=scan_details(path)[0]) if settings.engrave_name else settings
            pipeline = DentalModelPipeline(update)
            if gpu_worker is None:
                update("Loading scan", 0)
                model = pipeline.run(pipeline.load(path), build_settings)
            else:
                if pending is None:
                    update("Loading scan", 0)
                    source, prepared, recognition = _prepare_gpu_scan(path, pipeline, settings, gpu_worker, cancelled)
                else:
                    current, pending = pending, None
                    update("Getting the next scan's tooth recognition", 0)
                    prepared_result, prefetch_timer, prefetch_error = current.result()
                    prefetched = prefetch_timer.steps
                    started = prefetch_timer.started
                    if prefetch_error is not None:
                        raise prefetch_error
                    source, prepared, recognition = prepared_result
                if cancelled():
                    break
                if executor is not None and index + 1 < len(sources):
                    pending = executor.submit(_prepare_prefetch, sources[index + 1], settings, gpu_worker, cancelled)
                model = pipeline.run(source, build_settings, prepared_scan=prepared, tooth_recognition=recognition)
            if model.report is None or not model.report.watertight or model.report.components != 1:
                raise ModelBuildError("The final mesh failed closure or connectivity validation.")
            baseline = getattr(model, "engraving_source", None)
            item.review = model.review_required or (baseline is not None and not settings.batch_review_exceptions_only)
            upright = False
            if settings.standing_print:
                from .print_support import apply_standing_to_result

                update("Building standing print base", 96)
                upright = apply_standing_to_result(model, settings, scan_details(path)[0])
                item.review |= model.review_required
                if upright:
                    item.model_type = model.final_mesh.metadata["model_type"]
                    baseline = None
            final_mesh = model.final_mesh
            item.notes = list(model.warnings)
            if settings.engrave_name and not model.final_mesh.metadata.get("engraved_name"):
                item.review = True
                if not any(note.startswith("Name engraving could not be applied safely.") for note in item.notes):
                    item.notes.append("Name engraving could not be applied safely. The model has no engraving.")
            item.engraving_geometry = engraving_geometry(final_mesh)
            item.diagnostics = getattr(model, "diagnostics", [])
            subfolder = folder / ("review" if item.review else "ready")
            subfolder.mkdir(exist_ok=True)
            label = f"{suffix}_upright" if upright else suffix
            output = subfolder / f"{path.stem}_{label}.stl"
            number = 2
            while output.exists():
                output = subfolder / f"{path.stem}_{label}_{number}.stl"
                number += 1
            temporary = output.with_name(f".{output.stem}.tmp.stl")
            try:
                update("Saving validated STL", 97)
                pipeline.export(final_mesh, temporary)
                update("Checking saved STL", 98)
                try:
                    validate_final_stl(temporary, item.model_type)
                except (ValueError, RuntimeError):
                    from .catalog import repair_isolated_stl_edge

                    update("Retry: rebuilding one shared edge", 98)
                    repaired = repair_isolated_stl_edge(temporary.read_bytes(), item.model_type)
                    if repaired is None:
                        raise
                    temporary.write_bytes(repaired[0])
                    item.notes.append("Automatically rebuilt one isolated shared edge and validated the STL.")
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            item.artifact = output.relative_to(folder).as_posix()
            item.auto_approved = not item.review and (
                settings.batch_review_exceptions_only or bool(getattr(model, "auto_approved", False))
            )
            item.approved = item.auto_approved
            if item.auto_approved and settings.batch_review_exceptions_only and not getattr(model, "auto_approved", False):
                item.notes.append("Batch automatically approved the model after validating the saved STL.")
            if baseline is not None and item.review:
                item.engraving_base = save_engraving_base(folder, baseline)
        except Exception as exc:
            if cancelled():
                break
            item.error = str(exc)
            diagnostic = getattr(exc, "diagnostic_mesh", None)
            if diagnostic is None and model is not None:
                diagnostic = getattr(model, "stages", {}).get("Trimmed")
            if diagnostic is not None:
                try:
                    save_failure_preview(folder, completed_count + index, item, exc, diagnostic)
                except (OSError, ValueError) as preview_error:
                    item.diagnostics.append(f"Could not save the last cut: {preview_error}")
        timer.mark(None)
        item.elapsed_seconds = round(perf_counter() - started, 3)
        item.steps = [dict(step, background=True) for step in prefetched] + timer.steps
        item.recognition_triangles = recognition_triangle_counts(item.steps)
        result.append(item)
        _keep_failure_case(result, item, settings)
        changed(result)
        if archive is not None and item.artifact and not item.review:
            artifact = output.relative_to(folder).as_posix()
            begin = perf_counter()
            try:
                catalog_id, error = archive(item, output), None
            except Exception as exc:
                catalog_id, error = None, str(exc)
            with result.lock:
                if item.artifact == artifact:
                    item.catalog_id, item.catalog_error = catalog_id, error
                    item.steps.append({"stage": "Archiving validated STL", "seconds": round(perf_counter() - begin, 3)})
                    item.elapsed_seconds = round(perf_counter() - started, 3)
                    _keep_failure_case(result, item, settings)
                    result.save_report()
            changed(result)
    return result

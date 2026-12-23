"""Local review folder for models that failed, kept for later diagnosis and repair.

Only failures are stored here (a build error, a cut that could not complete, an engraving that could not be
applied, an archive error). Successful models are never copied. The folder lives under the local data root,
outside the Git repository, because it contains patient scans.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from shutil import copy2

from . import __version__

LOGGER = logging.getLogger(__name__)
ENGRAVING_FAILURE = "Name engraving could not be applied safely."
AUTO_SAVE = True  # the user can switch saving off in the Settings menu


def set_auto_save(enabled):
    global AUTO_SAVE
    AUTO_SAVE = bool(enabled)


def save_manual_failure(source, error, *, where="", settings=None, root=None):
    """Keep a failure from a single manual build, load or edit (outside Batch). Never raises."""
    if not AUTO_SAVE or not source or not error:
        return None
    from types import SimpleNamespace

    item = SimpleNamespace(source=str(source), error=str(error), notes=[where] if where else [], steps=[], diagnostics=[],
                           failure_preview=None, artifact=None, failure_points=[], failure_location_reason=None,
                           model_type=None, elapsed_seconds=None, catalog_error=None)
    return save_failure_case(item, None, settings, root=root)


def failure_cases_folder(*, create=True):
    from .catalog import data_root

    root = data_root() / "Failure cases"
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def failure_reason(item):
    """The text that explains why this item counts as a failure, or None when it succeeded."""
    if getattr(item, "error", None):
        return str(item.error)
    if getattr(item, "catalog_error", None):
        return f"Could not archive the finished model: {item.catalog_error}"
    for note in getattr(item, "notes", []) or []:
        if str(note).startswith(ENGRAVING_FAILURE):
            return str(note)
    return None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _settings_summary(settings):
    if settings is None:
        return {}
    values = settings if isinstance(settings, dict) else getattr(settings, "__dict__", {})
    return {name: value for name, value in values.items() if isinstance(value, (int, float, bool, str)) or value is None}


def save_failure_case(item, run_folder=None, settings=None, *, root=None, reason=None):
    """Keep the source scan, the report and any diagnostic mesh of a failed model. Never raises."""
    reason = reason or failure_reason(item)
    if not reason:
        return None
    try:
        from .diagnostics import ISSUES

        root = Path(root) if root is not None else failure_cases_folder()
        source = Path(item.source)
        stem = re.sub(r"[^\w\-]+", "_", source.stem, flags=re.UNICODE).strip("_")[:60] or "model"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = root / f"{stamp}_{stem}"
        number = 2
        while folder.exists():
            folder = root / f"{stamp}_{stem}_{number}"
            number += 1
        folder.mkdir(parents=True)
        details = {"source_scan": {"path": str(source), "name": source.name, "copied": False}}
        if source.is_file():
            stat = source.stat()
            details["source_scan"].update(size_bytes=stat.st_size, modified=datetime.fromtimestamp(stat.st_mtime).isoformat(),
                                          sha256=_sha256(source))
            try:
                copy2(source, folder / f"source{source.suffix.lower() or '.stl'}")
                details["source_scan"]["copied"] = True
            except OSError as error:
                details["source_scan"]["copy_error"] = str(error)
        files = {}
        if run_folder is not None:
            for label, relative in (("diagnostic_last_cut", getattr(item, "failure_preview", None)),
                                    ("output_with_problem", getattr(item, "artifact", None))):
                if relative and (Path(run_folder) / relative).is_file():
                    target = f"{label}.stl"
                    copy2(Path(run_folder) / relative, folder / target)
                    files[label] = target
        lowered = reason.lower()
        categories = [name for name, words in ISSUES.items() if any(word in lowered for word in words)] or ["other"]
        report = {
            "app_version": __version__, "saved_at": datetime.now().isoformat(timespec="seconds"),
            "failure": reason, "categories": categories, "model_type": getattr(item, "model_type", None),
            "notes": list(getattr(item, "notes", []) or []), "retry_outcomes": list(getattr(item, "diagnostics", []) or []),
            "failure_location_reason": getattr(item, "failure_location_reason", None),
            "failure_points": getattr(item, "failure_points", []) or [],
            "failure_tooth": getattr(item, "failure_tooth", None),
            "elapsed_seconds": getattr(item, "elapsed_seconds", None), "stage_seconds": list(getattr(item, "steps", []) or []),
            "settings": _settings_summary(settings), "files": files, **details,
        }
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        text = [f"Failed model: {source.name}", f"Reason: {reason}", f"Categories: {', '.join(categories)}",
                f"Saved: {report['saved_at']}  (Dental Model Builder {__version__})", ""]
        if report["failure_location_reason"]:
            text.append(f"Where: {report['failure_location_reason']}")
        text.extend(f"Note: {note}" for note in report["notes"])
        text.extend(f"Retry: {outcome}" for outcome in report["retry_outcomes"])
        text.extend(f"{step.get('stage')}: {step.get('seconds')} s" for step in report["stage_seconds"])
        text.append("")
        text.append("Files: " + (", ".join(sorted(files)) or "no diagnostic mesh") + (
            "; source scan copied as source.stl" if details["source_scan"]["copied"] else "; source scan was not copied "
            "(see report.json for its path and hash)"))
        (folder / "report.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
        return folder
    except Exception:  # keeping a diagnostic copy must never break a Batch
        LOGGER.exception("Could not save the failure case for %s", getattr(item, "source", "?"))
        return None

"""Build a diagnostic report with app-defined labels and no source metadata."""

import re


def recognition_triangle_count(stage):
    match = re.search(
        r"(?:Tooth recognition completed on (?:GPU|CPU)|Using saved tooth recognition) \(([\d,]+) triangles\)$",
        stage,
    )
    return int(match[1].replace(",", "")) if match else None


def recognition_triangle_counts(steps, *, include_legacy=False):
    stages = [step["stage"] for step in steps]
    counts = list(dict.fromkeys(count for stage in stages if (count := recognition_triangle_count(stage))))
    if not counts and include_legacy and any(stage.startswith("Calculating the gingival margin") for stage in stages):
        # Older GPU reports recorded the input size before inference. Require
        # evidence that the build reached trimming before showing that count.
        for stage in stages:
            match = re.fullmatch(r"Recognizing teeth on GPU \(([\d,]+) triangles\)", stage)
            if match:
                counts.append(int(match[1].replace(",", "")))
                break
    return counts


def format_recognition_triangles(counts):
    return " / ".join(f"{count:,}" for count in counts)


STAGES = (
    "Loading scan", "Cleaning mesh", "Detecting orientation", "Using saved tooth recognition",
    "Recognizing teeth on GPU", "Recognizing teeth on CPU", "Tooth recognition completed on GPU",
    "Tooth recognition completed on CPU", "Possible unmarked tooth",
    "Trying", "Starting with the last successful cut", "Reusing the prepared scan and tooth recognition",
    "Reusing the gingival distance field", "Calculating the gingival margin", "Selecting local margins",
    "Detecting dental region", "Building flat base", "Building hollow shell",
    "Building the open Hollow cavity", "Checking the wider base", "Widening the lower base",
    "Rebuilding the Hollow opening", "Validating printable mesh", "Saving validated STL", "Checking saved STL",
    "Archiving validated STL", "Model ready", "Getting the next scan",
    "Exporting approved STL", "Closing the marked cut", "Deleting marked triangles", "Filling the selected hole",
    "Smoothing the marked area",
    "Engraving patient name", "Applying engraving to printable model",
)

ISSUES = {
    "opening": ("opening", "open edges", "open boundary", "cavity"),
    "crossing seam": ("seam", "crosses", "contour", "fold"),
    "tooth coverage": ("unmarked tooth", "unlabeled tooth", "crown-like region", "protected scan", "tooth recognition", "segmentation"),
    "trim margin": ("margin", "cut line", "gingiva", "automatic cut"),
    "connectivity": ("connected", "component", "body", "winding", "closed volume"),
    "rear tissue": ("last tooth", "terminal tooth", "trailing scan material"),
    "height": ("height", "tall base"),
    "engraving": ("engraving", "lettering", "rear walls"),
    "storage": ("could not save", "access is denied", "permission", "failed to open", "no such file"),
}


def shareable_item(index, item):
    detail = "\n".join([item.error or "", item.catalog_error or "", *item.notes, *item.diagnostics]).lower()
    issues = [label for label, phrases in ISSUES.items() if any(phrase in detail for phrase in phrases)]
    steps = []
    for step in item.steps:
        stage = next((prefix for prefix in STAGES if step["stage"].startswith(prefix)), "Other application stage")
        numbers = re.findall(r"\d+(?:[.,]\d+)*(?=\s*(?:mm|triangles))", step["stage"]) if stage in {
            "Trying", "Building the open Hollow cavity", "Checking the wider base", "Recognizing teeth on GPU",
        } else []
        steps.append({
            "stage": stage, "seconds": step["seconds"], "background": step.get("background", False),
            **({"settings_numbers": numbers} if numbers else {}),
        })
    return {
        "model": index,
        "type": item.model_type if item.model_type in {"Hollow", "Horseshoe", "Full Base"} else None,
        "status": "failed" if item.error else "review" if item.review else "ready",
        "elapsed_seconds": item.elapsed_seconds,
        "recognition_triangles": item.completed_recognition_triangles,
        "issues": issues or (["other"] if detail else []),
        "retry_outcomes": [
            {
                "attempt": index,
                "issues": [label for label, phrases in ISSUES.items() if any(phrase in outcome.lower() for phrase in phrases)] or ["other"],
            }
            for index, outcome in enumerate(item.diagnostics, 1)
        ],
        "steps": steps,
    }

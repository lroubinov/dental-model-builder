"""Prepare a repeatable, uncut preview of the proposed dental trim."""

import argparse
from pathlib import Path

from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings
from experiments import crown_cut_line_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--prefix", required=True, help="Filename prefix for this review.")
    args = parser.parse_args()
    if not args.prefix.isascii() or not args.prefix.replace("_", "").replace("-", "").isalnum():
        parser.error("Use ASCII letters, numbers, underscores, or hyphens in the prefix.")

    folder = Path("make_solid_trial")
    folder.mkdir(exist_ok=True)
    reference = folder / f"{args.prefix}_staging.ply"
    pipeline = DentalModelPipeline()
    settings = ModelSettings(smart_cleanup=False)
    scan = pipeline.orient(pipeline.clean(pipeline.load(args.source), settings))
    print("Oriented the original scan. Building a separate orientation reference.", flush=True)
    trimmed, level = pipeline.automatic_trim(scan, settings)
    staging = pipeline.add_horseshoe_base(trimmed, level, 4.0)
    if not staging.is_volume or staging.body_count != 1:
        raise ValueError("Could not build one closed orientation reference.")
    staging.export(reference)
    print(f"Orientation reference saved to {reference}.", flush=True)

    crown_cut_line_preview.main([
        str(args.source), "--reference", str(reference), "--prefix", args.prefix,
        "--automatic-facial-guides", "--retain-front-mm", "1",
    ], oriented_scan=scan)


if __name__ == "__main__":
    main()

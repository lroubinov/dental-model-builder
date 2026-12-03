"""Run the experimental adaptive base and Hollow on an original STL scan."""

import argparse
from pathlib import Path
from time import perf_counter

import trimesh

from dental_model_builder.pipeline import DentalModelPipeline, ModelSettings
from experiments import approved_base_hollow, designed_base_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--resume-solid", action="store_true")
    parser.add_argument("--repair-seam", action="store_true")
    parser.add_argument("--prefix", help="Name generated trial files independently of the input filename.")
    args = parser.parse_args()
    started = perf_counter()
    pipeline = DentalModelPipeline()
    settings = ModelSettings(smart_cleanup=False)
    prefix = args.prefix or f"{args.scan.stem}_adaptive_test"
    staging = Path("make_solid_trial") / f"{prefix}_staging.ply"
    if args.resume_solid:
        solid = trimesh.load_mesh(staging)
        bottom_z = float(solid.bounds[0, 2])
    else:
        source = pipeline.load(args.scan)
        oriented = pipeline.orient(pipeline.clean(source, settings))
        trimmed, trim_z = pipeline.automatic_trim(oriented, settings)
        print(f"{args.scan.name}: automatic trim at {trim_z:.2f} mm.", flush=True)
        solid = pipeline.add_horseshoe_base(trimmed, trim_z, 4.0)
        bottom_z = trim_z - 4.0
    if not solid.is_volume or solid.body_count != 1:
        raise ValueError("The staging base did not produce one closed solid.")
    print(f"Validated the staging solid after {perf_counter()-started:.1f} s.", flush=True)
    if not args.resume_solid:
        solid.export(staging)
    output_prefix = f"{prefix}_local_seam" if args.repair_seam else prefix
    preview = designed_base_preview.main(
        solid, bottom_z, output_prefix, automatic=True, repair_seam=args.repair_seam
    )
    approved_base_hollow.main(preview, f"{output_prefix}_hollow")
    print(f"Total runtime: {perf_counter()-started:.1f} s.", flush=True)


if __name__ == "__main__":
    main()

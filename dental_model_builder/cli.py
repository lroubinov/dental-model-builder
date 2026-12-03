"""Command-line entry point for batch processing and reproducible testing."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .pipeline import DentalModelPipeline, ModelSettings


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a printable full-base dental model from an STL scan.")
    parser.add_argument("input", help="Input dental scan STL")
    parser.add_argument("output", help="Output printable STL")
    parser.add_argument("--base-height", type=float, default=3.0, help="Base height in mm (default: 3)")
    parser.add_argument("--trim-percentile", type=float, default=8.0, help="Vertical trim percentile (default: 8)")
    args = parser.parse_args()

    pipeline = DentalModelPipeline(lambda message, percent: print(f"[{percent:3d}%] {message}"))
    source = pipeline.load(args.input)
    result = pipeline.run(
        source,
        ModelSettings(base_height_mm=args.base_height, trim_percentile=args.trim_percentile),
    )
    pipeline.export(result.final_mesh, args.output)
    print(json.dumps(asdict(result.report), indent=2))
    for warning in result.warnings:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
CLI entry point: client CSV in -> saturation curve CSVs out.

Examples (with ./.venv activated):
    python run_pipeline.py --input data/input/client_data.csv
    python run_pipeline.py --mock
"""

from __future__ import annotations

import argparse
import logging
import sys

from mmm_saturation.config import PipelineConfig
from mmm_saturation.pipeline import run_from_client_csv, run_mock_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Meridian MMM and export Google Ads / Meta BM saturation curves.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input",
        type=str,
        help="Path to client CSV (weekly geo panel).",
    )
    source.add_argument(
        "--mock",
        action="store_true",
        help="Run demo pipeline on synthetic data.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/output",
        help="Directory for saturation curve CSV exports.",
    )
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--adapt", type=int, default=500)
    parser.add_argument("--burnin", type=int, default=500)
    parser.add_argument("--keep", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    args = _build_parser().parse_args(argv)
    config = PipelineConfig(
        random_seed=args.seed,
        n_chains=args.chains,
        n_adapt=args.adapt,
        n_burnin=args.burnin,
        n_keep=args.keep,
        output_dir=args.output_dir,
    )

    if args.mock:
        results = run_mock_pipeline(config)
    else:
        results = run_from_client_csv(args.input, config)

    curves = results["response_curves"]
    print("\nSaturation curves preview:")
    print(curves.head(8).to_string(index=False))
    print(f"\nRows exported: {len(curves)}")
    print(f"Saved to: {results['response_curves_path']}")
    print(f"Hill params: {results['hill_parameters_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

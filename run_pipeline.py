#!/usr/bin/env python
"""
CLI entry point: client CSV in -> numeric Meridian visualization CSVs out.

Examples (with ./.venv activated):
    python run_pipeline.py --input data/input/client_data.csv --optimize
    python run_pipeline.py --mock
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mmm_saturation.config import OptimizationConfig, PipelineConfig
from mmm_saturation.pipeline import run_from_client_csv, run_mock_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a Meridian MMM and export its decision products.",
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
        type=Path,
        default=Path("data/output"),
        help="Directory for fitted-model and optimization CSV exports.",
    )
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--prior-draws", type=int, default=500)
    parser.add_argument("--adapt", type=int, default=1000)
    parser.add_argument("--burnin", type=int, default=1000)
    parser.add_argument("--keep", type=int, default=2000)
    parser.add_argument(
        "--knots",
        type=int,
        default=None,
        help=(
            "Equally spaced knot count. Omit to use Meridian Automatic Knot "
            "Selection (enable_aks=True)."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=30,
        help="Seconds between elapsed-time updates; use 0 to disable.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail if TensorFlow cannot see a CUDA GPU.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if a GPU is visible.",
    )
    parser.add_argument(
        "--optimize",
        action="store_true",
        help=(
            "After a converged fit, run Meridian BudgetOptimizer and write "
            "current vs optimized spend CSVs. Off by default."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.cpu and args.require_gpu:
        parser.error("--cpu and --require-gpu cannot be used together")
    config = PipelineConfig(
        random_seed=args.seed,
        n_prior=args.prior_draws,
        n_chains=args.chains,
        n_adapt=args.adapt,
        n_burnin=args.burnin,
        n_keep=args.keep,
        n_knots=args.knots,
        output_dir=args.output_dir,
        progress_interval_seconds=args.progress_interval,
        prefer_gpu=not args.cpu,
        require_gpu=args.require_gpu,
        optimization=OptimizationConfig(enable_optimization=args.optimize),
    )

    if args.mock:
        results = run_mock_pipeline(config)
    else:
        results = run_from_client_csv(args.input, config)

    curves = results["response_curves"]
    print("\nSpend-response curves preview:")
    print(curves.head(8).to_string(index=False))
    print(f"\nRows exported: {len(curves)}")
    print(f"Spend response: {results['response_curves_path']}")
    print(f"Contribution decomposition: {results['decomposition_path']}")
    print(f"Channel mROI: {results['mroi_path']}")
    if results.get("optimization_path"):
        print(f"Budget optimization: {results['optimization_path']}")
        print(f"Optimization channels: {results['optimization_channel_path']}")
        print(
            "Optimization response curves: "
            f"{results['optimization_response_curves_path']}"
        )
    else:
        print("Budget optimization: skipped (pass --optimize to enable)")
    print(f"Hill params: {results['hill_parameters_path']}")
    print(f"Period summary: {results['channel_period_summary_path']}")
    print(f"Adstock decay: {results['adstock_decay_path']}")
    print(f"Hill curves: {results['hill_curves_path']}")
    print(f"Hill histogram: {results['hill_media_histogram_path']}")
    print(f"Diagnostics: {results['diagnostics_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

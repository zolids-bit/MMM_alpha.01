"""End-to-end orchestration: client data in, posterior products out."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from mmm_saturation.config import OptimizationConfigError, PipelineConfig
from mmm_saturation.data_loader import (
    load_meridian_input_data,
    prepare_client_dataframe,
    read_client_csv,
)
from mmm_saturation.decomposition import (
    extract_historical_kpi_decomposition,
    save_historical_kpi_decomposition,
)
from mmm_saturation.diagnostics import save_diagnostics, validate_convergence
from mmm_saturation.media_summary import (
    extract_adstock_decay,
    extract_channel_period_summary,
    extract_hill_tables,
    save_media_visualization_tables,
)
from mmm_saturation.mock_data import generate_mock_marketing_data
from mmm_saturation.model import train_meridian_model
from mmm_saturation.mroi import extract_channel_mroi, save_channel_mroi
from mmm_saturation.optimization import (
    extract_optimization_outputs,
    save_optimal_budget_allocation,
    save_optimization_visualization_tables,
    validate_optimization_config,
)
from mmm_saturation.saturation import (
    extract_hill_posterior_parameters,
    extract_saturation_response_curves,
    save_saturation_outputs,
)

logger = logging.getLogger(__name__)


def _panel_dates(df: pd.DataFrame, config: PipelineConfig) -> tuple[str, ...]:
    return tuple(
        pd.Timestamp(date).strftime("%Y-%m-%d")
        for date in pd.unique(df[config.schema.date])
    )


def _train_and_extract(df: pd.DataFrame, config: PipelineConfig) -> dict:
    """Shared core: validated dataframe -> trained model -> CSV outputs."""
    logger.info("Phase 1/9: validating client data.")
    prepared = prepare_client_dataframe(df, config)
    if config.optimization.enable_optimization:
        validate_optimization_config(
            config.optimization,
            config.schema.paid_channel_names,
            _panel_dates(prepared, config),
        )
    logger.info("Phase 2/9: building Meridian input data.")
    input_data = load_meridian_input_data(prepared, config)
    logger.info("Phase 3/9: training Meridian model.")
    mmm = train_meridian_model(input_data, config)

    logger.info("Phase 4/9: validating posterior convergence.")
    diagnostics_df = validate_convergence(
        mmm,
        max_rhat=config.max_rhat,
        min_ess=config.min_ess,
    )

    logger.info("Phase 5/9: extracting historical KPI decomposition.")
    decomposition_df = extract_historical_kpi_decomposition(
        mmm,
        config,
        aggregate_geos=config.aggregate_geos,
    )
    decomposition_path = save_historical_kpi_decomposition(decomposition_df, config)

    logger.info("Phase 6/9: extracting channel mROI.")
    mroi_df = extract_channel_mroi(
        mmm,
        aggregate_geos=config.aggregate_geos,
    )
    mroi_path = save_channel_mroi(mroi_df, config)

    logger.info("Phase 7/9: extracting spend-response outputs.")
    hill_params_df = extract_hill_posterior_parameters(mmm)
    response_curves_df = extract_saturation_response_curves(
        mmm,
        spend_multipliers=config.spend_multipliers,
        aggregate_geos=config.aggregate_geos,
    )
    output_paths = save_saturation_outputs(response_curves_df, hill_params_df, config)

    logger.info("Phase 8/9: extracting fitted-media visualization tables.")
    channel_period_summary_df = extract_channel_period_summary(mmm, config)
    adstock_decay_df = extract_adstock_decay(mmm, config)
    hill_curves_df, hill_media_histogram_df = extract_hill_tables(mmm)
    media_summary_paths = save_media_visualization_tables(
        channel_period_summary_df,
        adstock_decay_df,
        hill_curves_df,
        hill_media_histogram_df,
        config,
    )

    optimization_df = None
    optimization_channel = None
    optimization_response_curves = None
    optimization_path = None
    optimization_visualization_paths: dict[str, Path] = {}
    if config.optimization.enable_optimization:
        logger.info("Phase 9/9: extracting budget optimization tables.")
        try:
            optimization_outputs = extract_optimization_outputs(mmm, config)
        except OptimizationConfigError:
            raise
        except Exception as error:
            raise OptimizationConfigError(
                f"BudgetOptimizer failed ({error}). "
                "No optimized-spend CSVs were written."
            ) from error
        optimization_df = optimization_outputs["optimization"]
        optimization_channel = optimization_outputs["optimization_channel"]
        optimization_response_curves = optimization_outputs[
            "optimization_response_curves"
        ]
        optimization_path = save_optimal_budget_allocation(optimization_df, config)
        optimization_visualization_paths = save_optimization_visualization_tables(
            optimization_channel,
            optimization_response_curves,
            config,
        )
    else:
        logger.info("Phase 9/9: skipping budget optimization (enable_optimization=False).")

    diagnostics_path = save_diagnostics(
        diagnostics_df,
        config.output_dir,
        config.diagnostics_csv,
    )

    return {
        "input_data": prepared,
        "model": mmm,
        "decomposition": decomposition_df,
        "mroi": mroi_df,
        "optimization": optimization_df,
        "optimization_channel": optimization_channel,
        "optimization_response_curves": optimization_response_curves,
        "response_curves": response_curves_df,
        "hill_parameters": hill_params_df,
        "channel_period_summary": channel_period_summary_df,
        "adstock_decay": adstock_decay_df,
        "hill_curves": hill_curves_df,
        "hill_media_histogram": hill_media_histogram_df,
        "diagnostics": diagnostics_df,
        "response_curves_path": output_paths["response_curves_path"],
        "hill_parameters_path": output_paths["hill_parameters_path"],
        "decomposition_path": decomposition_path,
        "mroi_path": mroi_path,
        "optimization_path": optimization_path,
        **media_summary_paths,
        **optimization_visualization_paths,
        "diagnostics_path": diagnostics_path,
    }


def run_from_dataframe(
    df: pd.DataFrame,
    config: PipelineConfig | None = None,
) -> dict:
    """
    Run the pipeline on an in-memory client dataframe.

    Convenience entry point for automated runs. The notebook calls the same
    underlying stage functions explicitly so intermediate objects are visible.
    """
    config = config or PipelineConfig()
    logger.info("Starting pipeline from dataframe (%s rows).", len(df))
    return _train_and_extract(df, config)


def run_from_client_csv(
    csv_path: str | Path,
    config: PipelineConfig | None = None,
) -> dict:
    """
    Run the pipeline on a client CSV file.

    Primary entry point for production runs.
    """
    config = config or PipelineConfig()
    path = Path(csv_path)
    logger.info("Starting pipeline from client CSV: %s", path)
    df = read_client_csv(path, config)
    return _train_and_extract(df, config)


def run_mock_pipeline(config: PipelineConfig | None = None) -> dict:
    """
    Demo mode: generate synthetic API-like data, train, export curves.

    Useful when API integrations are not yet wired up.
    """
    config = config or PipelineConfig()
    mock_df = generate_mock_marketing_data(config)

    mock_path = config.input_dir / "mock_marketing_data.csv"
    mock_path.parent.mkdir(parents=True, exist_ok=True)
    mock_df.to_csv(mock_path, index=False)
    logger.info("Mock client file saved to %s (for inspection).", mock_path)

    results = _train_and_extract(mock_df, config)
    results["mock_data"] = mock_df
    results["mock_csv"] = mock_path
    return results

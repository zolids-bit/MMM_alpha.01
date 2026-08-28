"""Google Meridian MMM contribution and spend-response pipeline."""

from mmm_saturation.config import (
    DataSchema,
    MediaChannel,
    NonMediaChannel,
    OrganicChannel,
    OrganicRFChannel,
    OptimizationConfig,
    PipelineConfig,
    RFChannel,
)
from mmm_saturation.decomposition import extract_historical_kpi_decomposition
from mmm_saturation.media_summary import (
    extract_adstock_decay,
    extract_channel_period_summary,
    extract_hill_tables,
)
from mmm_saturation.mroi import extract_channel_mroi
from mmm_saturation.optimization import (
    extract_optimal_budget_allocation,
    extract_optimization_outputs,
)
from mmm_saturation.pipeline import run_from_client_csv, run_from_dataframe, run_mock_pipeline
from mmm_saturation.priors import (
    ChannelMediaPrior,
    ChannelRoiPrior,
    ControlPrior,
    NonMediaPrior,
    OrganicMediaPrior,
    OrganicRFMediaPrior,
    PriorBelief,
    PriorConfigError,
    RFMediaPrior,
    build_media_priors,
    build_roi_prior,
)

__all__ = [
    "ChannelMediaPrior",
    "ChannelRoiPrior",
    "ControlPrior",
    "DataSchema",
    "MediaChannel",
    "NonMediaChannel",
    "NonMediaPrior",
    "OrganicChannel",
    "OrganicMediaPrior",
    "OrganicRFChannel",
    "OrganicRFMediaPrior",
    "OptimizationConfig",
    "PipelineConfig",
    "PriorBelief",
    "PriorConfigError",
    "RFChannel",
    "RFMediaPrior",
    "build_media_priors",
    "build_roi_prior",
    "extract_adstock_decay",
    "extract_channel_mroi",
    "extract_channel_period_summary",
    "extract_hill_tables",
    "extract_historical_kpi_decomposition",
    "extract_optimal_budget_allocation",
    "extract_optimization_outputs",
    "run_from_client_csv",
    "run_from_dataframe",
    "run_mock_pipeline",
]

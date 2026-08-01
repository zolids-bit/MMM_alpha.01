"""Pipeline configuration and client data schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DataSchema:
    """
    Column mapping for client CSV files.

    Update these if your API export uses different header names.
    """

    date: str = "date"
    geo: str = "geo"
    kpi: str = "kpi_conversions"
    population: str = "population"

    google_spend: str = "google_ads_spend"
    google_impressions: str = "google_ads_impressions"
    meta_spend: str = "meta_bm_spend"
    meta_impressions: str = "meta_bm_impressions"

    controls: tuple[str, ...] = ("control_discount_rate", "control_seasonality_index")

    channel_google: str = "Google Ads"
    channel_meta: str = "Meta BM"

    @property
    def required_columns(self) -> tuple[str, ...]:
        return (
            self.date,
            self.geo,
            self.kpi,
            self.google_spend,
            self.google_impressions,
            self.meta_spend,
            self.meta_impressions,
            *self.controls,
        )

    @property
    def media_columns(self) -> tuple[str, str]:
        return (self.google_impressions, self.meta_impressions)

    @property
    def media_spend_columns(self) -> tuple[str, str]:
        return (self.google_spend, self.meta_spend)

    def media_to_channel(self) -> dict[str, str]:
        return {
            self.google_impressions: self.channel_google,
            self.meta_impressions: self.channel_meta,
        }

    def media_spend_to_channel(self) -> dict[str, str]:
        return {
            self.google_spend: self.channel_google,
            self.meta_spend: self.channel_meta,
        }


@dataclass
class PipelineConfig:
    """Runtime settings for ingestion, MCMC, and curve export."""

    schema: DataSchema = field(default_factory=DataSchema)
    random_seed: int = 42

    # MCMC (Meridian v1.7+: n_adapt, n_burnin, n_keep).
    n_chains: int = 2
    n_adapt: int = 500
    n_burnin: int = 500
    n_keep: int = 1000
    max_tree_depth: int = 10

    # Spend grid: 0%–200% of historical spend in 10% steps.
    spend_multipliers: tuple[float, ...] = field(
        default_factory=lambda: tuple(round(x, 2) for x in np.arange(0, 2.01, 0.1))
    )

    input_dir: Path = Path("data/input")
    output_dir: Path = Path("data/output")
    response_curves_csv: str = "saturation_response_curves.csv"
    hill_params_csv: str = "hill_posterior_parameters.csv"

    # Mock-data settings (demo / development only).
    mock_n_weeks: int = 104
    mock_geos: tuple[str, ...] = (
        "Region_1",
        "Region_2",
        "Region_3",
        "Region_4",
        "Region_5",
    )
    mock_start_date: str = "2024-01-01"

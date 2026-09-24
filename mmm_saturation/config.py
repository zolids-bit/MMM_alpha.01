"""Pipeline configuration and client data schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


class DataValidationError(ValueError):
    """Raised when schema or client data cannot be translated to Meridian."""


class OptimizationConfigError(ValueError):
    """Raised when budget-optimization knobs are inconsistent or out of range."""


@dataclass(frozen=True)
class MediaChannel:
    """Client column mapping for one paid-media channel."""

    name: str
    media: str
    spend: str


@dataclass(frozen=True)
class RFChannel:
    """Client column mapping for one paid reach-and-frequency channel."""

    name: str
    reach: str
    frequency: str
    spend: str


@dataclass(frozen=True)
class OrganicChannel:
    """Client column mapping for one spendless organic-media channel."""

    name: str
    media: str


@dataclass(frozen=True)
class OrganicRFChannel:
    """Client column mapping for one spendless organic RF channel."""

    name: str
    reach: str
    frequency: str


@dataclass(frozen=True)
class NonMediaChannel:
    """Non-media column and its counterfactual level in original input units."""

    name: str
    media: str
    baseline: float | str | None = None


@dataclass(frozen=True)
class DataSchema:
    """
    Column mapping from a marketing CSV to Meridian.

    ``channels`` and ``rf_channels`` are paid treatments with spend. Organic
    and non-media treatments have no spend denominator. Controls remain part
    of the baseline rather than being attributed as incremental treatments.

    Meridian requires at least one paid media or paid RF channel, while all
    other channel tuples are optional.
    """

    date: str = "date"
    geo: str = "geo"
    kpi: str = "kpi_conversions"
    population: str = "population"
    # Meridian: "non_revenue" (unit KPI) or "revenue".
    kpi_type: str = "non_revenue"
    # Optional revenue-per-KPI column. Passed to Meridian only for non-revenue KPIs.
    revenue_per_kpi: str | None = None

    controls: tuple[str, ...] = ("control_discount_rate", "control_seasonality_index")
    channels: tuple[MediaChannel, ...] = (
        MediaChannel("Google Ads", "google_ads_impressions", "google_ads_spend"),
        MediaChannel("Meta BM", "meta_bm_impressions", "meta_bm_spend"),
    )
    rf_channels: tuple[RFChannel, ...] = ()
    organic_channels: tuple[OrganicChannel, ...] = ()
    organic_rf_channels: tuple[OrganicRFChannel, ...] = ()
    non_media_channels: tuple[NonMediaChannel, ...] = ()

    def __post_init__(self) -> None:
        """Normalize bare channel objects and other iterables to tuples."""
        channel_fields = (
            ("channels", MediaChannel),
            ("rf_channels", RFChannel),
            ("organic_channels", OrganicChannel),
            ("organic_rf_channels", OrganicRFChannel),
            ("non_media_channels", NonMediaChannel),
        )
        for field_name, channel_type in channel_fields:
            configured = getattr(self, field_name)
            try:
                normalized = (
                    ()
                    if configured is None
                    else (
                        (configured,)
                        if isinstance(configured, channel_type)
                        else tuple(configured)
                    )
                )
            except TypeError as error:
                raise TypeError(
                    f"{field_name} must be one {channel_type.__name__} "
                    "or an iterable of them."
                ) from error
            if not all(isinstance(channel, channel_type) for channel in normalized):
                raise TypeError(
                    f"{field_name} must contain only {channel_type.__name__} objects."
                )
            object.__setattr__(self, field_name, normalized)

    @property
    def required_columns(self) -> tuple[str, ...]:
        kpi_columns = (self.kpi,)
        if self.revenue_per_kpi:
            kpi_columns = (self.kpi, self.revenue_per_kpi)
        return (
            self.date,
            self.geo,
            *kpi_columns,
            *self.media_columns,
            *self.media_spend_columns,
            *self.rf_reach_columns,
            *self.rf_frequency_columns,
            *self.rf_spend_columns,
            *self.organic_media_columns,
            *self.organic_rf_reach_columns,
            *self.organic_rf_frequency_columns,
            *self.non_media_columns,
            *self.controls,
        )

    @property
    def all_channels(
        self,
    ) -> tuple[
        MediaChannel | RFChannel | OrganicChannel | OrganicRFChannel | NonMediaChannel,
        ...,
    ]:
        """Return every configured treatment in Meridian's canonical order."""
        return (
            *self.channels,
            *self.rf_channels,
            *self.organic_channels,
            *self.organic_rf_channels,
            *self.non_media_channels,
        )

    @property
    def paid_channel_names(self) -> tuple[str, ...]:
        """Paid media then paid RF names, matching Meridian's optimizer order."""
        return tuple(channel.name for channel in (*self.channels, *self.rf_channels))

    @property
    def media_columns(self) -> tuple[str, ...]:
        return tuple(channel.media for channel in self.channels)

    @property
    def media_spend_columns(self) -> tuple[str, ...]:
        return tuple(channel.spend for channel in self.channels)

    @property
    def rf_reach_columns(self) -> tuple[str, ...]:
        return tuple(channel.reach for channel in self.rf_channels)

    @property
    def rf_frequency_columns(self) -> tuple[str, ...]:
        return tuple(channel.frequency for channel in self.rf_channels)

    @property
    def rf_spend_columns(self) -> tuple[str, ...]:
        return tuple(channel.spend for channel in self.rf_channels)

    @property
    def organic_media_columns(self) -> tuple[str, ...]:
        return tuple(channel.media for channel in self.organic_channels)

    @property
    def organic_rf_reach_columns(self) -> tuple[str, ...]:
        return tuple(channel.reach for channel in self.organic_rf_channels)

    @property
    def organic_rf_frequency_columns(self) -> tuple[str, ...]:
        return tuple(channel.frequency for channel in self.organic_rf_channels)

    @property
    def non_media_columns(self) -> tuple[str, ...]:
        return tuple(channel.media for channel in self.non_media_channels)

    def non_media_baseline_values(self) -> list[float | str] | None:
        """Return channel-ordered Meridian baselines, defaulting omissions to min.

        ``None`` for every channel omits the ModelSpec argument so Meridian uses
        its native minimum-value baseline. Once any baseline is explicit,
        unspecified peers become ``"min"`` in the aligned list.
        """
        values: list[float | str | None] = []
        for channel in self.non_media_channels:
            baseline = channel.baseline
            if isinstance(baseline, str):
                if baseline not in {"min", "max"}:
                    raise DataValidationError(
                        f"{channel.name}: non-media baseline must be 'min', "
                        f"'max', or numeric; got {baseline!r}."
                    )
                values.append(baseline)
            elif baseline is None:
                values.append(None)
            elif isinstance(baseline, (int, float, np.number)) and not isinstance(
                baseline, (bool, np.bool_)
            ):
                values.append(float(baseline))
            else:
                raise DataValidationError(
                    f"{channel.name}: non-media baseline must be 'min', "
                    f"'max', or numeric; got {baseline!r}."
                )
        if not values or all(value is None for value in values):
            return None
        return ["min" if value is None else value for value in values]

    def media_to_channel(self) -> dict[str, str]:
        return {channel.media: channel.name for channel in self.channels}

    def media_spend_to_channel(self) -> dict[str, str]:
        return {channel.spend: channel.name for channel in self.channels}

    def reach_to_channel(self) -> dict[str, str]:
        return {channel.reach: channel.name for channel in self.rf_channels}

    def frequency_to_channel(self) -> dict[str, str]:
        return {channel.frequency: channel.name for channel in self.rf_channels}

    def rf_spend_to_channel(self) -> dict[str, str]:
        return {channel.spend: channel.name for channel in self.rf_channels}

    def organic_reach_to_channel(self) -> dict[str, str]:
        return {
            channel.reach: channel.name for channel in self.organic_rf_channels
        }

    def organic_frequency_to_channel(self) -> dict[str, str]:
        return {
            channel.frequency: channel.name
            for channel in self.organic_rf_channels
        }

    def loader_rename_map(self) -> dict[str, str]:
        """Map columns whose Meridian dataframe loader lacks name mappings."""
        return {
            **{
                channel.media: channel.name
                for channel in self.organic_channels
                if channel.media != channel.name
            },
            **{
                channel.media: channel.name
                for channel in self.non_media_channels
                if channel.media != channel.name
            },
        }


@dataclass(frozen=True)
class OptimizationConfig:
    """Client knobs for Meridian ``BudgetOptimizer`` (off by default).

    Two supported scenarios:
    - ``fixed_budget=True``: same pot, reallocate within relative spend bounds.
    - ``fixed_budget=False``: total spend may change; set exactly one of
      ``target_roi`` or ``target_mroi`` (incremental KPI per $ when
      ``kpi_type="non_revenue"``).
    """

    enable_optimization: bool = False
    fixed_budget: bool = True
    budget: float | None = None
    target_roi: float | None = None
    target_mroi: float | None = None
    spend_constraint_lower: float | tuple[float, ...] | None = None
    spend_constraint_upper: float | tuple[float, ...] | None = None
    locked_channels: tuple[str, ...] = field(default_factory=tuple)
    pct_of_spend: tuple[float, ...] | None = None
    optimization_start_date: str | None = None
    optimization_end_date: str | None = None
    target_dates: tuple[str, ...] | None = None
    target_geo: str | None = None
    optimization_budget: float | None = None


@dataclass
class PipelineConfig:
    """Runtime settings for ingestion, MCMC, and curve export."""

    schema: DataSchema = field(default_factory=DataSchema)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    random_seed: int = 42
    # True: national exports. False: one row per geo in major output CSVs.
    aggregate_geos: bool = True

    # MCMC (Meridian v1.7+: n_adapt, n_burnin, n_keep).
    n_prior: int = 500
    n_chains: int = 4
    n_adapt: int = 1000
    n_burnin: int = 1000
    n_keep: int = 2000
    max_tree_depth: int = 10
    # Time-effect knots. None + enable_aks=True (default) lets Meridian AKS
    # choose count and placement. A non-None integer overrides AKS.
    n_knots: int | None = None
    enable_aks: bool = True
    progress_interval_seconds: float = 30.0
    max_rhat: float = 1.1
    min_ess: float = 400
    # Use a CUDA GPU when TensorFlow can see one. Native Windows cannot.
    prefer_gpu: bool = True
    require_gpu: bool = False

    # Meridian model knobs (override per client when needed).
    media_prior_type: str = "roi"
    rf_prior_type: str = "roi"
    organic_media_prior_type: str = "contribution"
    organic_rf_prior_type: str = "contribution"
    non_media_treatments_prior_type: str = "contribution"
    media_effects_dist: str = "log_normal"
    max_lag: int = 8
    # "binomial" and "none" are the other legal values, as a string or per-channel dict.
    adstock_decay_spec: str | dict[str, str] = "geometric"
    saturation_spec: str | dict[str, str] = "hill"
    # Optional PriorDistribution. Prefer build_media_priors() for client beliefs.
    prior: Any | None = None

    # Spend grid: 0%–200% of historical spend in 10% steps.
    spend_multipliers: tuple[float, ...] = field(
        default_factory=lambda: tuple(round(x, 2) for x in np.arange(0, 2.01, 0.1))
    )

    input_dir: Path = Path("data/input")
    output_dir: Path = Path("data/output")
    response_curves_csv: str = "saturation_response_curves.csv"
    hill_params_csv: str = "hill_posterior_parameters.csv"
    decomposition_csv: str = "historical_kpi_decomposition.csv"
    mroi_csv: str = "channel_mroi.csv"
    optimization_csv: str = "optimal_budget_allocation.csv"
    optimization_channel_csv: str = "optimization_channel.csv"
    optimization_response_curves_csv: str = "optimization_response_curves.csv"
    optimization_summary_html: str = "optimization_summary.html"
    diagnostics_csv: str = "model_diagnostics.csv"
    channel_period_summary_csv: str = "channel_period_summary.csv"
    adstock_decay_csv: str = "adstock_decay.csv"
    hill_curves_csv: str = "hill_curves.csv"
    hill_media_histogram_csv: str = "hill_media_histogram.csv"
    model_health_csv: str = "model_health.csv"
    health_card_html: str = "health_card.html"
    predictive_accuracy_csv: str = "predictive_accuracy.csv"
    expected_vs_actual_csv: str = "expected_vs_actual.csv"
    nuts_divergences_csv: str = "nuts_divergences.csv"
    mmm_binary: str = "mmm.binpb"
    summary_html: str = "summary_output.html"

    # Mock-data settings (demo fixture only; not a recommended channel taxonomy).
    mock_n_weeks: int = 104
    mock_geos: tuple[str, ...] = (
        "Jakarta",
        "Surabaya",
        "Bandung",
        "Medan",
        "Bali",
    )
    mock_start_date: str = "2024-01-01"

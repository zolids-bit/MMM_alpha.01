"""Synthetic mid-market marketing panel for demos and integration testing.

Mirrors a cleaned weekly geo extract a consultancy would receive after joining
Google Ads + Meta Business Manager spend/impressions with first-party orders.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from mmm_saturation.config import PipelineConfig

logger = logging.getLogger(__name__)

# Relative market size / population for default mock geos.
# Used when config.mock_geos matches these names; otherwise falls back to equal scale.
GEO_PROFILES: dict[str, dict[str, float]] = {
    "Jakarta": {"scale": 1.00, "population": 10_600_000},
    "Surabaya": {"scale": 0.48, "population": 2_900_000},
    "Bandung": {"scale": 0.36, "population": 2_500_000},
    "Medan": {"scale": 0.30, "population": 2_200_000},
    "Bali": {"scale": 0.22, "population": 1_400_000},
}


def _hill(x: np.ndarray, ec: float, slope: float) -> np.ndarray:
    x = np.maximum(x, 0.0)
    return 1.0 / (1.0 + np.power(x / ec, -slope))


def _geometric_adstock(series: np.ndarray, alpha: float, max_lag: int) -> np.ndarray:
    out = np.zeros_like(series, dtype=float)
    for t in range(len(series)):
        acc = 0.0
        for lag in range(min(t + 1, max_lag + 1)):
            acc += (alpha**lag) * series[t - lag]
        out[t] = acc
    return out


def _normalize_media(adstocked: np.ndarray) -> np.ndarray:
    scale = np.percentile(adstocked, 95)
    return adstocked if scale <= 0 else adstocked / scale


def _geo_profile(geo: str, geo_idx: int) -> dict[str, float]:
    if geo in GEO_PROFILES:
        return GEO_PROFILES[geo]
    return {
        "scale": 0.70 + 0.08 * geo_idx,
        "population": 1_000_000 * (1.0 + 0.15 * geo_idx),
    }


def _retail_calendar_intensity(dates: pd.DatetimeIndex) -> np.ndarray:
    """
    Campaign pressure typical of SEA online retail.

    Peaks around New Year, Ramadan/Lebaran window, mid-year sale,
    9.9–12.12 marketplace events, and Christmas/year-end.
    """
    intensity = np.ones(len(dates), dtype=float)
    for i, date in enumerate(dates):
        month, day = date.month, date.day
        # New Year clearance
        if month == 1 and day <= 14:
            intensity[i] = 1.35
        # Ramadan / Lebaran shopping window (approx Mar–Apr)
        elif month in (3, 4):
            intensity[i] = 1.45 if month == 4 and day <= 21 else 1.25
        # Mid-year sale
        elif month == 6:
            intensity[i] = 1.20
        # Marketplace mega dates 9.9 / 10.10 / 11.11 / 12.12
        elif month in (9, 10, 11, 12) and 7 <= day <= 14:
            intensity[i] = 1.70 if month >= 11 else 1.45
        # Christmas / year-end
        elif month == 12 and day >= 15:
            intensity[i] = 1.55
        # Soft January–February trough outside New Year
        elif month == 2:
            intensity[i] = 0.90
    return intensity


def generate_mock_marketing_data(config: PipelineConfig) -> pd.DataFrame:
    """
    Build a weekly multi-city panel for a mid-market online retailer.

    Scenario (USD, weekly):
      - Markets: large city + secondary cities with unequal demand
      - Google Ads: steadier performance/search budget, higher CPM
      - Meta BM: more flighted prospecting, lower CPM, stronger adstock
      - Promo depth and media both rise on retail event weeks
      - KPI = baseline demand + promo lift + saturated media effects + noise

    Hill + adstock effects are baked into the KPI so Meridian can recover curves.
    """
    schema = config.schema
    channels = {channel.name: channel for channel in schema.channels}
    try:
        google = channels["Google Ads"]
        meta = channels["Meta BM"]
    except KeyError as exc:
        raise ValueError(
            "Mock data requires the default Google Ads and Meta BM channel mappings."
        ) from exc

    rng = np.random.default_rng(config.random_seed)
    dates = pd.date_range(
        config.mock_start_date,
        periods=config.mock_n_weeks,
        freq="W-MON",
    )
    calendar = _retail_calendar_intensity(dates)
    t_idx = np.arange(config.mock_n_weeks)

    # Channel truth used only to synthesize KPI (not exposed to the model).
    # Google: shorter memory, saturates later; Meta: longer memory, saturates earlier.
    google_alpha, google_ec, google_beta = 0.35, 0.62, 3800.0
    meta_alpha, meta_ec, meta_beta = 0.55, 0.42, 2900.0
    max_lag = 8

    rows: list[dict[str, object]] = []
    for geo_idx, geo in enumerate(config.mock_geos):
        profile = _geo_profile(geo, geo_idx)
        geo_scale = profile["scale"]
        geo_population = profile["population"]

        # Soft annual seasonality + mild brand growth.
        seasonality = 1.0 + 0.12 * np.sin(2 * np.pi * (t_idx - 4) / 52.0)
        trend = 1.0 + 0.0025 * t_idx

        # Promo depth: mostly light always-on discounts, deep cuts on event weeks.
        base_discount = rng.uniform(0.05, 0.12, size=config.mock_n_weeks)
        event_discount = np.clip(
            0.08 * (calendar - 1.0) + rng.normal(0.0, 0.02, size=config.mock_n_weeks),
            0.0,
            0.45,
        )
        discount = np.clip(base_discount + event_discount, 0.0, 0.50)

        # Google: always-on search/shopping with modest event uplifts.
        google_spend = (
            geo_scale
            * trend
            * seasonality
            * (0.85 + 0.25 * calendar)
            * rng.lognormal(mean=np.log(22_000), sigma=0.14, size=config.mock_n_weeks)
        )
        # Meta: more volatile flights; occasional near-pause weeks outside events.
        meta_flight = rng.choice(
            [0.15, 0.55, 1.0, 1.25],
            size=config.mock_n_weeks,
            p=[0.08, 0.22, 0.45, 0.25],
        )
        meta_spend = (
            geo_scale
            * trend
            * seasonality
            * calendar
            * meta_flight
            * rng.lognormal(mean=np.log(16_000), sigma=0.22, size=config.mock_n_weeks)
        )

        # Auction CPMs drift up slowly and spike on contested event weeks.
        google_cpm = (
            rng.uniform(9.0, 13.0, size=config.mock_n_weeks)
            * (1.0 + 0.0015 * t_idx)
            * (1.0 + 0.12 * (calendar - 1.0))
        )
        meta_cpm = (
            rng.uniform(5.5, 9.5, size=config.mock_n_weeks)
            * (1.0 + 0.0012 * t_idx)
            * (1.0 + 0.18 * (calendar - 1.0))
        )
        google_impressions = google_spend / google_cpm * 1_000.0
        meta_impressions = meta_spend / meta_cpm * 1_000.0

        google_norm = _normalize_media(
            _geometric_adstock(google_impressions, google_alpha, max_lag)
        )
        meta_norm = _normalize_media(
            _geometric_adstock(meta_impressions, meta_alpha, max_lag)
        )
        google_effect = google_beta * geo_scale * _hill(google_norm, google_ec, 1.1)
        meta_effect = meta_beta * geo_scale * _hill(meta_norm, meta_ec, 0.95)

        # Baseline demand: city size, seasonality, growth, and promo lift.
        # Higher discount_rate increases conversions (typical retail promo).
        season_index = 0.88 + 0.22 * np.sin(2 * np.pi * (t_idx + geo_idx * 2) / 52.0)
        baseline = (
            2200.0 * geo_scale * trend * season_index
            + 1800.0 * geo_scale * discount
            + 400.0 * geo_scale * (calendar - 1.0)
        )
        kpi = (
            baseline
            + google_effect
            + meta_effect
            + rng.normal(0.0, 90.0 * geo_scale, size=config.mock_n_weeks)
        )
        kpi = np.maximum(kpi, 40.0)

        control_discount, control_seasonality = schema.controls
        for i, date in enumerate(dates):
            rows.append(
                {
                    schema.date: date.strftime("%Y-%m-%d"),
                    schema.geo: geo,
                    google.spend: round(float(google_spend[i]), 2),
                    google.media: round(float(google_impressions[i]), 2),
                    meta.spend: round(float(meta_spend[i]), 2),
                    meta.media: round(float(meta_impressions[i]), 2),
                    control_discount: round(float(discount[i]), 4),
                    control_seasonality: round(float(season_index[i]), 4),
                    schema.population: round(geo_population, 0),
                    schema.kpi: round(float(kpi[i]), 2),
                }
            )

    df = pd.DataFrame(rows)
    df[schema.date] = pd.to_datetime(df[schema.date])
    logger.info(
        "Generated mid-market mock panel: %s rows (%s geos x %s weeks).",
        len(df),
        len(config.mock_geos),
        config.mock_n_weeks,
    )
    return df

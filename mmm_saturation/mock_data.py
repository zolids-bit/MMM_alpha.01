"""Synthetic marketing panel for demos and integration testing."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from mmm_saturation.config import DataSchema, PipelineConfig

logger = logging.getLogger(__name__)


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


def generate_mock_marketing_data(config: PipelineConfig) -> pd.DataFrame:
    """
    Build a weekly geo panel mirroring cleaned Google Ads / Meta BM API data.

    Hill + adstock effects are baked into KPI so Meridian can recover curves.
    """
    schema = config.schema
    rng = np.random.default_rng(config.random_seed)
    dates = pd.date_range(
        config.mock_start_date,
        periods=config.mock_n_weeks,
        freq="W-MON",
    )

    google_alpha, google_ec, google_beta = 0.45, 0.55, 4200.0
    meta_alpha, meta_ec, meta_beta = 0.50, 0.48, 3100.0
    max_lag = 8

    rows: list[dict[str, object]] = []
    for geo_idx, geo in enumerate(config.mock_geos):
        geo_scale = 0.85 + 0.05 * geo_idx
        geo_population = 1_000_000 * (1.0 + 0.12 * geo_idx)
        t_idx = np.arange(config.mock_n_weeks)

        seasonality = 1.0 + 0.15 * np.sin(2 * np.pi * t_idx / 52.0)
        trend = 1.0 + 0.004 * t_idx

        google_spend = geo_scale * trend * seasonality * rng.lognormal(
            mean=np.log(18_000), sigma=0.18, size=config.mock_n_weeks
        )
        meta_spend = geo_scale * trend * seasonality * rng.lognormal(
            mean=np.log(14_000), sigma=0.20, size=config.mock_n_weeks
        )

        google_cpm = rng.uniform(8.0, 14.0, size=config.mock_n_weeks)
        meta_cpm = rng.uniform(6.0, 11.0, size=config.mock_n_weeks)
        google_impressions = google_spend / google_cpm * 1_000.0
        meta_impressions = meta_spend / meta_cpm * 1_000.0

        google_norm = _normalize_media(
            _geometric_adstock(google_impressions, google_alpha, max_lag)
        )
        meta_norm = _normalize_media(
            _geometric_adstock(meta_impressions, meta_alpha, max_lag)
        )

        google_effect = google_beta * _hill(google_norm, google_ec, 1.0)
        meta_effect = meta_beta * _hill(meta_norm, meta_ec, 1.0)

        discount = rng.uniform(0.0, 0.25, size=config.mock_n_weeks)
        season_index = 0.85 + 0.30 * np.sin(2 * np.pi * (t_idx + geo_idx * 3) / 52.0)

        kpi = (
            1800.0
            + 900.0 * season_index
            - 2800.0 * discount
            + google_effect
            + meta_effect
            + rng.normal(0.0, 120.0, size=config.mock_n_weeks)
        )
        kpi = np.maximum(kpi, 50.0)

        control_discount, control_seasonality = schema.controls
        for i, date in enumerate(dates):
            rows.append(
                {
                    schema.date: date.strftime("%Y-%m-%d"),
                    schema.geo: geo,
                    schema.google_spend: round(float(google_spend[i]), 2),
                    schema.google_impressions: round(float(google_impressions[i]), 2),
                    schema.meta_spend: round(float(meta_spend[i]), 2),
                    schema.meta_impressions: round(float(meta_impressions[i]), 2),
                    control_discount: round(float(discount[i]), 4),
                    control_seasonality: round(float(season_index[i]), 4),
                    schema.population: round(geo_population, 0),
                    schema.kpi: round(float(kpi[i]), 2),
                }
            )

    df = pd.DataFrame(rows)
    df[schema.date] = pd.to_datetime(df[schema.date])
    logger.info(
        "Generated mock panel: %s rows (%s geos x %s weeks).",
        len(df),
        len(config.mock_geos),
        config.mock_n_weeks,
    )
    return df

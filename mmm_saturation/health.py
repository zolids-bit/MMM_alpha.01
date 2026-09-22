"""Post-fit audit tables. Each function calls Meridian and writes the result."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from meridian import constants
from meridian.analysis.analyzer import Analyzer
from meridian.analysis.review.reviewer import ModelReviewer

from mmm_saturation.config import DataSchema, PipelineConfig

_IDENTITY_COLUMNS = ("check", "status", "channel", "recommendation")
_DIVERGENCE_COLUMNS = ("chain", "draws", "divergent_draws", "share", "note")
_UNAVAILABLE_NOTE = "sample stat is unavailable"
_ROI_CHECK = "ROIConsistency"
_CONVERGENCE_CHECK = "ConvergenceCheckResult"


def fit_use_kpi(schema: DataSchema) -> bool:
    """Use the KPI scale only when revenue per KPI is not part of the model.

    Meridian's ROI numerator is revenue when the KPI is already revenue or when
    ``revenue_per_kpi`` is set. Fit tables follow that scale. Existing
    decomposition, mROI, and response-curve extracts stay on ``use_kpi=True``.
    """
    return schema.kpi_type == "non_revenue" and not schema.revenue_per_kpi


def _write_frame(frame: pd.DataFrame, output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    frame.to_csv(path, index=False)
    return path


def _detail_value(value: Any) -> Any:
    """Keep Meridian's detail scalars; stringify nested objects for a CSV cell."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _check_name(result: object) -> str:
    name = type(result).__name__
    suffix = "CheckResult"
    if name.endswith(suffix):
        return name[: -len(suffix)]
    return name


def _detail_row(result: object, *, check: str, channel: str) -> dict[str, Any]:
    status = result.case.status.name
    row = {
        "check": check,
        "status": status,
        "channel": channel,
        "recommendation": getattr(result, "recommendation", ""),
    }
    details = getattr(result, "details", {}) or {}
    row.update({key: _detail_value(value) for key, value in details.items()})
    return row


def _battery_stopped_at_convergence(results: list[object]) -> bool:
    for result in results:
        if type(result).__name__ != _CONVERGENCE_CHECK:
            continue
        if getattr(result.case, "name", "") == "NOT_CONVERGED":
            return True
    return False


def _health_frame(summary) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    saw_roi_consistency = False
    for result in summary.results:
        check = _check_name(result)
        if check == _ROI_CHECK:
            saw_roi_consistency = True
        rows.append(_detail_row(result, check=check, channel=""))
        for channel_result in getattr(result, "channel_results", []) or []:
            rows.append(
                _detail_row(
                    channel_result,
                    check=check,
                    channel=str(getattr(channel_result, "channel_name", "")),
                )
            )
    if not saw_roi_consistency and not _battery_stopped_at_convergence(
        list(summary.results)
    ):
        rows.append(
            {
                "check": _ROI_CHECK,
                "status": "SKIPPED",
                "channel": "",
                "recommendation": (
                    "Skipped because the ROI consistency result is absent. "
                    "Meridian skips this check when the ROI prior is its default."
                ),
            }
        )
    frame = pd.DataFrame(rows)
    extra = [column for column in frame.columns if column not in _IDENTITY_COLUMNS]
    return frame.loc[:, [*_IDENTITY_COLUMNS, *extra]]


def write_model_health(
    mmm,
    output_dir: Path,
    *,
    health_csv: str,
    health_card: str,
) -> tuple[Path, Path]:
    """Write Meridian's review battery and its health card."""
    output_dir = Path(output_dir)
    summary = ModelReviewer(mmm).run()
    summary.output_model_health_card(health_card, str(output_dir))
    csv_path = _write_frame(_health_frame(summary), output_dir, health_csv)
    return csv_path, output_dir / health_card


def _dataset_frame(dataset) -> pd.DataFrame:
    frame = dataset.to_dataframe()
    if isinstance(frame.index, pd.MultiIndex) or frame.index.name is not None:
        return frame.reset_index()
    return frame.reset_index(drop=True)


def write_predictive_accuracy(mmm, config: PipelineConfig) -> Path:
    """Write R², MAPE, and wMAPE from ``Analyzer.predictive_accuracy``."""
    dataset = Analyzer(mmm).predictive_accuracy(use_kpi=fit_use_kpi(config.schema))
    return _write_frame(
        _dataset_frame(dataset),
        config.output_dir,
        config.predictive_accuracy_csv,
    )


def write_expected_vs_actual(mmm, config: PipelineConfig) -> Path:
    """Write expected versus actual outcome from the Analyzer."""
    dataset = Analyzer(mmm).expected_vs_actual_data(
        aggregate_geos=config.aggregate_geos,
        aggregate_times=False,
        use_kpi=fit_use_kpi(config.schema),
        confidence_level=0.9,
        non_media_baseline_values=config.schema.non_media_baseline_values(),
    )
    return _write_frame(
        _dataset_frame(dataset),
        config.output_dir,
        config.expected_vs_actual_csv,
    )


def _divergence_frame(sample_stats) -> pd.DataFrame:
    if sample_stats is None or constants.DIVERGING not in sample_stats:
        return pd.DataFrame(
            [
                {
                    "chain": pd.NA,
                    "draws": pd.NA,
                    "divergent_draws": pd.NA,
                    "share": pd.NA,
                    "note": _UNAVAILABLE_NOTE,
                }
            ],
            columns=list(_DIVERGENCE_COLUMNS),
        )
    array = sample_stats[constants.DIVERGING]
    if "chain" not in array.dims:
        chains = [None]
        slices = [array]
    else:
        chains = list(array.coords["chain"].values)
        slices = [array.sel(chain=chain) for chain in chains]
    rows = []
    for chain, values in zip(chains, slices):
        draws_array = np.asarray(values.values).astype(bool).reshape(-1)
        draws = int(draws_array.size)
        divergent = int(draws_array.sum())
        rows.append(
            {
                "chain": chain,
                "draws": draws,
                "divergent_draws": divergent,
                "share": float(divergent / draws) if draws else np.nan,
                "note": "",
            }
        )
    return pd.DataFrame(rows, columns=list(_DIVERGENCE_COLUMNS))


def write_nuts_divergences(mmm, output_dir: Path, *, filename: str) -> Path:
    """Count NUTS divergent draws by chain from ``sample_stats``."""
    sample_stats = getattr(mmm.inference_data, "sample_stats", None)
    return _write_frame(_divergence_frame(sample_stats), Path(output_dir), filename)

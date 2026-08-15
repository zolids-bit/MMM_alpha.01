"""Convergence checks required before exporting client-facing results."""

from __future__ import annotations

import warnings
from pathlib import Path

import arviz as az
import pandas as pd


class ConvergenceError(RuntimeError):
    """Raised when posterior sampling is not reliable enough for delivery."""


def validate_convergence(
    mmm,
    *,
    max_rhat: float = 1.1,
    min_ess: float = 400,
) -> pd.DataFrame:
    """Return ArviZ diagnostics, or halt when R-hat/ESS guardrails fail."""
    posterior = mmm.inference_data.posterior
    if posterior.sizes.get("chain", 0) < 2:
        raise ConvergenceError("Posterior diagnostics require at least two chains.")

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered in scalar divide",
            category=RuntimeWarning,
        )
        summary = az.summary(mmm.inference_data, kind="all", round_to="none")
    constant = summary["sd"].eq(0)
    failed = summary[
        (summary["r_hat"].isna() & ~constant)
        | summary["ess_bulk"].isna()
        | summary["ess_tail"].isna()
        | (summary["r_hat"] >= max_rhat)
        | (summary["ess_bulk"] <= min_ess)
        | (summary["ess_tail"] <= min_ess)
    ]
    if not failed.empty:
        worst = failed.sort_values(["r_hat", "ess_bulk"], ascending=[False, True]).head(10)
        raise ConvergenceError(
            "Posterior diagnostics failed; results were not exported. "
            f"Required R-hat < {max_rhat} and bulk/tail ESS > {min_ess}. "
            "R-hat is not applicable to fixed zero-variance parameters.\n"
            f"{worst[['r_hat', 'ess_bulk', 'ess_tail']].to_string()}"
        )
    return summary.rename_axis("Parameter").reset_index()


def save_diagnostics(
    diagnostics: pd.DataFrame,
    output_dir: Path,
    filename: str,
) -> Path:
    """Save the passing convergence table for auditability."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    diagnostics.to_csv(path, index=False)
    return path

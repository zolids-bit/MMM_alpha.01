"""Convergence checks required before exporting client-facing results."""

from __future__ import annotations

import warnings
from pathlib import Path

import arviz as az
import pandas as pd
from meridian.analysis import visualizer

# One treatment parameter per family, then Hill EC and adstock for that family.
_TREATMENT_CANDIDATES = (
    ("roi_m", "mroi_m", "contribution_m", "beta_m"),
    ("roi_rf", "mroi_rf", "contribution_rf", "beta_rf"),
    ("contribution_om", "beta_om"),
    ("contribution_orf", "beta_orf"),
    ("contribution_n", "gamma_n"),
)
_SHAPE_PARAMETERS = (
    "ec_m",
    "ec_rf",
    "ec_om",
    "ec_orf",
    "alpha_m",
    "alpha_rf",
    "alpha_om",
    "alpha_orf",
)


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


def _sampled_parameter_names(mmm) -> set[str]:
    """Return names present in both prior and posterior draws."""
    inference_data = mmm.inference_data
    if not (
        hasattr(inference_data, "prior") and hasattr(inference_data, "posterior")
    ):
        raise ValueError(
            "Prior vs posterior plots require both prior and posterior samples."
        )
    return set(inference_data.prior.data_vars) & set(inference_data.posterior.data_vars)


def select_prior_posterior_parameters(mmm) -> list[str]:
    """Return client-facing parameters to overlay prior vs posterior.

    Prefers the treatment prior actually used by the family (ROI, then mROI,
    then contribution, then coefficient). Appends Hill ``ec`` and geometric
    ``alpha`` when those draws exist. Geo-level and nuisance parameters are
    omitted.
    """
    available = _sampled_parameter_names(mmm)
    selected = []
    for candidates in _TREATMENT_CANDIDATES:
        for name in candidates:
            if name in available:
                selected.append(name)
                break
    selected.extend(name for name in _SHAPE_PARAMETERS if name in available)
    return selected


def plot_prior_posterior_distributions(mmm) -> dict[str, object]:
    """Return Meridian Altair prior/posterior overlays for key parameters."""
    model_diagnostics = visualizer.ModelDiagnostics(mmm)
    return {
        parameter: model_diagnostics.plot_prior_and_posterior_distribution(parameter)
        for parameter in select_prior_posterior_parameters(mmm)
    }

"""Meridian model specification and posterior sampling."""

from __future__ import annotations

import logging

from meridian.model import model as meridian_model
from meridian.model import prior_distribution
from meridian.model import spec

from mmm_saturation.config import PipelineConfig

logger = logging.getLogger(__name__)


def build_model_spec() -> spec.ModelSpec:
    """Configure Meridian with LogNormal ROI priors and Hill saturation."""
    prior = prior_distribution.PriorDistribution()
    return spec.ModelSpec(
        prior=prior,
        media_effects_dist="log_normal",
        media_prior_type="roi",
        saturation_spec="hill",
        adstock_decay_spec="geometric",
        max_lag=8,
    )


def train_meridian_model(
    input_data,
    config: PipelineConfig,
) -> meridian_model.Meridian:
    """Initialize Meridian and draw posterior samples with NUTS."""
    mmm = meridian_model.Meridian(
        input_data=input_data,
        model_spec=build_model_spec(),
    )

    logger.info(
        "Posterior sampling: chains=%s adapt=%s burnin=%s keep=%s",
        config.n_chains,
        config.n_adapt,
        config.n_burnin,
        config.n_keep,
    )
    mmm.sample_posterior(
        n_chains=config.n_chains,
        n_adapt=config.n_adapt,
        n_burnin=config.n_burnin,
        n_keep=config.n_keep,
        max_tree_depth=config.max_tree_depth,
        seed=config.random_seed,
    )
    logger.info("Posterior sampling complete.")
    return mmm

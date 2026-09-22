"""Meridian model specification and posterior sampling."""

from __future__ import annotations

import logging
import threading
import time

from meridian import constants
from meridian.model import model as meridian_model
from meridian.model import prior_distribution
from meridian.model import spec

from mmm_saturation.config import DataValidationError, PipelineConfig
from mmm_saturation.device import configure_compute_device

logger = logging.getLogger(__name__)


def _log_sampling_progress(stop: threading.Event, interval_seconds: float) -> None:
    """Report elapsed time while Meridian's blocking sampler is running."""
    started = time.monotonic()
    while not stop.wait(interval_seconds):
        logger.info(
            "Posterior sampling still running (elapsed %.1f minutes).",
            (time.monotonic() - started) / 60,
        )


def _validate_channel_spec(
    value: str | dict[str, str],
    allowed: set[str] | frozenset[str],
    name: str,
) -> None:
    """Reject decay or saturation choices Meridian's ModelSpec does not accept."""
    choices = ", ".join(sorted(allowed))
    if isinstance(value, str):
        if value not in allowed:
            raise DataValidationError(
                f"{name} must be one of {choices}; got {value!r}."
            )
        return
    if isinstance(value, dict):
        for channel, choice in value.items():
            if (
                not isinstance(channel, str)
                or not isinstance(choice, str)
                or choice not in allowed
            ):
                raise DataValidationError(
                    f"{name} for channel {channel!r} must be one of {choices}; "
                    f"got {choice!r}."
                )
        return
    raise DataValidationError(
        f"{name} must be a string or a dict of channel names to one of {choices}."
    )


def build_model_spec(config: PipelineConfig) -> spec.ModelSpec:
    """Configure Meridian with client-overridable priors, decay, and saturation."""
    _validate_channel_spec(
        config.adstock_decay_spec,
        constants.ADSTOCK_DECAY_FUNCTIONS,
        "adstock_decay_spec",
    )
    _validate_channel_spec(
        config.saturation_spec,
        {item.value for item in spec.SaturationType},
        "saturation_spec",
    )
    prior = config.prior if config.prior is not None else prior_distribution.PriorDistribution()
    model_args = dict(
        prior=prior,
        media_effects_dist=config.media_effects_dist,
        media_prior_type=config.media_prior_type,
        rf_prior_type=config.rf_prior_type,
        organic_media_prior_type=config.organic_media_prior_type,
        organic_rf_prior_type=config.organic_rf_prior_type,
        non_media_treatments_prior_type=config.non_media_treatments_prior_type,
        saturation_spec=config.saturation_spec,
        adstock_decay_spec=config.adstock_decay_spec,
        max_lag=config.max_lag,
    )
    if config.n_knots is not None:
        model_args["knots"] = config.n_knots
        model_args["enable_aks"] = False
    else:
        model_args["enable_aks"] = config.enable_aks
    non_media_baselines = config.schema.non_media_baseline_values()
    if non_media_baselines is not None:
        model_args["non_media_baseline_values"] = non_media_baselines
    return spec.ModelSpec(**model_args)


def train_meridian_model(
    input_data,
    config: PipelineConfig,
) -> meridian_model.Meridian:
    """Initialize Meridian and draw posterior samples with NUTS."""
    configure_compute_device(
        prefer_gpu=config.prefer_gpu,
        require_gpu=config.require_gpu,
    )
    mmm = meridian_model.Meridian(
        input_data=input_data,
        model_spec=build_model_spec(config),
    )

    logger.info("Prior sampling started: draws=%s", config.n_prior)
    mmm.sample_prior(config.n_prior, seed=config.random_seed)
    logger.info("Prior sampling complete.")

    logger.info(
        "Posterior sampling started: chains=%s adapt=%s burnin=%s keep=%s",
        config.n_chains,
        config.n_adapt,
        config.n_burnin,
        config.n_keep,
    )
    logger.info(
        "Meridian does not expose draw-level progress; elapsed time will be reported."
    )
    stop = threading.Event()
    progress_thread = None
    if config.progress_interval_seconds > 0:
        progress_thread = threading.Thread(
            target=_log_sampling_progress,
            args=(stop, config.progress_interval_seconds),
            daemon=True,
        )
        progress_thread.start()

    try:
        mmm.sample_posterior(
            n_chains=config.n_chains,
            n_adapt=config.n_adapt,
            n_burnin=config.n_burnin,
            n_keep=config.n_keep,
            max_tree_depth=config.max_tree_depth,
            seed=config.random_seed,
        )
    finally:
        stop.set()
        if progress_thread is not None:
            progress_thread.join()

    logger.info("Posterior sampling complete.")
    return mmm

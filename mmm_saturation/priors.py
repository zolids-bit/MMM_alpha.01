"""Client-language media and control priors → Meridian ``PriorDistribution``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from meridian import backend
from meridian.model import prior_distribution

from mmm_saturation.config import DataSchema

_DEFAULTS = prior_distribution.PriorDistribution()


def _scalar(value) -> float:
    if hasattr(value, "numpy"):
        value = value.numpy()
    return float(value)


def _float(value):
    return backend.np_float_dtype(value)


class PriorConfigError(ValueError):
    """Raised when a consultancy prior spec cannot be translated."""


@dataclass(frozen=True)
class PriorBelief:
    """A belief expressed as ``mean``/``sd`` or ``low``/``high``."""

    mean: float | None = None
    sd: float | None = None
    low: float | None = None
    high: float | None = None

    def _kind(self, label: str) -> str:
        has_mean = self.mean is not None or self.sd is not None
        has_range = self.low is not None or self.high is not None
        if has_mean and has_range:
            raise PriorConfigError(f"{label}: use mean/sd or low/high, not both.")
        if self.mean is not None and self.sd is not None:
            return "mean_sd"
        if self.low is not None and self.high is not None:
            return "range"
        raise PriorConfigError(f"{label}: provide mean and sd, or low and high.")

    def positive_distribution(self, label: str):
        """Return a positive LogNormal; ranges contain 95% prior mass."""
        if self._kind(label) == "mean_sd":
            if self.mean <= 0 or self.sd <= 0:
                raise PriorConfigError(
                    f"{label}: mean and sd must be positive, got "
                    f"mean={self.mean}, sd={self.sd}."
                )
            return prior_distribution.lognormal_dist_from_mean_std(
                _float(self.mean), _float(self.sd)
            )
        if not (0 < self.low < self.high):
            raise PriorConfigError(
                f"{label}: require 0 < low < high, got "
                f"low={self.low}, high={self.high}."
            )
        return prior_distribution.lognormal_dist_from_range(
            _float(self.low), _float(self.high)
        )

    def alpha_distribution(self, label: str):
        """Return a Beta mean/sd prior or a bounded Uniform range prior."""
        if self._kind(label) == "range":
            if not (0 < self.low < self.high < 1):
                raise PriorConfigError(
                    f"{label}: require 0 < low < high < 1, got "
                    f"low={self.low}, high={self.high}."
                )
            return backend.tfd.Uniform(_float(self.low), _float(self.high))

        if not (0 < self.mean < 1) or self.sd <= 0:
            raise PriorConfigError(
                f"{label}: require 0 < mean < 1 and sd > 0, got "
                f"mean={self.mean}, sd={self.sd}."
            )
        variance = self.sd**2
        concentration = self.mean * (1 - self.mean) / variance - 1
        if concentration <= 0:
            raise PriorConfigError(
                f"{label}: sd={self.sd} is too large for mean={self.mean}; "
                f"require sd < {(self.mean * (1 - self.mean)) ** 0.5:.4g}."
            )
        return backend.tfd.Beta(
            _float(self.mean * concentration),
            _float((1 - self.mean) * concentration),
        )


@dataclass(frozen=True)
class ChannelRoiPrior:
    """Backward-compatible per-channel ROI belief."""

    name: str
    mean: float | None = None
    sd: float | None = None
    low: float | None = None
    high: float | None = None

    def belief(self) -> PriorBelief:
        return PriorBelief(self.mean, self.sd, self.low, self.high)


@dataclass(frozen=True)
class ChannelMediaPrior:
    """Optional ROI, carryover, and Hill beliefs for one media channel."""

    name: str
    roi: PriorBelief | None = None
    adstock_alpha: PriorBelief | None = None
    ec: PriorBelief | None = None
    slope: PriorBelief | None = None


@dataclass(frozen=True)
class ControlPrior:
    """Control coefficient prior and optional geo-level variation scale."""

    name: str
    mean: float = 0.0
    sd: float = 5.0
    geo_sd: float | None = None


def _validate_named_specs(specs, known: set[str], kind: str) -> dict:
    by_name = {}
    for spec in specs:
        if spec.name not in known:
            raise PriorConfigError(
                f"Unknown {kind} {spec.name!r}. Configured {kind}s: {sorted(known)}"
            )
        if spec.name in by_name:
            raise PriorConfigError(f"Duplicate prior for {kind} {spec.name!r}.")
        by_name[spec.name] = spec
    return by_name


def _independent(distributions):
    return prior_distribution.IndependentMultivariateDistribution(distributions)


def build_media_priors(
    schema: DataSchema,
    *,
    channels: Sequence[ChannelMediaPrior] = (),
    controls: Sequence[ControlPrior] = (),
    media_prior_type: str = "roi",
) -> prior_distribution.PriorDistribution:
    """Build optional channel-shape and control priors in schema order."""
    channel_specs = _validate_named_specs(
        channels, {channel.name for channel in schema.channels}, "channel"
    )
    control_specs = _validate_named_specs(
        controls, set(schema.controls), "control"
    )
    if media_prior_type != "roi" and any(spec.roi for spec in channels):
        raise PriorConfigError(
            "ROI beliefs require media_prior_type='roi', "
            f"got {media_prior_type!r}. Pass a raw PriorDistribution for "
            "contribution / mroi / coefficient priors."
        )

    kwargs = {}
    fields = {
        "roi_m": ("roi", _DEFAULTS.roi_m, PriorBelief.positive_distribution),
        "alpha_m": (
            "adstock_alpha",
            _DEFAULTS.alpha_m,
            PriorBelief.alpha_distribution,
        ),
        "ec_m": ("ec", _DEFAULTS.ec_m, PriorBelief.positive_distribution),
        "slope_m": (
            "slope",
            _DEFAULTS.slope_m,
            PriorBelief.positive_distribution,
        ),
    }
    for parameter, (attribute, default, make_distribution) in fields.items():
        if not any(getattr(spec, attribute) for spec in channels):
            continue
        distributions = []
        for channel in schema.channels:
            belief = getattr(channel_specs.get(channel.name), attribute, None)
            if belief is not None:
                distributions.append(
                    make_distribution(belief, f"{channel.name} {attribute}")
                )
            elif parameter == "slope_m":
                # Meridian's mixed-family container rejects Deterministic(1).
                # A tiny Uniform keeps omitted slopes effectively at the default.
                distributions.append(
                    backend.tfd.Uniform(_float(1 - 1e-6), _float(1 + 1e-6))
                )
            else:
                distributions.append(default)
        kwargs[parameter] = _independent(distributions)

    if controls:
        gamma_mean = []
        gamma_sd = []
        xi_sd = []
        customize_xi = any(spec.geo_sd is not None for spec in controls)
        default_gamma_mean = _scalar(_DEFAULTS.gamma_c.mean())
        default_gamma_sd = _scalar(_DEFAULTS.gamma_c.stddev())
        default_xi_sd = _scalar(_DEFAULTS.xi_c.scale)
        for name in schema.controls:
            control = control_specs.get(name)
            if control is None:
                gamma_mean.append(default_gamma_mean)
                gamma_sd.append(default_gamma_sd)
                xi_sd.append(default_xi_sd)
                continue
            if control.sd <= 0:
                raise PriorConfigError(
                    f"{name}: control sd must be positive, got {control.sd}."
                )
            if control.geo_sd is not None and control.geo_sd <= 0:
                raise PriorConfigError(
                    f"{name}: control geo_sd must be positive, got "
                    f"{control.geo_sd}."
                )
            gamma_mean.append(control.mean)
            gamma_sd.append(control.sd)
            xi_sd.append(
                default_xi_sd if control.geo_sd is None else control.geo_sd
            )
        kwargs["gamma_c"] = backend.tfd.Normal(
            _float(gamma_mean), _float(gamma_sd)
        )
        if customize_xi:
            kwargs["xi_c"] = backend.tfd.HalfNormal(_float(xi_sd))

    return prior_distribution.PriorDistribution(**kwargs)


def build_roi_prior(
    schema: DataSchema,
    specs: Sequence[ChannelRoiPrior],
    *,
    media_prior_type: str = "roi",
) -> prior_distribution.PriorDistribution:
    """Build a Meridian ``PriorDistribution`` from per-channel ROI beliefs.

    Unspecified channels keep Meridian's default ``LogNormal(0.2, 0.9)``.
    Setting any custom ROI prior opts paid media out of the non-revenue
    total-contribution default (``p_mean≈0.4``).
    """
    if media_prior_type != "roi":
        raise PriorConfigError(
            "build_roi_prior() requires media_prior_type='roi', "
            f"got {media_prior_type!r}. Pass a raw PriorDistribution for "
            "contribution / mroi / coefficient priors."
        )
    return build_media_priors(
        schema,
        channels=[
            ChannelMediaPrior(spec.name, roi=spec.belief()) for spec in specs
        ],
        media_prior_type=media_prior_type,
    )

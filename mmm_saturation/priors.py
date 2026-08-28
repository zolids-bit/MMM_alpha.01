"""Client-language treatment and control priors → ``PriorDistribution``."""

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

    def normal_distribution(self, label: str):
        """Return a signed Normal or a bounded Uniform distribution."""
        if self._kind(label) == "range":
            if not self.low < self.high:
                raise PriorConfigError(
                    f"{label}: require low < high, got "
                    f"low={self.low}, high={self.high}."
                )
            return backend.tfd.Uniform(_float(self.low), _float(self.high))
        if self.sd <= 0:
            raise PriorConfigError(f"{label}: sd must be positive, got {self.sd}.")
        return backend.tfd.Normal(_float(self.mean), _float(self.sd))

    def signed_contribution_distribution(self, label: str):
        """Return a non-media contribution prior constrained to [-1, 1]."""
        if self._kind(label) == "range":
            if not (-1 <= self.low < self.high <= 1):
                raise PriorConfigError(
                    f"{label}: require -1 <= low < high <= 1, got "
                    f"low={self.low}, high={self.high}."
                )
            return backend.tfd.Uniform(_float(self.low), _float(self.high))
        if not (-1 < self.mean < 1) or self.sd <= 0:
            raise PriorConfigError(
                f"{label}: require -1 < mean < 1 and sd > 0, got "
                f"mean={self.mean}, sd={self.sd}."
            )
        return backend.tfd.TruncatedNormal(
            _float(self.mean),
            _float(self.sd),
            _float(-1),
            _float(1),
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
    """Treatment-effect, carryover, and Hill beliefs for paid media."""

    name: str
    roi: PriorBelief | None = None
    mroi: PriorBelief | None = None
    contribution: PriorBelief | None = None
    coefficient: PriorBelief | None = None
    adstock_alpha: PriorBelief | None = None
    ec: PriorBelief | None = None
    slope: PriorBelief | None = None


@dataclass(frozen=True)
class RFMediaPrior:
    """Treatment-effect, carryover, and Hill beliefs for paid RF media."""

    name: str
    roi: PriorBelief | None = None
    mroi: PriorBelief | None = None
    contribution: PriorBelief | None = None
    coefficient: PriorBelief | None = None
    adstock_alpha: PriorBelief | None = None
    ec: PriorBelief | None = None
    slope: PriorBelief | None = None


@dataclass(frozen=True)
class OrganicMediaPrior:
    """Contribution/coefficient and shape beliefs for organic media."""

    name: str
    contribution: PriorBelief | None = None
    coefficient: PriorBelief | None = None
    adstock_alpha: PriorBelief | None = None
    ec: PriorBelief | None = None
    slope: PriorBelief | None = None


@dataclass(frozen=True)
class OrganicRFMediaPrior:
    """Contribution/coefficient and shape beliefs for organic RF media."""

    name: str
    contribution: PriorBelief | None = None
    coefficient: PriorBelief | None = None
    adstock_alpha: PriorBelief | None = None
    ec: PriorBelief | None = None
    slope: PriorBelief | None = None


@dataclass(frozen=True)
class NonMediaPrior:
    """Non-media effect belief; counterfactual baseline lives on its channel."""

    name: str
    contribution: PriorBelief | None = None
    coefficient: PriorBelief | None = None
    geo_sd: float | None = None


@dataclass(frozen=True)
class ControlPrior:
    """Control coefficient prior and optional geo-level variation scale."""

    name: str
    mean: float = 0.0
    sd: float = 5.0
    geo_sd: float | None = None


def _normalize_specs(specs, item_type, label: str) -> tuple:
    """Accept zero, one, or many typed prior specifications."""
    if specs is None:
        return ()
    try:
        normalized = (specs,) if isinstance(specs, item_type) else tuple(specs)
    except TypeError as error:
        raise PriorConfigError(
            f"{label} must be one {item_type.__name__} or a sequence of them."
        ) from error
    if not all(isinstance(spec, item_type) for spec in normalized):
        raise PriorConfigError(
            f"{label} must contain only {item_type.__name__} objects."
        )
    return normalized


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


def _parameter_vector(
    *,
    parameter: str,
    attribute: str,
    schema_channels,
    specs: dict,
    make_distribution,
):
    """Build a channel-ordered prior vector while retaining omitted defaults."""
    if not any(getattr(spec, attribute, None) is not None for spec in specs.values()):
        return None
    default = getattr(_DEFAULTS, parameter)
    distributions = []
    for channel in schema_channels:
        belief = getattr(specs.get(channel.name), attribute, None)
        if belief is not None:
            distributions.append(
                make_distribution(belief, f"{channel.name} {attribute}")
            )
        elif parameter in {"slope_m", "slope_om"}:
            # Meridian's mixed-family container rejects Deterministic(1).
            distributions.append(
                backend.tfd.Uniform(_float(1 - 1e-6), _float(1 + 1e-6))
            )
        else:
            distributions.append(default)
    return _independent(distributions)


def _validate_treatment_specs(
    specs,
    *,
    prior_type: str,
    allowed_types: set[str],
    kind: str,
) -> None:
    """Require each configured treatment belief to match ModelSpec's switch."""
    if prior_type not in allowed_types:
        raise PriorConfigError(
            f"{kind} prior type must be one of {sorted(allowed_types)}, "
            f"got {prior_type!r}."
        )
    treatment_fields = ("roi", "mroi", "contribution", "coefficient")
    for spec in specs:
        configured = [
            field
            for field in treatment_fields
            if getattr(spec, field, None) is not None
        ]
        if len(configured) > 1:
            raise PriorConfigError(
                f"{spec.name}: configure only one treatment-effect belief, "
                f"got {configured}."
            )
        if configured and configured[0] != prior_type:
            raise PriorConfigError(
                f"{spec.name}: {configured[0]} belief requires {kind}_prior_type="
                f"{configured[0]!r}, got {prior_type!r}."
            )


def _add_media_family(
    kwargs: dict,
    *,
    schema_channels,
    specs,
    suffix: str,
    prior_type: str,
    allowed_types: set[str],
    kind: str,
) -> None:
    """Translate one Hill/adstock channel family into Meridian prior fields."""
    _validate_treatment_specs(
        specs,
        prior_type=prior_type,
        allowed_types=allowed_types,
        kind=kind,
    )
    known = {channel.name for channel in schema_channels}
    by_name = _validate_named_specs(specs, known, kind)

    treatment_parameter = {
        "roi": f"roi_{suffix}",
        "mroi": f"mroi_{suffix}",
        "contribution": f"contribution_{suffix}",
        "coefficient": f"beta_{suffix}",
    }[prior_type]
    treatment_distribution = {
        "roi": PriorBelief.positive_distribution,
        "mroi": PriorBelief.positive_distribution,
        "contribution": PriorBelief.alpha_distribution,
        "coefficient": PriorBelief.positive_distribution,
    }[prior_type]
    vector = _parameter_vector(
        parameter=treatment_parameter,
        attribute=prior_type,
        schema_channels=schema_channels,
        specs=by_name,
        make_distribution=treatment_distribution,
    )
    if vector is not None:
        kwargs[treatment_parameter] = vector

    for parameter, attribute, make_distribution in (
        (f"alpha_{suffix}", "adstock_alpha", PriorBelief.alpha_distribution),
        (f"ec_{suffix}", "ec", PriorBelief.positive_distribution),
        (f"slope_{suffix}", "slope", PriorBelief.positive_distribution),
    ):
        vector = _parameter_vector(
            parameter=parameter,
            attribute=attribute,
            schema_channels=schema_channels,
            specs=by_name,
            make_distribution=make_distribution,
        )
        if vector is not None:
            kwargs[parameter] = vector


def _add_non_media_family(
    kwargs: dict,
    *,
    schema: DataSchema,
    specs: Sequence[NonMediaPrior],
    prior_type: str,
) -> None:
    """Translate non-media beliefs, which have no Adstock, Hill, or ROI."""
    _validate_treatment_specs(
        specs,
        prior_type=prior_type,
        allowed_types={"contribution", "coefficient"},
        kind="non_media_treatments",
    )
    by_name = _validate_named_specs(
        specs,
        {channel.name for channel in schema.non_media_channels},
        "non-media channel",
    )
    parameter = (
        "contribution_n" if prior_type == "contribution" else "gamma_n"
    )
    make_distribution = (
        PriorBelief.signed_contribution_distribution
        if prior_type == "contribution"
        else PriorBelief.normal_distribution
    )
    vector = _parameter_vector(
        parameter=parameter,
        attribute=prior_type,
        schema_channels=schema.non_media_channels,
        specs=by_name,
        make_distribution=make_distribution,
    )
    if vector is not None:
        kwargs[parameter] = vector

    if any(spec.geo_sd is not None for spec in specs):
        default_xi_sd = _scalar(_DEFAULTS.xi_n.scale)
        xi_sd = []
        for channel in schema.non_media_channels:
            channel_spec = by_name.get(channel.name)
            geo_sd = None if channel_spec is None else channel_spec.geo_sd
            if geo_sd is not None and geo_sd <= 0:
                raise PriorConfigError(
                    f"{channel.name}: non-media geo_sd must be positive, "
                    f"got {geo_sd}."
                )
            xi_sd.append(default_xi_sd if geo_sd is None else geo_sd)
        kwargs["xi_n"] = backend.tfd.HalfNormal(_float(xi_sd))


def _add_control_priors(
    kwargs: dict,
    *,
    schema: DataSchema,
    controls: Sequence[ControlPrior],
) -> None:
    """Translate control coefficient and geo-scale beliefs."""
    control_specs = _validate_named_specs(
        controls, set(schema.controls), "control"
    )
    if not controls:
        return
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
        xi_sd.append(default_xi_sd if control.geo_sd is None else control.geo_sd)
    kwargs["gamma_c"] = backend.tfd.Normal(
        _float(gamma_mean), _float(gamma_sd)
    )
    if customize_xi:
        kwargs["xi_c"] = backend.tfd.HalfNormal(_float(xi_sd))


def build_media_priors(
    schema: DataSchema,
    *,
    channels: Sequence[ChannelMediaPrior] | ChannelMediaPrior | None = (),
    rf_channels: Sequence[RFMediaPrior] | RFMediaPrior | None = (),
    organic_channels: Sequence[OrganicMediaPrior] | OrganicMediaPrior | None = (),
    organic_rf_channels: (
        Sequence[OrganicRFMediaPrior] | OrganicRFMediaPrior | None
    ) = (),
    non_media_channels: Sequence[NonMediaPrior] | NonMediaPrior | None = (),
    controls: Sequence[ControlPrior] | ControlPrior | None = (),
    media_prior_type: str = "roi",
    rf_prior_type: str = "roi",
    organic_media_prior_type: str = "contribution",
    organic_rf_prior_type: str = "contribution",
    non_media_treatments_prior_type: str = "contribution",
) -> prior_distribution.PriorDistribution:
    """Build typed Meridian priors for all configured treatment families.

    Treatment-effect beliefs must match the corresponding ``ModelSpec`` prior
    type. Shape beliefs are independent of that switch. Omitted parameters keep
    Meridian defaults, and returned vectors always follow ``DataSchema`` order.
    """
    channels = _normalize_specs(channels, ChannelMediaPrior, "channels")
    rf_channels = _normalize_specs(rf_channels, RFMediaPrior, "rf_channels")
    organic_channels = _normalize_specs(
        organic_channels, OrganicMediaPrior, "organic_channels"
    )
    organic_rf_channels = _normalize_specs(
        organic_rf_channels, OrganicRFMediaPrior, "organic_rf_channels"
    )
    non_media_channels = _normalize_specs(
        non_media_channels, NonMediaPrior, "non_media_channels"
    )
    controls = _normalize_specs(controls, ControlPrior, "controls")
    kwargs = {}
    _add_media_family(
        kwargs,
        schema_channels=schema.channels,
        specs=channels,
        suffix="m",
        prior_type=media_prior_type,
        allowed_types={"roi", "mroi", "contribution", "coefficient"},
        kind="media",
    )
    _add_media_family(
        kwargs,
        schema_channels=schema.rf_channels,
        specs=rf_channels,
        suffix="rf",
        prior_type=rf_prior_type,
        allowed_types={"roi", "mroi", "contribution", "coefficient"},
        kind="rf",
    )
    _add_media_family(
        kwargs,
        schema_channels=schema.organic_channels,
        specs=organic_channels,
        suffix="om",
        prior_type=organic_media_prior_type,
        allowed_types={"contribution", "coefficient"},
        kind="organic_media",
    )
    _add_media_family(
        kwargs,
        schema_channels=schema.organic_rf_channels,
        specs=organic_rf_channels,
        suffix="orf",
        prior_type=organic_rf_prior_type,
        allowed_types={"contribution", "coefficient"},
        kind="organic_rf",
    )
    _add_non_media_family(
        kwargs,
        schema=schema,
        specs=non_media_channels,
        prior_type=non_media_treatments_prior_type,
    )
    _add_control_priors(kwargs, schema=schema, controls=controls)
    return prior_distribution.PriorDistribution(**kwargs)


def build_roi_prior(
    schema: DataSchema,
    specs: Sequence[ChannelRoiPrior] | ChannelRoiPrior | None,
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
            f"got {media_prior_type!r}. Use build_media_priors() for "
            "contribution, mroi, or coefficient beliefs."
        )
    specs = _normalize_specs(specs, ChannelRoiPrior, "specs")
    return build_media_priors(
        schema,
        channels=[
            ChannelMediaPrior(spec.name, roi=spec.belief()) for spec in specs
        ],
        media_prior_type=media_prior_type,
    )

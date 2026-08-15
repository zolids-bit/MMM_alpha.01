import unittest

from meridian.model import prior_distribution

from mmm_saturation.config import DataSchema, MediaChannel, PipelineConfig
from mmm_saturation.model import build_model_spec
from mmm_saturation.priors import (
    ChannelMediaPrior,
    ChannelRoiPrior,
    ControlPrior,
    PriorBelief,
    PriorConfigError,
    build_media_priors,
    build_roi_prior,
)


def _mean(dist):
    value = dist.mean()
    return value.numpy() if hasattr(value, "numpy") else value


class PriorBuilderTest(unittest.TestCase):
    def setUp(self):
        self.schema = DataSchema(
            channels=(
                MediaChannel("Google Ads", "google_impressions", "google_spend"),
                MediaChannel("Meta BM", "meta_impressions", "meta_spend"),
            ),
            controls=("control_discount_rate", "control_seasonality_index"),
        )

    def test_mean_sd_and_range_wire_into_model_spec(self):
        prior = build_roi_prior(
            self.schema,
            [
                ChannelRoiPrior("Google Ads", mean=1.2, sd=0.3),
                ChannelRoiPrior("Meta BM", low=0.8, high=1.5),
            ],
        )
        spec = build_model_spec(
            PipelineConfig(
                schema=self.schema,
                media_prior_type="roi",
                prior=prior,
            )
        )

        self.assertIs(spec.prior, prior)
        self.assertIsInstance(prior, prior_distribution.PriorDistribution)
        self.assertAlmostEqual(_mean(prior.roi_m)[0], 1.2, places=5)
        expected_meta = _mean(
            prior_distribution.lognormal_dist_from_range(0.8, 1.5)
        )
        self.assertAlmostEqual(_mean(prior.roi_m)[1], expected_meta, places=5)

    def test_unknown_channel_and_incompatible_type_raise(self):
        with self.assertRaises(PriorConfigError):
            build_roi_prior(
                self.schema,
                [ChannelRoiPrior("TikTok", mean=1.0, sd=0.2)],
            )
        with self.assertRaises(PriorConfigError):
            build_roi_prior(
                self.schema,
                [ChannelRoiPrior("Google Ads", mean=1.2, sd=0.3)],
                media_prior_type="contribution",
            )

    def test_empty_specs_keep_meridian_default(self):
        prior = build_roi_prior(self.schema, [])
        default = prior_distribution.PriorDistribution()
        self.assertAlmostEqual(_mean(prior.roi_m), _mean(default.roi_m), places=5)

    def test_media_shape_and_control_priors_override_named_fields(self):
        prior = build_media_priors(
            self.schema,
            channels=[
                ChannelMediaPrior(
                    "Google Ads",
                    roi=PriorBelief(mean=1.2, sd=0.3),
                    adstock_alpha=PriorBelief(mean=0.3, sd=0.1),
                    ec=PriorBelief(low=0.6, high=1.0),
                    slope=PriorBelief(mean=1.4, sd=0.2),
                ),
                ChannelMediaPrior(
                    "Meta BM",
                    adstock_alpha=PriorBelief(low=0.5, high=0.8),
                    ec=PriorBelief(mean=0.4, sd=0.1),
                ),
            ],
            controls=[
                ControlPrior(
                    "control_discount_rate",
                    mean=1.0,
                    sd=2.0,
                    geo_sd=1.5,
                )
            ],
        )
        model_spec = build_model_spec(PipelineConfig(schema=self.schema, prior=prior))

        self.assertIs(model_spec.prior, prior)
        self.assertAlmostEqual(_mean(prior.roi_m)[0], 1.2, places=5)
        self.assertAlmostEqual(_mean(prior.alpha_m)[0], 0.3, places=5)
        self.assertAlmostEqual(_mean(prior.alpha_m)[1], 0.65, places=5)
        self.assertAlmostEqual(_mean(prior.ec_m)[1], 0.4, places=5)
        self.assertAlmostEqual(_mean(prior.slope_m)[0], 1.4, places=5)
        self.assertAlmostEqual(_mean(prior.slope_m)[1], 1.0, places=5)
        self.assertAlmostEqual(_mean(prior.gamma_c)[0], 1.0, places=5)
        self.assertAlmostEqual(_mean(prior.gamma_c)[1], 0.0, places=5)
        expected_geo_mean = 1.5 * (2 / 3.141592653589793) ** 0.5
        self.assertAlmostEqual(_mean(prior.xi_c)[0], expected_geo_mean, places=5)

    def test_omitted_fields_keep_meridian_defaults(self):
        prior = build_media_priors(
            self.schema,
            channels=[
                ChannelMediaPrior(
                    "Google Ads",
                    roi=PriorBelief(mean=1.2, sd=0.3),
                )
            ],
        )
        default = prior_distribution.PriorDistribution()

        self.assertTrue(
            prior_distribution.distributions_are_equal(prior.alpha_m, default.alpha_m)
        )
        self.assertTrue(
            prior_distribution.distributions_are_equal(prior.ec_m, default.ec_m)
        )
        self.assertTrue(
            prior_distribution.distributions_are_equal(prior.slope_m, default.slope_m)
        )
        self.assertTrue(
            prior_distribution.distributions_are_equal(prior.gamma_c, default.gamma_c)
        )

    def test_unknown_names_and_invalid_alpha_raise(self):
        with self.assertRaises(PriorConfigError):
            build_media_priors(
                self.schema,
                channels=[ChannelMediaPrior("TikTok", ec=PriorBelief(mean=1, sd=0.2))],
            )
        with self.assertRaises(PriorConfigError):
            build_media_priors(
                self.schema,
                controls=[ControlPrior("price_index", sd=1.0)],
            )
        with self.assertRaises(PriorConfigError):
            build_media_priors(
                self.schema,
                channels=[
                    ChannelMediaPrior(
                        "Meta BM",
                        adstock_alpha=PriorBelief(low=0.8, high=1.2),
                    )
                ],
            )
        with self.assertRaises(PriorConfigError):
            build_media_priors(
                self.schema,
                channels=[
                    ChannelMediaPrior(
                        "Meta BM",
                        ec=PriorBelief(mean=0.0, sd=0.1),
                    )
                ],
            )


if __name__ == "__main__":
    unittest.main()

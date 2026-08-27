import unittest

from meridian.model import prior_distribution

from mmm_saturation.config import (
    DataSchema,
    MediaChannel,
    NonMediaChannel,
    OrganicChannel,
    OrganicRFChannel,
    PipelineConfig,
    RFChannel,
)
from mmm_saturation.model import build_model_spec
from mmm_saturation.priors import (
    ChannelMediaPrior,
    ChannelRoiPrior,
    ControlPrior,
    NonMediaPrior,
    OrganicMediaPrior,
    OrganicRFMediaPrior,
    PriorBelief,
    PriorConfigError,
    RFMediaPrior,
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

    def test_roi_builder_accepts_one_bare_prior_object(self):
        prior = build_roi_prior(
            self.schema,
            ChannelRoiPrior("Google Ads", mean=1.2, sd=0.3),
        )

        self.assertEqual(_mean(prior.roi_m).shape, (2,))
        self.assertAlmostEqual(_mean(prior.roi_m)[0], 1.2, places=5)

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

    def test_all_treatment_families_map_to_native_prior_fields(self):
        schema = DataSchema(
            controls=(),
            channels=(MediaChannel("Paid", "paid_media", "paid_spend"),),
            rf_channels=(RFChannel("RF", "reach", "frequency", "rf_spend"),),
            organic_channels=(OrganicChannel("Organic", "organic_media"),),
            organic_rf_channels=(
                OrganicRFChannel("Organic RF", "organic_reach", "organic_frequency"),
            ),
            non_media_channels=(NonMediaChannel("Promotion", "promotion"),),
        )
        prior = build_media_priors(
            schema,
            channels=[
                ChannelMediaPrior(
                    "Paid",
                    contribution=PriorBelief(mean=0.20, sd=0.05),
                )
            ],
            rf_channels=[
                RFMediaPrior(
                    "RF",
                    roi=PriorBelief(mean=1.5, sd=0.3),
                    adstock_alpha=PriorBelief(mean=0.4, sd=0.1),
                )
            ],
            organic_channels=[
                OrganicMediaPrior(
                    "Organic",
                    contribution=PriorBelief(mean=0.10, sd=0.03),
                    ec=PriorBelief(mean=0.8, sd=0.2),
                )
            ],
            organic_rf_channels=[
                OrganicRFMediaPrior(
                    "Organic RF",
                    coefficient=PriorBelief(mean=0.4, sd=0.1),
                    slope=PriorBelief(mean=1.2, sd=0.2),
                )
            ],
            non_media_channels=[
                NonMediaPrior(
                    "Promotion",
                    coefficient=PriorBelief(mean=-0.2, sd=0.1),
                    geo_sd=1.5,
                )
            ],
            media_prior_type="contribution",
            rf_prior_type="roi",
            organic_media_prior_type="contribution",
            organic_rf_prior_type="coefficient",
            non_media_treatments_prior_type="coefficient",
        )

        self.assertAlmostEqual(_mean(prior.contribution_m)[0], 0.20, places=5)
        self.assertAlmostEqual(_mean(prior.roi_rf)[0], 1.5, places=5)
        self.assertAlmostEqual(_mean(prior.alpha_rf)[0], 0.4, places=5)
        self.assertAlmostEqual(_mean(prior.contribution_om)[0], 0.10, places=5)
        self.assertAlmostEqual(_mean(prior.ec_om)[0], 0.8, places=5)
        self.assertAlmostEqual(_mean(prior.beta_orf)[0], 0.4, places=5)
        self.assertAlmostEqual(_mean(prior.slope_orf)[0], 1.2, places=5)
        self.assertAlmostEqual(_mean(prior.gamma_n)[0], -0.2, places=5)
        expected_geo_mean = 1.5 * (2 / 3.141592653589793) ** 0.5
        self.assertAlmostEqual(_mean(prior.xi_n)[0], expected_geo_mean, places=5)

    def test_accepts_one_bare_prior_object_per_channel_family(self):
        schema = DataSchema(
            controls=(),
            channels=MediaChannel("Paid", "paid_media", "paid_spend"),
            rf_channels=RFChannel("RF", "reach", "frequency", "rf_spend"),
            organic_channels=OrganicChannel("Organic", "organic_media"),
            organic_rf_channels=OrganicRFChannel(
                "Organic RF", "organic_reach", "organic_frequency"
            ),
            non_media_channels=NonMediaChannel("Promotion", "promotion"),
        )

        prior = build_media_priors(
            schema,
            channels=ChannelMediaPrior(
                "Paid", roi=PriorBelief(mean=1.0, sd=0.2)
            ),
            rf_channels=RFMediaPrior(
                "RF", roi=PriorBelief(mean=1.1, sd=0.2)
            ),
            organic_channels=OrganicMediaPrior(
                "Organic", contribution=PriorBelief(mean=0.1, sd=0.03)
            ),
            organic_rf_channels=OrganicRFMediaPrior(
                "Organic RF", contribution=PriorBelief(mean=0.05, sd=0.02)
            ),
            non_media_channels=NonMediaPrior(
                "Promotion",
                coefficient=PriorBelief(mean=0.2, sd=0.1),
            ),
            non_media_treatments_prior_type="coefficient",
        )

        self.assertEqual(_mean(prior.roi_m).shape, (1,))
        self.assertEqual(_mean(prior.roi_rf).shape, (1,))
        self.assertEqual(_mean(prior.contribution_om).shape, (1,))
        self.assertEqual(_mean(prior.contribution_orf).shape, (1,))
        self.assertEqual(_mean(prior.gamma_n).shape, (1,))

    def test_rejects_family_incompatible_treatment_prior_types(self):
        schema = DataSchema(
            controls=(),
            channels=(MediaChannel("Paid", "paid_media", "paid_spend"),),
            rf_channels=(RFChannel("RF", "reach", "frequency", "rf_spend"),),
            organic_channels=(OrganicChannel("Organic", "organic_media"),),
            non_media_channels=(NonMediaChannel("Promotion", "promotion"),),
        )
        with self.assertRaises(PriorConfigError):
            build_media_priors(
                schema,
                rf_channels=[
                    RFMediaPrior("RF", roi=PriorBelief(mean=1.0, sd=0.2))
                ],
                rf_prior_type="coefficient",
            )
        with self.assertRaises(PriorConfigError):
            build_media_priors(schema, organic_media_prior_type="roi")
        with self.assertRaises(PriorConfigError):
            build_media_priors(schema, non_media_treatments_prior_type="roi")


if __name__ == "__main__":
    unittest.main()

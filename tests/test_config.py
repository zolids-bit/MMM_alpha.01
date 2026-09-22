import unittest
from types import SimpleNamespace
from unittest import mock

import arviz as az
import numpy as np

from mmm_saturation.config import (
    DataValidationError,
    DataSchema,
    MediaChannel,
    NonMediaChannel,
    OrganicChannel,
    OrganicRFChannel,
    OptimizationConfig,
    PipelineConfig,
    RFChannel,
)
from mmm_saturation.diagnostics import (
    ConvergenceError,
    plot_prior_posterior_distributions,
    select_prior_posterior_parameters,
    validate_convergence,
)
from mmm_saturation.model import build_model_spec


class DataSchemaTest(unittest.TestCase):
    def test_custom_channels_drive_meridian_column_maps(self):
        channels = (
            MediaChannel("TikTok", "tiktok_impressions", "tiktok_spend"),
            MediaChannel("Lazada", "lazada_clicks", "lazada_spend"),
        )
        schema = DataSchema(channels=channels, controls=())

        self.assertEqual(schema.media_columns, ("tiktok_impressions", "lazada_clicks"))
        self.assertEqual(schema.media_spend_columns, ("tiktok_spend", "lazada_spend"))
        self.assertEqual(
            schema.media_to_channel(),
            {"tiktok_impressions": "TikTok", "lazada_clicks": "Lazada"},
        )

    def test_all_channel_families_drive_required_columns_and_maps(self):
        schema = DataSchema(
            controls=(),
            channels=(MediaChannel("Paid", "paid_media", "paid_spend"),),
            rf_channels=(RFChannel("RF", "rf_reach", "rf_frequency", "rf_spend"),),
            organic_channels=(OrganicChannel("Organic", "organic_media"),),
            organic_rf_channels=(
                OrganicRFChannel("Organic RF", "organic_reach", "organic_frequency"),
            ),
            non_media_channels=(NonMediaChannel("Promotion", "promotion"),),
        )

        self.assertEqual(schema.rf_reach_columns, ("rf_reach",))
        self.assertEqual(schema.rf_frequency_columns, ("rf_frequency",))
        self.assertEqual(schema.rf_spend_columns, ("rf_spend",))
        self.assertEqual(schema.reach_to_channel(), {"rf_reach": "RF"})
        self.assertEqual(
            schema.organic_reach_to_channel(),
            {"organic_reach": "Organic RF"},
        )
        self.assertEqual(
            schema.loader_rename_map(),
            {"organic_media": "Organic", "promotion": "Promotion"},
        )
        self.assertTrue(
            {
                "paid_media",
                "paid_spend",
                "rf_reach",
                "rf_frequency",
                "rf_spend",
                "organic_media",
                "organic_reach",
                "organic_frequency",
                "promotion",
            }.issubset(schema.required_columns)
        )

    def test_accepts_bare_single_channel_objects(self):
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

        self.assertEqual([channel.name for channel in schema.all_channels], [
            "Paid",
            "RF",
            "Organic",
            "Organic RF",
            "Promotion",
        ])
        self.assertTrue(
            all(
                isinstance(configured, tuple)
                for configured in (
                    schema.channels,
                    schema.rf_channels,
                    schema.organic_channels,
                    schema.organic_rf_channels,
                    schema.non_media_channels,
                )
            )
        )

    def test_non_media_baselines_reach_model_spec_in_schema_order(self):
        schema = DataSchema(
            controls=("seasonality",),
            non_media_channels=(
                NonMediaChannel("Discounts", "discount", baseline=0.0),
                NonMediaChannel("Promotion", "promotion"),
            ),
        )

        self.assertEqual(
            schema.non_media_baseline_values(),
            [0.0, "min"],
        )
        self.assertEqual(
            build_model_spec(PipelineConfig(schema=schema)).non_media_baseline_values,
            [0.0, "min"],
        )
        self.assertEqual(schema.controls, ("seasonality",))

    def test_default_non_media_baseline_keeps_meridian_min(self):
        schema = DataSchema(
            non_media_channels=(
                NonMediaChannel("Discounts", "discount", baseline=None),
            ),
        )

        self.assertIsNone(schema.non_media_baseline_values())
        self.assertIsNone(
            build_model_spec(PipelineConfig(schema=schema)).non_media_baseline_values
        )

    def test_invalid_non_media_baseline_raises(self):
        schema = DataSchema(
            non_media_channels=(
                NonMediaChannel("Discounts", "discount", baseline="average"),
            ),
        )

        with self.assertRaisesRegex(DataValidationError, "baseline"):
            schema.non_media_baseline_values()

    def test_default_model_settings_are_convergence_ready(self):
        config = PipelineConfig()

        self.assertEqual(config.n_chains, 4)
        self.assertIsNone(config.n_knots)
        self.assertTrue(config.enable_aks)
        self.assertTrue(config.aggregate_geos)
        self.assertEqual(config.optimization_csv, "optimal_budget_allocation.csv")
        self.assertEqual(config.channel_period_summary_csv, "channel_period_summary.csv")
        self.assertEqual(config.adstock_decay_csv, "adstock_decay.csv")
        self.assertEqual(config.hill_curves_csv, "hill_curves.csv")
        self.assertEqual(config.hill_media_histogram_csv, "hill_media_histogram.csv")
        self.assertEqual(config.optimization_channel_csv, "optimization_channel.csv")
        self.assertEqual(
            config.optimization_response_curves_csv,
            "optimization_response_curves.csv",
        )
        self.assertEqual(config.optimization, OptimizationConfig())
        self.assertFalse(config.optimization.enable_optimization)
        self.assertTrue(config.optimization.fixed_budget)
        self.assertEqual(config.schema.paid_channel_names, ("Google Ads", "Meta BM"))
        self.assertGreaterEqual(config.n_adapt + config.n_burnin, 2000)
        spec = build_model_spec(config)
        self.assertTrue(spec.enable_aks)
        self.assertIsNone(spec.knots)

    def test_integer_n_knots_overrides_automatic_knot_selection(self):
        spec = build_model_spec(PipelineConfig(enable_aks=True, n_knots=13))

        self.assertEqual(spec.knots, 13)
        self.assertFalse(spec.enable_aks)

    def test_aks_off_with_no_knot_count_keeps_meridian_default(self):
        spec = build_model_spec(PipelineConfig(enable_aks=False, n_knots=None))

        self.assertFalse(spec.enable_aks)
        self.assertIsNone(spec.knots)

    def test_custom_schema_and_prior_knobs_survive_into_config(self):
        schema = DataSchema(
            kpi="orders",
            kpi_type="revenue",
            controls=("promo_index", "price_index"),
            channels=(MediaChannel("TikTok", "tiktok_impressions", "tiktok_spend"),),
        )
        prior = object()
        config = PipelineConfig(
            schema=schema,
            media_prior_type="contribution",
            media_effects_dist="normal",
            max_lag=4,
            prior=prior,
        )

        self.assertEqual(config.schema.kpi, "orders")
        self.assertEqual(config.schema.kpi_type, "revenue")
        self.assertEqual(config.schema.controls, ("promo_index", "price_index"))
        self.assertEqual(config.media_prior_type, "contribution")
        self.assertEqual(config.media_effects_dist, "normal")
        self.assertEqual(config.max_lag, 4)
        self.assertIs(config.prior, prior)

    def test_build_model_spec_uses_config_prior_knobs(self):
        config = PipelineConfig(
            media_prior_type="contribution",
            rf_prior_type="mroi",
            organic_media_prior_type="coefficient",
            organic_rf_prior_type="coefficient",
            non_media_treatments_prior_type="coefficient",
            media_effects_dist="normal",
            max_lag=4,
            n_knots=13,
        )
        model_spec = build_model_spec(config)

        self.assertEqual(model_spec.media_prior_type, "contribution")
        self.assertEqual(model_spec.rf_prior_type, "mroi")
        self.assertEqual(model_spec.organic_media_prior_type, "coefficient")
        self.assertEqual(model_spec.organic_rf_prior_type, "coefficient")
        self.assertEqual(
            model_spec.non_media_treatments_prior_type,
            "coefficient",
        )
        self.assertEqual(model_spec.media_effects_dist, "normal")
        self.assertEqual(model_spec.max_lag, 4)
        self.assertEqual(model_spec.knots, 13)
        self.assertFalse(model_spec.enable_aks)

    def test_build_model_spec_ignores_optimization_knobs(self):
        baseline = build_model_spec(PipelineConfig())
        with_optimizer = build_model_spec(
            PipelineConfig(
                optimization=OptimizationConfig(
                    enable_optimization=True,
                    fixed_budget=False,
                    target_mroi=0.5,
                    spend_constraint_lower=0.3,
                    locked_channels=("Google Ads",),
                )
            )
        )

        self.assertEqual(baseline.enable_aks, with_optimizer.enable_aks)
        self.assertEqual(baseline.knots, with_optimizer.knots)
        self.assertEqual(baseline.media_prior_type, with_optimizer.media_prior_type)
        self.assertEqual(baseline.max_lag, with_optimizer.max_lag)
        self.assertEqual(baseline.media_effects_dist, with_optimizer.media_effects_dist)

    def test_build_model_spec_defaults_to_geometric_hill(self):
        model_spec = build_model_spec(PipelineConfig())

        self.assertEqual(model_spec.adstock_decay_spec, "geometric")
        self.assertEqual(model_spec.saturation_spec, "hill")

    def test_build_model_spec_passes_binomial_and_none(self):
        saturation = {"Google Ads": "none", "Meta BM": "hill"}
        model_spec = build_model_spec(
            PipelineConfig(
                adstock_decay_spec="binomial",
                saturation_spec=saturation,
            )
        )

        self.assertEqual(model_spec.adstock_decay_spec, "binomial")
        self.assertEqual(model_spec.saturation_spec, saturation)

    def test_build_model_spec_rejects_illegal_decay_before_model_spec(self):
        with mock.patch("mmm_saturation.model.spec.ModelSpec") as model_spec:
            with self.assertRaises(DataValidationError):
                build_model_spec(PipelineConfig(adstock_decay_spec="weibull"))

        model_spec.assert_not_called()


class DiagnosticsTest(unittest.TestCase):
    def test_convergence_gate_accepts_well_mixed_draws(self):
        draws = np.random.default_rng(42).normal(size=(4, 1000))
        mmm = SimpleNamespace(inference_data=az.from_dict(posterior={"beta": draws}))

        diagnostics = validate_convergence(mmm)

        self.assertEqual(diagnostics["Parameter"].tolist(), ["beta"])

    def test_convergence_gate_accepts_fixed_parameters_with_nan_rhat(self):
        draws = np.ones((4, 1000))
        mmm = SimpleNamespace(inference_data=az.from_dict(posterior={"fixed": draws}))

        diagnostics = validate_convergence(mmm)

        self.assertEqual(diagnostics.loc[0, "sd"], 0)
        self.assertTrue(np.isnan(diagnostics.loc[0, "r_hat"]))

    def test_convergence_gate_rejects_one_chain(self):
        draws = np.random.default_rng(42).normal(size=(1, 1000))
        mmm = SimpleNamespace(inference_data=az.from_dict(posterior={"beta": draws}))

        with self.assertRaises(ConvergenceError):
            validate_convergence(mmm)

    def test_prior_posterior_selector_keeps_roi_and_shape_drops_internals(self):
        mmm = _mmm_with_draws(
            "roi_m",
            "ec_m",
            "alpha_m",
            "beta_gm",
            "sigma",
        )

        self.assertEqual(
            select_prior_posterior_parameters(mmm),
            ["roi_m", "ec_m", "alpha_m"],
        )

    def test_prior_posterior_selector_adds_organic_contribution_family(self):
        mmm = _mmm_with_draws(
            "roi_m",
            "ec_m",
            "alpha_m",
            "contribution_om",
            "ec_om",
            "alpha_om",
        )

        self.assertEqual(
            select_prior_posterior_parameters(mmm),
            [
                "roi_m",
                "contribution_om",
                "ec_m",
                "ec_om",
                "alpha_m",
                "alpha_om",
            ],
        )

    def test_prior_posterior_selector_falls_back_to_coefficient(self):
        mmm = _mmm_with_draws("beta_m", "ec_m", "alpha_m")

        self.assertEqual(
            select_prior_posterior_parameters(mmm),
            ["beta_m", "ec_m", "alpha_m"],
        )

    def test_prior_posterior_selector_prefers_roi_over_coefficient(self):
        mmm = _mmm_with_draws("roi_m", "beta_m", "ec_m")

        self.assertEqual(
            select_prior_posterior_parameters(mmm),
            ["roi_m", "ec_m"],
        )

    @mock.patch("mmm_saturation.diagnostics.visualizer.ModelDiagnostics")
    def test_plot_prior_posterior_distributions_uses_selected_parameters(
        self, diagnostics_cls
    ):
        mmm = _mmm_with_draws("roi_m", "ec_m", "alpha_m", "sigma")
        diagnostics = diagnostics_cls.return_value
        diagnostics.plot_prior_and_posterior_distribution.side_effect = (
            lambda parameter: f"chart:{parameter}"
        )

        charts = plot_prior_posterior_distributions(mmm)

        self.assertEqual(
            charts,
            {
                "roi_m": "chart:roi_m",
                "ec_m": "chart:ec_m",
                "alpha_m": "chart:alpha_m",
            },
        )
        diagnostics_cls.assert_called_once_with(mmm)


def _mmm_with_draws(*names: str):
    draws = {name: np.random.default_rng(0).normal(size=(2, 8)) for name in names}
    return SimpleNamespace(
        inference_data=az.from_dict(prior=draws, posterior=draws)
    )


if __name__ == "__main__":
    unittest.main()

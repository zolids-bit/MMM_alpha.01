# Meridian MMM Client Template

Schema-driven consultancy template for turning cleaned marketing data into
Bayesian historical decompositions and decision products with Google Meridian.

**Per analysis, customize only `DataSchema` / `PipelineConfig`** (columns, KPI,
controls, priors) and point at the CSV. Analysis code in `mmm_saturation/`
stays unchanged. Meridian does not know what platforms, tactics, or ad types the
data came from; that meaning is entirely in the configured channel families.

The template exposes Meridian's five treatment families: paid media, paid
reach-and-frequency (RF), organic media, organic RF, and non-media treatments.
Only paid media and paid RF have spend, so only those families participate in
mROI, response-curve, and budget-allocation products.

## What it does

1. Validates a complete weekly `geo x date` panel.
2. Loads it with Meridian's `DataFrameDataLoader`.
3. Samples the prior and posterior using Meridian's NUTS implementation.
4. Blocks export unless every posterior parameter has R-hat `< 1.1` and bulk
   and tail ESS `> 400`.
5. Exports baseline/channel contribution over time.
6. Exports channel mROI at historical spend.
7. Exports spend-response curves, Hill parameters, and fitted-media plot tables.
8. Optionally runs Meridian `BudgetOptimizer` after a **converged** fit
   (`enable_optimization=True`). Off by default. Exports current vs optimized
   spend and incremental KPI only — not yes/no spend labels.
9. Writes flat CSVs for client reporting.

Historical decomposition estimates how expected KPI is split between Meridian's
baseline and every configured treatment. It is a historical attribution view
from the fitted posterior, not a separate model.

Response curves estimate the incremental KPI associated with proportional
changes to each paid media/RF channel's historical spend pattern. Values far
outside the observed range are extrapolations and should not be treated as
equally reliable evidence.

mROI is next-dollar efficiency: expected incremental KPI from a small spend
increase at the channel's historical spend level. It differs from average ROI
and CPA (average cost per KPI); a much lower mROI than average ROI is evidence
that a channel is saturating. For `kpi_type="non_revenue"`, mROI is KPI units
per currency unit spent, not revenue ROI.

The curve alone does not produce a defensible yes/no budget recommendation.
That decision also needs the KPI value, target CPA, or minimum mROI. Do not
label a channel "spend more" until that business threshold is mapped.

## Budget optimization

`OptimizationConfig.enable_optimization` is **False** by default, so existing
fits do not reallocate spend. Turn it on after the model has converged.

Two client scenarios:

1. **Same pot, reallocate** — `fixed_budget=True` (Meridian default). `budget=None`
   uses historical paid total; a float sets the pot. Channels move inside
   relative bounds (`spend_constraint_lower` / `upper`, default ±30% when you
   set locks or explicit bounds; otherwise Meridian's defaults). Lock a paid
   channel with `locked_channels=("Google Ads",)` so it cannot move.
2. **May change total spend** — `fixed_budget=False` and **exactly one of**
   `target_roi` or `target_mroi`. That is the only way the model changes overall
   spend. For `kpi_type="non_revenue"`, those targets are incremental KPI per $,
   not money ROAS. The pipeline passes `use_kpi=True` in that case.

`spend_multipliers` remains the Hill/response grid (0–200%). It is not the
optimizer's spend box. Organic / non-media / controls are not in the paid
optimizer; do not invent spend for them.

CLI: `python run_pipeline.py --input ... --optimize`. Other knobs stay on
`OptimizationConfig` (or the notebook Config cell).

See [Budget optimization scenarios](https://developers.google.com/meridian/docs/user-guide/budget-optimization-scenarios).

## Setup

Python 3.11 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

CPU-only is the default on native Windows. GPU MCMC needs Linux or WSL2; see
**GPU setup** below.

## GPU setup

Meridian MCMC uses TensorFlow. A GPU is used automatically **only if TensorFlow
can see it**. There is no extra switch inside Meridian itself.

Official TensorFlow CUDA wheels for native Windows stopped after TF 2.10.
Meridian 1.7 needs a current TensorFlow, so **native Windows cannot run Meridian
MCMC on CUDA**. Do not install `google-meridian[and-cuda]` into a Windows
`.venv`; that extra is a Linux CUDA build.

**Viable path: WSL2 Ubuntu**

1. Keep the NVIDIA Windows driver installed (`nvidia-smi` already works).
2. Install WSL2 + Ubuntu (`wsl --install`).
3. In Ubuntu, create a Python 3.11 venv in this repo and install the GPU overlay:

```bash
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-gpu.txt
python -m mmm_saturation.device
```

Expected GPU check output includes a `/physical_device:GPU:0` line and
`compute_device: gpu`. Then train from that same WSL venv.

**Verify during training**

- Log line at train start: `Meridian MCMC will use GPU: [...]`
- Optional: Windows Task Manager → Performance → GPU → CUDA activity while
  `sample_posterior` is running (from WSL)

**CPU fallback:** if no GPU is visible, training still runs and logs a warning.
`PipelineConfig.require_gpu=True` or `python run_pipeline.py --mock --require-gpu`
fails instead of silently using CPU. `--cpu` forces CPU even when a GPU exists.

Enable memory growth (the device helper does this) and drop `n_chains` /
`n_keep` if you hit OOM.

## Run

Open `notebooks/run_saturation_curves.ipynb` for the interactive workflow
(config → data check → train → validate → export). Edit the **Config** cell per
analysis. Or run the CLI for batch automation:

```powershell
python run_pipeline.py --mock
python run_pipeline.py --input data/input/client_data.csv
```

`--mock` synthesizes a multi-geo weekly panel with two paid channels, two
controls, and a non-revenue KPI. It exists so the template runs without a
client file; it is not a recommended channel taxonomy.

Meridian does not currently expose iteration-level progress from
`sample_posterior()`. The pipeline reports each phase and prints elapsed
sampling time every 30 seconds. Change this with
`--progress-interval SECONDS`; use `0` to disable the heartbeat.

## Input schema

Meridian only sees column names you map in `DataSchema`. It does not infer
platforms, campaign types, or tactics from the labels. You decide whether to
merge related activity into one channel or split it into independently modeled
treatments based on the CSV.

The demo schema (`DataSchema()`) is a two-channel fixture used by mock data.
For a real file, map whatever headers exist:

- `date`: ISO week date
- `geo`: geo / market identifier
- KPI column named in `kpi` (`kpi_type` is `"non_revenue"` or `"revenue"`)
- `population`: required for multi-geo data; inferred when absent
- `channels`: `MediaChannel(name, media, spend)` for paid execution metrics
- `rf_channels`: `RFChannel(name, reach, frequency, spend)` for paid RF
- `organic_channels`: `OrganicChannel(name, media)` for spendless activity
- `organic_rf_channels`: `OrganicRFChannel(name, reach, frequency)`
- `non_media_channels`: `NonMediaChannel(name, media, baseline=None)` for
  intervenable treatments such as price or promotion
- `controls`: covariates that remain in Meridian's baseline, not attributed
  treatments

Meridian requires at least one paid `MediaChannel` or `RFChannel`; an
organic/non-media-only model is not supported. Channel display names must be
unique across all families. Negative media/RF execution or spend, incomplete
panels, duplicate geo-date rows, zero-spend paid channels, and zero-variance
treatments are rejected before fitting. Non-media values may be signed.

`baseline` is the non-media counterfactual in the CSV's original units:
`0.0` means “off,” `"min"`/`None` means the lightest observed treatment, and
`"max"` means the largest observed value. For a one-item tuple, retain the
comma: `non_media_channels=(NonMediaChannel(...),)`.

## Customize per analysis

Pass a custom `DataSchema` and optional prior/model knobs; the rest of the
pipeline stays unchanged. Channel `name` values are display labels that appear
in CSVs; they must match later prior and lock names.

Mixed-family example:

```python
from mmm_saturation import (
    ChannelMediaPrior,
    ControlPrior,
    DataSchema,
    MediaChannel,
    NonMediaChannel,
    NonMediaPrior,
    OrganicChannel,
    OrganicMediaPrior,
    OrganicRFChannel,
    OrganicRFMediaPrior,
    PipelineConfig,
    PriorBelief,
    RFChannel,
    RFMediaPrior,
    build_media_priors,
)

schema = DataSchema(
    kpi="conversions",
    kpi_type="non_revenue",  # or "revenue"
    channels=(
        MediaChannel("Paid A", "paid_a_impressions", "paid_a_spend"),
    ),
    rf_channels=(
        RFChannel("Paid RF", "rf_reach", "rf_frequency", "rf_spend"),
    ),
    organic_channels=(OrganicChannel("Organic A", "organic_activity"),),
    organic_rf_channels=(
        OrganicRFChannel("Organic RF", "organic_reach", "organic_frequency"),
    ),
    non_media_channels=(
        NonMediaChannel("Promotion", "promotion_index", baseline=0.0),
    ),
    controls=("promo_index", "price_index"),
)
```

The same family can contain multiple platform-, format-, or tactic-level
channels. Keep each channel's execution unit consistent over time.

Priors keyed to those names:

```python
prior = build_media_priors(
    schema,
    channels=[
        ChannelMediaPrior(
            "Paid A",
            roi=PriorBelief(mean=1.2, sd=0.3),
            adstock_alpha=PriorBelief(mean=0.25, sd=0.08),
            ec=PriorBelief(low=0.7, high=1.3),
        ),
    ],
    rf_channels=[
        RFMediaPrior("Paid RF", roi=PriorBelief(low=0.8, high=1.5)),
    ],
    organic_channels=[
        OrganicMediaPrior(
            "Organic A",
            contribution=PriorBelief(mean=0.08, sd=0.03),
        ),
    ],
    organic_rf_channels=[
        OrganicRFMediaPrior(
            "Organic RF",
            contribution=PriorBelief(mean=0.04, sd=0.02),
        ),
    ],
    non_media_channels=[
        NonMediaPrior(
            "Promotion",
            contribution=PriorBelief(mean=0.10, sd=0.05),
        ),
    ],
    controls=[
        ControlPrior(
            "promo_index",
            mean=1.0,
            sd=2.0,
            geo_sd=0.5,
        ),
    ],
    media_prior_type="roi",
    rf_prior_type="roi",
    organic_media_prior_type="contribution",
    organic_rf_prior_type="contribution",
    non_media_treatments_prior_type="contribution",
)
config = PipelineConfig(
    schema=schema,
    media_prior_type="roi",
    rf_prior_type="roi",
    organic_media_prior_type="contribution",
    organic_rf_prior_type="contribution",
    non_media_treatments_prior_type="contribution",
    prior=prior,
)
```

Time-effect knots default to Meridian Automatic Knot Selection
(`enable_aks=True`, `n_knots=None`). Pass an integer `n_knots` to turn AKS
off and use that equally spaced count. `enable_aks=False` with
`n_knots=None` is Meridian's non-AKS default (1 knot nationally, one per week
for a geo model).

## Priors per analysis

Priors are beliefs, not truth. Customize them only from lift tests, previous
models, or defensible domain knowledge; otherwise leave `prior=None` and use
Meridian defaults. `build_media_priors()` is the entry point for all of the
channel and control settings below.

- **Paid media and paid RF** allow `roi`, `mroi`, `contribution`, or
  `coefficient`, selected by `media_prior_type` / `rf_prior_type`.
- **Organic media and organic RF** have no spend, so they allow only
  `contribution` or `coefficient`; ROI and mROI are undefined.
- **Non-media treatments** allow `contribution_n` or coefficient `gamma_n`.
  They have no spend, Adstock, or Hill parameters. Optional `geo_sd` sets
  `xi_n`, the cross-geo coefficient variation.
- **Memory/carryover (`adstock_alpha`)** applies to paid, RF, organic, and
  organic RF families. Higher values mean effects persist longer.
- **Saturation knee (`ec`)** and **shape (`slope`)** apply to those same four
  Hill families. Lower `ec` implies earlier saturation.
- **Controls**: `mean` and `sd` describe the average control effect and its
  uncertainty on Meridian's model scale. Optional `geo_sd` sets `xi_c`, the
  amount that the control coefficient can vary across geos.

Baseline and contribution are separate knobs. “Turn discounts off and KPI
drops about 10%” means `NonMediaChannel(..., baseline=0.0)` plus
`NonMediaPrior(..., contribution=PriorBelief(mean=0.10, sd=...))`. Meridian's
default minimum baseline measures against the lightest observed discount, not
necessarily against no discount.

`PriorBelief(mean=..., sd=...)` or `PriorBelief(low=..., high=...)` supplies the
distribution. ROI/mROI and positive coefficients use positive distributions;
paid/organic contribution is bounded to `(0, 1)`; non-media contribution may
be negative within `[-1, 1]`.

Meridian still estimates geo-specific effects (`beta_gm`, `beta_grf`, and
related parameters) and baseline geo effects (`tau_g`) through its hierarchy.
These are not direct prior-builder inputs.

Names must match the corresponding `DataSchema` family. The selected treatment
belief must match the same prior-type string passed to both
`build_media_priors()` and `PipelineConfig`. Omitted parameters keep Meridian
defaults. For backward compatibility, ROI-only paid-media code still works:

```python
from mmm_saturation import ChannelRoiPrior, build_roi_prior

prior = build_roi_prior(
    schema,
    [
        ChannelRoiPrior("Platform A", mean=1.2, sd=0.3),
        ChannelRoiPrior("Platform B", low=0.8, high=1.5),
    ],
)
```

**Non-revenue KPI (`kpi_type="non_revenue"`, no `revenue_per_kpi`):** if you
do **not** pass a custom ROI prior, Meridian ignores default `roi_m` and uses
a total paid-media contribution prior (`p_mean≈0.4`, `p_sd=0.2`). Custom ROI
priors override that. A custom mROI prior is required when choosing `mroi` for
an unknown-revenue KPI.

Advanced overrides: pass any Meridian `PriorDistribution` as `config.prior`.
See [treatment prior types](https://developers.google.com/meridian/docs/advanced-modeling/how-to-choose-treatment-prior-types)
and [unknown-revenue KPI](https://developers.google.com/meridian/docs/advanced-modeling/unknown-revenue-kpi-custom#set-total-paid-media-contribution-prior).

## Outputs

Client-ready numeric CSVs are written to `data/output/` and ignored by Git. Channel
labels in those files are the configured `name` values from `DataSchema`;
extractors read them from Meridian `InputData` and do not hardcode names.

Existing product contracts remain unchanged:

- `historical_kpi_decomposition.csv`: weekly date × component contribution
- `channel_mroi.csv`: paid-channel next-dollar efficiency
- `optimal_budget_allocation.csv`: legacy historical-versus-optimal allocation
  (only when `enable_optimization=True`)
- `saturation_response_curves.csv`: historical spend-multiplier response grid
- `hill_posterior_parameters.csv`: compact `ec` / `slope` posterior table
- `model_diagnostics.csv`: R-hat / ESS delivery audit

Additional visualization tables:

- `channel_period_summary.csv`: full-window baseline/channel contribution,
  spend, ROI, mROI, CPIK, and effectiveness
- `adstock_decay.csv`: prior/posterior decay from lag 0 through `max_lag`
- `hill_curves.csv`: posterior Hill function on Meridian's plotted media scale
- `hill_media_histogram.csv`: observed Hill-axis distribution by channel
- `optimization_channel.csv`: current vs optimized spend and incremental KPI
  (written only when `enable_optimization=True`)
- `optimization_response_curves.csv`: optimizer grid with current/optimized
  flags and constraint bounds (not a copy of `saturation_response_curves.csv`)

The grains are intentionally different: weekly decomposition is retained for
area/bump charts, the historical response grid is retained for unconstrained
spend curves, and compact Hill parameters are retained alongside Hill(x) rows.
No CSV contains qualitative “spend more/less” labels.

Mixed-family exports include `Channel_Type` or `Component_Type` so reporting
does not infer economic semantics from a display label.

The notebook intentionally exposes each stage for debugging:

- After the R-hat / ESS gate, it overlays prior vs posterior for ROI or
  contribution, Hill `ec`, and adstock `alpha`. Shift and tighter mass usually
  mean the data informed the estimate; overlap means a weak channel or a tight
  prior.

```python
input_data = load_meridian_input_data(df, config)
mmm = train_meridian_model(input_data, config)
diagnostics = validate_convergence(
    mmm,
    max_rhat=config.max_rhat,
    min_ess=config.min_ess,
)
decomposition = extract_historical_kpi_decomposition(mmm, config)
mroi = extract_channel_mroi(mmm)
response_curves = extract_saturation_response_curves(
    mmm,
    config.spend_multipliers,
)
```

The CLI still uses the one-call pipeline because automation does not need to
inspect intermediate objects.

## Project layout

- `mmm_saturation/config.py`: `DataSchema` / `PipelineConfig` (analysis knobs)
- `mmm_saturation/priors.py`: treatment/control beliefs → `PriorDistribution`
- `mmm_saturation/data_loader.py`: validation and Meridian ingestion
- `mmm_saturation/channel_types.py`: canonical output family labels
- `mmm_saturation/model.py`: model specification and sampling
- `mmm_saturation/device.py`: TensorFlow GPU/CPU detection before MCMC
- `mmm_saturation/diagnostics.py`: R-hat and ESS delivery gate; prior vs posterior overlays
- `mmm_saturation/decomposition.py`: historical baseline/channel contribution
- `mmm_saturation/mroi.py`: channel next-dollar efficiency at historical spend
- `mmm_saturation/optimization.py`: optional `BudgetOptimizer` (fixed or flexible)
- `mmm_saturation/media_summary.py`: period, adstock, Hill, and histogram tables
- `mmm_saturation/saturation.py`: response-curve and Hill exports
- `mmm_saturation/pipeline.py`: orchestration
- `notebooks/run_saturation_curves.ipynb`: configuration and export workflow
- `run_pipeline.py`: CLI entry point

## Meridian references

- [Run the model](https://developers.google.com/meridian/docs/user-guide/run-model)
- [Set knots](https://developers.google.com/meridian/docs/advanced-modeling/setting-knots)
- [Plot media visualizations](https://developers.google.com/meridian/docs/user-guide/plot-media-visualizations)
- [Budget optimization scenarios](https://developers.google.com/meridian/docs/user-guide/budget-optimization-scenarios)
- [Plot optimization visualizations](https://developers.google.com/meridian/docs/user-guide/plot-optimization-visualizations)
- [Interpret response curves](https://developers.google.com/meridian/docs/advanced-modeling/interpret-visualizations)
- [Model debugging](https://developers.google.com/meridian/docs/advanced-modeling/model-debugging)

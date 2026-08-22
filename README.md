# Meridian MMM Client Template

Standardized consultancy template for turning cleaned client marketing data into
Google Meridian historical contribution decompositions, channel mROI, and
spend-response curves.

**Per client, customize only `DataSchema` / `PipelineConfig`** (columns, KPI,
controls, priors) and point at their CSV. Analysis code in `mmm_saturation/`
stays unchanged. The default schema covers Google Ads and Meta BM and extends to
TikTok, Lazada, Tokopedia, or other paid channels the same way.

## What it does

1. Validates a complete weekly `geo x date` client panel.
2. Loads it with Meridian's `DataFrameDataLoader`.
3. Samples the prior and posterior using Meridian's NUTS implementation.
4. Blocks export unless every posterior parameter has R-hat `< 1.1` and bulk
   and tail ESS `> 400`.
5. Exports baseline/channel contribution over time.
6. Exports channel mROI at historical spend.
7. Exports spend-response curves, Hill parameters, and diagnostics.
8. Produces normalized CSV tables for a Tableau dashboard connector.

Historical decomposition estimates how expected KPI is split between Meridian's
baseline and each configured channel. It is a historical attribution view from
the fitted posterior, not a separate model.

Response curves estimate the incremental KPI associated with proportional
changes to each channel's historical spend pattern. Values far outside the
observed media range are extrapolations and should not be treated as equally
reliable evidence.

mROI is next-dollar efficiency: expected incremental KPI from a small spend
increase at the channel's historical spend level. It differs from average ROI
and CPA (average cost per KPI); a much lower mROI than average ROI is evidence
that a channel is saturating. For `kpi_type="non_revenue"`, mROI is KPI units
per currency unit spent, not revenue ROI.

The curve alone does not produce a defensible yes/no budget recommendation.
That decision also needs the client's KPI value, target CPA, or minimum mROAS.
Do not label a channel "spend more" until that business threshold is mapped.

## Setup

Python 3.11 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

CPU-only is the default and is what native Windows uses. GPU MCMC needs Linux
or WSL2; see **GPU setup** below.

## GPU setup

Meridian MCMC uses TensorFlow. A GPU is used automatically **only if TensorFlow
can see it**. There is no extra switch inside Meridian itself.

**This Windows machine (investigation, Aug 2026):**

- `nvidia-smi` sees `NVIDIA GeForce RTX 3050` (driver 577.02, CUDA 12.9)
- Project venv: TensorFlow **2.20.0**, Meridian **1.7.0**
- `tf.test.is_built_with_cuda()` is **False**
- `tf.config.list_physical_devices("GPU")` is **empty**

That is expected. Official TensorFlow CUDA wheels for native Windows stopped
after TF 2.10. Meridian 1.7 needs a current TF, so **native Windows cannot run
Meridian MCMC on the 3050**. Do not install `google-meridian[and-cuda]` into
the Windows `.venv`; that extra is a Linux CUDA build.

**Viable path: WSL2 Ubuntu (recommended for the 3050)**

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

The 3050 laptop SKU has 6 GB VRAM. Meridian was tested on larger GPUs; enable
memory growth (the device helper does this) and drop `n_chains` / `n_keep` if
you hit OOM.

## Run

Open `notebooks/run_saturation_curves.ipynb` for the interactive workflow
(config → data check → train → validate → export). Edit the **Config** cell per
client. Or run the CLI for batch automation:

```powershell
python run_pipeline.py --mock
python run_pipeline.py --input data/input/client_data.csv
```

`--mock` synthesizes a mid-market SEA online-retailer panel: Jakarta plus
secondary cities, Google Ads always-on search/shopping, flighted Meta BM,
promo spikes around Ramadan and 9.9–12.12 events, and a single orders KPI.

Meridian does not currently expose iteration-level progress from
`sample_posterior()`. The pipeline reports each phase and prints elapsed
sampling time every 30 seconds. Change this with
`--progress-interval SECONDS`; use `0` to disable the heartbeat.

## Input schema

The default schema expects:

- `date`: ISO week date
- `geo`: region identifier
- `kpi_conversions`: target KPI (`kpi_type` defaults to `non_revenue`)
- `population`: required for multi-geo data; inferred when absent
- `google_ads_impressions` and `google_ads_spend`
- `meta_bm_impressions` and `meta_bm_spend`
- `control_discount_rate` and `control_seasonality_index`

Negative media/spend, incomplete panels, duplicate geo-date rows, zero-spend
channels, and zero-variance media are rejected before fitting.

## Customize per client

Pass a custom `DataSchema` and optional prior/model knobs; the rest of the
pipeline stays unchanged:

```python
from mmm_saturation import (
    ChannelMediaPrior,
    ControlPrior,
    DataSchema,
    MediaChannel,
    PipelineConfig,
    PriorBelief,
    build_media_priors,
)

schema = DataSchema(
    kpi="orders",
    kpi_type="non_revenue",  # or "revenue"
    channels=(
        MediaChannel("Google Ads", "google_impressions", "google_spend"),
        MediaChannel("Meta", "meta_impressions", "meta_spend"),
        MediaChannel("TikTok", "tiktok_impressions", "tiktok_spend"),
        MediaChannel("Lazada", "lazada_clicks", "lazada_spend"),
        MediaChannel("Tokopedia", "tokopedia_clicks", "tokopedia_spend"),
    ),
    controls=("promotion", "price_index"),
)
prior = build_media_priors(
    schema,
    channels=[
        ChannelMediaPrior(
            "Google Ads",
            roi=PriorBelief(mean=1.2, sd=0.3),
            adstock_alpha=PriorBelief(mean=0.25, sd=0.08),
            ec=PriorBelief(low=0.7, high=1.3),
        ),
        ChannelMediaPrior(
            "Meta",
            roi=PriorBelief(low=0.8, high=1.5),
            adstock_alpha=PriorBelief(mean=0.55, sd=0.10),
            ec=PriorBelief(mean=0.4, sd=0.1),
            slope=PriorBelief(mean=1.3, sd=0.2),
        ),
    ],
    controls=[
        ControlPrior(
            "promotion",
            mean=1.0,
            sd=2.0,
            geo_sd=0.5,
        ),
    ],
)
config = PipelineConfig(
    schema=schema,
    media_prior_type="roi",
    prior=prior,
)
```

Keep each channel's media metric consistent over time. Impressions and clicks
can both be modeled, but do not silently mix units within a channel.

## Priors per client

Priors are beliefs, not truth. Customize them only from lift tests, previous
models, or defensible domain knowledge; otherwise leave `prior=None` and use
Meridian defaults. `build_media_priors()` is the client-friendly entry point
for all of the channel and control settings below.

- **ROI (`roi_m`)**: expected incremental KPI or revenue per spend. Positive
  mean/sd or low/high range; ranges contain 95% prior mass.
- **Memory/carryover (`adstock_alpha` → `alpha_m`)**: higher values mean media
  persists longer.
  Mean/sd maps to a Beta prior; low/high defines a Uniform prior inside `(0, 1)`.
- **Saturation knee (`ec` → `ec_m`)**: half-saturation point. Lower values imply
  earlier saturation.
  Positive mean/sd or a 95%-mass low/high range.
- **Saturation shape (`slope` → `slope_m`)**: curve steepness around the knee.
  Use positive mean/sd or a 95%-mass low/high range.
- **Controls**: `mean` and `sd` describe the average control effect and its
  uncertainty on Meridian's model scale. Optional `geo_sd` sets `xi_c`, the
  amount that the control coefficient can vary across geos.

Meridian still estimates geo-specific media effects (`beta_gm`) and baseline
geo effects (`tau_g`) through its hierarchy. Do not provide manual values for
each geo; this helper intentionally accepts channel-level beliefs plus optional
control `geo_sd`, not geo-by-geo parameter arrays.

Names must match `DataSchema.channels` and `DataSchema.controls`. Omitted
parameters keep Meridian defaults. For backward compatibility, ROI-only code
still works:

```python
from mmm_saturation import ChannelRoiPrior, build_roi_prior

prior = build_roi_prior(
    schema,
    [
        ChannelRoiPrior("Google Ads", mean=1.2, sd=0.3),
        ChannelRoiPrior("Meta", low=0.8, high=1.5),
    ],
)
```

`build_media_priors()` only configures ROI media effects. If ROI beliefs are
provided with another `media_prior_type`, it raises `PriorConfigError`.

**Non-revenue KPI (`kpi_type="non_revenue"`, no `revenue_per_kpi`):** if you
do **not** pass a custom ROI prior, Meridian ignores default `roi_m` and uses
a total paid-media contribution prior (`p_mean≈0.4`, `p_sd=0.2`). Custom ROI
priors from `build_roi_prior()` override that. Use contribution priors instead
when the belief is share-of-KPI ("paid media is ~15% of orders"): set
`media_prior_type="contribution"` and pass a raw
`PriorDistribution(contribution_m=...)`.

Advanced overrides: pass any Meridian `PriorDistribution` as `config.prior`.
See [treatment prior types](https://developers.google.com/meridian/docs/advanced-modeling/how-to-choose-treatment-prior-types)
and [unknown-revenue KPI](https://developers.google.com/meridian/docs/advanced-modeling/unknown-revenue-kpi-custom#set-total-paid-media-contribution-prior).

## Outputs

Tableau-ready files are written to `data/output/` and ignored by Git:

- `saturation_response_curves.csv`
- `historical_kpi_decomposition.csv`
- `channel_mroi.csv`
- `hill_posterior_parameters.csv`
- `model_diagnostics.csv`

The notebook intentionally exposes each stage for client-specific debugging:

```python
input_data = load_meridian_input_data(df, config)
mmm = train_meridian_model(input_data, config)
diagnostics = validate_convergence(
    mmm,
    max_rhat=config.max_rhat,
    min_ess=config.min_ess,
)
decomposition = extract_historical_kpi_decomposition(mmm)
mroi = extract_channel_mroi(mmm)
response_curves = extract_saturation_response_curves(
    mmm,
    config.spend_multipliers,
)
```

The CLI still uses the one-call pipeline because automation does not need to
inspect intermediate objects.

## Project layout

- `mmm_saturation/config.py`: `DataSchema` / `PipelineConfig` (client knobs)
- `mmm_saturation/priors.py`: client media/control beliefs → `PriorDistribution`
- `mmm_saturation/data_loader.py`: client validation and Meridian ingestion
- `mmm_saturation/model.py`: model specification and sampling
- `mmm_saturation/device.py`: TensorFlow GPU/CPU detection before MCMC
- `mmm_saturation/diagnostics.py`: R-hat and ESS delivery gate
- `mmm_saturation/decomposition.py`: historical baseline/channel contribution
- `mmm_saturation/mroi.py`: channel next-dollar efficiency at historical spend
- `mmm_saturation/saturation.py`: response-curve and Hill exports
- `mmm_saturation/pipeline.py`: orchestration
- `notebooks/run_saturation_curves.ipynb`: client configuration and export workflow
- `run_pipeline.py`: CLI entry point

## Meridian references

- [Run the model](https://developers.google.com/meridian/docs/user-guide/run-model)
- [Interpret response curves](https://developers.google.com/meridian/docs/advanced-modeling/interpret-visualizations)
- [Model debugging](https://developers.google.com/meridian/docs/advanced-modeling/model-debugging)

# Collab_Late_Trajectory_Prediction
CoLTP framework - Collaborative Multi-Agent Trajectory Prediction with Late Fusion

### Current workspace navigation

- Production inference and fusion: `main.py`, `intelligent_vehicles/`, and `evaluation/`.
- Production certificate fitting and lookup: `calibration/`.
- Saved runtime configurations: `data/configs/`.
- Certificate storage and registry: [`data/CERTIFICATES.txt`](data/CERTIFICATES.txt).
- Saved evaluation and calibration detections: [`data/DETECTIONS.txt`](data/DETECTIONS.txt).
- Held-out calibration datasets: [`data/CALIBRATION.txt`](data/CALIBRATION.txt).

### Dataset preprocessing

```bash
python -m data.preprocess.preprocess_OPV2V /path/to/OPV2V
python -m data.preprocess.preprocess_DeepAccident /path/to/DeepAccident
```

Both preprocessors write world states in the shared `waymo_v1` convention
with positions in metres, headings in radians and velocities in m/s. Both reflect
the native world Y axis. LiDAR files and sensor-local axes stay native.
DeepAccident recovers the released object velocity convention and reads ego
world velocity from the label header. Numeric frame gaps are retained in
DeepAccident.

Reconversion invalidates derived `tmp/vehicle_*.pkl` files so initialization
rebuilds them from the updated dataset.

Trajectory predictors are trained externally. COLTP consumes pretrained predictors for inference.

### Run a saved configuration

Run production inference directly from the repository root. Put TrajZoo's
sibling `trajzoo-code` directory on `PYTHONPATH` and select the saved YAML config:

```bash
export PYTHONPATH="../TrajZoo/trajzoo-code${PYTHONPATH:+:$PYTHONPATH}"
python main.py --config data/configs/OPV2V/experiments/gt_controls_v1_10_20/gt_risk.yaml --output-dir outputs/gt_risk
```

Each YAML specifies the dataset split, ego vehicle, predictor assignments,
checkpoints, risk inputs and certificate paths. Dataset files, saved detections
and the corresponding checkpoints must exist at those paths. OPV2V test scenes
use the configured vehicle slots when available.

The production evaluator saves `metrics.json` and runtime measurements under
`--output-dir`. It reports forecast changes for all matched ego-local forecasts,
accepted outputs and fallback outputs. Category S has no ego-only counterpart.
Production creates the output directory when a new run starts.

### Replay a prediction run in 2D

Add `--save-replay` to a `main.py` command to record each prediction cycle
without opening a viewer. The output directory gains a `replay/` folder with
one compressed JSON Lines file per scenario. Each line includes the original
ego forecast, aligned peer forecasts, fused outputs where available, tracked
histories, ground truth, matching labels and Category L decisions. The
zero-based `cycle_index` identifies the data row in the ego runtime CSV
across scenarios. The `frame_index` starts at zero within each scenario.
Recording occurs after the timed prediction and fusion stages. LiDAR display
uses the saved scan path and requires access to the original scans.

Use the same Python environment and TrajZoo path as for inference. For the
mixed-horizon OPV2V runs, open the viewer or export a single frame with
these commands.

```bash
log=outputs/opv2v_mixed_horizon_lstm_v1/config_01/replay/2021_08_18_19_48_05.jsonl.gz
python -m visualization.replay "$log"
python -m visualization.replay "$log" --frame 11
```

The second command saves PNG, PDF, SVG and view metadata under
`visualizations/<scenario>/<timestamp_ms>/` in the run directory.

### Excluded dataset

We excluded V2V4Real from our COLTP evaluation because our audit identified
temporal annotation jitter and inconsistent cross-vehicle trajectory references
in the inspected recordings. One vehicle annotation jumps 0.61 m between
consecutive labels nominally 0.1 s apart; its annotated trajectory accumulates
2.37 m of movement despite only 0.11 m net displacement. For another matched
vehicle, annotations transformed using the supplied poses disagree by a median
0.54 m, reaching 0.95 m. Matching frame indices do not establish exact sensor
synchronization, and the contributions of localization, timing and object
annotation errors remain unresolved. Our repair pilot did not establish
reliable corrected ground truth. These uncertainties would confound comparisons
of prediction accuracy and uncertainty calibration, motivating exclusion from
these experiments.

V2V4Real preprocessing, configurations and local model/data copies have been
removed from the active project.

### Calibration certificates

`calibration/motion_cov_certificate.py` implements the single
`motion_covariance` certificate method, including motion classification, input
validation and whole-trajectory bootstrap resampling.
`calibration/data/load_calibration_set.py` reads the calibration set.
`calibration/create_certificate.py` fits certificates on the original histories.
Runtime lookup lives in `calibration/lookup.py`. The sibling repository
[`uncertainty_Callibration`](../uncertainty_Callibration/README.md) owns Gaussian
history fitting, parameters, certificates and associated evaluation configs.
It uses the same estimator and predictor adapters. CoLTP can fit clean
certificates and run the standard experiments independently.

Put TrajZoo's `trajzoo-code` on `PYTHONPATH`. Calibration archives and checkpoints
must use the shared Waymo coordinate convention. Observation length, future
horizon and sampling rate come from their metadata; the same commands apply to
OPV2V and DeepAccident.

Clean certificates are stored with their datasets. See [`data/CERTIFICATES.txt`](data/CERTIFICATES.txt)
for the shared registry and absolute paths. In the fitting examples, replace
`DATASET` and `MODEL` with the selected dataset and predictor, and use `20_30/`
for the twenty-observed/thirty-forecast setting. Existing artifacts are never overwritten.

Fit the motion/covariance certificate (the default method, with 10 trace-quantile
bins by default). `--covariance-source model` is the default and uses the
predictor's reported covariance.

```bash
python -m calibration.create_certificate fit --method motion_covariance --cov-bins 10 --checkpoint /path/to/best.pth --dataset /path/to/heldout.pkl --device cpu --output /media/nadya/86bf701c-9a26-47cf-89c1-3a952cb40cc1/coltp_datasets/DATASET/certificates/10_20/model/clean/MODEL.json
```

`calibration/gt_cov_certificate.py` supplies the alternative GT-derived
covariance source. For each predicted point and its matching native-step GT
future, it constructs
$\Sigma^{GT}=(\|\hat y-y^{GT}\|^2/2+10^{-6})I_2$ and passes these matrices to
the same motion/covariance estimator. Predicted positions remain unchanged.
This is a realised-error covariance proxy, rather than evidence of conditional
covariance calibration.

Fit that source into a separate output file:

```bash
python -m calibration.create_certificate fit --covariance-source gt --checkpoint /path/to/best.pth --dataset /path/to/heldout.pkl --device cpu --output /media/nadya/86bf701c-9a26-47cf-89c1-3a952cb40cc1/coltp_datasets/DATASET/certificates/10_20/gt/clean/MODEL.json
```

The saved artifact records the covariance source and GT proxy definition and
epsilon, alongside checkpoint and calibration provenance. Fitting refuses to
overwrite an existing output.

Each vehicle selects `predictor.risk_input: model_cov`, `gt_cov` or `gt_risk`.
GT-cov computes the matching native-step proxy before alignment and certificate
lookup. GT-risk bypasses certificate lookup and supplies exact squared-error
bounds at the receiver after alignment.

Fitting uses 2,000 whole-trajectory bootstrap draws, seed 42, and the
95th percentile spectral-norm deviation of the raw, uncentred error moment.
Motion and covariance grouping stores direct lower/upper risks in m². The
forecast covariance trace selects the frozen bin. Each group needs 100
valid calibration forecasts; sparse covariance bins use their parent
motion/horizon risk. Duplicate quantile boundaries are removed. These are
approximate group-moment estimates; their conditional transfer to selected
deployment forecasts remains an assumption.

Each vehicle loads its own certificate using `predictor.calibration_certificate`
and transmits lower and upper error bounds at each forecast step.
Category L uses linear fusion with a single coverage threshold.

```yaml
category_l:
  alignment:
    align: true
  fusion:
    min_coverage_ratio: 0.85
```

A peer must provide usable aligned positions, covariances and error bounds
continuously from the first ego forecast step. `min_coverage_ratio` is the
required fraction of the ego horizon and must lie in $(0,1]$. The default
of 0.85 requires at least 17 of 20 steps or 26 of 30 steps.

Let $A_T$ contain ego and all eligible peers, and let $T$ be their common
forecast prefix. Each source receives one weight proportional to the inverse
of its mean upper error bound over $T$. If one or more means are zero,
those sources share the full weight equally. The gate accepts the fused
prefix when

$$
U_{\rm fused}=\frac{1}{|T|}\sum_{t\in T}
\left(\sum_{r\in A_T}\alpha_r\sqrt{U_r(t)}\right)^2
<\frac{1}{|T|}\sum_{t\in T}L_{\rm ego}(t).
$$

The gate rejects equality within numerical tolerance. If no peer qualifies
or the gate rejects the full set, the ego forecast is retained. After
acceptance, any remaining steps use constant velocity estimated from the
last three fused positions (two if only two are available). The error bound
covers the fused prefix only. Extrapolated positions have no calibrated
covariance.

For example, if three peers cover the first 20, 18 and 8 steps of a
20-step ego forecast, the first two qualify. Fusion considers their first
18 steps together. On acceptance, constant velocity supplies the final
two steps.

Cauchy–Schwarz bounds the cross-error terms and allows arbitrary dependence
between source errors. The expected MSE comparison assumes the conditional
error bounds remain valid after alignment and weighting. Empirical
calibration alone cannot guarantee improvement for every realised trajectory.

Category S retains its own `fusion.type` setting (`gp` or `gp_vector`).
The vector GP processes nodes sequentially with one CPU thread.
The predictor controls `gt_cov` and `gt_risk` use linear Category L fusion.

`--device` selects CPU or a CUDA device; `--batch-size` limits track inference
batches. Scene models preserve their complete scene context. Fitting saves the
certificate and its input provenance without requiring prediction-cache files.

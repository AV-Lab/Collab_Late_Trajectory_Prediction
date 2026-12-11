# Collab_Late_Trajectory_Prediction
CoLTP framework - Collaborative Multi-Agent Trajectory Prediction with Late Fusion

### Current workspace navigation

- Production inference and fusion: `main.py`, `intelligent_vehicles/`, and `evaluation/`.
- Production certificate fitting and lookup: `calibration/`.
- Saved runtime configurations: `data/configs/`.
- Certificate storage beside the datasets: [`data/CERTIFICATES.txt`](data/CERTIFICATES.txt).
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
`calibration/data/` contains calibration-set loading and Gaussian history-error
parameter fitting/sampling. `calibration/create_certificate.py` runs predictor
inference and coordinates fitting; runtime lookup lives in `calibration/lookup.py`. See
[`calibration/README.txt`](calibration/README.txt) for the file responsibilities.

Put TrajZoo's `trajzoo-code` on `PYTHONPATH`. Calibration archives and checkpoints
must use the shared Waymo coordinate convention. Observation length, future
horizon and sampling rate come from their metadata; the same commands apply to
OPV2V and DeepAccident.

Certificates are stored with their datasets. See [`data/CERTIFICATES.txt`](data/CERTIFICATES.txt)
for the shared registry and absolute paths. In the fitting examples, replace
`DATASET` and `MODEL` with the selected dataset and predictor, and use `20_30/`
for the twenty-observed/thirty-forecast setting. Existing artifacts are never overwritten.

Fit the motion/covariance certificate (the default method, with 10 trace-quantile
bins by default). `--covariance-source model` is the default and uses the
predictor's reported covariance; `--histories clean` is also the default:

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
python -m calibration.create_certificate fit --covariance-source gt --histories clean --checkpoint /path/to/best.pth --dataset /path/to/heldout.pkl --device cpu --output /media/nadya/86bf701c-9a26-47cf-89c1-3a952cb40cc1/coltp_datasets/DATASET/certificates/10_20/gt/clean/MODEL.json
```

The saved artifact records the covariance source and GT proxy definition and
epsilon, alongside checkpoint and calibration provenance. Fitting refuses to
overwrite an existing output. `--covariance-source model|gt` and
`--histories clean|gaussian` are independent choices; GT-cov fitting can also use
Gaussian-corrupted input histories with the noise parameters below.

Each vehicle selects `predictor.risk_input: model_cov`, `gt_cov` or `gt_risk`.
GT-cov computes the matching native-step proxy before alignment and certificate
lookup. GT-risk bypasses certificate lookup and supplies exact squared-error
bounds at the receiver after alignment.

For Gaussian-corrupted input histories, first measure paired clean/tracked histories from
held-out physical scenes for that dataset and detector/tracker setup. Each
paired frame contains `contexts.clean`, `contexts.tracked`, and current
tracked-to-clean identity `matches`; future GT is not needed for this step.
The accompanying `history.json` declares the history grid, calibration split,
source identity and detector/tracker settings. The collector also accepts the
existing matched-history captures.

```bash
python -m calibration.data.gaussian --histories /path/to/paired_histories --output data/noise/DATASET/10_20/noise_parameters.json
python -m calibration.create_certificate fit --method motion_covariance --histories gaussian --noise-model data/noise/DATASET/10_20/noise_parameters.json --checkpoint /path/to/best.pth --dataset /path/to/heldout.pkl --device cpu --output /media/nadya/86bf701c-9a26-47cf-89c1-3a952cb40cc1/coltp_datasets/DATASET/certificates/10_20/model/gaussian/MODEL.json
```

Replace `DATASET` with `OPV2V` or `DeepAccident`. Use `10_20/` for ten
observed steps and `20_30/` for twenty observed steps. Saved Gaussian profiles
are stored under `data/noise/<dataset>/<setting>/`.

Noise parameters retain category/observed-length frequencies, measured bias and
full temporal XY covariance. Sampling changes observed XY, including the current
point, while retaining clean scene membership and GT futures. One joint draw is
used per agent/window. Short histories remain short; motion fitting excludes
windows without a motion tag. Both input-history conditions use COLTP's runtime
predictor adapters. Gaussian parameter-fitting uncertainty is outside
the certificate bootstrap.

Fitting uses 2,000 whole-trajectory bootstrap draws, seed 42, and the
95th percentile spectral-norm deviation of the raw, uncentred error moment.
Motion and covariance grouping stores direct lower/upper risks in m². The
forecast covariance trace selects the frozen bin. Each group needs 100
valid calibration forecasts; sparse covariance bins use their parent
motion/horizon risk. Duplicate quantile boundaries are removed. These are
approximate group-moment estimates; their conditional transfer to selected
deployment forecasts remains an assumption.

Each vehicle loads its own certificate using `predictor.calibration_certificate`
and transmits selected per-step lower/upper risks. The certificate uses
`category_l.fusion.type: linear_fusion`: one inverse-upper-risk weight per
source and availability interval. For interval timestamps $T$, the cross-error
bound and gate are

$$
U_{\rm fused}=\frac{1}{|T|}\sum_{t\in T}
\left(\sum_r\alpha_r\sqrt{U_r(t)}\right)^2
<\texttt{gate\_ratio}\,\frac{1}{|T|}\sum_{t\in T}L_{\rm ego}(t).
$$

Cauchy–Schwarz bounds the cross-error terms and allows arbitrary dependence
between source errors. The expected squared-error comparison requires valid
conditional upper/lower risks on the selected forecasts and transfer through
alignment; approximate calibration does not establish these assumptions or a
guarantee for every realised trajectory. Receivers consume transmitted risks;
they do not load peers' certificates.

Category S `gp_vector` fusion processes nodes sequentially with one CPU thread.

`--device` selects CPU or a CUDA device; `--batch-size` limits track inference
batches. Scene models preserve their complete scene context. Fitting saves the
certificate and its input provenance without requiring prediction-cache files.

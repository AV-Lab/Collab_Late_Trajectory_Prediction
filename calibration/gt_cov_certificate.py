"""Fit the existing motion certificate using a GT-derived covariance proxy.

Predicted means stay unchanged. At each matching native forecast/GT step, the
squared Euclidean error determines an isotropic covariance. The trace selects
fit-only bins; raw error moments, bootstrap radii and L/U calculations use the
same estimator as model-covariance fitting. This is an oracle error-scale
signal, not an estimate of conditional covariance from repeated outcomes.
"""

import numpy as np

from .motion_cov_certificate import (
    BOOTSTRAP_DRAWS, CONFIDENCE, DEFAULT_COV_BINS, MIN_VALID_ROWS, SEED,
    estimate_motion_covariance_profiles,
)


GT_COV_EPSILON = 1e-6
GT_COV_FORMULA = "(squared_native_error / 2 + epsilon) * I2"


def compute_gt_covariances(means, targets, *, epsilon=GT_COV_EPSILON):
    """Return (..., 2, 2) proxies from equally shaped (..., 2) XY arrays.

The diagonal is ``||mean - target||² / 2 + epsilon`` and the off-diagonal
entries are zero. Inputs are not modified. Nonfinite points propagate to the
proxy so the certificate estimator can report its ordinary point exclusions.
The positive epsilon keeps zero-error points positive definite.
    """
    means = np.asarray(means, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if means.ndim < 1 or means.shape[-1] != 2 or targets.shape != means.shape:
        raise ValueError("means and targets must have the same shape ending in two XY coordinates.")
    if isinstance(epsilon, (bool, np.bool_)) or not np.isscalar(epsilon):
        raise ValueError("epsilon must be finite and positive.")
    try:
        epsilon = float(epsilon)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("epsilon must be finite and positive.") from error
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")
    with np.errstate(over="ignore", invalid="ignore"):
        error = means - targets
        scale = np.sum(error * error, axis=-1) / 2. + epsilon
    covariances = np.zeros(means.shape[:-1] + (2, 2), dtype=np.float64)
    covariances[..., 0, 0] = scale
    covariances[..., 1, 1] = scale
    return covariances


def fit_gt_cov_certificate(
        means, targets, categories, motion_tags, sample_fps, *,
        cov_bins=DEFAULT_COV_BINS, draws=BOOTSTRAP_DRAWS, seed=SEED,
        min_rows=MIN_VALID_ROWS, confidence=CONFIDENCE, epsilon=GT_COV_EPSILON):
    """Return (profiles, exclusions) using GT-proxy bins and the existing fitter.

Reported predictor covariance is not an input and cannot affect these bins or
their eligibility. Means, targets and motion tags retain their native pairing.
    """
    covariances = compute_gt_covariances(means, targets, epsilon=epsilon)
    return estimate_motion_covariance_profiles(
        means, targets, covariances, categories, motion_tags, sample_fps,
        cov_bins=cov_bins, draws=draws, seed=seed, min_rows=min_rows,
        confidence=confidence)

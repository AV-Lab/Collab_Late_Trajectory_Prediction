"""Fit motion/covariance certificates and define their motion classification.

Fit-only quantiles define each category/motion/horizon's covariance-trace bins.
Whole-trajectory bootstrap draws are shared across parents, bins and horizons
within a category. Sparse bins use their parent motion/horizon risk at lookup.
The sparse fallback is a parent-population estimate, not a conditional-bin guarantee.

Runtime consumers use the motion definitions and classifier without loading
SciPy; sparse-matrix support is imported only when fitting a certificate.
"""

import math

import numpy as np


BOOTSTRAP_DRAWS = 2000


BOOTSTRAP_BATCH_SIZE = 50


MIN_VALID_ROWS = 100


SEED = 42


CONFIDENCE = 0.95


SYMMETRY_ATOL = 1e-12


SYMMETRY_RTOL = 1e-10


EXCLUSION_REASONS = (
    "nonfinite_mean",
    "nonfinite_target",
    "nonfinite_covariance",
    "asymmetric_covariance",
    "non_positive_definite_covariance",
    "nonfinite_normalized_error",
)


def _validate_dataset(means, targets, covariances, categories, sample_fps):
    means = np.asarray(means, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    covariances = np.asarray(covariances, dtype=np.float64)
    categories = np.asarray(categories, dtype=object)
    if means.ndim != 3 or means.shape[-1] != 2:
        raise ValueError("means must have shape (N, T, 2).")
    if means.shape[0] == 0 or means.shape[1] == 0:
        raise ValueError("At least one trajectory and future step are required.")
    if targets.shape != means.shape:
        raise ValueError("targets must have the same shape as means.")
    if covariances.shape != means.shape + (2,):
        raise ValueError("covariances must have shape (N, T, 2, 2).")
    if categories.ndim != 1 or len(categories) != len(means):
        raise ValueError("categories must contain one category per trajectory.")
    if any(not isinstance(category, str) or not category.strip() for category in categories):
        raise ValueError("Every category must be a nonempty string.")
    if isinstance(sample_fps, (bool, np.bool_)):
        raise ValueError("sample_fps must be finite and positive.")
    sample_fps = float(sample_fps)
    if not np.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps must be finite and positive.")
    return means, targets, covariances, categories, sample_fps


def _whiten_point(mean, target, covariance):
    """Return (error, normalized error, symmetrized, exclusion reason)."""
    for value, reason in (
        (mean, "nonfinite_mean"),
        (target, "nonfinite_target"),
        (covariance, "nonfinite_covariance"),
    ):
        if not np.isfinite(value).all():
            return None, None, False, reason
    tolerance = SYMMETRY_ATOL + SYMMETRY_RTOL * np.abs(covariance).max()
    with np.errstate(over="ignore", invalid="ignore"):
        asymmetry = np.abs(covariance - covariance.T).max()
    if asymmetry > tolerance:
        return None, None, False, "asymmetric_covariance"
    symmetrized = not np.array_equal(covariance, covariance.T)
    covariance = 0.5 * covariance + 0.5 * covariance.T
    try:
        cholesky = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return None, None, False, "non_positive_definite_covariance"
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        error = mean - target
        try:
            normalized = np.linalg.solve(cholesky, error)
        except np.linalg.LinAlgError:
            return None, None, False, "nonfinite_normalized_error"
    if not np.isfinite(error).all() or not np.isfinite(normalized).all():
        return None, None, False, "nonfinite_normalized_error"
    return error, normalized, symmetrized, None


def _valid_category_points(means, targets, covariances):
    """Retain the production estimator's exclusion policy without centering errors."""
    errors = np.zeros_like(means)
    valid = np.zeros(means.shape[:2], dtype=bool)
    traces = np.zeros(means.shape[:2])
    exclusions = dict.fromkeys(EXCLUSION_REASONS, 0)
    for row in range(len(means)):
        for step in range(means.shape[1]):
            error, _, _, reason = _whiten_point(means[row, step], targets[row, step],
                                               covariances[row, step])
            if reason is not None:
                exclusions[reason] += 1
                continue
            errors[row, step] = error
            traces[row, step] = np.trace(covariances[row, step])
            valid[row, step] = True
    return errors, traces, valid, exclusions


def _bootstrap_items(usable, design, rng, draws, confidence):
    """Resample all group/horizon sums using the same whole-trajectory draw."""
    if not usable:
        return
    moments = np.array([item["M_hat"] for item in usable])
    deviations = np.empty((draws, len(usable)))
    count = design.shape[0]
    probabilities = np.full(count, 1.0 / count)
    for start in range(0, draws, BOOTSTRAP_BATCH_SIZE):
        stop = min(start + BOOTSTRAP_BATCH_SIZE, draws)
        weights = rng.multinomial(count, probabilities, size=stop - start).astype(float)
        totals = (weights @ design).reshape(stop - start, len(usable), 4)
        if np.any(totals[..., 0] == 0):
            raise ValueError("A bootstrap resample has an empty usable group; no certificate was saved.")
        values = totals[..., 1:] / totals[..., :1]
        matrices = np.empty(values.shape[:-1] + (2, 2))
        matrices[..., 0, 0], matrices[..., 0, 1] = values[..., 0], values[..., 1]
        matrices[..., 1, 0], matrices[..., 1, 1] = values[..., 1], values[..., 2]
        deviations[start:stop] = np.abs(np.linalg.eigvalsh(matrices - moments)).max(axis=-1)
    for index, item in enumerate(usable):
        item["radius"] = float(np.quantile(deviations[:, index], confidence))
        item["status"] = "approximate_group_moment"


def _validate_bootstrap_settings(draws, seed, min_rows, confidence):
    for name, value in (("draws", draws), ("seed", seed), ("min_rows", min_rows)):
        minimum = 0 if name == "seed" else 1
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if isinstance(confidence, bool) or not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")


MOTION_TAGS = (
    "stationary", "straight", "turn_left_mild", "turn_left_sharp",
    "turn_right_mild", "turn_right_sharp", "u_turn", "merge_left", "merge_right",
)


MOTION_DEFINITION = {
    "version": 1,
    "tags": list(MOTION_TAGS),
    "coordinate_convention": "waymo_v1",
    "input_policy": "last_obs_len_history_including_current_plus_original_prediction",
    "heading_policy": "first_and_last_displacement_at_least_0.1m",
    "thresholds": {
        "stationary_min_displacement": 2.0,
        "straight_max_turn_deg": 20.0,
        "mild_max_turn_deg": 60.0,
        "uturn_min_turn_deg": 150.0,
        "merge_min_lateral_offset": 2.0,
        "min_points": 3,
        "heading_epsilon_meters": 0.1,
    },
}


def classify_motion(history, prediction, obs_len):
    """Return one native-forecast tag, or None for incomplete/invalid inputs."""
    if (isinstance(obs_len, (bool, np.bool_))
            or not isinstance(obs_len, (int, np.integer)) or obs_len < 2):
        return None
    try:
        history = np.asarray(history, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        if (history.ndim != 2 or history.shape[1] < 2 or len(history) < obs_len
                or prediction.ndim != 2 or prediction.shape[1] < 2 or not len(prediction)):
            return None
        points = np.concatenate((history[-obs_len:, :2], prediction[:, :2]))
        if not np.isfinite(points).all():
            return None
        with np.errstate(over="raise", invalid="raise"):
            initial = points[1:] - points[0]
            final = points[-1] - points[-2::-1]
            displacement = points[-1] - points[0]
            if math.hypot(*displacement) < 2.0:
                return "stationary"
            headings = []
            for differences in (initial, final):
                eligible = next((delta for delta in differences if math.hypot(*delta) >= 0.1), None)
                headings.append(math.atan2(eligible[1], eligible[0]) if eligible is not None else 0.0)
            turn = (math.degrees(headings[1] - headings[0]) + 180.0) % 360.0 - 180.0
            if turn <= -180.0:
                turn = 180.0
            lateral = -math.sin(headings[0]) * displacement[0] + math.cos(headings[0]) * displacement[1]
            magnitude = abs(turn)
            if magnitude >= 150.0:
                return "u_turn"
            if magnitude > 60.0:
                return "turn_left_sharp" if turn > 0.0 else "turn_right_sharp"
            if magnitude >= 20.0:
                return "turn_left_mild" if turn > 0.0 else "turn_right_mild"
            if abs(lateral) >= 2.0:
                return "merge_left" if lateral > 0.0 else "merge_right"
            return "straight"
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        return None


ESTIMATOR = "motion_covariance_raw_moment"
DEFAULT_COV_BINS = 10


def validate_cov_bins(cov_bins):
    if isinstance(cov_bins, (bool, np.bool_)) or not isinstance(cov_bins, (int, np.integer)) or cov_bins < 1:
        raise ValueError("cov_bins must be a positive integer.")


def _item(errors, mask, minimum, **fields):
    count = int(mask.sum())
    usable = count >= minimum
    error = errors[mask]
    return dict(fields, n_valid=count, usable_for_gate=usable,
                M_hat=(error.T @ error / count).tolist() if usable else None,
                radius=None, lower=None, upper=None,
                status="pending" if usable else "insufficient_fit_samples")


def estimate_motion_covariance_profiles(
        means, targets, covariances, categories, motion_tags, sample_fps, *,
        cov_bins=DEFAULT_COV_BINS, draws=BOOTSTRAP_DRAWS, seed=SEED,
        min_rows=MIN_VALID_ROWS, confidence=CONFIDENCE):
    """Fit raw moments and m² risks; covariance selects bins without scaling risk."""
    from scipy.sparse import csc_matrix

    validate_cov_bins(cov_bins)
    means, targets, covariances, categories, sample_fps = _validate_dataset(
        means, targets, covariances, categories, sample_fps)
    _validate_bootstrap_settings(draws, seed, min_rows, confidence)
    tags = np.asarray(motion_tags, dtype=object)
    if tags.shape != (len(means),) or any(tag is not None and tag not in MOTION_TAGS for tag in tags):
        raise ValueError("motion_tags must contain one known tag or None per trajectory.")
    quantiles = np.arange(1, cov_bins, dtype=float) / cov_bins
    profiles, exclusions = [], {}
    rng = np.random.default_rng(seed)
    for category in sorted(set(categories)):
        design = None
        selected = categories == category
        category_tags = tags[selected]
        errors, traces, valid, exclusions[category] = _valid_category_points(
            means[selected], targets[selected], covariances[selected])
        exclusions[category]["unavailable_motion_trajectories"] = int(sum(tag is None for tag in category_tags))
        category_profiles, usable, data, rows, indptr = [], [], [], [], [0]
        row_dtype = np.int32 if len(errors) <= np.iinfo(np.int32).max else np.int64

        def register(item, point_errors, mask):
            if not item["usable_for_gate"]:
                return
            indices = np.flatnonzero(mask).astype(row_dtype, copy=False)
            e = point_errors[mask]
            stats = np.column_stack((np.ones(len(e)), e[:, 0] ** 2, e[:, 0] * e[:, 1], e[:, 1] ** 2))
            data.append(stats.T.ravel())
            rows.append(np.tile(indices, 4))
            indptr.extend(range(indptr[-1] + len(e), indptr[-1] + 5 * len(e), len(e)))
            usable.append(item)

        for tag in MOTION_TAGS:
            for step in range(means.shape[1]):
                mask = valid[:, step] & (category_tags == tag)
                point_errors, point_traces = errors[:, step], traces[:, step]
                parent = _item(point_errors, mask, min_rows, category=category, motion_tag=tag,
                               horizon_step=step + 1, horizon_seconds=(step + 1) / sample_fps)
                cutpoints = np.unique(np.quantile(point_traces[mask], quantiles)) if mask.any() else np.empty(0)
                assignments = np.searchsorted(cutpoints, point_traces, side="right")
                parent.update(uncertainty_cutpoints=cutpoints.tolist(), bins=[])
                register(parent, point_errors, mask)
                for index in range(len(cutpoints) + 1):
                    item = _item(point_errors, mask & (assignments == index), min_rows,
                                 uncertainty_bin=index)
                    parent["bins"].append(item)
                    register(item, point_errors, mask & (assignments == index))
                category_profiles.append(parent)
        if usable:
            design = csc_matrix((np.concatenate(data), np.concatenate(rows), indptr),
                                shape=(len(errors), 4 * len(usable)))
            data.clear()
            rows.clear()
            _bootstrap_items(usable, design, rng, draws, confidence)
            for item in usable:
                trace, radius = float(np.trace(item["M_hat"])), item["radius"]
                item.update(lower=max(0., trace - 2 * radius), upper=trace + 2 * radius)
        profiles.extend(category_profiles)
        print("Motion covariance bootstrap fitted: {}, {} trajectories, {} supported moments".format(
            category, int(selected.sum()), len(usable)), flush=True)
    return profiles, exclusions

"""Load a motion/covariance certificate and select native squared-error risks.

The original model covariance selects a frozen trace bin. Stored lower/upper
risks are in square metres; sparse bins use their parent motion/horizon risk.
Lookup does not establish certificate transfer to interpolated predictions.
"""

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from calibration.motion_cov_certificate import MOTION_DEFINITION, MOTION_TAGS


def file_identity(path):
    path = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest()}


def valid_bounds(bounds):
    """Unavailable bounds are None; malformed non-null bounds are invalid."""
    if not isinstance(bounds, Mapping):
        return False
    values = [bounds.get("lower"), bounds.get("upper")]
    return (all(isinstance(v, (int, float, np.integer, np.floating))
                and not isinstance(v, (bool, np.bool_)) and np.isfinite(v)
                for v in values) and 0 <= values[0] <= values[1])


def _number(value, path, minimum=0, inclusive=False, integer=False):
    valid_type = isinstance(value, int) if integer else isinstance(value, (int, float))
    if (not valid_type or isinstance(value, bool) or not math.isfinite(value)
            or (value < minimum if inclusive else value <= minimum)):
        raise ValueError(f"{path}: invalid finite {'integer' if integer else 'number'}")


def _boolean(value, path):
    if not isinstance(value, bool):
        raise ValueError(f"{path}: must be a boolean")


def _covariance(value):
    covariance = np.asarray(value, dtype=np.float64)
    if covariance.shape != (2, 2) or not np.isfinite(covariance).all():
        raise ValueError("Covariance must be a finite 2x2 matrix.")
    tolerance = 1e-12 + 1e-10 * np.max(np.abs(covariance))
    if np.max(np.abs(covariance - covariance.T)) > tolerance:
        raise ValueError("Covariance must be symmetric.")
    covariance = 0.5 * covariance + 0.5 * covariance.T
    np.linalg.cholesky(covariance)
    return covariance


class Certificate:
    """A validated motion/covariance artifact with native-step L/U lookup."""

    def __init__(self, document):
        if not isinstance(document, dict):
            raise ValueError("Certificate must be a dictionary.")
        self.document = document
        self.inference = document.get("inference")
        if not isinstance(self.inference, dict):
            raise ValueError("Certificate inference must be a dictionary.")
        _number(self.inference.get("pred_len"), "inference.pred_len", integer=True)
        _number(self.inference.get("sample_fps"), "inference.sample_fps")
        self.method = document.get("estimator")
        if self.method != "motion_covariance_raw_moment":
            raise ValueError("Certificate estimator must be motion_covariance_raw_moment.")
        self._load_motion_profiles(document)
        self.certificate_id = hashlib.sha256(json.dumps(
            document, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()

    @property
    def needs_motion(self):
        return True

    @property
    def needs_covariance_for_bounds(self):
        return True

    @classmethod
    def from_file(cls, path, checkpoint_path=None, expected=None):
        path = Path(path).expanduser().resolve()
        try:
            raw = path.read_bytes()
            certificate = cls(json.loads(raw))
            if checkpoint_path is not None:
                identity = certificate.document.get("checkpoint", {})
                if not isinstance(identity, dict):
                    raise ValueError("Certificate checkpoint identity must be a dictionary.")
                if identity.get("sha256") != file_identity(checkpoint_path)["sha256"]:
                    raise ValueError("Checkpoint SHA256 does not match the certificate.")
            for name, value in (expected or {}).items():
                actual = certificate.inference.get(name)
                if name == "sample_fps":
                    _number(actual, "inference.sample_fps")
                    matches = math.isclose(actual, value, rel_tol=1e-9, abs_tol=0)
                else:
                    matches = type(actual) is type(value) and actual == value
                if not matches:
                    raise ValueError(f"inference.{name}: expected {value!r}, got {actual!r}")
            certificate.certificate_id = hashlib.sha256(raw).hexdigest()
            return certificate
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error

    def bounds(self, category, horizon_ms, covariance=None, grouping_covariance=None,
               motion_tag=None):
        """Return native expected squared-error bounds in m², or None."""
        if (not isinstance(category, str) or not isinstance(motion_tag, str)
                or not isinstance(horizon_ms, (int, np.integer))
                or isinstance(horizon_ms, (bool, np.bool_))):
            return None
        entry = self._covariance_profiles.get((category, motion_tag, int(horizon_ms)))
        if entry is None:
            return None
        try:
            with np.errstate(over="raise", invalid="raise"):
                covariance = _covariance(covariance if grouping_covariance is None else grouping_covariance)
                trace = float(np.trace(covariance))
                if not np.isfinite(trace):
                    return None
                index = int(np.searchsorted(entry["cutpoints"], trace, side="right"))
                selected = entry["bins"][index] or entry["parent"]
                return dict(selected) if selected is not None else None
        except (ValueError, TypeError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
            return None

    def trajectory_bounds(self, category, horizons_ms, covariances=None, motion_tag=None):
        """Look up each native covariance/motion/horizon tuple without interpolation."""
        horizons = list(horizons_ms)
        if covariances is None:
            return [None] * len(horizons)
        covariances = list(covariances)
        if len(covariances) != len(horizons):
            raise ValueError("Covariances must match the native horizon count.")
        return [self.bounds(category, horizon, covariance, motion_tag=motion_tag)
                for horizon, covariance in zip(horizons, covariances)]

    def _load_motion_profiles(self, document):
        """Validate the complete native table and index frozen covariance-trace bins."""
        if type(document.get("schema_version")) is not int or document["schema_version"] != 4:
            raise ValueError("Motion certificates require schema_version=4.")
        if document.get("method") != "motion_covariance" or document.get("risk_unit") != "m2":
            raise ValueError("Motion certificates require method=motion_covariance and risk_unit=m2.")
        if document.get("motion") != MOTION_DEFINITION:
            raise ValueError("Certificate motion definition differs from the runtime categorizer.")
        _number(self.inference.get("obs_len"), "inference.obs_len", integer=True)
        if self.inference.get("coordinate_convention") != "waymo_v1":
            raise ValueError("Motion certificates require Waymo coordinates.")
        profiles = document.get("profiles")
        if not isinstance(profiles, list) or not profiles:
            raise ValueError("Motion certificate profiles must be a non-empty list.")
        categories = set()
        for profile in profiles:
            category = profile.get("category") if isinstance(profile, dict) else None
            if not isinstance(category, str) or not category.strip():
                raise ValueError("Each motion profile requires a non-empty category.")
            categories.add(category)
        pred_len = self.inference["pred_len"]
        horizons = [round(1000 * step / self.inference["sample_fps"])
                    for step in range(1, pred_len + 1)]
        if horizons[0] <= 0 or len(set(horizons)) != pred_len:
            raise ValueError("Native horizons must be distinct positive milliseconds.")
        settings = document.get("settings")
        if not isinstance(settings, dict):
            raise ValueError("Motion certificate settings must be a dictionary.")
        minimum = settings.get("min_fit_rows")
        _number(minimum, "settings.min_fit_rows", integer=True)
        _number(settings.get("covariance_bins"), "settings.covariance_bins", integer=True)
        self._covariance_profiles = {}
        seen, usable_parents = set(), 0
        for index, profile in enumerate(profiles):
            path = f"certificate.profiles[{index}]"
            tag = profile.get("motion_tag")
            if not isinstance(tag, str) or tag not in MOTION_TAGS:
                raise ValueError(f"{path}.motion_tag: unknown motion category")
            step = profile.get("horizon_step")
            _number(step, path + ".horizon_step", integer=True)
            if step > pred_len:
                raise ValueError(f"{path}.horizon_step: exceeds prediction length")
            seconds = profile.get("horizon_seconds")
            _number(seconds, path + ".horizon_seconds")
            if not math.isclose(seconds, step / self.inference["sample_fps"],
                                rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"{path}.horizon_seconds: inconsistent with native step")
            key = (profile["category"], tag, step - 1)
            if key in seen:
                raise ValueError(f"{path}: duplicate category/motion/horizon")
            seen.add(key)
            bounds = _motion_risk(profile, path, minimum)
            self._covariance_profiles[profile["category"], tag, horizons[step - 1]] = (
                _motion_covariance_profile(profile, path, minimum, settings["covariance_bins"], bounds))
            usable_parents += bounds is not None
        if len(seen) != len(categories) * len(MOTION_TAGS) * pred_len:
            raise ValueError("Motion profiles must cover every category, motion tag and native horizon.")
        usable_count = document.get("usable_profile_count")
        _number(usable_count, "usable_profile_count", integer=True, inclusive=True)
        if usable_count != usable_parents:
            raise ValueError("usable_profile_count disagrees with motion profiles.")


def _motion_risk(entry, path, minimum):
    """Validate one direct parent/bin moment and its stored squared-error risk."""
    count = entry.get("n_valid")
    _number(count, path + ".n_valid", integer=True, inclusive=True)
    usable = entry.get("usable_for_gate")
    _boolean(usable, path + ".usable_for_gate")
    if not usable:
        if (count >= minimum or entry.get("status") != "insufficient_fit_samples"
                or any(entry.get(name) is not None for name in ("M_hat", "radius", "lower", "upper"))):
            raise ValueError(f"{path}: inconsistent unavailable profile")
        return None
    if count < minimum or entry.get("status") != "approximate_group_moment":
        raise ValueError(f"{path}: usable profile lacks minimum support or valid status")
    moment = _moment(entry.get("M_hat"), path + ".M_hat")
    radius = entry.get("radius")
    _number(radius, path + ".radius", inclusive=True)
    bounds = {"lower": entry.get("lower"), "upper": entry.get("upper")}
    if not valid_bounds(bounds):
        raise ValueError(f"{path}: invalid squared-error bounds")
    trace = float(np.trace(moment))
    expected = {"lower": max(0., trace - 2 * radius), "upper": trace + 2 * radius}
    if any(not math.isclose(bounds[name], expected[name], rel_tol=1e-10, abs_tol=1e-12)
           for name in expected):
        raise ValueError(f"{path}: bounds disagree with moment and radius")
    return {name: float(value) for name, value in bounds.items()}


def _motion_covariance_profile(profile, path, minimum, requested_bins, parent):
    cutpoints = profile.get("uncertainty_cutpoints")
    if not isinstance(cutpoints, list) or len(cutpoints) >= requested_bins:
        raise ValueError(f"{path}.uncertainty_cutpoints: invalid requested bin count")
    for index, value in enumerate(cutpoints):
        _number(value, f"{path}.uncertainty_cutpoints[{index}]")
        if index and value <= cutpoints[index - 1]:
            raise ValueError(f"{path}.uncertainty_cutpoints: must be strictly increasing")
    bins = profile.get("bins")
    if not isinstance(bins, list) or len(bins) != len(cutpoints) + 1:
        raise ValueError(f"{path}.bins: requires one bin per interval")
    indexed = []
    for index, entry in enumerate(bins):
        location = f"{path}.bins[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{location}: must be a dictionary")
        bin_index = entry.get("uncertainty_bin")
        _number(bin_index, location + ".uncertainty_bin", integer=True, inclusive=True)
        if bin_index != index:
            raise ValueError(f"{location}: bins must be complete and ordered")
        indexed.append(_motion_risk(entry, location, minimum))
    if sum(item["n_valid"] for item in bins) != profile["n_valid"]:
        raise ValueError(f"{path}: bin counts disagree with parent count")
    return {"parent": parent, "cutpoints": cutpoints, "bins": indexed}


def _moment(raw, path):
    if (not isinstance(raw, list) or len(raw) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in raw)
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for row in raw for value in row)):
        raise ValueError(f"{path}: must be a finite numeric 2x2 matrix")
    moment = np.asarray(raw, dtype=np.float64)
    tolerance = 1e-12 + 1e-10 * np.max(np.abs(moment))
    if np.max(np.abs(moment - moment.T)) > tolerance:
        raise ValueError(f"{path}: must be symmetric")
    moment = 0.5 * moment + 0.5 * moment.T
    if np.linalg.eigvalsh(moment)[0] < -tolerance:
        raise ValueError(f"{path}: must be positive semidefinite")
    return moment



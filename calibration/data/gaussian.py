"""Estimate Gaussian history-error parameters and draw noise from them.

Parameter fitting uses saved identity-matched clean/tracked observed histories.
Residuals are tracking minus GT in local forward/left coordinates. Gaussian
pools retain the measured bias and full temporal/XY covariance by category and
observed length. Sampling draws fresh independent agent histories; singular
support is retained without covariance floors or jitter. Future GT is not read
when estimating these history-error parameters.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import pickle
from pathlib import Path

import numpy as np

from ..lookup import file_identity


MODEL_TYPE = "joint_gaussian_history_residual"
COORDINATE_CONVENTION = "fixed per-history heading; x forward, y left"


def _rotate(values, heading, inverse):
    values, heading = np.asarray(values, dtype=float), np.asarray(heading, dtype=float)
    if values.ndim < 1 or values.shape[-1] != 2:
        raise ValueError("Vectors must end in two XY coordinates")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(heading)):
        raise ValueError("Rotation inputs must be finite")
    cosine, sine = np.cos(heading), np.sin(heading)
    while cosine.ndim < values.ndim - 1:
        cosine, sine = cosine[..., None], sine[..., None]
    x, y = values[..., 0], values[..., 1]
    if inverse:
        return np.stack((cosine * x - sine * y, sine * x + cosine * y), axis=-1)
    return np.stack((cosine * x + sine * y, -sine * x + cosine * y), axis=-1)


def world_to_local(residuals, heading):
    """Rotate world XY vectors into forward/left axes at heading radians."""
    return _rotate(residuals, heading, False)


def local_to_world(residuals, heading):
    """Invert :func:`world_to_local`; heading can be scalar or per history."""
    return _rotate(residuals, heading, True)


def _strings(values, count, name):
    result = np.asarray(values)
    if result.shape != (count,) or any(value is None for value in result):
        raise ValueError(f"{name} must contain one nonempty value per history")
    result = result.astype(str, copy=True)
    if np.any(result == ""):
        raise ValueError(f"{name} must not contain empty values")
    return result


def _positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _frequency(value):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError("sample_fps must be positive and finite")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("sample_fps must be positive and finite") from error
    if not np.isfinite(value) or value <= 0:
        raise ValueError("sample_fps must be positive and finite")
    return value


def _lengths(values, count, history_steps):
    values = np.asarray(values)
    if (values.shape != (count,) or not np.issubdtype(values.dtype, np.number)
            or not np.all(np.isfinite(values)) or np.any(values < 1)
            or np.any(values != np.floor(values)) or np.any(values > np.iinfo(np.int64).max)):
        raise ValueError("history_lengths must be a vector of positive finite integers")
    return np.minimum(values, history_steps).astype(np.int64)


def _psd_eigh(covariance):
    """Use the fitted PSD support; remove only machine-precision null values."""
    covariance = np.asarray(covariance, dtype=float)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or not covariance.size or not np.all(np.isfinite(covariance))):
        raise ValueError("Covariance must be a finite nonempty square matrix")
    tolerance = np.finfo(float).eps * len(covariance) * np.max(np.abs(covariance)) * 8
    if np.max(np.abs(covariance - covariance.T)) > tolerance:
        raise ValueError("Covariance is not symmetric within floating-point precision")
    covariance = (covariance + covariance.T) / 2
    values, vectors = np.linalg.eigh(covariance)
    tolerance = np.finfo(float).eps * len(covariance) * np.max(np.abs(values)) * 8
    if np.any(values < -tolerance):
        raise ValueError("Covariance has a materially negative eigenvalue")
    values[np.abs(values) <= tolerance] = 0.
    return covariance, values, vectors, float(tolerance)


def _profile(category, length, mean, covariance, counts, history_steps, minimum):
    mean = np.asarray(mean, dtype=float)
    covariance, values, vectors, tolerance = _psd_eigh(covariance)
    if (mean.shape != (2 * length,) or not np.all(np.isfinite(mean))
            or covariance.shape != (2 * length, 2 * length)):
        raise ValueError("Profile mean/covariance must have shapes (2k,) and (2k, 2k)")
    description = dict(counts, category=str(category), history_length=int(length),
        supported=counts["n_histories"] >= minimum,
        reason="" if counts["n_histories"] >= minimum else "sparse_pool",
        valid_timestep_indices=list(range(history_steps - length, history_steps)),
        mean_valid_2k=mean.tolist(), mean_valid_kx2=mean.reshape(length, 2).tolist(),
        covariance_valid_2kx2k=covariance.tolist(),
        joint_rank=int(np.count_nonzero(values > 0)),
        joint_eigenvalues=values.tolist(), eigenvalue_roundoff_tolerance=tolerance)
    result = dict(mean=mean.copy(), covariance=covariance, factor=vectors * np.sqrt(values)[None, :],
                  description=description)
    for name in ("mean", "covariance", "factor"):
        result[name].flags.writeable = False
    return result


class HistoryNoiseModel:
    """Compact fitted parameters; measured donor histories are not retained."""

    def __init__(self, profiles, min_pool_size, history_steps, sample_fps, metadata=None):
        self._profiles = profiles
        self.min_pool_size = _positive_integer(min_pool_size, "min_pool_size", 2)
        self.history_steps = _positive_integer(history_steps, "history_steps")
        self.sample_fps = _frequency(sample_fps)
        self.coordinate_convention = COORDINATE_CONVENTION
        self._fit_metadata = copy.deepcopy(metadata or {})

    @property
    def fit_metadata(self):
        return copy.deepcopy(self._fit_metadata)

    def summary(self):
        pools = [copy.deepcopy(value["description"]) for _, value in sorted(self._profiles.items())]
        probabilities = []
        for category in sorted({key[0] for key in self._profiles}):
            selected = [pool for pool in pools if pool["category"] == category]
            total = sum(pool["n_histories"] for pool in selected)
            supported = sum(pool["n_histories"] for pool in selected if pool["supported"])
            probabilities.extend(dict(category=category, history_length=pool["history_length"],
                n_histories=pool["n_histories"], supported=pool["supported"],
                calibration_probability=pool["n_histories"] / total,
                sampling_probability=pool["n_histories"] / supported if pool["supported"] and supported else 0.)
                for pool in selected)
        return dict(schema_version=2, model_type=MODEL_TYPE, history_steps=self.history_steps,
            sample_fps=self.sample_fps, coordinate_convention=self.coordinate_convention,
            min_pool_size=self.min_pool_size, covariance_denominator="N-1",
            variance_floor=None, covariance_jitter=0., same_scene_conditioning=False,
            distributional_assumption="joint Gaussian per category and observed history length",
            sampling_unit="independent fresh joint XY residual history per agent",
            future_coverage_guarantee=False, no_donor_bank_required_after_loading=True,
            n_histories=sum(pool["n_histories"] for pool in pools), n_pools=len(pools),
            n_supported_pools=sum(pool["supported"] for pool in pools),
            fit_metadata=self.fit_metadata, length_probabilities=probabilities, pools=pools)

    def save(self, path):
        document = json.dumps(self.summary(), indent=2, allow_nan=False) + "\n"
        with Path(path).open("x") as stream:
            stream.write(document)

    @classmethod
    def from_file(cls, path):
        """Load saved parameters; schema 1 explicitly uses its legacy 10 Hz grid."""
        payload = json.loads(Path(path).read_text())
        version = payload.get("schema_version")
        if payload.get("model_type") != MODEL_TYPE or version not in (1, 2):
            raise ValueError("Unsupported history-noise model format")
        if payload.get("covariance_denominator") != "N-1":
            raise ValueError("Unsupported covariance convention")
        steps = _positive_integer(payload.get("history_steps", 10 if version == 1 else None), "history_steps")
        if version == 1 and steps != 10 and "sample_fps" not in payload:
            raise ValueError("Legacy metadata defaults apply only to ten-step profiles")
        fps = _frequency(payload.get("sample_fps", 10. if version == 1 else None))
        if payload.get("coordinate_convention", COORDINATE_CONVENTION) != COORDINATE_CONVENTION:
            raise ValueError("Unsupported residual coordinate convention")
        minimum = _positive_integer(payload["min_pool_size"], "min_pool_size", 2)
        profiles = {}
        for pool in payload["pools"]:
            category = str(pool["category"])
            length = _positive_integer(pool["history_length"], "history_length")
            if not category or length > steps or (category, length) in profiles:
                raise ValueError("Invalid or duplicate category/length profile")
            counts = {name: _positive_integer(pool[name], name)
                      for name in ("n_histories", "n_scenes", "n_tracks")}
            profiles[category, length] = _profile(category, length, pool["mean_valid_2k"],
                pool["covariance_valid_2kx2k"], counts, steps, minimum)
        if not profiles:
            raise ValueError("Saved model has no profiles")
        return cls(profiles, minimum, steps, fps, payload.get("fit_metadata"))

    load = from_file

    def sample(self, categories, history_lengths=None, *, rng=None, seed=None):
        """Draw category/length mixtures; unsupported requested pools have no fallback."""
        raw = np.asarray(categories)
        if raw.ndim != 1:
            raise ValueError("categories must be a vector")
        count, steps = len(raw), self.history_steps
        categories = _strings(raw, count, "categories")
        lengths = None if history_lengths is None else _lengths(history_lengths, count, steps)
        if rng is not None and seed is not None:
            raise ValueError("Supply either rng or seed")
        generator = np.random.default_rng(seed) if rng is None else rng
        if not isinstance(generator, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        result = dict(residuals=np.zeros((count, steps, 2)), valid_mask=np.zeros((count, steps), bool),
            available=np.zeros(count, bool), reasons=np.full(count, "", object),
            sampled_history_lengths=np.zeros(count, np.int64), profile_keys=np.full(count, "", object))
        choices = {}
        for row, category in enumerate(categories):
            if lengths is None:
                if category not in choices:
                    options = [(length, profile["description"]["n_histories"])
                               for (cat, length), profile in sorted(self._profiles.items())
                               if cat == category and profile["description"]["supported"]]
                    weights = np.asarray([number for _, number in options], dtype=float)
                    choices[category] = [length for length, _ in options], weights / weights.sum() if len(weights) else weights
                options, weights = choices[category]
                if not options:
                    result["reasons"][row] = ("no_supported_length_pool" if any(cat == category for cat, _ in self._profiles)
                                               else "missing_category_pool")
                    continue
                length = int(generator.choice(options, p=weights))
            else:
                length = int(lengths[row])
            profile = self._profiles.get((str(category), length))
            if profile is None or not profile["description"]["supported"]:
                result["reasons"][row] = "missing_category_length_pool" if profile is None else "sparse_pool"
                continue
            value = profile["mean"] + profile["factor"] @ generator.standard_normal(2 * length)
            result["residuals"][row, -length:] = value.reshape(length, 2)
            result["valid_mask"][row, -length:] = True
            result["available"][row] = True
            result["sampled_history_lengths"][row] = length
            result["profile_keys"][row] = f"{category}|{length}"
        return result


def fit_history_noise(residuals, categories, lengths, *, scene_ids, track_ids=None,
                      keys=None, sample_fps, min_pool_size=2, metadata=None):
    """Fit biased means and full N-1 covariance within category × observed length."""
    minimum = _positive_integer(min_pool_size, "min_pool_size", 2)
    fps = _frequency(sample_fps)
    raw = np.asarray(residuals, dtype=float)
    if raw.ndim != 3 or raw.shape[2] != 2 or not raw.shape[1] or not len(raw):
        raise ValueError("A nonempty residual array with shape (N, H, 2) is required")
    count, steps = raw.shape[:2]
    categories, scenes = _strings(categories, count, "categories"), _strings(scene_ids, count, "scene_ids")
    tracks = _strings(track_ids if track_ids is not None else np.arange(count), count, "track_ids")
    windows = _strings(keys if keys is not None else np.arange(count), count, "keys")
    lengths = _lengths(lengths, count, steps)
    valid = np.arange(steps)[None, :] >= steps - lengths[:, None]
    if not np.all(np.isfinite(raw[valid])):
        raise ValueError("Observed residual tails must be finite")
    if len(set(zip(scenes.tolist(), tracks.tolist(), windows.tolist()))) != count:
        raise ValueError("Duplicate scene/track/window identities would reweight the fit")
    profiles = {}
    for category, length in sorted(set(zip(categories.tolist(), lengths.tolist()))):
        indices = np.flatnonzero((categories == category) & (lengths == length))
        values = raw[indices, -length:].reshape(len(indices), 2 * length)
        mean = values[0] + np.mean(values - values[0], axis=0)
        centered = values - mean
        covariance = centered.T @ centered / (len(indices) - 1) if len(indices) > 1 else np.zeros((2 * length, 2 * length))
        counts = dict(n_histories=int(len(indices)), n_scenes=len(set(scenes[indices].tolist())),
                      n_tracks=len(set(zip(scenes[indices].tolist(), tracks[indices].tolist()))))
        profiles[category, length] = _profile(category, length, mean, covariance, counts, steps, minimum)
    fit_metadata = copy.deepcopy(metadata or {})
    fit_metadata.update(n_scenes=len(set(scenes.tolist())), source_group_ids=sorted(set(scenes.tolist())),
        n_tracks=len(set(zip(scenes.tolist(), tracks.tolist()))), coordinate_frame=COORDINATE_CONVENTION,
        donor_histories_retained=False)
    return HistoryNoiseModel(profiles, minimum, steps, fps, fit_metadata)


def load_gaussian_parameters(path):
    """Load the fitted Gaussian parameters and their history-grid metadata."""
    return HistoryNoiseModel.from_file(path)


def save_gaussian_parameters(model, path):
    """Save Gaussian parameters and provenance without overwriting a file."""
    model.save(path)


def sample_gaussian_noise(model, categories, history_lengths=None, *, rng=None, seed=None):
    """Draw fresh joint XY history noise from the fitted category/length pools."""
    return model.sample(categories, history_lengths=history_lengths, rng=rng, seed=seed)


def iter_history_records(path):
    """Read a trusted local capture's gzip pickle stream or JSON/JSONL frames."""
    path = Path(path)
    if path.suffix == ".json":
        yield from json.loads(path.read_text())
    elif path.suffix == ".jsonl":
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            while True:
                try:
                    yield pickle.load(stream)
                except EOFError:
                    return


def _history_times(track, history, sample_fps):
    for name, scale in (("history_timestamps_s", 1.), ("history_timestamps_ms", .001)):
        if name in track:
            values = np.asarray(track[name], dtype=float) * scale
            if values.shape != (len(history),) or not np.all(np.isfinite(values)):
                raise ValueError("History timestamps must be finite and match history length")
            difference = np.diff(values)
            if np.any(difference <= 0) or (sample_fps is not None and not np.allclose(
                    difference, 1. / sample_fps, rtol=0., atol=2e-6)):
                raise ValueError("History timestamps disagree with the sampling grid")
            return values
    return None


def collect_history_errors(records, history_steps, *, sample_fps=None):
    """Return residual arrays and counts without changing any supplied record.

    Matches must reference tracks in the same frame. Short tracked tails retain
    a leading missing mask, and clean queues must span the requested window.
    """
    steps = _positive_integer(history_steps, "history_steps")
    fps = None if sample_fps is None else _frequency(sample_fps)
    names = ("residuals", "clean_xy", "tracked_xy", "valid_mask", "headings", "categories",
             "history_lengths", "scene_ids", "agent_ids", "track_ids", "window_keys")
    arrays, identities, frames, timestamped = {name: [] for name in names}, set(), 0, 0
    for frame in records:
        frames += 1
        contexts = frame["contexts"]
        clean = {str(track["id"]): track for track in contexts["clean"]}
        tracked = {str(track["id"]): track for track in contexts["tracked"]}
        if len(clean) != len(contexts["clean"]) or len(tracked) != len(contexts["tracked"]):
            raise ValueError("Duplicate track IDs in a paired context")
        scene = str(frame.get("scenario", frame.get("scene_id", "")))
        agent = str(frame.get("agent", frame.get("agent_id", "0")))
        if not scene:
            raise ValueError("Paired contexts require a physical scene ID")
        matches = frame.get("matches", frame.get("targets"))
        if matches is None:
            raise ValueError("Paired contexts require explicit tracked-to-clean matches")
        for tracked_id, match in matches.items():
            tracked_id = str(tracked_id)
            target = match if isinstance(match, dict) else {"clean_id": match}
            clean_id = str(target["clean_id"])
            real, truth = tracked[tracked_id], clean[clean_id]
            c, t = np.asarray(truth["history"], dtype=float), np.asarray(real["history"], dtype=float)
            if (c.ndim != 2 or t.ndim != 2 or c.shape[1] < 4 or t.shape[1] < 2
                    or len(c) < steps or not len(t) or not np.all(np.isfinite(c))
                    or not np.all(np.isfinite(t))):
                raise ValueError("Malformed matched history or incomplete clean history")
            category = str(real["category"])
            if not category or ("category" in truth and str(truth["category"]) != category):
                raise ValueError("Matched clean/tracked categories disagree")
            k = min(steps, len(t))
            clean_times, tracked_times = _history_times(truth, c, fps), _history_times(real, t, fps)
            if (clean_times is None) != (tracked_times is None):
                raise ValueError("Both matched histories must supply timestamps when either does")
            if clean_times is not None:
                timestamped += 1
                if not np.allclose(clean_times[-k:], tracked_times[-k:], rtol=0., atol=2e-6):
                    raise ValueError("Matched clean/tracked history timestamps differ")
                if "frame_time_s" in frame and not np.isclose(clean_times[-1], float(frame["frame_time_s"]), rtol=0., atol=2e-6):
                    raise ValueError("History timestamps do not end at the current frame")
            origin = frame.get("origin_ms", frame.get("frame_time_s", frame.get("frame_index", frames)))
            key = str(target.get("key", f"{scene}|{agent}|{origin}|{clean_id}"))
            identity = (scene, agent, tracked_id, key)
            if identity in identities:
                raise ValueError("Duplicate matched scene/agent/track/window identity")
            identities.add(identity)
            delta, observed = np.zeros((steps, 2)), np.zeros((steps, 2))
            heading = float(c[-1, 3])
            delta[-k:] = world_to_local(t[-k:, :2] - c[-k:, :2], heading)
            observed[-k:] = t[-k:, :2]
            values = dict(residuals=delta, clean_xy=c[-steps:, :2].copy(), tracked_xy=observed,
                valid_mask=np.arange(steps) >= steps - k, headings=heading, categories=category,
                history_lengths=k, scene_ids=scene, agent_ids=agent, track_ids=tracked_id, window_keys=key)
            for name in names:
                arrays[name].append(values[name])
    if not arrays["residuals"]:
        raise ValueError("No matched history windows were supplied")
    result = {name: np.asarray(values) for name, values in arrays.items()}
    return result, dict(frames=frames, matched_windows=len(identities), timestamped_windows=timestamped,
                       source_group_ids=sorted(set(result["scene_ids"].tolist())))


def fit_noise_from_histories(histories, output=None, *, history_steps=None,
                             sample_fps=None, manifest_path=None, min_pool_size=2):
    """Fit an explicit training/heldout capture and optionally save its profile.

    ``histories`` is a directory (history.json + histories.pkl.gz) or a specific
    records file. A manifest is required to establish split and physical grid.
    Without per-track timestamps, history_contract must declare obs_len/fps;
    this declares uniformly sampled queues ending at the current frame.
    Existing detector/tracker provenance is carried into fit_metadata.
    """
    source = Path(histories).resolve()
    if output is not None and Path(output).exists():
        raise FileExistsError(f"Output already exists: {output}")
    directory = source if source.is_dir() else source.parent
    path = source / "histories.pkl.gz" if source.is_dir() else source
    manifest_path = Path(manifest_path).resolve() if manifest_path is not None else directory / "history.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("status") != "complete" or manifest.get("source_split") not in ("train", "heldout", "calibration")
            or manifest.get("evaluation_used_for_fitting") is not False or manifest.get("evaluation_only", False)):
        raise ValueError("Noise fitting requires completed train/heldout histories with evaluation_used_for_fitting=false")
    contract = manifest.get("history_contract", {})
    declared_steps = contract.get("obs_len", manifest.get("history_steps", manifest.get("obs_len")))
    declared_fps = contract.get("fps", manifest.get("sample_fps", manifest.get("fps")))
    steps = _positive_integer(history_steps if history_steps is not None else declared_steps, "history_steps")
    fps = _frequency(sample_fps if sample_fps is not None else declared_fps)
    if declared_steps is not None and steps != declared_steps:
        raise ValueError("Requested history_steps differs from the capture contract")
    if declared_fps is not None and not np.isclose(fps, float(declared_fps), rtol=0., atol=1e-12):
        raise ValueError("Requested sample_fps differs from the capture contract")
    before = file_identity(path)
    if manifest.get("histories", {}).get("sha256", before["sha256"]) != before["sha256"]:
        raise ValueError("History capture hash differs from its manifest")
    manifest_identity = file_identity(manifest_path)
    arrays, metadata = collect_history_errors(iter_history_records(path), steps, sample_fps=fps)
    if metadata["timestamped_windows"] != metadata["matched_windows"] and not {"obs_len", "fps"} <= contract.keys():
        raise ValueError("Histories without timestamps require history_contract.obs_len and history_contract.fps")
    metadata.update(source_manifest=manifest_identity, source_history_manifest=manifest_identity,
        histories=before, source_split=manifest["source_split"], evaluation_used_for_fitting=False,
        history_contract=contract)
    for name in ("runtime_pipeline", "runtime_pipeline_id", "detector_training_overlap", "detector_config", "tracker_config"):
        if name in manifest:
            metadata[name] = manifest[name]
    if file_identity(path) != before or file_identity(manifest_path) != manifest_identity:
        raise ValueError("History source changed during extraction")
    tracks = [f"{agent}|{track}" for agent, track in zip(arrays["agent_ids"], arrays["track_ids"])]
    model = fit_history_noise(arrays["residuals"], arrays["categories"], arrays["history_lengths"],
        scene_ids=arrays["scene_ids"], track_ids=tracks, keys=arrays["window_keys"],
        sample_fps=fps, min_pool_size=min_pool_size, metadata=metadata)
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_gaussian_parameters(model, output)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, required=True, help="Paired records file or capture directory")
    parser.add_argument("--manifest", type=Path, help="Capture manifest (default: adjacent history.json)")
    parser.add_argument("--output", type=Path, required=True, help="Fitted noise parameters JSON")
    parser.add_argument("--history-steps", type=int, help="Observed window length; defaults to capture metadata")
    parser.add_argument("--sample-fps", type=float, help="Physical sampling frequency; defaults to capture metadata")
    parser.add_argument("--min-pool-size", type=int, default=2)
    args = parser.parse_args(argv)
    model = fit_noise_from_histories(args.histories, args.output, history_steps=args.history_steps,
        sample_fps=args.sample_fps, manifest_path=args.manifest, min_pool_size=args.min_pool_size)
    print(f"Saved {model.summary()['n_pools']} noise pools to {args.output}")


if __name__ == "__main__":
    main()

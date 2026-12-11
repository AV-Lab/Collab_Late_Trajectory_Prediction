"""Fit a motion/covariance prediction certificate.

With TrajZoo on PYTHONPATH:
    python -m calibration.create_certificate fit --method motion_covariance \
        --checkpoint best.pth --dataset heldout.pkl --output certificate.json

Fitting uses supplied calibration scenes, not predictor-training data. No
prediction cache is written. Confidence concerns approximate group moments.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import random
from pathlib import Path
import inspect
import tempfile
from types import SimpleNamespace

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration.motion_cov_certificate import (
    BOOTSTRAP_DRAWS, CONFIDENCE, MIN_VALID_ROWS, SEED,
    MOTION_DEFINITION, MOTION_TAGS, classify_motion,
    DEFAULT_COV_BINS, ESTIMATOR, estimate_motion_covariance_profiles, validate_cov_bins,
)
from calibration.gt_cov_certificate import (
    GT_COV_EPSILON, GT_COV_FORMULA, fit_gt_cov_certificate,
)
from calibration.data.load_calibration_set import (
    COMMON_CONTRACT, CONTRACT_FIELDS, _xy, calibration_rows, load_dataset,
)
from calibration.lookup import Certificate, file_identity as _file_identity


BATCH_SIZE = 32


def create_predictor(checkpoint_path, device=None):
    """Restore the model's preprocessing, weights and public prediction modes."""
    import torch
    from predictor import Predictor

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    return Predictor.from_checkpoint(checkpoint_path=str(checkpoint_path), device=device)


def validate_predictor(predictor, metadata):
    """Check the saved input contract rather than inferring it from directory names."""
    config = predictor.config
    saved = config.get("data", {}).get("input_contract")
    if (not isinstance(saved, dict) or type(saved.get("schema_version")) is not int
            or saved["schema_version"] != 1):
        raise ValueError("Checkpoint must contain data.input_contract schema_version=1.")
    layout = config.get("dataloader", {}).get("name")
    if layout not in ("track", "scene"):
        raise ValueError("Checkpoint must declare track or scene layout.")
    for name in CONTRACT_FIELDS:
        actual, expected = saved.get(name), metadata.get(name)
        matches = (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                   and np.isfinite(actual) and np.isclose(actual, expected, rtol=1e-9, atol=0)
                   if name == "sample_fps" else type(actual) is type(expected) and actual == expected)
        if not matches:
            raise ValueError("Checkpoint input_contract.{} does not match the archive.".format(name))
    for name in ("obs_len", "pred_len"):
        value = config["model"]["params"].get(name)
        if type(value) is not int or value != saved[name]:
            raise ValueError("Checkpoint model {} conflicts with its saved input contract.".format(name))
    for name, expected in COMMON_CONTRACT.items():
        if type(saved.get(name)) is not type(expected) or saved[name] != expected:
            raise ValueError("Checkpoint {} must be {!r}.".format(name, expected))
    if config.get("map_preprocessor") is not None or config.get("map_encoder") is not None:
        if not metadata.get("capabilities", {}).get("maps", {}).get("all_scenes", False):
            raise ValueError("Map-dependent checkpoint requires map data in every archive scene.")
    return {
        **{name: saved[name] for name in CONTRACT_FIELDS}, "layout": layout,
        "coordinate_source_profile": saved.get("coordinate_source_profile"),
        "timing_check": "checkpoint_verified",
        "context_policy": "preserved_scene_context" if layout == "scene" else "independent_tracks",
        "history_policy": "past_traj_plus_current_state_center",
        "alignment_policy": "native_forecast_timestamps",
        "mode_selection": "runtime_output_index_0",
    }


def _history(obj):
    return np.concatenate((_xy(obj["past_traj"], "past_traj", allow_empty=True),
                           _xy([obj["current_state"]["center"]], "current_state.center")))


def collect_predictions(predictor, dataset, layout, batch_size=BATCH_SIZE, *,
                        rows=None, noise_model=None, seed=SEED, stats=None):
    """Run the runtime adapters; keep GT separate and retain actual input histories.

    ``rows`` may be supplied so motion assignment uses the sampled history.
    Scene membership stays fixed. A short clean context retains its observed
    length; full histories use the fitted category/length mixture.
    """
    from intelligent_vehicles.perception.predictors.initialize import initialize_predictor
    from calibration.data.gaussian import local_to_world, sample_gaussian_noise

    if layout not in ("track", "scene") or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Require track/scene layout and a positive batch_size.")
    metadata = dataset["metadata"]
    obs_len, horizon, fps = (metadata[name] for name in ("obs_len", "pred_len", "sample_fps"))
    if noise_model is not None and (noise_model.history_steps != obs_len
                                   or not np.isclose(noise_model.sample_fps, fps, rtol=1e-9, atol=0)):
        raise ValueError("Noise model history length/frequency does not match the checkpoint.")
    rows = calibration_rows(dataset) if rows is None else rows
    stats = {} if stats is None else stats
    rng = np.random.default_rng(seed)
    wrapper = initialize_predictor(dict(layout=layout, device=str(predictor.device), fps=fps,
        observed_past=obs_len, prediction_horizon=horizon), predictor=predictor)
    by_scene = {}
    for index, row in enumerate(rows):
        by_scene.setdefault(row["scene_index"], {})[row["object_index"]] = index
    means = np.empty((len(rows), horizon, 2))
    covariances = np.empty((len(rows), horizon, 2, 2))
    expected_times = np.rint(np.arange(1, horizon + 1) / fps * 1000).astype(int)
    if len(set(expected_times)) != horizon:
        raise ValueError("Native forecast timestamps must be distinct milliseconds.")
    for scene_index, sample in enumerate(dataset["samples"]):
        targets = by_scene.get(scene_index, {})
        tracks, target_indices = [], []
        for object_index, obj in enumerate(sample["objects"]):
            history = _history(obj)[-obs_len:]
            if not (obj["use_as_past"] or obj["use_as_context"]) or len(history) < 2:
                continue
            if noise_model is not None:
                draw = sample_gaussian_noise(noise_model, [obj["agent_class"]],
                    history_lengths=[len(history)] if len(history) < obs_len else None, rng=rng)
                if draw["available"][0]:
                    heading = obj["current_state"].get("heading")
                    if heading is None or not np.isfinite(heading):
                        raise ValueError("Gaussian histories require a finite current heading in radians.")
                    length = int(draw["sampled_history_lengths"][0])
                    history = history[-length:] + local_to_world(draw["residuals"][0, -length:], heading)
                    stats["sampled_contexts"] = stats.get("sampled_contexts", 0) + 1
                elif object_index in targets:
                    raise ValueError("Noise model does not support calibration target category/history.")
                else:
                    stats["unsupported_contexts_kept_clean"] = stats.get("unsupported_contexts_kept_clean", 0) + 1
            target = targets.get(object_index)
            if target is not None:
                rows[target]["history"] = history.copy()
            # Runtime wrappers consume observed XY only; current is already the
            # last history point and must not be appended a second time.
            if layout == "scene" or target is not None:
                tracks.append(dict(id="calibration-{}-{}".format(scene_index, object_index),
                    category=obj["agent_class"],
                    tracklet=[SimpleNamespace(x=float(x), y=float(y)) for x, y in history]))
                target_indices.append(target)
        if not targets:
            continue
        for start in range(0, len(tracks), len(tracks) if layout == "scene" else batch_size):
            batch = tracks[start:] if layout == "scene" else tracks[start:start + batch_size]
            indices = target_indices[start:start + len(batch)]
            try:
                predicted, reported = wrapper.predict(wrapper.format_input(batch))
            except (IndexError, KeyError) as error:
                raise ValueError("Predictor did not return every calibration target/context.") from error
            if len(predicted) != len(batch) or len(reported) != len(batch):
                raise ValueError("Predictor did not return every calibration target/context.")
            for index, mean, covariance in zip(indices, predicted, reported):
                times = sorted(mean)
                if times != sorted(covariance) or not np.array_equal(
                        np.rint(np.asarray(times) * 1000), expected_times):
                    raise ValueError("Predictor returned a different native forecast grid.")
                if index is not None:
                    means[index] = np.asarray([mean[t] for t in times])
                    covariances[index] = np.asarray([covariance[t] for t in times])
        print("Predicted {}/{} calibration scenes".format(scene_index + 1, len(dataset["samples"])), flush=True)
    return means, covariances


def _save_json(document, output_path):
    """Publish a complete report without overwriting an existing artifact."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".{}.".format(path.name)) as handle:
        json.dump(document, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.link(handle.name, path)


def _ensure_new_output(output_path):
    if Path(output_path).exists() or Path(output_path).is_symlink():
        raise FileExistsError("Output already exists: {}".format(output_path))


def _settings(method="motion_covariance", cov_bins=DEFAULT_COV_BINS):
    if method != "motion_covariance":
        raise ValueError("Unsupported certificate method: {}".format(method))
    return {
        "bootstrap_draws": BOOTSTRAP_DRAWS, "seed": SEED,
        "min_fit_rows": MIN_VALID_ROWS, "confidence": CONFIDENCE,
        "grouping": "object category x predicted motion x native horizon x fit-only covariance-trace bin",
        "uncertainty_bins": "fit-only covariance-trace quantiles; duplicate edges removed",
        "resampling": "whole trajectories within each category; one draw shared across horizons",
        "moment": "uncentered raw error second moment",
        "radius": "95th percentile bootstrap spectral-norm deviation",
        "confidence_scope": "approximate 95% per group; not simultaneous",
        "covariance_bins": int(cov_bins),
        "sparse_bin_fallback": "parent category/motion/native-horizon risk; not a conditional-bin guarantee",
    }


def _assumptions(layout, method="motion_covariance"):
    if method != "motion_covariance":
        raise ValueError("Unsupported certificate method: {}".format(method))
    return {
        "sample_independence_verified": False,
        "source_group_ids_available": True,
        "population": "calibration target distribution within category, predicted motion, native horizon and trace bin",
        "bootstrap": "empirical trajectory resampling; overlapping windows and cross-CAV dependence are not removed",
        "conditional_moments": "a group moment is an approximation for inputs assigned to that group",
        "transfer_to_runtime": "group second-moment transfer is assumed, not verified",
        "cross_source_error_moments": "unknown dependence; runtime gate uses a worst-case Cauchy-Schwarz cross-error bound",
        "input_scope": "observed histories and {} at native forecast timestamps".format(
            "preserved scene context" if layout == "scene" else "independent tracks"),
        "confidence_scope": "approximate per group; no simultaneous or deployment guarantee",
        "interpolation_transfer": "nearest native covariance/risk-bound pairing does not certify interpolated means",
    }


def _motion_tags(rows, means, obs_len):
    return [classify_motion(row["history"], prediction, obs_len)
            for row, prediction in zip(rows, means)]


def _training_groups(predictor):
    """Read the checkpoint's prepared training view when it declares one."""
    specification = predictor.config.get("datasets", {}).get("train", {})
    if specification.get("name") != "prepared_dataset":
        return set(), None
    parameters = specification["params"]
    root = Path(parameters["root"])
    if not root.is_absolute():
        root = Path(inspect.getfile(type(predictor))).resolve().parent / root
    path = root / (parameters["split"] + ".dataset.json")
    view = json.loads(path.read_text())
    groups = {str(group) for source in view["storage"]["sources"] for group in source.get("included_groups", [])}
    if not groups:
        raise ValueError("Predictor training view lacks physical source groups.")
    return groups, _file_identity(path)


def create_certificate(checkpoint_path, dataset_path, output_path, method="motion_covariance", *, cov_bins=None,
                       histories="clean", noise_model_path=None, device=None, batch_size=BATCH_SIZE,
                       covariance_source="model"):
    """Fit the motion/covariance certificate on complete calibration targets."""
    if method != "motion_covariance":
        raise ValueError("Unsupported certificate method: {}. Use motion_covariance.".format(method))
    if covariance_source not in ("model", "gt"):
        raise ValueError("covariance_source must be model or gt.")
    if histories not in ("clean", "gaussian") or (histories == "gaussian") != (noise_model_path is not None):
        raise ValueError("Gaussian histories require --noise-model; clean histories do not use it.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    cov_bins = DEFAULT_COV_BINS if cov_bins is None else cov_bins
    validate_cov_bins(cov_bins)
    _ensure_new_output(output_path)
    inputs = {"checkpoint": _file_identity(checkpoint_path), "dataset": _file_identity(dataset_path)}
    dataset = load_dataset(dataset_path)
    rows = calibration_rows(dataset)
    predictor = create_predictor(checkpoint_path) if device is None else create_predictor(checkpoint_path, device=device)
    contract = validate_predictor(predictor, dataset["metadata"])
    source_groups = {row["source_group_id"] for row in rows}
    trained, training_view = _training_groups(predictor)
    if source_groups & trained:
        raise ValueError("Certificate calibration overlaps predictor-training physical scenarios.")
    if training_view is not None:
        inputs["training_view"] = training_view
    noise_model, noise_groups = None, set()
    if histories == "gaussian":
        from calibration.data.gaussian import load_gaussian_parameters
        inputs["noise_model"] = _file_identity(noise_model_path)
        noise_model = load_gaussian_parameters(noise_model_path)
        metadata = noise_model.fit_metadata
        noise_groups = set(metadata.get("source_group_ids", []))
        if not noise_groups or metadata.get("evaluation_used_for_fitting") is not False:
            raise ValueError("Noise model needs calibration-only physical source groups; fit with calibration.data.gaussian.")
        if noise_groups & trained:
            raise ValueError("History-noise calibration overlaps predictor-training physical scenarios.")
    stats = {}
    means, covariances = collect_predictions(predictor, dataset, contract["layout"], batch_size,
        rows=rows, noise_model=noise_model, stats=stats)
    targets = np.stack([row["future"] for row in rows])
    categories = [row["category"] for row in rows]
    motion_tags = _motion_tags(rows, means, contract["obs_len"])
    known = np.array([tag is not None for tag in motion_tags])
    if not known.any():
        raise ValueError("No calibration forecasts have a complete observed history for motion assignment.")
    if covariance_source == "gt":
        profiles, exclusions = fit_gt_cov_certificate(
            means[known], targets[known], np.asarray(categories)[known],
            np.asarray(motion_tags, dtype=object)[known], contract["sample_fps"], cov_bins=cov_bins)
    else:
        profiles, exclusions = estimate_motion_covariance_profiles(
            means[known], targets[known], covariances[known], np.asarray(categories)[known],
            np.asarray(motion_tags, dtype=object)[known], contract["sample_fps"], cov_bins=cov_bins)
    usable = sum(profile["usable_for_gate"] for profile in profiles)
    result = {
        "schema_version": 4,
        "estimator": ESTIMATOR,
        "method": method,
        "covariance_source": covariance_source,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "bootstrap_group_moment_approximate" if usable else "no_usable_profiles",
        "usable_profile_count": usable,
        "checkpoint": {**inputs["checkpoint"], "model_name": predictor.config["model"]["name"]},
        "dataset": {**inputs["dataset"], "metadata": dataset["metadata"],
                    "n_samples": len(rows), "n_scenes": len(dataset["samples"])},
        "inference": {**contract, "seed": SEED, "batch_size": batch_size,
                      "device": str(predictor.device), "checkpoint_config": predictor.config},
        "settings": _settings(method, cov_bins), "assumptions": _assumptions(contract["layout"], method),
        "fit_provenance": {
            "purpose": "calibration_fit", "selection": "complete scoring targets in supplied archive",
            "n_input": len(rows), "n_fit": int(known.sum()),
            "excluded_unavailable_motion": int((~known).sum()),
            "source_group_ids": sorted(source_groups | noise_groups),
            "source_groups": "physical scenarios; all CAV views retain their shared source_group_id",
            "predictor_training_disjointness_verified": training_view is not None,
            "evaluation_used_for_fitting": False,
            "inputs": inputs, "history_kind": histories, "history_statistics": stats,
            "covariance_source": covariance_source,
            "prediction_adapter": "COLTP runtime track/scene wrapper; original native timestamps",
        },
        "exclusions": exclusions, "profiles": profiles,
    }
    if covariance_source == "gt":
        result["fit_provenance"]["covariance_proxy"] = {
            "definition": GT_COV_FORMULA, "epsilon": GT_COV_EPSILON,
            "epsilon_unit": "m2", "trace": "squared_native_error + 2 * epsilon",
            "requires_future_gt": True, "reported_covariance_used": False,
            "prediction_space": "native unquantized predictor means",
            "target_pairing": "same calibration target and native forecast step",
            "interpretation": "realised-error-scale oracle; not conditional covariance calibration",
        }
    if noise_model is not None:
        result["fit_provenance"].update(noise_model=inputs["noise_model"], generation_seed=SEED,
            one_sample_per_original_window=True, parameter_estimation_uncertainty_in_bootstrap=False)
        result["assumptions"].update(input_scope="Gaussian-corrupted XY histories; clean scene membership and headings",
            history_length_sampling="measured category/length mixture; short contexts retain their available length",
            input_error_distribution="joint Gaussian with measured bias and full temporal covariance",
            noise_model_estimation_uncertainty_covered=False)
    counts = Counter(zip(categories, motion_tags))
    result.update({
        "risk_unit": "m2", "motion": MOTION_DEFINITION,
        "motion_counts": {
            category: {**{tag: counts[category, tag] for tag in MOTION_TAGS},
                       "unavailable": counts[category, None]}
            for category in sorted(set(categories))
        },
    })
    Certificate(result)
    for item in inputs.values():
        if _file_identity(item["path"]) != item:
            raise ValueError("Calibration input changed during certificate fitting.")
    _save_json(result, output_path)
    print("Certificate saved to: {}".format(Path(output_path).resolve()), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fit", allow_abbrev=False)
    command.add_argument("--method", choices=("motion_covariance",), default="motion_covariance")
    command.add_argument("--cov-bins", type=int,
                         help="Requested trace-quantile bins for motion_covariance (default: 10).")
    command.add_argument("--histories", choices=("clean", "gaussian"), default="clean")
    command.add_argument("--covariance-source", choices=("model", "gt"), default="model",
                         help="Covariance used to fit trace bins: predictor output or GT-derived error proxy.")
    command.add_argument("--noise-model", type=Path)
    command.add_argument("--checkpoint", required=True, type=Path)
    command.add_argument("--dataset", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--device", help="Predictor device, e.g. cpu or cuda:1.")
    command.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args(argv)
    create_certificate(args.checkpoint, args.dataset, args.output, args.method, cov_bins=args.cov_bins,
                       histories=args.histories, noise_model_path=args.noise_model,
                       device=args.device, batch_size=args.batch_size,
                       covariance_source=args.covariance_source)


if __name__ == "__main__":
    main()

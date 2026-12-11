"""Load and validate the held-out calibration set and index scoring targets.

The archive supplies observed histories, scene context and separate GT futures.
Loading preserves the supplied scenes and objects; calibration_rows indexes
eligible targets with sufficient history and complete native futures.
"""

from pathlib import Path
import pickle

import numpy as np


CONTRACT_FIELDS = (
    "obs_len", "pred_len", "sample_fps", "coordinate_frame", "coordinate_units",
    "common_coordinates", "coordinate_convention", "coordinate_transform_version",
)
COMMON_CONTRACT = {
    "coordinate_frame": "world", "coordinate_units": "meters",
    "common_coordinates": True, "coordinate_convention": "waymo_v1",
    "coordinate_transform_version": 1,
}


def _xy(values, name, allow_empty=False):
    points = np.asarray(values, dtype=np.float64)
    if allow_empty and points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2 or not np.isfinite(points).all():
        raise ValueError("{} must contain finite coordinate vectors with XY.".format(name))
    return points[:, :2]


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{} must be a nonempty string.".format(name))
    return value


def load_dataset(path):
    """Load a trusted local schema-3 archive without opening sensor files."""
    with Path(path).open("rb") as handle:
        dataset = pickle.load(handle)
    if not isinstance(dataset, dict) or not isinstance(dataset.get("metadata"), dict):
        raise ValueError("Calibration archive requires metadata and samples.")
    metadata = dataset["metadata"]
    if type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 3 or metadata.get("layout") != "scene":
        raise ValueError("Calibration requires schema_version=3, layout='scene'.")
    contract = metadata.get("input_contract")
    if (not isinstance(contract, dict) or type(contract.get("schema_version")) is not int
            or contract["schema_version"] != 1):
        raise ValueError("Archive requires input_contract schema_version=1.")
    for name in CONTRACT_FIELDS:
        if (name not in metadata or metadata[name] != contract.get(name)
                or (name != "sample_fps" and type(metadata[name]) is not type(contract.get(name)))):
            raise ValueError("metadata.{} must match input_contract.".format(name))
    for name in ("obs_len", "pred_len"):
        if type(metadata[name]) is not int or metadata[name] < (2 if name == "obs_len" else 1):
            raise ValueError("metadata.{} has an invalid length.".format(name))
    fps = metadata["sample_fps"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("metadata.sample_fps must be finite and positive.")
    for name, expected in COMMON_CONTRACT.items():
        if type(metadata[name]) is not type(expected) or metadata[name] != expected:
            raise ValueError("metadata.{} must be {!r}.".format(name, expected))
    samples = dataset.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Archive samples must be a nonempty list.")
    seen, scenario_groups = set(), {}
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError("Scene {} must be a dictionary.".format(index))
        sample_id = _identifier(sample.get("sample_id"), "sample_id")
        if sample_id in seen:
            raise ValueError("Duplicate scene sample_id: {}".format(sample_id))
        seen.add(sample_id)
        scenario = _identifier(sample.get("scenario_id"), "scenario_id")
        group = _identifier(sample.get("source_group_id"), "source_group_id")
        if scenario_groups.setdefault(scenario, group) != group:
            raise ValueError("One scenario has conflicting physical source groups.")
        scene_metadata = sample.get("metadata")
        if scene_metadata is not None:
            if not isinstance(scene_metadata, dict):
                raise ValueError("Scene metadata must be a dictionary or None.")
            for field in ("sample_fps", "coordinate_convention", "coordinate_transform_version"):
                if field in scene_metadata and scene_metadata[field] != metadata[field]:
                    raise ValueError("Scene {} conflicts with the archive contract.".format(field))
        if not isinstance(sample.get("objects"), list):
            raise ValueError("Scene objects must be a list.")
        for obj in sample["objects"]:
            if not isinstance(obj, dict):
                raise ValueError("Scene objects must be dictionaries.")
            _identifier(obj.get("agent_class"), "agent_class")
            if obj.get("track_id") is None:
                raise ValueError("Object track_id is required.")
            if any(not isinstance(obj.get(role), (bool, np.bool_))
                   for role in ("target_agent", "use_as_past", "use_as_context")):
                raise ValueError("Objects require boolean target/history/context roles.")
            if not isinstance(obj.get("current_state"), dict):
                raise ValueError("Object current_state is required.")
            _xy([obj["current_state"].get("center")], "current_state.center")
            past = _xy(obj.get("past_traj"), "past_traj", allow_empty=True)
            if len(past) >= metadata["obs_len"]:
                raise ValueError("past_traj excludes the current point and must be shorter than obs_len.")
            future = obj.get("future_traj")
            if future is not None:
                _xy(future, "future_traj", allow_empty=True)
    calibration_rows(dataset)
    return dataset


def calibration_rows(dataset):
    """Index complete scoring targets while leaving their scene context intact."""
    metadata = dataset["metadata"]
    minimum = metadata.get("required_obs_len", metadata["obs_len"])
    if type(minimum) is not int or not 2 <= minimum <= metadata["obs_len"]:
        raise ValueError("required_obs_len must be between two and obs_len.")
    rows = []
    for scene_index, sample in enumerate(dataset["samples"]):
        for object_index, obj in enumerate(sample["objects"]):
            if not obj["target_agent"] or not obj["use_as_past"]:
                continue
            past = _xy(obj["past_traj"], "past_traj", allow_empty=True)
            current = _xy([obj["current_state"]["center"]], "current_state.center")
            raw_future = obj.get("future_traj")
            future = _xy([] if raw_future is None else raw_future, "future_traj", allow_empty=True)
            if len(past) + 1 < minimum or len(future) != metadata["pred_len"]:
                continue
            rows.append({
                "scene_index": scene_index, "object_index": object_index,
                "track_id": "calibration-{}-{}".format(scene_index, object_index),
                "category": obj["agent_class"], "history": np.concatenate((past, current)),
                "future": future, "source_group_id": sample["source_group_id"],
            })
    if not rows:
        raise ValueError("Archive has no targets with sufficient history and complete futures.")
    return rows

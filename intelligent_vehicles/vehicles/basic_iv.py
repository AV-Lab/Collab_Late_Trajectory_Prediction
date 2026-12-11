#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  8 14:11:22 2024

@author: nadya
"""

import torch
import os
import time
import time
import numpy as np

from intelligent_vehicles.vehicles.dataloader import TrajDataloader
from intelligent_vehicles.perception.detectors.initialize import initialize_detector
from intelligent_vehicles.perception.trackers.initialize import initialize_tracker
from intelligent_vehicles.perception.predictors.initialize import initialize_predictor
from intelligent_vehicles.objectstore import initialize_prediction_map
from calibration.gt_cov_certificate import compute_gt_covariances
from calibration.motion_cov_certificate import classify_motion
from calibration.lookup import Certificate
from evaluation.matching import match_predictions


class BasicIV:
    """ 
    Intelligent agent class.
    
    Parameters:
        name (str): Name of the agent.
        data_folder (str, optional): Folder for data.
        dataloader (object, optional): Dataloader object.
        predictor (object, optional): Predictor object.
        prediction_map (object, optional): Agent-level prediction map.
    """
    

    def _init_dataloader(self, data_file, sensors, fps, load_lidar):
        return TrajDataloader(data_file, sensors, fps, load_lidar)

    def _init_detector(self, detector_config):
        print(f"Initializing detector with config: {detector_config}")
        self.detector = initialize_detector(detector_config)

    def _init_tracker(self, tracker_config):
        print(f"Initializing tracker with config: {tracker_config}")
        self.tracker = initialize_tracker(tracker_config)

    def _init_predictor(self, predictor_config):
        print(f"Initializing predictor with config: {predictor_config}")
        self.predictor = initialize_predictor(predictor_config)

    def _init_certificate(self, predictor_config):
        self.risk_input = predictor_config.get("risk_input", "model_cov")
        path = predictor_config.get("calibration_certificate")
        self.certificate = None
        if self.risk_input == "gt_risk" or path is None:
            return
        expected = {
            "layout": predictor_config["layout"],
            "obs_len": self.observed_past, "pred_len": self.prediction_horizon,
            "sample_fps": self.fps,
            "mode_selection": "runtime_output_index_0",
            "alignment_policy": "native_forecast_timestamps",
            "coordinate_frame": "world", "coordinate_units": "meters",
            "coordinate_convention": "waymo_v1", "common_coordinates": True,
            "coordinate_transform_version": 1,
        }
        self.certificate = Certificate.from_file(
            path, checkpoint_path=predictor_config["checkpoint"], expected=expected,
        )
        expected_source = {"model_cov": "model", "gt_cov": "gt"}.get(self.risk_input)
        if (expected_source is not None
                and self.certificate.document.get("covariance_source", "model") != expected_source):
            raise ValueError("Certificate covariance source does not match predictor.risk_input.")
        
    def _init_prediction_map(self):
        print("Initializing prediction map")
        self.prediction_map = initialize_prediction_map()
    
    def run_detector(self, t, frame_data, calibration, scenario=None):
        if hasattr(self.detector, "load_detections") and self.detector.load_detections:
            detections = self.detector.detect(scenario, t)
        else:
            detections = self.detector.detect(frame_data)
            
        return detections 

    def run_tracker(self, detections):
        self.tracker.track(detections)
        tracklets = self.tracker.get_tracked_objects()
        return tracklets
    

    def run_predictor(self, tracklets, sim_time_s):
        # measure start time
        pred_ts_ms = int(round(sim_time_s * 1000.0))
        past_trajs = self.predictor.format_input(tracklets)       
        mean_trajs, cov_trajs = self.predictor.predict(past_trajs)
        self.prediction_map.update_by_predictor(tracklets, mean_trajs, cov_trajs, pred_ts_ms)
        self._annotate_certificates(tracklets, pred_ts_ms)
        predictions = self.prediction_map.extract_predictions()
        return predictions

    def _annotate_certificates(self, tracklets, pred_ts_ms):
        """Select bounds once on fresh native forecasts, using predictor history."""
        if self.certificate is None:
            return
        histories = {
            tracklet["id"]: [[float(record.x), float(record.y)]
                             for record in tracklet["tracklet"][-self.observed_past:]]
            for tracklet in tracklets
        }
        predictions = [prediction
                       for prediction in self.prediction_map.extract_predictions(category_II_nodes=False)
                       if prediction["timestamp"] == pred_ts_ms]
        gt_cov = getattr(self, "risk_input", "model_cov") == "gt_cov"
        targets = self._gt_targets_for_predictions(predictions, pred_ts_ms) if gt_cov else {}
        for prediction in predictions:
            forecast = prediction["prediction"]
            timestamps = sorted(forecast["pred"])
            motion_tag = classify_motion(
                histories[prediction["id"]],
                [forecast["pred"][t] for t in timestamps],
                self.observed_past,
            )
            truth = targets.get(prediction["id"])
            if gt_cov and truth is None:
                selected = [None] * len(timestamps)
            else:
                if gt_cov:
                    lookup_covariances = compute_gt_covariances(
                        [forecast["pred"][t] for t in timestamps], truth,
                    )
                else:
                    lookup_covariances = [forecast["cov"][t] for t in timestamps]
                selected = self.certificate.trajectory_bounds(
                    prediction["category"],
                    [int(round(float(t) * 1000.0)) for t in timestamps],
                    lookup_covariances,
                    motion_tag=motion_tag,
                )
            forecast.update(
                bounds=dict(zip(timestamps, selected)), motion_tag=motion_tag,
                risk_unit="m2", certificate_id=self.certificate.certificate_id,
                certificate_method=self.certificate.method,
            )

    def _match_predictions_to_gt(self, predictions):
        """Match local current-state boxes to one-to-one GT identities."""
        if not predictions or not 0 < self.loader.current_frame <= len(self.loader.timestamps):
            return {}
        frame = self.loader.loaded_frames[self.loader.timestamps[self.loader.current_frame - 1]]
        ground_truth = {
            label["obj_id"]: {
                "category": label["label"],
                "current_state": [label[key] for key in
                                  ("x", "y", "z", "length", "width", "height", "yaw")],
            }
            for label in frame["labels"]
        }
        matches, _, _ = match_predictions(predictions, ground_truth, .7)
        return {predictions[index]["id"]: gt_id for gt_id, index in matches}

    def _gt_targets_for_predictions(self, predictions, pred_ts_ms):
        """Match current local objects, then collect exact native-step GT XY."""
        identities = self._match_predictions_to_gt(predictions)
        targets = {}
        for prediction in predictions:
            if prediction["id"] not in identities:
                continue
            gt_id = identities[prediction["id"]]
            times = [pred_ts_ms + int(round(float(t) * 1000.0))
                     for t in sorted(prediction["prediction"]["pred"])]
            positions = self.loader.ground_truth_positions(gt_id, times, pred_ts_ms)
            if times and all(t in positions for t in times):
                targets[prediction["id"]] = np.stack([positions[t] for t in times])
        return targets

    def _compute_gt_risk_bounds(self, means, targets):
        """Exact squared XY errors for forecasts at matching GT timestamps."""
        means, targets = np.asarray(means, dtype=float), np.asarray(targets, dtype=float)
        if (means.ndim != 2 or means.shape[1] != 2 or targets.shape != means.shape
                or not np.isfinite(means).all() or not np.isfinite(targets).all()):
            raise ValueError("GT-risk requires matching finite (T, 2) means and targets.")
        try:
            with np.errstate(over="raise", invalid="raise"):
                errors = np.sum((means - targets) ** 2, axis=1)
        except FloatingPointError as error:
            raise ValueError("GT-risk squared errors must be finite.") from error
        return [{"lower": float(error), "upper": float(error)} for error in errors]
    
    def reset_time_steps(self):
        self.starting_time = 0.0  
        self.next_observation_time = self.starting_time  
        self.next_prediction_time = self.starting_time + 1.0  
    
    def reset(self):
        self.reset_time_steps()
        self.tracker.reset()
        self.prediction_map.reset()
    
    def ego_motion_compensation(self, detections, calibration):
        """
        Convert detector-frame boxes to world frame (position + heading).
        """
    
        T_lw = np.array(calibration["ego_to_world"]) @ np.array(calibration["lidar_to_ego"])
        if getattr(self.detector, "reflect_lidar_y", False):
            T_lw = T_lw @ np.diag([1.0, -1.0, 1.0, 1.0])
        R_lw = T_lw[:3, :3]
        max_distance_m = getattr(self.detector, "max_distance_m", None)
        ego_xy = np.asarray(calibration["ego_to_world"])[:2, 3]

        compensated = []
        for det in detections:
            pos_lidar = np.array([det["x"], det["y"], det["z"], 1.0])
            pos_world = T_lw @ pos_lidar
            if (max_distance_m is not None
                    and np.linalg.norm(pos_world[:2] - ego_xy) > max_distance_m + 1e-6):
                continue
    
            heading_world = R_lw @ np.array([np.cos(det["yaw"]), np.sin(det["yaw"]), 0.0])
            yaw_world = np.arctan2(heading_world[1], heading_world[0])
    
            new_det = det.copy()
            new_det["x"], new_det["y"], new_det["z"] = pos_world[:3]
            new_det["yaw"] = yaw_world
            compensated.append(new_det)
    
        return compensated
        
    def __init__(self, 
                 name, 
                 detector_config, 
                 tracker_config, 
                 predictor_config, 
                 parameters, 
                 sensors, 
                 data,
                 clock_step,
                 load_lidar):
    
        self.name = name
        self.cur_location = None
        self.cur_velocity = None
        self.cur_yaw = None
        self.load_gt_detections = False

        # timing/init
        self.reset_time_steps()

        # params
        self.fps = parameters["fps"]
        self.tracking_buffer_s = parameters["tracking_buffer_s"]
        self.observed_past_s = parameters["observed_past_s"]
        self.prediction_horizon_s = parameters["prediction_horizon_s"]
        self.device = parameters["device"]
        self.gt_control_mode = parameters.get("gt_control")

        self.tracking_buffer = round(self.tracking_buffer_s * self.fps)
        self.observed_past = round(self.observed_past_s * self.fps)
        self.prediction_horizon = round(self.prediction_horizon_s * self.fps)
        self.prediction_frequency = self.fps
        
        detector_config["device"] = self.device
        predictor_config["device"] = self.device
        tracker_config["tracking_history"] = self.tracking_buffer
        tracker_config["observed_past"] = self.observed_past
        tracker_config["fps"] = self.fps
        predictor_config["observed_past"] = self.observed_past
        predictor_config["prediction_horizon"] = self.prediction_horizon
        predictor_config["fps"] = self.fps
        
        # intialize predictor         
        self._init_predictor(predictor_config)
        self._init_certificate(predictor_config)
        self.prediction_sampling = self.fps
        self.obs_period  = 1.0 / self.fps
        self.pred_period = 1.0 / self.fps
        self.delta       = clock_step

        # intialize detector, tracker, prediction map
        self._init_detector(detector_config)
        self._init_tracker(tracker_config)
        self._init_prediction_map()
        
        self.loader = self._init_dataloader(data, sensors, self.fps, load_lidar)
    
    
    def run(self, t, scenario=None):
        response = None
        
        if (t + self.delta) >= self.next_observation_time:
            frame_data = self.loader.get_frame_data(t)
            self.next_observation_time += self.obs_period
            
            if frame_data is None:
                print(f"Vehicle {self.name} left the scene.")
                return None
            
            # if we received observation 
            ego_state = frame_data["ego_state"]
            calibration = frame_data["calibration"]
            trajectories = frame_data["trajectories"]
            point_cloud = frame_data["lidar"]
                 
            # update location
            if ego_state is not None:
                self.cur_location = ego_state

            # Run detection            
            detections = self.run_detector(t, frame_data, calibration, scenario)
            if not self.detector.global_coordinates:
                detections = self.ego_motion_compensation(detections, calibration)
                
            # Update the tracker 
            tracklets = self.run_tracker(detections)

            # Due-or-late gate for prediction            
            if (t + self.delta) >= self.next_prediction_time:
                if len(tracklets) > 0:
                    predictions = self.run_predictor(tracklets, t)
                    response = {
                        "predictions": predictions,
                        "detections": detections,
                        "timestamp_ms": int(round(t * 1000.0)),
                        "fps": self.fps,
                        "observation_length": self.observed_past,
                        "lidar_path": frame_data.get("lidar_path"),
                        "tracklets": tracklets,
                        "trajectories": trajectories,
                        "point_cloud": point_cloud,
                        "ego_state": ego_state,
                        "calibration": calibration,
                    }
                self.next_prediction_time += self.pred_period  
            
        return response

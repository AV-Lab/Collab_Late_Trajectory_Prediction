#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Mar 16 23:18:44 2024

@author: nadya
"""


import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

# Select the output root before modules bind their runtime/logging paths.
if __name__ == "__main__":
    output_options = argparse.ArgumentParser(add_help=False)
    output_options.add_argument("--output-dir")
    output_args, _ = output_options.parse_known_args()
    if output_args.output_dir is not None:
        os.environ["COLTP_OUTPUT_DIR"] = output_args.output_dir

from parser import (load_config, parse_config)
from intelligent_vehicles.initialize import initialize_vehicles

from evaluation import Evaluator
from evaluation.gt_calibration import GTCalibrationExperiment
from evaluation.evaluator import _json_value
from evaluation.matching import match_predictions
from evaluation.paths import OUTPUTS_DIR
import numpy as np
import time
import threading, zmq
import warnings
warnings.filterwarnings("ignore")
_PROXY_THREAD = None

def ensure_proxy_started(channel_root: str):
    global _PROXY_THREAD
    if _PROXY_THREAD and _PROXY_THREAD.is_alive():
        return
    ctx = zmq.Context.instance()
    xsub = ctx.socket(zmq.XSUB); xsub.bind(f"{channel_root}.in")
    xpub = ctx.socket(zmq.XPUB); xpub.bind(f"{channel_root}.out")
    xsub.setsockopt(zmq.RCVHWM, 100)
    xpub.setsockopt(zmq.SNDHWM, 100)
    _PROXY_THREAD = threading.Thread(target=zmq.proxy, args=(xsub, xpub), daemon=True)
    _PROXY_THREAD.start()
    print(f"[Proxy] XSUB bound {channel_root}.in | XPUB bound {channel_root}.out")

def parse_configuration(config_path, *, gt_control=None):
    try:
        config = load_config(config_path)
        parsed = parse_config(config, gt_control=gt_control)
        if gt_control is not None:
            for vehicle in parsed["vehicles"].values():
                vehicle["parameters"]["gt_control"] = gt_control
        return parsed
        
    except (FileNotFoundError, ValueError) as e:
        print(f"Error parsing config: {e}")
        raise


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    parser.add_argument("--viz", choices=("2d", "3d"),
                        help="Enable top-down 2D or existing 3D trajectory visualization.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR,
                        help="Directory for metrics and plots.")
    parser.add_argument("--channel-root", default="ipc:///tmp/prediction",
                        help="ZMQ channel root; use a different root for parallel runs.")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--gt-calibration", action="store_true",
                          help="Compare original fusion with pointwise GT calibration of Category I ego/sharing and Category II sharing covariance (gp_vector only).")
    controls.add_argument("--gt-control", choices=("exact-risk", "covariance"),
                          help="Run a paired Category L cross-bound control using exact GT risks or GT covariance proxies.")
    parser.add_argument("--fusion-workers", type=int, default=None,
                        help="Number of CPU processes for independent vector-GP nodes (1: sequential).")
    args = parser.parse_args()
    if args.fusion_workers is not None and args.fusion_workers < 1:
        parser.error("--fusion-workers must be at least 1.")
    return args


def apply_fusion_options(ego_config, *, workers=None, gt_calibration=False, gt_control=None):
    """Apply CLI overrides to category branches before vehicle initialization."""
    fusion_configs = [ego_config.get(category, {}).get("fusion", {})
                      for category in ("category_l", "category_s")]
    if gt_control is not None:
        if gt_calibration:
            raise ValueError("--gt-control and --gt-calibration are mutually exclusive.")
        if gt_control not in ("exact-risk", "covariance"):
            raise ValueError("--gt-control must be exact-risk or covariance.")
        local = fusion_configs[0]
        if (ego_config["type"] != "aggregating" or local.get("type") != "linear_fusion_cross"
                or "cap" in local):
            raise ValueError("--gt-control requires an aggregating ego with uncapped category_l linear_fusion_cross.")
    if workers is not None:
        vector_configs = [fusion for fusion in fusion_configs
                          if fusion.get("type") == "gp_vector"]
        if ego_config["type"] != "aggregating" or not vector_configs:
            raise ValueError("--fusion-workers requires an aggregating ego vehicle with gp_vector fusion.")
        for branch in vector_configs:
            branch["workers"] = workers
    if gt_calibration and (
        ego_config["type"] != "aggregating"
        or any(fusion.get("type") != "gp_vector" for fusion in fusion_configs)
    ):
        raise ValueError("--gt-calibration requires gp_vector fusion for both category_l and category_s.")


def attach_evaluation_timestamps(response, vehicle):
    """Attach exact future frame times to the inputs measured by evaluation."""
    predictions = [prediction for prediction in response["predictions"]
                   if "fusion_inputs" in prediction]
    if not predictions:
        return
    frame_index = vehicle.loader.current_frame - 1
    frame_time = vehicle.loader.timestamps[frame_index]
    horizon = vehicle.predictor.prediction_horizon
    gt_times_ms = [vehicle.last_prediction_timestamp + int(round(1000 * (t - frame_time)))
                   for t in vehicle.loader.timestamps[frame_index + 1:frame_index + 1 + horizon]]
    for prediction in predictions:
        prediction["gt_future_timestamps_ms"] = gt_times_ms


if __name__ == '__main__':
    args = parse_arguments()
    args.output_dir = args.output_dir.resolve()
    
    channel_root = args.channel_root
    
    config_path = args.config
    print(f"Loading configuration from: {config_path}")
    configuration = parse_configuration(config_path, gt_control=args.gt_control)
    ego_config = configuration["vehicles"][configuration["ego_vehicle"]]
    apply_fusion_options(ego_config, workers=args.fusion_workers,
                         gt_calibration=args.gt_calibration, gt_control=args.gt_control)
    print("Config parsed successfully")
    if any(vehicle["type"] != "basic" for vehicle in configuration["vehicles"].values()):
        ensure_proxy_started(channel_root)
    
    dt = 0.02               # step in seconds
    clock_step =  dt / 2
    
    ego_vehicle = None
    vehicles = []
    visualizer = None
    linear_audit_file = None
    stopped_by_viewer = False
    try:
        scenarios, ego_vehicle, vehicles = initialize_vehicles(
            configuration,
            clock_step,
            channel_root,
            visualize=args.viz == "3d",
        )
        
        # parameters
        pred_len = ego_vehicle.predictor.prediction_horizon
        past_len = ego_vehicle.predictor.observed_past
    
        evaluator = Evaluator(
            prediction_horizon=pred_len,
            observation_length=past_len,
            sample_fps=ego_vehicle.predictor.fps,
            output_dir=args.output_dir,
        )
        control_evaluator = None
        calibration_experiment = None
        linear_control = None
        linear_control_dir = None
        if args.gt_calibration:
            calibration_experiment = GTCalibrationExperiment(
                fuse_pools=ego_vehicle.fuse_pools, ego_vehicle=ego_vehicle.name,
                prediction_horizon=pred_len, covariance_jitter=evaluator.covariance_jitter,
            )
            ego_vehicle.fusion_observer = calibration_experiment.capture
            evaluator.run_metadata.update(condition="original", gt_calibration=False)
            control_evaluator = Evaluator(
                prediction_horizon=pred_len, observation_length=past_len,
                sample_fps=ego_vehicle.predictor.fps,
                iou_threshold=evaluator.iou_threshold, covariance_jitter=evaluator.covariance_jitter,
                output_dir=args.output_dir / "gt_control",
                run_metadata=dict(condition="gt_control", gt_calibration=True,
                                  gt_calibration_categories=["category_I", "category_II"],
                                  gt_control_variance_floor_m2=1e-6),
            )
            audit_path = control_evaluator.output_dir / "covariance_changes.jsonl"
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text("")
        if args.gt_control is not None:
            from evaluation.gt_calibration import LinearGTControlExperiment

            linear_control = LinearGTControlExperiment(
                mode=args.gt_control, ego_vehicle=ego_vehicle.name,
                prediction_horizon=pred_len,
                certificates={vehicle.name: vehicle.certificate for vehicle in [ego_vehicle, *vehicles]
                              if vehicle.certificate is not None},
                target_lookup=ego_vehicle.loader.ground_truth_positions,
                gate_ratio=ego_config["category_l"]["fusion"].get("gate_ratio", 1.0),
            )
            ego_vehicle.fusion_observer = linear_control.capture
            linear_control_dir = args.output_dir / ("gt_control_" + args.gt_control)
            linear_control_dir.mkdir(parents=True, exist_ok=True)
            linear_audit_file = (linear_control_dir / "decisions.jsonl").open("w")
            evaluator.run_metadata.update(gt_control_mode=args.gt_control)
        if args.viz == "2d":
            from visualization.bev_visualize import BEVVisualizer
            from visualization.scene import build_scene
            from intelligent_vehicles.vehicles.dataloader import TrajDataloader

            visualizer = BEVVisualizer(
                output_dir=args.output_dir / "visualizations",
                lidar_loader=TrajDataloader.load_lidar_points,
                vehicle_names=configuration["vehicles"],
            )
        elif args.viz == "3d":
            from visualization.trajectory_visualize import PredictorVisualizer

            visualizer = PredictorVisualizer()
     
        for scenario, (number_of_vehicles, sim_time) in scenarios.items():
            if args.viz == "2d":
                visualizer.reset()
            # first preload all data for scenario
            ego_vehicle.reset()
            res = ego_vehicle.loader.preload_data(scenario)
            if not res:
                raise ValueError(f"Scenario '{scenario}' not found in dataset, for ego-vehicle it must be present.")
            
            print(f"For ego_vehicle {ego_vehicle.name} scnerio {scenario} is loaded")
            N = min(len(vehicles), number_of_vehicles-1)
            print(f"Total number of vehicles apart from ego: {N}")
            for iv in vehicles[:N]:
                iv.reset()
                iv.loader.preload_data(scenario)
                print(f"For {iv.name} scnerio {scenario} is loaded")
        
            t_global = 0.0
            prediction_frame_index = 0
            evaluator.begin_scenario(scenario)
            if control_evaluator is not None:
                control_evaluator.begin_scenario(scenario)
            if linear_control is not None:
                linear_control.begin_scenario(scenario)
        
            # run global_clock (sequential, ego advances time)
            while t_global < sim_time:
                # step all other vehicles at current sim-time
                for iv in vehicles[:N]:
                    iv.run(t_global, scenario)
                # step ego at current sim-time
                response = ego_vehicle.run(t_global, scenario)
                if response is not None:
                    attach_evaluation_timestamps(response, ego_vehicle)
                    associations = None
                    if args.viz == "2d" or control_evaluator is not None or linear_control is not None:
                        associations = match_predictions(
                            response["predictions"], response["trajectories"], evaluator.iou_threshold,
                        )
                    forecasts = evaluator.compute(response, associations=associations)
                    if control_evaluator is not None:
                        controlled = calibration_experiment.build_response(
                            response, associations[0],
                        )
                        control_evaluator.compute(controlled, associations=associations)
                        with audit_path.open("a") as audit_file:
                            for audit in controlled["gt_control_changes"]:
                                audit.update(scenario=scenario, frame_index=prediction_frame_index)
                                audit_file.write(json.dumps(_json_value(audit), allow_nan=False) + "\n")
                    if linear_control is not None:
                        controlled = linear_control.build_response(response, associations[0])
                        for audit in controlled["gt_control_changes"]:
                            record = dict(audit, scenario=scenario, frame_index=prediction_frame_index)
                            linear_audit_file.write(json.dumps(_json_value(record), allow_nan=False) + "\n")
                
                    if args.viz == "2d":
                        scene = build_scene(
                            scenario, response["timestamp_ms"], ego_vehicle.name,
                            {ego_vehicle.name: response},
                            associations=associations,
                            received_vehicle_poses=getattr(ego_vehicle, "received_vehicle_poses", {}),
                            iou_threshold=evaluator.iou_threshold,
                        )
                        if not visualizer.update(scene):
                            stopped_by_viewer = True
                            evaluator.run_metadata["stopped_by_viewer"] = True
                            break
                    elif visualizer is not None:
                        visualizer.visualize_forecasts(
                            point_cloud=response["point_cloud"],
                            ego_pose=response["ego_state"],
                            calibration=response["calibration"],
                            forecasts=forecasts,
                            show_past=True,
                            show_future=True,
                            show_missing=True,
                            show_false=True,
                            sigma_scale=1.0
                        )
                    prediction_frame_index += 1

                # advance sim-time
                t_global += dt
            
            evaluator.end_scenario()
            if control_evaluator is not None:
                control_evaluator.end_scenario()
            if linear_audit_file is not None:
                linear_audit_file.flush()
            if args.viz == "2d" and visualizer.closed:
                break
        if control_evaluator is None:
            evaluator.evaluate()
        else:
            evaluator.evaluate(gt_control=control_evaluator.evaluate(print_results=False))
        if linear_control is not None:
            linear_control.evaluate(linear_control_dir)

    finally:
        with ExitStack() as cleanup:
            for resource in [ego_vehicle, *vehicles, visualizer, linear_audit_file]:
                close = getattr(resource, "close", None)
                if callable(close):
                    cleanup.callback(close)

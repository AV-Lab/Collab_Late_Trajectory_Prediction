#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Mar 16 23:18:44 2024

@author: nadya
"""


import argparse
from contextlib import ExitStack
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
from intelligent_vehicles.initialize import initialize_vehicles, vehicle_slot

from evaluation import Evaluator
from evaluation.matching import match_predictions
from evaluation.paths import OUTPUTS_DIR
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

def parse_configuration(config_path):
    try:
        config = load_config(config_path)
        return parse_config(config)
        
    except (FileNotFoundError, ValueError) as e:
        print(f"Error parsing config: {e}")
        raise


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the YAML configuration file.")
    parser.add_argument("--viz", choices=("2d", "3d"),
                        help="Enable top-down 2D or existing 3D trajectory visualization.")
    parser.add_argument("--save-replay", action="store_true",
                        help="Save BEV scenes and fusion decisions for offline replay.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR,
                        help="Directory for metrics and plots.")
    parser.add_argument("--channel-root", default="ipc:///tmp/prediction",
                        help="ZMQ channel root; use a different root for parallel runs.")
    return parser.parse_args()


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
    configuration = parse_configuration(config_path)
    ego_config = configuration["vehicles"][configuration["ego_vehicle"]]
    print("Config parsed successfully")
    if any(vehicle["type"] != "basic" for vehicle in configuration["vehicles"].values()):
        ensure_proxy_started(channel_root)
    
    dt = 0.02               # step in seconds
    clock_step =  dt / 2
    
    ego_vehicle = None
    vehicles = []
    visualizer = None
    recorder = None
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

        local_fusion = ego_config.get("category_l", {}).get("fusion", {})
        evaluator = Evaluator(
            prediction_horizon=pred_len,
            observation_length=past_len,
            sample_fps=ego_vehicle.predictor.fps,
            output_dir=args.output_dir,
            run_metadata={"category_l_fusion": dict(local_fusion)},
        )
        if args.save_replay or args.viz == "2d":
            from visualization.scene import build_scene
        if args.save_replay:
            from visualization.replay import ReplayRecorder

            recorder = ReplayRecorder(args.output_dir / "replay", configuration["vehicles"])
            evaluator.run_metadata["replay"] = "replay"
        if args.viz == "2d":
            from visualization.bev_visualize import BEVVisualizer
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
            active_vehicles = [iv for iv in vehicles
                               if vehicle_slot(iv.name) < number_of_vehicles]
            print(f"Total number of vehicles apart from ego: {len(active_vehicles)}")
            for iv in active_vehicles:
                iv.reset()
                iv.loader.preload_data(scenario)
                print(f"For {iv.name} scnerio {scenario} is loaded")
        
            t_global = 0.0
            prediction_frame_index = 0
            evaluator.begin_scenario(scenario)
        
            # run global_clock (sequential, ego advances time)
            while t_global < sim_time:
                # step all other vehicles at current sim-time
                for iv in active_vehicles:
                    iv.run(t_global, scenario)
                # step ego at current sim-time
                response = ego_vehicle.run(t_global, scenario)
                if response is not None:
                    attach_evaluation_timestamps(response, ego_vehicle)
                    associations = None
                    if recorder is not None or args.viz == "2d":
                        associations = match_predictions(
                            response["predictions"], response["trajectories"], evaluator.iou_threshold,
                        )
                    forecasts = evaluator.compute(response, associations=associations)
                
                    if recorder is not None or args.viz == "2d":
                        scene = build_scene(
                            scenario, response["timestamp_ms"], ego_vehicle.name,
                            {ego_vehicle.name: response},
                            associations=associations,
                            received_vehicle_poses=getattr(ego_vehicle, "received_vehicle_poses", {}),
                            iou_threshold=evaluator.iou_threshold,
                        )
                        if recorder is not None:
                            recorder.write(scene, prediction_frame_index, ego_vehicle)
                    if args.viz == "2d":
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
            if args.viz == "2d" and visualizer.closed:
                break
        evaluator.evaluate()

    finally:
        with ExitStack() as cleanup:
            for resource in [ego_vehicle, *vehicles, visualizer, recorder]:
                close = getattr(resource, "close", None)
                if callable(close):
                    cleanup.callback(close)

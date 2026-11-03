"""Ground-truth covariance and risk controls on copied fusion inputs."""

from collections import Counter
from copy import deepcopy

import numpy as np
import torch

from evaluation.uncertainty_accumulator import prepare_uncertainty_batch


def pointwise_gt_covariances(means, covariances, timestamps_ms, targets_by_timestamp,
                            *, max_steps, jitter=1e-6, variance_floor=1e-6):
    """Replace supported, originally valid covariances with per-point GT error.

    Each replacement is ``diag(max((target - mean)**2, variance_floor))``;
    no residuals are averaged or centered. Absolute timestamps must match GT
    exactly. Duplicate/nonfinite timestamps, absent GT, and invalid uncertainty
    samples retain their original values. The returned list is a separate copy;
    an entirely missing covariance input returns ``None`` unchanged.
    """
    if not isinstance(max_steps, (int, np.integer)) or isinstance(max_steps, bool) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer.")
    variance_floor = float(variance_floor)
    if not np.isfinite(variance_floor) or variance_floor <= 0:
        raise ValueError("Variance floor must be finite and positive.")
    jitter = float(jitter)
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("Covariance jitter must be finite and nonnegative.")
    means = np.asarray(means, dtype=np.float64)
    if means.shape == (0,):
        means = means.reshape(0, 2)
    if means.ndim != 2 or means.shape[1] != 2:
        raise ValueError("Means must have shape [N, 2].")
    count = len(means)
    timestamps_ms = list(timestamps_ms)
    if len(timestamps_ms) != count:
        raise ValueError("Means, covariances, and timestamps must have equal lengths.")
    copied = None if covariances is None else deepcopy(list(covariances))
    if copied is not None and len(copied) != count:
        raise ValueError("Means, covariances, and timestamps must have equal lengths.")
    covariance_array = np.full((count, 2, 2), np.nan, dtype=np.float64)
    for index, value in enumerate(copied or []):
        if value is not None:
            matrix = np.asarray(value, dtype=np.float64)
            if matrix.shape != (2, 2):
                raise ValueError("Each position covariance must have shape [2, 2].")
            covariance_array[index] = matrix
    times = []
    for value in timestamps_ms:
        timestamp = float(value) if value is not None else np.nan
        times.append(timestamp if np.isfinite(timestamp) else None)
    counts = Counter(times)
    exclusions = Counter()
    selected = []
    for index, timestamp in enumerate(times):
        if timestamp is None:
            exclusions["nonfinite_timestamp"] += 1
        elif counts[timestamp] > 1:
            exclusions["duplicate_timestamp"] += 1
        elif timestamp not in targets_by_timestamp:
            exclusions["no_matching_gt_timestamp"] += 1
        else:
            selected.append(index)
    selected.sort(key=lambda index: times[index])
    selected = selected[:max_steps]
    audit = dict(total_points=count, modified_points=0, unmodified_points=count,
                 modified_indices=[], supported_timestamps_ms=[],
                 alignment_exclusions=dict(exclusions), covariance_exclusions={},
                 variance_before_floor=None, variance_after_floor=None,
                 floored_coordinates=0)
    if selected:
        batch = prepare_uncertainty_batch(
            means[selected],
            np.asarray([targets_by_timestamp[times[index]] for index in selected], dtype=np.float64),
            covariance_array[selected], jitter=jitter,
            timestamps=np.asarray([times[index] / 1000 for index in selected]),
        )
        audit["covariance_exclusions"] = batch.exclusion_counts
        indices = [selected[index] for index in batch.valid_indices]
        if indices:
            with np.errstate(over="ignore", invalid="ignore"):
                variances = (batch.targets - batch.means) ** 2
            if not np.isfinite(variances).all():
                raise ValueError("Nonfinite GT-derived variance.")
            floored = np.maximum(variances, variance_floor)
            for index, variance in zip(indices, floored):
                copied[index] = np.diag(variance).tolist()
            audit.update(modified_points=len(indices), unmodified_points=count - len(indices),
                         modified_indices=indices,
                         supported_timestamps_ms=[times[index] for index in indices],
                         variance_before_floor=variances.tolist(),
                         variance_after_floor=floored.tolist(),
                         floored_coordinates=int(np.count_nonzero(variances < variance_floor)))
    return copied, audit


class GTCalibrationExperiment:
    """Replay fusion with GT-derived covariance copies on fixed associations."""

    def __init__(self, fuse_pools, ego_vehicle, prediction_horizon, covariance_jitter=1e-6):
        self.fuse_pools = fuse_pools
        self.ego_vehicle = ego_vehicle
        self.prediction_horizon = prediction_horizon
        self.covariance_jitter = covariance_jitter
        self._frame = None

    def capture(self, ego_ts, pools):
        """Capture the complete ordered frame before the original fusion call."""
        self._frame = (list(ego_ts), deepcopy(pools), torch.get_rng_state().clone())

    def build_response(self, response, matches):
        """Fuse covariance-modified copies on the original evaluator associations.

        Category I updates ego and sharing covariance; Category II updates
        sharing covariance only because it has no ego forecast.
        The normal response and live prediction map retain the original run.
        The control uses the same GP initialization without advancing its RNG.
        """
        if self._frame is None:
            raise RuntimeError("GT calibration requires an enabled, unconsumed prediction frame.")
        ego_ts, inputs, rng_state = self._frame
        self._frame = None
        controlled = dict(response, predictions=deepcopy(response["predictions"]))
        audits, changed_ids = [], set()

        for gt_id, index in matches:
            prediction = controlled["predictions"][index]
            node_id = prediction["id"]
            if node_id not in inputs:
                continue
            timestamp, ego, pool, node_type = inputs[node_id]
            if node_type not in (1, 2) or not pool or not prediction.get("fused_prediction"):
                continue
            future = response["trajectories"][gt_id]["future"][:self.prediction_horizon]
            targets = dict(zip(prediction["gt_future_timestamps_ms"][:len(future)],
                               [np.asarray(point, dtype=np.float64)[:2] for point in future]))

            def replace(means, covariances, times, origin_ms, role, vehicle, object_id, pool_index):
                absolute_times = [int(origin_ms) + int(round(1000 * float(t)))
                                  if np.isfinite(float(t)) else None for t in times]
                new_covariances, audit = pointwise_gt_covariances(
                    means, covariances, absolute_times, targets,
                    max_steps=self.prediction_horizon, jitter=self.covariance_jitter,
                )
                audit.update(role=role, source_vehicle=vehicle, source_object_id=object_id,
                             target_id=node_id, ground_truth_id=gt_id, origin_ms=origin_ms,
                             pool_index=pool_index,
                             fusion_category="category_I" if node_type == 1 else "category_II")
                audits.append(audit)
                return new_covariances

            if node_type == 1:
                keys = sorted(ego["pred"], key=float)
                covariances = replace(
                    [ego["pred"][key] for key in keys], [ego["cov"][key] for key in keys],
                    keys, timestamp, "ego", self.ego_vehicle, node_id, None,
                )
                for key, covariance in zip(keys, covariances):
                    ego["cov"][key] = covariance
                prediction["prediction"] = ego
            for pool_index, remote in enumerate(pool):
                remote["cov"] = replace(
                    remote["xy"], remote["cov"], remote["t"], remote["origin_ms"],
                    "sharing", remote["source_vehicle"], remote["source_object_id"], pool_index,
                )
            prediction["fusion_inputs"] = pool
            changed_ids.add(node_id)

        if changed_ids:
            # Replay the whole ordered frame so every node keeps its GP RNG position.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(rng_state)
                fused = self.fuse_pools(ego_ts, inputs)
            for prediction in controlled["predictions"]:
                if prediction["id"] in changed_ids:
                    prediction["fused_prediction"] = fused[prediction["id"]]
        controlled["gt_control_changes"] = audits
        return controlled


class _UnavailableGTControl(ValueError):
    pass


class LinearGTControlExperiment:
    """Paired Category L diagnostics on copied inputs and receiver-reference GT.

    ``exact-risk`` injects aligned realised risks without certificate lookup.
    ``covariance`` looks up the unchanged certificates using an isotropic
    error-scale proxy at native, decoded forecast steps, then transfers those
    P/L/U tuples using the original alignment's selected native horizons.
    Geometric associations and packet order stay fixed; risk-dependent packet
    eligibility, inverse-risk weights and gate decisions are recomputed.
    """

    def __init__(self, mode, ego_vehicle, prediction_horizon, certificates=None,
                 target_lookup=None, gate_ratio=1.0):
        from intelligent_vehicles.fusion.linear_fusion_cross import LinearFusionCross

        if mode not in ("exact-risk", "covariance"):
            raise ValueError("Unknown linear GT control mode.")
        if (isinstance(prediction_horizon, bool) or not isinstance(prediction_horizon, int)
                or prediction_horizon < 1):
            raise ValueError("prediction_horizon must be a positive integer.")
        self.mode, self.ego_vehicle = mode, ego_vehicle
        self.prediction_horizon = prediction_horizon
        self.certificates = dict(certificates or {})
        self.target_lookup = target_lookup
        self.fuser = LinearFusionCross(ego_vehicle, gate_ratio=gate_ratio)
        self._frame, self._scenario = None, None
        self._totals = {}

    def begin_scenario(self, scenario):
        self._scenario, self._frame = scenario, None

    def capture(self, ego_ts, pools):
        # One frame only; native packet snapshots live in these bounded pools.
        self._frame = (list(ego_ts), deepcopy({node: pool for node, pool in pools.items()
                                             if pool[3] == 1 and pool[2]}))

    @staticmethod
    def _metrics(means, targets):
        squared = np.sum((np.asarray(means, dtype=float) - np.asarray(targets, dtype=float)) ** 2, axis=1)
        distance = np.sqrt(squared)
        return dict(ADE=float(distance.mean()), FDE=float(distance[-1]), MSE_2D=float(squared.mean()))

    @staticmethod
    def _time_map(values, origin):
        result = {int(origin) + int(round(float(t) * 1000)): value for t, value in values.items()}
        if len(result) != len(values):
            raise _UnavailableGTControl("duplicate_forecast_timestamps")
        return result

    def _targets(self, response, prediction, gt_id, times, origin):
        future = response["trajectories"][gt_id]["future"]
        targets = dict(zip(prediction.get("gt_future_timestamps_ms", []), future))
        if self.target_lookup is not None:
            targets.update(self.target_lookup(gt_id, list(times), origin))
        result = {}
        for t in times:
            if t not in targets:
                raise _UnavailableGTControl("missing_gt_timestamp")
            point = np.asarray(targets[t], dtype=float)
            if point.ndim != 1 or len(point) < 2 or not np.isfinite(point[:2]).all():
                raise _UnavailableGTControl("invalid_gt_position")
            result[t] = point[:2]
        return result

    @staticmethod
    def _risk(mean, target):
        difference = np.asarray(mean, dtype=float) - target
        value = float(difference @ difference)
        if difference.shape != (2,) or not np.isfinite(value):
            raise _UnavailableGTControl("invalid_forecast_mean")
        return dict(lower=value, upper=value)

    def _proxy_bounds(self, source, category, horizons, means, targets, motion_tag):
        certificate = self.certificates.get(source)
        if certificate is None:
            raise _UnavailableGTControl("missing_certificate")
        risks = [self._risk(mean, target)["upper"] for mean, target in zip(means, targets)]
        covariances = [(risk / 2. + 1e-6) * np.eye(2) for risk in risks]
        bounds = certificate.trajectory_bounds(category, horizons, covariances, motion_tag=motion_tag)
        return [p.tolist() for p in covariances], bounds

    def _transform(self, response, prediction, gt_id, pool):
        origin, ego, packets, node_type = deepcopy(pool)
        times = sorted(ego["pred"], key=float)
        absolute = [origin + int(round(float(t) * 1000)) for t in times]
        if len(times) != self.prediction_horizon or len(set(absolute)) != len(times):
            raise _UnavailableGTControl("incomplete_ego_forecast")
        required = set(absolute)
        for packet in packets:
            if self.mode == "exact-risk":
                required.update(int(packet["origin_ms"]) + int(round(float(t) * 1000))
                                for t in packet["t"])
            else:
                native = packet.get("gt_native_forecast")
                if native is None:
                    raise _UnavailableGTControl("missing_native_forecast")
                required.update(int(native["forecast_origin_ms"]) + int(h)
                                for h in packet["native_horizon_ms"])
        targets = self._targets(response, prediction, gt_id, required, origin)
        ego["risk_unit"] = "m2"
        if self.mode == "exact-risk":
            ego["bounds"] = {t: self._risk(ego["pred"][t], targets[a]) for t, a in zip(times, absolute)}
        else:
            covariances, bounds = self._proxy_bounds(
                self.ego_vehicle, prediction["category"],
                [int(round(float(t) * 1000)) for t in times],
                [ego["pred"][t] for t in times], [targets[a] for a in absolute], ego.get("motion_tag"))
            ego["cov"], ego["bounds"] = dict(zip(times, covariances)), dict(zip(times, bounds))
        for packet in packets:
            packet["risk_unit"] = "m2"
            if self.mode == "exact-risk":
                packet["bounds"] = [self._risk(mean, targets[int(packet["origin_ms"]) + int(round(t * 1000))])
                                    for t, mean in zip(packet["t"], packet["xy"])]
                continue
            native = packet["gt_native_forecast"]
            indices = {int(h): i for i, h in enumerate(native["native_horizon_ms"])}
            needed = sorted(set(map(int, packet["native_horizon_ms"])))
            if any(h not in indices for h in needed):
                raise _UnavailableGTControl("missing_native_horizon")
            covariances, bounds = self._proxy_bounds(
                packet["source_vehicle"], native.get("category", prediction["category"]), needed,
                [native["xy"][indices[h]] for h in needed],
                [targets[int(native["forecast_origin_ms"]) + h] for h in needed], native.get("motion_tag"))
            table = dict(zip(needed, zip(covariances, bounds)))
            packet["cov"] = [table[int(h)][0] for h in packet["native_horizon_ms"]]
            packet["bounds"] = [table[int(h)][1] for h in packet["native_horizon_ms"]]
        return (origin, ego, packets, node_type), {t: targets[t] for t in absolute}

    def _totals_for(self, scope):
        if scope not in self._totals:
            self._totals[scope] = dict(counts=Counter(), sums=np.zeros((3, 3)), reports={})
        return self._totals[scope]

    def _record(self, audit):
        for scope in ("ALL", self._scenario, ("category", audit["category"])):
            total = self._totals_for(scope)
            total["counts"]["associated_candidates"] += 1
            if audit["status"] == "excluded":
                total["counts"]["excluded:" + audit["reason"]] += 1
                continue
            total["counts"]["scored_forecasts"] += 1
            total["counts"]["accepted_forecasts"] += int(audit["accepted"])
            total["counts"]["baseline_accepted_forecasts"] += int(audit["baseline_accepted"])
            total["counts"]["MSE_regressions"] += int(audit["fused"]["MSE_2D"] > audit["ego"]["MSE_2D"] + 1e-9)
            total["sums"] += [[audit[source][metric] for metric in ("ADE", "FDE", "MSE_2D")]
                              for source in ("ego", "baseline", "fused")]
            for report in audit["reports"]:
                for group in ("all_associated", report["group"]):
                    value = total["reports"].setdefault(group, dict(count=0, sums=np.zeros((3, 3))))
                    value["count"] += 1
                    value["sums"] += [[report[source][metric] for metric in ("ADE", "FDE", "MSE_2D")]
                                      for source in ("ego", "shared", "fused")]

    def _reports(self, pool, forecast, targets, decision):
        origin, ego, packets, _ = pool
        ego_points = self._time_map(ego["pred"], origin)
        output = self._time_map(forecast["pred"], origin)
        reports = []
        for index, packet in enumerate(packets):
            shared = self._time_map(dict(zip(packet["t"], packet["xy"])), packet["origin_ms"])
            common = sorted(shared.keys() & targets.keys() & ego_points.keys() & output.keys())
            if not common:
                continue
            source = packet["source_vehicle"]
            selected = decision["selected_packets"].get(source, {}).get("pool_index") == index
            intervals = [interval for interval in decision["intervals"]
                         if interval["U"] is not None and source in interval["source_ids"]] if selected else []
            group = ("gate_accepted" if any(i["gate_passed"] for i in intervals) else
                     "gate_rejected" if intervals else "not_selected_for_gating")
            truth = [targets[t] for t in common]
            reports.append(dict(pool_index=index, source_vehicle=source,
                source_object_id=packet.get("source_object_id"), group=group, points=len(common),
                ego=self._metrics([ego_points[t] for t in common], truth),
                shared=self._metrics([shared[t] for t in common], truth),
                fused=self._metrics([output[t] for t in common], truth)))
        return reports

    def build_response(self, response, matches):
        if self._frame is None:
            raise RuntimeError("Linear GT control requires an unconsumed captured frame.")
        queries, pools = self._frame
        self._frame = None
        controlled = dict(response, predictions=deepcopy(response["predictions"]))
        audits = []
        for gt_id, index in matches:
            prediction = controlled["predictions"][index]
            node = prediction["id"]
            if node not in pools:
                continue
            audit = dict(node_id=node, gt_id=gt_id, category=prediction["category"], mode=self.mode)
            try:
                transformed, targets = self._transform(response, prediction, gt_id, pools[node])
            except _UnavailableGTControl as error:
                audit.update(status="excluded", reason=str(error))
                audits.append(audit)
                self._record(audit)
                continue
            origin, ego, packets, _ = transformed
            outputs = self.fuser.fuse(queries, {node: transformed})
            output = outputs.get(node, ego)
            decision = self.fuser.decisions[node]
            times = sorted(targets)
            truth = [targets[t] for t in times]
            before = self._time_map(pools[node][1]["pred"], origin)
            baseline = prediction.get("fused_prediction") or pools[node][1]
            baseline_points = self._time_map(baseline["pred"], origin)
            after = self._time_map(output["pred"], origin)
            for interval in decision["intervals"]:
                if not interval["gate_passed"]:
                    continue
                selected = [origin + int(round(t * 1000)) for t in interval["query_times_s"]]
                gt = [targets[t] for t in selected]
                risk = self._metrics([after[t] for t in selected], gt)["MSE_2D"]
                ego_risk = self._metrics([before[t] for t in selected], gt)["MSE_2D"]
                interval.update(actual_ego_MSE=ego_risk, actual_fused_MSE=risk)
                if self.mode == "exact-risk" and (risk > ego_risk + 1e-9 * max(1., ego_risk)
                                                  or risk > interval["U"] + 1e-9 * max(1., risk)):
                    raise AssertionError("Exact-risk cross gate accepted an MSE regression.")
            prediction.update(prediction=ego, fusion_inputs=packets, fused_prediction=outputs.get(node, {}))
            audit.update(status="scored", accepted=node in outputs,
                baseline_accepted=bool(response["predictions"][index].get("fused_prediction")),
                ego=self._metrics([before[t] for t in times], truth),
                baseline=self._metrics([baseline_points[t] for t in times], truth),
                fused=self._metrics([after[t] for t in times], truth),
                intervals=decision["intervals"], selected_packets=decision["selected_packets"],
                reports=self._reports(transformed, output, targets, decision))
            audits.append(audit)
            self._record(audit)
        controlled["gt_control_changes"] = audits
        return controlled

    def evaluate(self, output_dir):
        import json
        from pathlib import Path

        def summarize(total):
            count = total["counts"]["scored_forecasts"]
            metrics = {source: dict(zip(("ADE", "FDE", "MSE_2D"), (total["sums"][i] / count).tolist()))
                       for i, source in enumerate(("ego", "baseline", "fused"))} if count else {}
            reports = {group: dict(count=value["count"], **{
                source: dict(zip(("ADE", "FDE", "MSE_2D"), (value["sums"][i] / value["count"]).tolist()))
                for i, source in enumerate(("ego", "shared", "fused"))})
                for group, value in total["reports"].items()}
            return dict(counts=dict(total["counts"]), metrics=metrics, associated_reports=reports)

        result = dict(mode=self.mode, risk_bound="worst_case_cross", category="L",
            covariance_proxy="(squared_native_error / 2 + 1e-6) * I2" if self.mode == "covariance" else None,
            certificates={source: certificate.certificate_id for source, certificate in self.certificates.items()
                          if certificate is not None} if self.mode == "covariance" else {},
            overall=summarize(self._totals_for("ALL")),
            per_scenario={scene: summarize(total) for scene, total in self._totals.items()
                          if isinstance(scene, str) and scene != "ALL"},
            per_category={scope[1]: summarize(total) for scope, total in self._totals.items()
                          if isinstance(scope, tuple)},
            cohort="Complete receiver GT on the full ego horizon and every required shared/native timestamp. "
                   "Original and controlled metrics use the same eligible candidates, including originally rejected ones.",
            packet_policy="Same received packet order and associations; ordinary risk-dependent packet selection reruns.",
            shared_metrics_scope="Associated packet appearances on each report's common ego/GT timestamp support.")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("\n================ GT CONTROL: " + self.mode + " ================")
        print("Group              ADE(m)    FDE(m)    MSE_2D(m²)")
        for source, values in result["overall"]["metrics"].items():
            print(f"{source:<18} {values['ADE']:8.4f} {values['FDE']:9.4f} {values['MSE_2D']:13.4f}")
        print("Counts:", result["overall"]["counts"])
        return result

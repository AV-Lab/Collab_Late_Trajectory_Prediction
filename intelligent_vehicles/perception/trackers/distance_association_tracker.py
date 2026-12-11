"""Category-wise Euclidean association with confirmed tracks matched first."""

from collections import deque, namedtuple
from queue import Queue

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

MIN_CONFIRM_HITS = {
    "vehicle": 3,
    "pedestrian": 2,
    "cyclist": 2,
    "motorcyclist": 2,
}

TRACK_TIMEOUT_S = {
    "vehicle": 1.0,
    "pedestrian": 0.5,
    "cyclist": 0.7,
    "motorcyclist": 0.7,
}

MEASUREMENT_VARIANCE = (0.01, 0.01)
INITIAL_STATE_VARIANCE = (1.0, 1.0, 10.0, 10.0, 25.0, 25.0)

PROCESS_NOISE = {
    "vehicle": {"position": 0.10, "velocity": 0.40, "acceleration": 0.60},
    "pedestrian": {"position": 0.15, "velocity": 0.25, "acceleration": 0.40},
    "cyclist": {"position": 0.12, "velocity": 0.30, "acceleration": 0.50},
    "motorcyclist": {"position": 0.12, "velocity": 0.40, "acceleration": 0.60},
}

ASSOCIATION_DISTANCE = {
    "vehicle": {"tentative": 4.0, "confirmed": 2.0},
    "pedestrian": {"tentative": 2.0, "confirmed": 1.0},
    "cyclist": {"tentative": 3.0, "confirmed": 1.5},
    "motorcyclist": {"tentative": 4.0, "confirmed": 2.0},
}

position = namedtuple("Position", ["x", "y", "z", "yaw"])


class DistanceAssociationTracker:
    def __init__(self, history_len, fps):
        print("Tracklets produced by GT-/CP detections + 6-state KF.")
        self.active_tracklets = []
        self.next_track_id = 0
        self.history_len = history_len
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.track_timeout = {
            category: max(1, round(timeout_s * self.fps))
            for category, timeout_s in TRACK_TIMEOUT_S.items()
        }
        self.dist_thresh = ASSOCIATION_DISTANCE

    def _assoc_dist_for(self, track):
        state = "confirmed" if track.is_confirmed else "tentative"
        return float(self.dist_thresh[track.category][state])

    def _match_group(self, track_indices, detection_indices, detections):
        if not track_indices or not detection_indices:
            return []
        tracks = [self.active_tracklets[i] for i in track_indices]
        predicted = np.array([(tr.kf.H @ (tr.kf.F @ tr.kf.x)).ravel() for tr in tracks])
        observed = np.array([[detections[j]['x'], detections[j]['y']]
                             for j in detection_indices])
        distances = np.linalg.norm(predicted[:, None] - observed[None, :], axis=2)
        limit = self._assoc_dist_for(tracks[0])
        n_tracks, n_detections = distances.shape
        # Dummy columns permit misses; the penalty prioritizes valid match count.
        penalty = (min(n_tracks, n_detections) + 1) * limit
        cost = np.full((n_tracks, n_detections + n_tracks), penalty)
        cost[:, :n_detections] = np.where(distances <= limit, distances, np.inf)
        rows, columns = linear_sum_assignment(cost)
        return [(track_indices[i], detection_indices[j]) for i, j in zip(rows, columns)
                if j < n_detections]

    def track(self, detections):
        matched_tracks = set()
        remaining = set(range(len(detections)))
        for category in MIN_CONFIRM_HITS:
            for confirmed in (True, False):
                track_indices = [i for i, tr in enumerate(self.active_tracklets)
                                 if tr.category == category and tr.is_confirmed == confirmed]
                detection_indices = [j for j in sorted(remaining)
                                     if detections[j]['label'] == category]
                for i, j in self._match_group(track_indices, detection_indices, detections):
                    self.active_tracklets[i].update(detections[j])
                    matched_tracks.add(i)
                    remaining.remove(j)

        for i, tr in enumerate(self.active_tracklets):
            if i not in matched_tracks:
                tr.predict()
                tr.miss_count += 1
        for j in sorted(remaining):
            self._create_track(detections[j])
        self.active_tracklets = [tr for tr in self.active_tracklets
                                 if tr.miss_count < self.track_timeout[tr.category]]

    def _create_track(self, det):
        tr = self.Track(self.history_len, det, dt=self.dt, track_id=self.next_track_id)
        self.next_track_id += 1
        self.active_tracklets.append(tr)
        return tr

    def get_tracked_objects(self):
        return [{
            "id": tr.id,
            "category": tr.category,
            "current_pos": tr.current_pos.to_array(),
            "tracklet": list(tr.history.queue),
            "missed_frames": tr.miss_count,
        } for tr in self.active_tracklets if tr.is_confirmed]

    def reset(self):
        self.active_tracklets.clear()
        self.next_track_id = 0

    class Track:
        """Constant-acceleration KF state: x, y, vx, vy, ax, ay."""

        def __init__(self, len_hist, det, dt=0.1, track_id=None):
            self.history = Queue(maxsize=len_hist)
            self.category = det["label"]
            self.id = det["obj_id"] if track_id is None else track_id
            self.dx, self.dy, self.dz = det["dx"], det["dy"], det["dz"]
            self.kf = self._init_kf(det, dt)
            self.yaw = det["yaw"]
            self.current_pos = DistanceAssociationTracker.BBox(det)
            self.history.put(self.current_pos.to_position())
            self.miss_count = 0
            self.hit_count = 1
            self.is_confirmed = self.hit_count >= MIN_CONFIRM_HITS[self.category]
            self.upd_flags = deque([True], maxlen=len_hist)

        def _init_kf(self, det, dt):
            kf = KalmanFilter(dim_x=6, dim_z=2)
            F = np.eye(6)
            F[0, 2] = F[1, 3] = dt
            F[0, 4] = F[1, 5] = 0.5 * dt * dt
            F[2, 4] = F[3, 5] = dt
            kf.F = F

            H = np.zeros((2, 6))
            H[0, 0] = H[1, 1] = 1.0
            kf.H = H
            kf.R = np.diag(MEASUREMENT_VARIANCE)
            kf.P = np.diag(INITIAL_STATE_VARIANCE)

            params = PROCESS_NOISE[self.category]
            q_pos = params["position"] * dt**2
            q_vel = params["velocity"] * dt
            q_acc = params["acceleration"]
            kf.Q = np.diag([q_pos, q_pos, q_vel, q_vel, q_acc, q_acc])

            # Motion starts at zero and is learned from subsequent hits.
            kf.x[:] = 0.0
            kf.x[0, 0] = float(det["x"])
            kf.x[1, 0] = float(det["y"])
            return kf

        def update(self, det, alpha=0.2):
            self.kf.predict()
            z = np.array([det["x"], det["y"]], dtype=float).reshape(2, 1)
            self.kf.update(z)

            dx, dy, dz = float(det["dx"]), float(det["dy"]), float(det["dz"])
            self.dx = (1.0 - alpha) * self.dx + alpha * dx
            self.dy = (1.0 - alpha) * self.dy + alpha * dy
            self.dz = (1.0 - alpha) * self.dz + alpha * dz
            self.yaw = det["yaw"]
            self.current_pos = DistanceAssociationTracker.BBox({
                "x": self.kf.x[0, 0], "y": self.kf.x[1, 0], "z": det["z"],
                "dx": self.dx, "dy": self.dy, "dz": self.dz, "yaw": self.yaw,
            })

            self._push_history()
            self.miss_count = 0
            if not self.is_confirmed:
                self.hit_count += 1
                if self.hit_count >= MIN_CONFIRM_HITS[self.category]:
                    self.is_confirmed = True
            self.upd_flags.append(True)

        def predict(self):
            self.kf.predict()
            if not self.is_confirmed:
                self.hit_count = 0
            self.current_pos = DistanceAssociationTracker.BBox({
                "x": self.kf.x[0, 0], "y": self.kf.x[1, 0], "z": self.current_pos.z,
                "dx": self.dx, "dy": self.dy, "dz": self.dz, "yaw": self.yaw,
            })
            self._push_history()
            self.upd_flags.append(False)

        def _push_history(self):
            if self.history.full():
                self.history.get()
            self.history.put(self.current_pos.to_position())

    class BBox:
        def __init__(self, values):
            self.x, self.y, self.z = values["x"], values["y"], values["z"]
            self.dx, self.dy, self.dz = values["dx"], values["dy"], values["dz"]
            self.yaw = values["yaw"]

        @classmethod
        def from_array(cls, arr):
            raise RuntimeError("use explicit dict initialiser")

        def to_array(self):
            return np.array([self.x, self.y, self.z, self.dx, self.dy, self.dz, self.yaw])

        def to_position(self):
            return position(self.x, self.y, self.z, self.yaw)

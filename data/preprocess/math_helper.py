from __future__ import annotations
from typing import Iterable, Tuple
import math
import numpy as np

# ------------------------------- simple trig/SE(3) -------------------------------

def cosd(a_deg: float) -> float:
    return math.cos(math.radians(a_deg))

def sind(a_deg: float) -> float:
    return math.sin(math.radians(a_deg))

def carla_rotation_matrix(roll_deg: float, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """CARLA local-to-world rotation; angles are in degrees (roll, yaw, pitch)."""
    roll, yaw, pitch = map(math.radians, (roll_deg, yaw_deg, pitch_deg))
    cr, sr = math.cos(roll), math.sin(roll)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr],
    ], dtype=np.float64)

def carla_pose_to_T(pose: Iterable[float]) -> np.ndarray:
    """Build a native CARLA transform from [x, y, z, roll, yaw, pitch]."""
    x, y, z, roll, yaw, pitch = map(float, pose)
    T = np.eye(4, dtype=np.float64)
    T[:3,:3] = carla_rotation_matrix(roll, yaw, pitch)
    T[:3, 3] = np.array([x, y, z], dtype=np.float64)
    return T

def wrap_yaw(yaw: float) -> float:
    """Wrap a heading in radians to [-pi, pi)."""
    return (yaw + math.pi) % (2.0 * math.pi) - math.pi

def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3,:3]
    t = T[:3,3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3,:3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

# --------------------------- LiDAR and BEV box geometry ---------------------------

def points_in_box(points: np.ndarray, box: Iterable[float], margin: float = 0.0) -> np.ndarray:
    """Mask points inside an inclusive yaw-oriented XYZ box in the same frame.

    Box fields are centre XYZ, full length/width/height, and yaw in radians.
    ``margin`` expands each half-dimension, for removing sensor-body returns.
    """
    x, y, z, length, width, height, yaw = box
    offset = points[:, :3] - (x, y, z)
    c, s = math.cos(yaw), math.sin(yaw)
    return (
        (np.abs(offset[:, 0] * c + offset[:, 1] * s) <= length / 2.0 + margin)
        & (np.abs(-offset[:, 0] * s + offset[:, 1] * c) <= width / 2.0 + margin)
        & (np.abs(offset[:, 2]) <= height / 2.0 + margin)
    )


def count_points_in_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Count single-scan LiDAR returns in each box, including its faces."""
    from scipy.spatial import cKDTree

    counts = np.zeros(len(boxes), dtype=np.int64)
    if len(points) == 0 or len(boxes) == 0:
        return counts
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    tree = cKDTree(xyz)
    for index, box in enumerate(boxes):
        # A containing cube limits exact rotated-box checks to nearby points.
        radius = np.nextafter(np.linalg.norm(box[3:6]) / 2.0, np.inf)
        nearby = tree.query_ball_point(box[:3], radius, p=np.inf)
        counts[index] = np.count_nonzero(points_in_box(xyz[nearby], box))
    return counts

def rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)

def box_corners_xy(cx: float, cy: float, length: float, width: float, yaw_rad: float) -> np.ndarray:
    """Return 4x2 corners (x,y) of an oriented rectangle."""
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array([[ hl,  hw], [ hl, -hw], [-hl, -hw], [-hl,  hw]], dtype=np.float64)
    R = rot2d(yaw_rad)
    return (local @ R.T) + np.array([cx, cy], dtype=np.float64)

def angles_from(origin: np.ndarray, pts: np.ndarray) -> np.ndarray:
    v = pts - origin[None, :]
    return np.arctan2(v[:, 1], v[:, 0])

def min_covering_arc(angles: np.ndarray) -> Tuple[float, float]:
    """Smallest unwrapped arc [L,R] covering all input angles (wrap-aware)."""
    a = np.sort((angles + np.pi) % (2 * np.pi)) - np.pi
    diffs = np.diff(np.r_[a, a[0] + 2 * np.pi])
    i = int(np.argmax(diffs))
    L = a[(i + 1) % len(a)]
    R = L + (2 * np.pi - diffs[i])
    return L, R

def rect_angular_span(origin: np.ndarray, corners: np.ndarray) -> Tuple[float, float]:
    return min_covering_arc(angles_from(origin, corners))

def ray_segment_intersection(s: np.ndarray, d: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> float | None:
    """Ray s + t d (t>=0) with segment p0->p1. Returns t or None."""
    v = p1 - p0
    M = np.array([[d[0], -v[0]], [d[1], -v[1]]], dtype=np.float64)
    b = p0 - s
    det = M[0,0]*M[1,1] - M[0,1]*M[1,0]
    if abs(det) < 1e-12:
        return None
    inv = np.array([[ M[1,1], -M[0,1]], [-M[1,0],  M[0,0]]], dtype=np.float64) / det
    t, u = (inv @ b)
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return float(t)
    return None

def ray_rect_distance(s: np.ndarray, theta: float, corners: np.ndarray) -> float | None:
    """First intersection distance from origin to rectangle edges; None if miss."""
    d = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    ts = []
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        t = ray_segment_intersection(s, d, p0, p1)
        if t is not None:
            ts.append(t)
    return float(min(ts)) if ts else None

def bounds_from_corners(all_corners: Iterable[np.ndarray]) -> Tuple[float, float, float, float]:
    xs, ys = [], []
    for cs in all_corners:
        xs.extend(cs[:, 0].tolist())
        ys.extend(cs[:, 1].tolist())
    return (min(xs), max(xs), min(ys), max(ys)) if xs else (0.0, 0.0, 0.0, 0.0)

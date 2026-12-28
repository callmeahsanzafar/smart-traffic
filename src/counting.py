"""Vehicle counting by background subtraction + centroid tracking.

Pipeline (classic computer vision, NumPy only, runs offline):
  1. Background model = per-pixel median of the first N frames
     (road markings are static, vehicles move, so the median is road).
  2. Foreground mask = |frame - background| > threshold.
  3. Morphological cleanup (3x3 opening then closing, NumPy shifts).
  4. Connected components (union-find) -> blobs with area filter.
  5. Nearest-centroid tracking between frames; a track is counted
     once when its centroid crosses the counting line top -> bottom.

Honest limits: works for a fixed camera, steady lighting and
well-separated vehicles.  Real deployments need a learned detector
(e.g. YOLO — see README "Future scope") plus tracking (e.g. SORT /
ByteTrack) to handle occlusion, shadows and night traffic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def estimate_background(frames: list[np.ndarray], n: int = 25) -> np.ndarray:
    """Per-pixel median of the first ``n`` frames.

    Uses frames spread across the whole sequence when available, so a
    vehicle present in the first frames does not burn into the model.
    """
    if len(frames) > n:
        idx = np.linspace(0, len(frames) - 1, n).astype(int)
        sample = [frames[i] for i in idx]
    else:
        sample = frames
    return np.median(np.stack(sample).astype(np.float64), axis=0)


def _erode(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, constant_values=False)
    return np.logical_and.reduce(
        [p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
         for dy in range(3) for dx in range(3)])


def _dilate(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, constant_values=False)
    return np.logical_or.reduce(
        [p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
         for dy in range(3) for dx in range(3)])


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Opening (remove specks) then closing (fill windshield holes)."""
    opened = _dilate(_erode(mask))
    closed = _erode(_dilate(_dilate(opened)))
    return closed


def connected_components(mask: np.ndarray, min_area: int = 900) -> list[dict]:
    """Label 4-connected foreground blobs; return centroid/area/bbox list.

    Run-length union-find (no SciPy/OpenCV needed): each row's True
    runs are unioned with overlapping runs in the row above, and blob
    statistics are accumulated from run lengths, so the cost scales
    with foreground runs rather than total pixels.
    """
    parent: list[int] = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    runs = []  # (y, x0, x1_exclusive, label)
    prev_runs = []
    for y in range(mask.shape[0]):
        row = mask[y].astype(np.int8)
        edges = np.diff(np.concatenate(([0], row, [0])))
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        cur_runs = []
        for x0, x1 in zip(starts.tolist(), ends.tolist()):
            label = len(parent)
            parent.append(label)
            for px0, px1, plabel in prev_runs:
                if px0 < x1 and x0 < px1:  # overlap => 4-connected
                    union(label, plabel)
            cur_runs.append((x0, x1, label))
            runs.append((y, x0, x1, label))
        prev_runs = cur_runs

    blobs: dict[int, dict] = {}
    for y, x0, x1, label in runs:
        root = find(label)
        length = x1 - x0
        b = blobs.setdefault(root, {"area": 0, "sum_x": 0.0, "sum_y": 0.0,
                                    "x0": x0, "x1": x1 - 1, "y0": y, "y1": y})
        b["area"] += length
        b["sum_x"] += length * (x0 + x1 - 1) / 2.0
        b["sum_y"] += length * y
        b["x0"], b["x1"] = min(b["x0"], x0), max(b["x1"], x1 - 1)
        b["y0"], b["y1"] = min(b["y0"], y), max(b["y1"], y)

    result = []
    for b in blobs.values():
        if b["area"] >= min_area:
            result.append({
                "area": b["area"],
                "cx": b["sum_x"] / b["area"],
                "cy": b["sum_y"] / b["area"],
                "bbox": (b["x0"], b["y0"], b["x1"], b["y1"]),
            })
    result.sort(key=lambda d: d["cx"])
    return result


@dataclass
class Track:
    track_id: int
    cx: float
    cy: float
    counted: bool = False
    missed: int = 0
    history: list = field(default_factory=list)


class VehicleCounter:
    """Nearest-centroid tracker with a horizontal counting line."""

    def __init__(self, count_line_y: int, max_distance: float = 45.0,
                 max_missed: int = 5):
        self.count_line_y = count_line_y
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.count = 0
        self.count_events: list[dict] = []

    def update(self, detections: list[dict], frame_idx: int) -> int:
        unmatched = set(self.tracks.keys())
        for det in detections:
            best_id, best_dist = None, self.max_distance
            for tid in unmatched:
                t = self.tracks[tid]
                dist = float(np.hypot(det["cx"] - t.cx, det["cy"] - t.cy))
                if dist < best_dist:
                    best_id, best_dist = tid, dist
            if best_id is None:
                track = Track(self.next_id, det["cx"], det["cy"])
                self.tracks[self.next_id] = track
                self.next_id += 1
            else:
                track = self.tracks[best_id]
                unmatched.discard(best_id)
                prev_cy = track.cy
                track.cx, track.cy, track.missed = det["cx"], det["cy"], 0
                if (not track.counted
                        and prev_cy < self.count_line_y <= track.cy):
                    track.counted = True
                    self.count += 1
                    self.count_events.append({
                        "frame": frame_idx, "track_id": track.track_id,
                        "cx": round(track.cx, 1), "cy": round(track.cy, 1)})
            track.history.append((frame_idx, round(track.cx, 1),
                                  round(track.cy, 1)))
        for tid in list(unmatched):
            self.tracks[tid].missed += 1
            if self.tracks[tid].missed > self.max_missed:
                del self.tracks[tid]
        return self.count


def count_vehicles(frames: list[np.ndarray], count_line_y: int,
                   threshold: int = 32, min_area: int = 900) -> dict:
    """Run the full counting pipeline over a frame sequence."""
    background = estimate_background(frames)
    counter = VehicleCounter(count_line_y)
    per_frame = []
    for i, frame in enumerate(frames):
        mask = np.abs(frame.astype(np.float64) - background) > threshold
        detections = connected_components(clean_mask(mask), min_area=min_area)
        counter.update(detections, i)
        per_frame.append({"frame": i, "detections": len(detections),
                          "running_count": counter.count})
    return {"count": counter.count, "events": counter.count_events,
            "per_frame": per_frame, "background": background}

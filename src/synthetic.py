"""Generate synthetic traffic frames with known ground truth.

A fixed camera looks at a 3-lane road.  Vehicles are dark rectangles
(with a lighter windshield band) moving top -> bottom at constant
speed, entering at staggered times so they never overlap.  Because we
generate them, the true count of vehicles crossing the counting line
is known exactly, which lets the counting demo be *evaluated* instead
of merely displayed.

Honest limit: rectangles on a clean road are far easier than real
video (shadows, occlusion, headlights, camera shake, weather).  Good
numbers here prove the pipeline logic, not real-world performance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WIDTH, HEIGHT = 480, 360
LANE_CENTERS = [110, 240, 370]
COUNT_LINE_Y = 250
ROAD_GRAY, LANE_GRAY = 165, 210


@dataclass
class Vehicle:
    lane: int
    start_frame: int
    speed: float          # pixels per frame
    width: int
    height: int
    shade: int            # body gray value (dark against the road)
    counted_truth: bool = False

    def center_y(self, frame: int) -> float:
        return -self.height / 2 + (frame - self.start_frame) * self.speed


def make_vehicles(seed: int = 42, n_frames: int = 190) -> list[Vehicle]:
    """Deterministic schedule: 12 vehicles, spaced so none overlap."""
    rng = np.random.default_rng(seed)
    vehicles: list[Vehicle] = []
    # (lane, start_frame) hand-spaced, then jittered sizes/shades.
    schedule = [(0, 5), (1, 12), (2, 20), (0, 38), (1, 45), (2, 55),
                (0, 72), (1, 80), (2, 88), (0, 105), (1, 112), (2, 120)]
    for lane, start in schedule:
        vehicles.append(Vehicle(
            lane=lane, start_frame=start,
            speed=float(rng.uniform(5.0, 7.0)),
            width=int(rng.integers(52, 66)),
            height=int(rng.integers(78, 98)),
            shade=int(rng.integers(35, 80)),
        ))
    return vehicles


def render_frame(vehicles: list[Vehicle], frame: int,
                 seed: int = 42) -> np.ndarray:
    """Render one grayscale frame (uint8) with mild sensor noise."""
    rng = np.random.default_rng(seed * 10000 + frame)
    img = np.full((HEIGHT, WIDTH), ROAD_GRAY, dtype=np.float64)
    # Lane markings (dashed) and road edges: static background.
    for x in (175, 305):
        for y in range(0, HEIGHT, 44):
            img[y:y + 24, x - 3:x + 3] = LANE_GRAY
    img[:, :28] = 120
    img[:, -28:] = 120

    for v in vehicles:
        cy = v.center_y(frame)
        if cy + v.height / 2 < 0 or cy - v.height / 2 > HEIGHT:
            continue
        cx = LANE_CENTERS[v.lane]
        x0, x1 = cx - v.width // 2, cx + v.width // 2
        y0, y1 = int(cy - v.height / 2), int(cy + v.height / 2)
        cy0, cy1 = max(0, y0), min(HEIGHT, y1)
        img[cy0:cy1, x0:x1] = v.shade
        # Windshield band (lighter) near the front of the vehicle.
        wy0, wy1 = max(0, y1 - 26), min(HEIGHT, y1 - 12)
        if wy1 > wy0:
            img[wy0:wy1, x0 + 6:x1 - 6] = v.shade + 70

    img += rng.normal(0, 3.0, img.shape)  # sensor noise
    return img.clip(0, 255).astype(np.uint8)


def generate_sequence(n_frames: int = 190, seed: int = 42):
    """Return (frames, vehicles, ground_truth_count).

    Ground truth = vehicles whose centre crosses COUNT_LINE_Y during
    the sequence.
    """
    vehicles = make_vehicles(seed=seed, n_frames=n_frames)
    frames = [render_frame(vehicles, f, seed=seed) for f in range(n_frames)]
    truth = 0
    for v in vehicles:
        crossed = any(v.center_y(f - 1) < COUNT_LINE_Y <= v.center_y(f)
                      for f in range(1, n_frames))
        v.counted_truth = crossed
        truth += int(crossed)
    return frames, vehicles, truth

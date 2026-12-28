"""Smoke tests. Run: python test_traffic.py"""
import numpy as np

from src.counting import clean_mask, connected_components, count_vehicles
from src.signal import compare_controllers, generate_arrivals
from src.synthetic import COUNT_LINE_Y, generate_sequence


def main() -> None:
    # Connected components finds two separated blobs, ignores a speck.
    mask = np.zeros((80, 120), dtype=bool)
    mask[10:40, 10:40] = True
    mask[10:40, 70:100] = True
    mask[70, 70] = True
    blobs = connected_components(clean_mask(mask), min_area=100)
    assert len(blobs) == 2, blobs

    # Counting matches synthetic ground truth exactly.
    frames, _vehicles, truth = generate_sequence()
    result = count_vehicles(frames, COUNT_LINE_Y)
    assert result["count"] == truth, (result["count"], truth)
    assert len(result["events"]) == truth

    # Simulation is deterministic and conserves vehicles.
    arrivals = generate_arrivals(600, {"North": 0.1, "East": 0.03,
                                       "South": 0.09, "West": 0.025}, seed=1)
    assert arrivals == generate_arrivals(
        600, {"North": 0.1, "East": 0.03, "South": 0.09, "West": 0.025}, seed=1)
    comparison = compare_controllers(duration_s=900, seed=42)
    for key in ("fixed", "adaptive"):
        m = comparison[key]
        assert m["vehicles_served"] + m["vehicles_still_queued"] \
            == m["vehicles_arrived"]
        assert m["avg_wait_s"] >= 0
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()

"""Full offline demo: synthetic frames -> counting -> signal simulation.

Usage:  python demo.py [--out output] [--seed 42]
Writes output/results.json, output/report.html and sample frame PNGs.
Only NumPy + Pillow are required; no network, no GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.counting import count_vehicles
from src.report import render_report
from src.signal import compare_controllers
from src.synthetic import COUNT_LINE_Y, generate_sequence

SCENARIOS = [
    ("Asymmetric peak (busy N-S road)",
     {"North": 0.10, "East": 0.03, "South": 0.09, "West": 0.025}),
    ("Balanced demand",
     {"North": 0.09, "East": 0.06, "South": 0.085, "West": 0.055}),
]


def save_annotated(frame: np.ndarray, path: Path, label: str) -> None:
    img = Image.fromarray(frame).convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.line([(0, COUNT_LINE_Y), (img.width, COUNT_LINE_Y)],
              fill=(255, 60, 60), width=3)
    draw.text((10, COUNT_LINE_Y - 22), f"counting line  {label}",
              fill=(255, 60, 60))
    img.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. Vehicle counting on synthetic frames -------------------------
    frames, vehicles, truth = generate_sequence(seed=args.seed)
    result = count_vehicles(frames, COUNT_LINE_Y)
    print(f"Counting: {len(frames)} synthetic frames, "
          f"ground truth={truth}, counted={result['count']}, "
          f"error={result['count'] - truth}")
    for event in result["events"]:
        print(f"  frame {event['frame']:3d}  track {event['track_id']:2d}  "
              f"centroid=({event['cx']}, {event['cy']})")
    save_annotated(frames[len(frames) // 3], out / "sample_frame_1.png", "sample")
    save_annotated(frames[2 * len(frames) // 3], out / "sample_frame_2.png", "sample")
    Image.fromarray(result["background"].clip(0, 255).astype(np.uint8)).save(
        out / "background_model.png")

    # ---- 2. Signal timing simulation -------------------------------------
    scenarios = []
    for name, rates in SCENARIOS:
        comparison = compare_controllers(seed=args.seed, rates=rates)
        comparison["name"] = name
        scenarios.append(comparison)
        print(f"\nScenario: {name}  (rates veh/s: {rates})")
        for key in ("fixed", "adaptive"):
            m = comparison[key]
            print(f"  {m['controller']:34s} served={m['vehicles_served']} "
                  f"avg_wait={m['avg_wait_s']}s p95={m['p95_wait_s']}s "
                  f"max_queue={m['max_queue_vehicles']} "
                  f"still_queued={m['vehicles_still_queued']}")
        print(f"  avg-wait improvement: "
              f"{comparison['avg_wait_improvement_pct']}% "
              "(negative means adaptive was worse)")

    results = {
        "seed": args.seed,
        "counting": {"frames": len(frames), "ground_truth": truth,
                     "count": result["count"], "events": result["events"]},
        "signal_scenarios": [
            {k: v for k, v in sc.items()
             if k not in ("fixed", "adaptive")} |
            {key: {kk: vv for kk, vv in sc[key].items() if kk != "green_log"}
             for key in ("fixed", "adaptive")}
            for sc in scenarios
        ],
    }
    (out / "results.json").write_text(json.dumps(results, indent=2),
                                      encoding="utf-8")
    (out / "report.html").write_text(render_report(results), encoding="utf-8")
    print(f"\nWrote {out}/results.json, {out}/report.html and sample frames.")


if __name__ == "__main__":
    main()

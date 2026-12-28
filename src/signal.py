"""Queue-based traffic-signal simulation: fixed vs adaptive timing.

A single 4-approach intersection (North/East/South/West), one lane
each.  Vehicles arrive as a Poisson process with different rates per
approach (asymmetric demand is where adaptive control helps).  Each
approach gets green in turn; during green, queued vehicles discharge
at a saturation headway.  Two controllers are compared on the *same*
seeded arrival stream:

* Fixed-time: equal green for every approach, every cycle.
* Adaptive: green split proportional to current queue length
  (a simple max-pressure / queue-proportional heuristic), bounded by
  minimum/maximum green, same total cycle length.

Metrics: average waiting time per vehicle, throughput (vehicles
served), maximum queue, and vehicles still queued at the end.

Honest limits: this is a point-queue simulation — no car-following,
turning movements, pedestrians, spillback between intersections, or
driver behaviour.  It compares *control policies* under stated
assumptions; it does not predict a real junction's performance.
"""
from __future__ import annotations

from collections import deque

import numpy as np

APPROACHES = ["North", "East", "South", "West"]
# Vehicles per second per approach (asymmetric: N/S are the busy road).
DEFAULT_RATES = {"North": 0.10, "East": 0.03, "South": 0.09, "West": 0.025}  # 360/108/324/90 veh/h


def generate_arrivals(duration_s: int, rates: dict, seed: int = 42) -> dict:
    """Poisson arrivals: {approach: sorted list of arrival times (s)}."""
    rng = np.random.default_rng(seed)
    arrivals = {}
    for name in APPROACHES:
        times, t = [], 0.0
        while True:
            t += rng.exponential(1.0 / rates[name])
            if t >= duration_s:
                break
            times.append(t)
        arrivals[name] = times
    return arrivals


def simulate(arrivals: dict, duration_s: int = 1800, cycle_s: int = 120,
             min_green_s: int = 12, max_green_s: int = 55,
             lost_time_s: int = 4, saturation_headway_s: float = 2.0,
             adaptive: bool = False) -> dict:
    """Simulate one controller. Returns metrics + per-cycle green splits."""
    queues = {name: deque() for name in APPROACHES}   # arrival times
    pointers = {name: 0 for name in APPROACHES}
    waits: list[float] = []
    max_queue = 0
    green_log: list[dict] = []
    now = 0.0

    def admit(until: float) -> None:
        for name in APPROACHES:
            times = arrivals[name]
            while pointers[name] < len(times) and times[pointers[name]] <= until:
                queues[name].append(times[pointers[name]])
                pointers[name] += 1

    while now < duration_s:
        admit(now)
        usable = cycle_s - len(APPROACHES) * lost_time_s
        if adaptive:
            total_q = sum(len(q) for q in queues.values())
            if total_q == 0:
                greens = {name: usable // len(APPROACHES) for name in APPROACHES}
            else:
                greens = {}
                for name in APPROACHES:
                    share = usable * len(queues[name]) / total_q
                    greens[name] = int(min(max_green_s,
                                           max(min_green_s, round(share))))
                # Rescale to the usable cycle length after clamping.
                diff = usable - sum(greens.values())
                order = sorted(APPROACHES, key=lambda n: -len(queues[n]))
                i = 0
                while diff != 0 and i < 200:
                    name = order[i % len(order)]
                    step = 1 if diff > 0 else -1
                    if min_green_s <= greens[name] + step <= max_green_s:
                        greens[name] += step
                        diff -= step
                    i += 1
        else:
            greens = {name: usable // len(APPROACHES) for name in APPROACHES}

        green_log.append({"cycle_start_s": round(now, 1), **greens,
                          **{f"queue_{n}": len(queues[n]) for n in APPROACHES}})

        for name in APPROACHES:
            green_end = now + greens[name]
            admit(green_end)
            # Discharge: first vehicle after start-up loss, then headway.
            depart = now + 2.0
            while queues[name]:
                depart_at = max(depart, queues[name][0])
                if depart_at > green_end:
                    break
                arrival = queues[name].popleft()
                waits.append(depart_at - arrival)
                depart = depart_at + saturation_headway_s
            max_queue = max(max_queue,
                            max(len(q) for q in queues.values()))
            now = green_end + lost_time_s
            admit(now)

    remaining = sum(len(q) for q in queues.values())
    return {
        "controller": "adaptive (queue-proportional)" if adaptive
                      else "fixed-time (equal split)",
        "vehicles_arrived": sum(len(v) for v in arrivals.values()),
        "vehicles_served": len(waits),
        "vehicles_still_queued": remaining,
        "avg_wait_s": round(float(np.mean(waits)), 2) if waits else 0.0,
        "p95_wait_s": round(float(np.percentile(waits, 95)), 2) if waits else 0.0,
        "max_wait_s": round(float(np.max(waits)), 2) if waits else 0.0,
        "max_queue_vehicles": int(max_queue),
        "green_log": green_log,
    }


def compare_controllers(duration_s: int = 1800, seed: int = 42,
                        rates: dict | None = None) -> dict:
    """Same arrival stream, both controllers — a fair comparison."""
    rates = rates or DEFAULT_RATES
    arrivals = generate_arrivals(duration_s, rates, seed=seed)
    fixed = simulate(arrivals, duration_s=duration_s, adaptive=False)
    adaptive = simulate(arrivals, duration_s=duration_s, adaptive=True)
    improvement = 0.0
    if fixed["avg_wait_s"]:
        improvement = round(100.0 * (fixed["avg_wait_s"] - adaptive["avg_wait_s"])
                            / fixed["avg_wait_s"], 1)
    return {"duration_s": duration_s, "seed": seed, "rates_veh_per_s": rates,
            "fixed": fixed, "adaptive": adaptive,
            "avg_wait_improvement_pct": improvement}

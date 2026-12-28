# Final Year Project Proposal

**Title:** Smart Traffic Management — Camera-Based Vehicle Counting
with Adaptive Signal Timing

**Programme:** BS Artificial Intelligence (8th semester)
**Student:** ______________________  **Supervisor:** ______________________

## Abstract

Urban intersections commonly run fixed-time signal plans that give
equal green time to every approach regardless of demand, wasting
capacity on empty roads while queues grow on busy ones. This project
implements the two halves of a demand-responsive system. First,
vehicles are counted from camera frames using background subtraction,
morphological cleanup, connected-component blob detection and centroid
tracking across a counting line. Second, an adaptive signal controller
that splits green time in proportion to measured queue lengths is
compared with fixed-time control in a queue-based simulation of a
four-approach intersection, using identical seeded arrival streams for
a fair comparison. The complete demo runs offline on synthetic data
with known ground truth: counting is exact on the generated sequence,
and adaptive timing reduces average waiting time substantially under
asymmetric demand while offering little benefit under balanced demand
— a limitation reported as part of the findings. The work provides a
transparent, reproducible baseline that can later be extended with a
learned vehicle detector (YOLO-class), real camera input and
multi-intersection coordination.

**Keywords:** intelligent transportation, vehicle counting, background
subtraction, adaptive traffic signal, queueing simulation

## Objectives

1. Implement a vehicle-counting pipeline (background modelling,
   foreground segmentation, blob detection, tracking, counting line)
   that runs on CPU without pretrained models.
2. Generate synthetic traffic data with exact ground truth so counting
   accuracy can be measured, not just displayed.
3. Implement fixed-time and queue-proportional adaptive signal
   controllers in a point-queue intersection simulation.
4. Compare controllers on waiting time, throughput and queue length
   across demand patterns and multiple random seeds.
5. Produce an automated results report (HTML/JSON) from each run.

## Scope

**In scope:** one fixed camera view / one four-approach intersection;
synthetic evaluation with ground truth; offline CPU execution;
classical computer vision and heuristic adaptive control.

**Out of scope (future scope):** learned detection (YOLO) and
multi-object tracking on real video, live camera deployment,
multi-intersection coordination, pedestrian/emergency priority, and
reinforcement-learning control. These are documented as extensions,
not claimed as delivered.

## Methodology

1. **Synthetic data generation** — a 3-lane road rendered frame by
   frame with vehicles entering at staggered times, sensor noise and
   static lane markings; ground-truth line crossings recorded.
2. **Counting pipeline** — per-pixel median background model;
   thresholded foreground; opening/closing morphology; run-length
   union-find connected components with an area filter;
   nearest-centroid tracking; count once per track at the line.
3. **Signal simulation** — Poisson arrivals per approach; point queues
   discharging at a 2.0 s saturation headway during green; 120 s
   cycle with lost time; fixed equal splits vs adaptive
   queue-proportional splits bounded by minimum/maximum green.
4. **Evaluation** — counting error vs ground truth and sensitivity to
   threshold/spacing/noise; controller metrics (average and p95 wait,
   throughput, maximum queue, residual queue) over multiple seeds and
   demand scenarios (asymmetric, balanced, oversaturated), reporting
   spread rather than a single favourable run.
5. **Reporting** — results exported to JSON and a standalone HTML
   report with assumptions and limitations stated alongside numbers.

## Timeline (16 weeks)

| Weeks | Milestone |
|---|---|
| 1–2 | Literature survey (counting, adaptive control), requirements |
| 3–5 | Synthetic frame generator + counting pipeline, ground-truth tests |
| 6–8 | Signal simulation: fixed-time controller and metrics |
| 9–11 | Adaptive controller; multi-seed, multi-scenario evaluation |
| 12–13 | Robustness/sensitivity experiments; report generation |
| 14 | Optional stretch: trial a pretrained detector on sample footage |
| 15–16 | Final report, presentation and viva preparation |

## Expected outcomes

- A runnable, offline system: synthetic frames in, vehicle counts and
  a fixed-vs-adaptive signal comparison out, with an HTML report.
- Measured counting accuracy against ground truth and quantified
  waiting-time differences between controllers, including scenarios
  where adaptive control does not help.
- A documented codebase (README, tests, seeded reproducibility) ready
  to extend with YOLO-based detection and real camera input.
- Final report and demonstration with limitations stated plainly.

## Resources required

Standard PC (CPU only); Python with NumPy and Pillow. No GPU, camera
or external dataset is required for the core project; a camera and
public traffic footage would only be needed for the optional stretch
goal, subject to dataset licences.

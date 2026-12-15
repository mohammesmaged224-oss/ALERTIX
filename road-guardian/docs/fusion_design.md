# Fusion design

## Formula

Each available source becomes a danger component in [0, 1]:

| Source | Component |
|---|---|
| road_context | `road_context_weight × pre_trip_risk` |
| collision_vision | `collision_vision_weight × max(0, (p − floor) / (1 − floor))`, floor = 0.10 |
| driving_behavior | `behavior_weight[label] × confidence` |
| reported_incident_text | `reported_incident_text_weight × P(traffic impact severity ≥ 3)` |

`score = 100 × (1 − Π (1 − component))` (noisy-OR). One strong source can raise the alarm alone, several moderate ones add up,
the score is bounded by 100, and removing a source has an interpretable effect (leave-one-out contributions in the UI).

Levels: Normal < 25 ≤ Warning < 60 ≤ Danger. **Crash** overrides the score (minimum 85) only when the temporal rule confirms it;
the extra points added by that rule are reported separately (`crash_override_points`) so the explanation always adds up.

## Driving behavior (rules on measurements)

Each rule maps a measurement linearly from "safe" (confidence 0) to "critical" (confidence 1):

| Behavior | Measurement | Safe | Critical |
|---|---|---|---|
| tailgating | time headway = gap / speed | ≥ 1.5 s | ≤ 0.5 s (ignored below 30 km/h) |
| lane_departure | abs(offset from lane center) | ≤ 0.5 m | ≥ 1.2 m |
| harsh_braking | deceleration | ≤ 3 m/s² | ≥ 6 m/s² |

These are plain thresholds (`driving_behavior_rules` in `configs/default.yaml`), not a trained model.

## Crash confirmation

At least 2 of the last 3 frames of the same vehicle must be above 0.80. One frame never confirms a crash (even at 0.999)
unless `single_frame_threshold` is explicitly set. A lone high frame yields *crash suspected* (level Danger), not an emergency call.

## Why these weights?

They are **expert-set**, not learned: no dataset contains road conditions, dashcam frames, vehicle measurements and incident text for
the same event, so nothing can be fitted. Treat them as a starting point to calibrate with the incident log (operator feedback).

## Measured behavior (`scripts/fusion_sensitivity_analysis.py`)

Source ablation of the four demo scenarios (score / level):

| Scenario | all | − road | − collision | − behavior | − text |
|---|---|---|---|---|---|
| Calm road | 1 / normal | 0 / normal | 1 / normal | 1 / normal | 1 / normal |
| Tailgating in rain | 44 / warning | 36 / warning | 44 / warning | **13 / normal** | 44 / warning |
| Lane departure at night | 62 / danger | 50 / warning | 60 / warning | **28 / warning** | 62 / danger |
| Crash on desert road | 96 / crash | 96 / crash | **28 / warning** | 96 / crash | 96 / crash |

Weight robustness (road, behavior and text weights scaled by ±25% / ±50%): **Normal and Crash decisions never change**, but the
**Warning/Danger boundary moves** (tailgating in rain becomes Normal at −50% and Danger at +50%; lane departure becomes Warning at −25%).
Conclusion: the extreme levels are robust; the intermediate levels depend on the weights and need calibration before any real use.

## Alert hygiene

* Crash confirmation window (2 of 3 frames) prevents single-frame false alarms.
* Notification cooldown (300 s per vehicle) prevents repeated e-mails for the same incident; a failed delivery does not start the cooldown.

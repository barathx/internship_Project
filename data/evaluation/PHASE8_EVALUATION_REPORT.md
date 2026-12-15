# Phase 8 Testing and Evaluation Report

**System:** Animal Detection and Activity Monitoring System (`yolo26n.pt` + ByteTrack + Zone Counter + SQLite + Analytics + Forecasting)  
**Structured Results:** [`data/evaluation/phase8_results.json`](phase8_results.json)  
**Media Attribution & Licenses:** [`data/evaluation/MEDIA_SOURCES.md`](MEDIA_SOURCES.md)  
**Automated Test Suite:** `pytest -v` (`58 passed in 77.04s` across Phases 0–8)

---

## 1. Executive Summary

Phase 8 evaluated Phases 0–7 using a strict separation between **real-world empirical measurements** against manually verified ground truth (never generated from model predictions) and **isolated deterministic software/statistical verification** using temporary SQLite databases. Production records in `data/animal_monitoring.db` (2 sessions, 4 zones, 3 events) remained untouched throughout evaluation and testing.

- **Image Detection (`yolo26n.pt`, default `conf=0.35`, IoU >= 0.50):** `Micro P = 1.0000`, `Micro R = 0.9167`, `Micro F1 = 0.9565`, `Macro F1 = 0.9778`, `Mean Matched IoU = 0.8830`, `0` false positives on negative control (`no_animals.jpg`).
- **Video Tracking (ByteTrack, keyframe IoU >= 0.50):** Strong tracking on standard-view clips (`cat_laser_reentry`: `MOTA = 1.0000`, `IDF1 = 1.0000`, `32.78 FPS`; `multi_animals_sample`: `MOTA = 0.8000`, `IDF1 = 0.9032`, `14.86 FPS`), while close-up overhead interaction with heavy occlusion (`two_cats_crossing`) exposed detector dropout sensitivity (`MOTA = 0.0417`, `IDF1 = 0.2000`, `20/24` missed keyframe instances).
- **Zone Counting:** Exact counts on `multi_animals_sample` (`3/3`) and `no_animals_sample` (`0/0`), `5/5` deterministic synthetic logic rules passing, 1 missed boundary entry on `cat_laser_reentry` (`1/2`), and `+9` duplicate/misclassified entries on `two_cats_crossing` (`11/2`) caused by detector dropouts exceeding `exit_grace_frames = 5`.
- **Database & Analytics:** `9/9` isolated SQLite and analytics checks passed, including FK enforcement, duplicate suppression, all 4 time-block boundaries, tie handling, and Windows zero-leak file cleanup.
- **Predictive Analytics & Option A Z-Score Guard:** Chronological walk-forward backtests beat the naive last-value baseline on `stable` and `irregular` regimes and cut naive-mean MAE in half on `increasing`/`decreasing` ramps. Option A (`MIN_OBSERVATIONS_FOR_ANOMALY = 6`) cleanly blocks `n = 4` and `n = 5` (Samuelson's inequality) and safely handles `MAD = 0` for `n >= 6`.

---

## 2. Image Detection Evaluation (Real-World Ground Truth)

Evaluated on 6 images (12 manually verified ground-truth objects across all 5 target classes: `bird`, `cat`, `dog`, `horse`, `cow`, plus 1 negative control `no_animals.jpg`) using 1-to-1 maximum-weight Hungarian matching at `IoU >= 0.50`.

### 2.1 Default Threshold (`conf = 0.35`) Per-Class Results

| Class | Support | TP | FP | FN | Precision | Recall | F1 | Mean IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bird` | 1 | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.8909 |
| `cat` | 3 | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.8472 |
| `dog` | 1 | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9798 |
| `horse` | 5 | 4 | 0 | 1 | 1.0000 | 0.8000 | 0.8889 | 0.8347 |
| `cow` | 2 | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9807 |
| **Micro Total** | **12** | **11** | **0** | **1** | **1.0000** | **0.9167** | **0.9565** | **0.8830** |
| **Macro Avg** | — | — | — | — | **1.0000** | **0.9600** | **0.9778** | — |

- `no_animals.jpg` (negative control containing pedestrians and a bus): `0` false positives across all tested thresholds (`0.20`–`0.75`).
- `horses_sample.jpg` accounted for the sole `FN = 1` at `conf = 0.35` (4/5 partially occluded herd horses detected).

### 2.2 Confidence Threshold Sweep

| Confidence | TP | FP | FN | Micro P | Micro R | Micro F1 | Macro F1 | Mean IoU | Neg Image FPs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` | 12 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8728 | 0 |
| `0.25` | 12 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8728 | 0 |
| `0.35` *(default)* | 11 | 0 | 1 | 1.0000 | 0.9167 | 0.9565 | 0.9778 | 0.8830 | 0 |
| `0.50` | 10 | 0 | 2 | 1.0000 | 0.8333 | 0.9091 | 0.7778 | 0.8822 | 0 |
| `0.65` | 9 | 0 | 3 | 1.0000 | 0.7500 | 0.8571 | 0.7500 | 0.8909 | 0 |
| `0.75` | 8 | 0 | 4 | 1.0000 | 0.6667 | 0.8000 | 0.7100 | 0.9267 | 0 |

---

## 3. Video Tracking & Stress Benchmark (ByteTrack)

| Video | Frames | Source FPS | Track FPS | Speedup | GT Obj | TP / FP / FN | IDSW | MOTA | IDF1 | Consistency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `multi_animals_sample` | 45 | 15.00 | 14.86 | 0.99x | 15 | 15 / 1 / 0 | 2 | 0.8000 | 0.9032 | 93.33% |
| `cat_laser_reentry` | 210 | 14.98 | 32.78 | 2.19x | 11 | 11 / 0 / 0 | 0 | 1.0000 | 1.0000 | 100.00% |
| `two_cats_crossing` | 220 | 17.54 | 38.28 | 2.18x | 24 | 4 / 2 / 20 | 1 | 0.0417 | 0.2000 | 12.50% |
| `no_animals_sample` | 30 | 15.00 | 18.20 | 1.21x | 0 | 0 / 0 / 0 | 0 | N/A | N/A | N/A |

- **Unassigned Track IDs:** `0` across all 4 annotated videos (every emitted detection received a valid ByteTrack ID).
- **High-Density Stress Benchmark (`tokyo_dogs_multi`, 136 frames @ 15.00 FPS, ~10 dogs):** Processed at `27.38 FPS` (tracking) and `22.35 FPS` (zone counting) with `29` unique track IDs and `29` `dog` zone events emitted, demonstrating stable throughput under crowded multi-object scenes.

---

## 4. Zone Counting Evaluation

### 4.1 Real-World Video Zone Counting

| Video | Zone Config | Actual | Predicted | Error | Duplicate Errors | Missed | Zone FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `multi_animals_sample` | `config/zones.json` | 3 | 3 | 0 | 0 | 0 | 22.29 |
| `cat_laser_reentry` | `eval_zones_reentry.json` | 2 | 1 | -1 | 0 | 1 | 27.02 |
| `two_cats_crossing` | `config/zones.json` | 2 | 11 | +9 | 9 | 0 | 35.05 |
| `no_animals_sample` | `config/zones.json` | 0 | 0 | 0 | 0 | 0 | 19.20 |

**Observed Failure Modes:**
1. **Boundary Hovering (`cat_laser_reentry`):** The initial excursion around frame 80–100 kept the bounding-box center near the `x = 0.55` zone border without satisfying `min_entry_frames = 2` cleanly, whereas the sustained re-entry at frame 171 was captured (`predicted = 1` vs `actual = 2`).
2. **Detector Dropout + Grace Window Expiry (`two_cats_crossing`):** Under close-up overhead occlusion (`20/24` GT keyframe misses), intermittent dropouts lasting `>= 5` frames expired `exit_grace_frames = 5`, causing re-detection of the same cat (`track_id = 4` / `12`) to emit repeated entry events (`8` cat events + `3` misclassified `dog`/`bird` events at `0.36–0.61` confidence).

### 4.2 Synthetic Deterministic Zone Logic (`5/5` Passed)

All 5 controlled `ZoneCounter` state-machine scenarios passed:
- `stay_inside_counted_once`: expected `1`, actual `1` (PASS)
- `brief_exit_grace_period` (<5 absent frames): expected `1`, actual `1` (PASS)
- `sustained_exit_and_reentry` (>=5 absent frames): expected `2`, actual `2` (PASS)
- `track_id_switch_iou_suppression` (IoU >= 0.45): expected `1`, actual `1` (PASS)
- `multi_zone_transition`: expected `2`, actual `2` (PASS)

---

## 5. Database Integrity & Analytics Verification (`9/9` Passed)

Verified in an isolated temporary SQLite database covering boundary timestamps (`05:59:59Z`, `06:00:01Z`, `12:00:00Z`, `18:00:00Z`):
- `duplicate_events_ignored`: `True` (`(2, 0)` on initial insert, `(0, 2)` on duplicate insert)
- `foreign_keys_enforced`: `True` (`sqlite3.IntegrityError` on invalid `session_id`/`zone_id`)
- `persistence_verified`: `True` (2 sessions, 4 events across re-instantiation)
- `total_appearances_exact`: `True` (`4`)
- `tie_handling_exact`: `True` (`tied_classes == ["cat", "dog"]`)
- `time_block_boundaries_exact`: `True` (`Morning=1, Afternoon=1, Evening=1, Night=1`)
- `zone_summary_exact`: `True` (`Zone A=3, Zone B=1`)
- `session_comparison_exact`: `True` (`2` sessions, sum `4`)
- `windows_file_cleanup_zero_leak`: `True` (immediate `unlink()` succeeded without WinError 32)

---

## 6. Predictive Walk-Forward & Small-Sample Z-Score Evaluation

### 6.1 Chronological Walk-Forward Backtest (`min_train = 6`, 6 OOS folds per regime)

| Pattern | Folds | Model MAE | Model RMSE | Naive Last MAE | Naive Last RMSE | Naive Mean MAE | Naive Mean RMSE | Beats Naive Mean MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `increasing` | 6 | 2.3550 | 2.8538 | 1.0000 | 1.0000 | 4.7500 | 4.8261 | Yes |
| `decreasing` | 6 | 2.3550 | 2.8538 | 1.0000 | 1.0000 | 4.7500 | 4.8261 | Yes |
| `stable` | 6 | 0.7197 | 0.8499 | 1.1667 | 1.3540 | 0.7056 | 0.8657 | No *(RMSE beats)* |
| `irregular` | 6 | 3.3403 | 3.7342 | 6.0000 | 6.4291 | 3.3365 | 3.8208 | No *(RMSE beats)* |

- Because `forecast_activity` blends `0.5 * ses_level + 0.5 * linear_trend_proj`, on purely linear ramps (`increasing`/`decreasing`) the SES component introduces lag relative to naive last-value (`MAE 2.355` vs `1.000`), while outperforming expanding mean by >50% and beating naive last-value substantially on `stable` and `irregular` series.

### 6.2 Option A Small-Sample Z-Score & `MAD = 0` Verification (`z_threshold = 2.0`)

Synthetic sequence `[2, ..., 2, 20]` (producing `baseline_mad = 0.0`):

| `n` | Samuelson Max `(n-1)/sqrt(n)` | Spike Raw Z | `is_sufficient` | Reliability Label | `baseline_mad` | Flagged |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `4` | 1.5000 | 1.5000 | `False` | `Insufficient Data` | 0.0 | `0` |
| `5` | 1.7889 | 1.7889 | `False` | `Insufficient Data` | 0.0 | `0` |
| `6` | 2.0412 | 2.0412 | `True` | `Experimental Anomaly Baseline (6 intervals; < 10 observations)` | 0.0 | `1` |
| `8` | 2.4749 | 2.4749 | `True` | `Experimental Anomaly Baseline (8 intervals; < 10 observations)` | 0.0 | `1` |
| `12` | 3.1754 | 3.1754 | `True` | `Statistical Anomaly Baseline (12 intervals)` | 0.0 | `1` |

---

## 7. Complete Automated Test Suite (`pytest`)

- **Command:** `.\.venv\Scripts\pytest.exe -v`
- **Result:** `58 passed in 77.04s (0:01:17)` (`0` failed, `0` skipped)
  - Phase 0 (`test_phase0_setup.py`): 4 passed
  - Phase 1 (`test_phase1_image_detection.py`): 5 passed
  - Phase 2 (`test_phase2_video_tracking.py`): 5 passed
  - Phase 3 (`test_phase3_zone_counting.py`): 10 passed
  - Phase 4 (`test_phase4_database.py`): 7 passed
  - Phase 5 (`test_phase5_analytics.py`): 8 passed
  - Phase 6 (`test_phase6_dashboard.py`): 8 passed
  - Phase 7 (`test_phase7_predictive.py`): 6 passed
  - Phase 8 (`test_phase8_evaluation.py`): 5 passed

---

## 8. Limitations & Takeaways

1. **Evaluation Corpus Size:** Image evaluation covers 6 images (12 GT instances) and video evaluation covers 4 annotated clips plus 1 stress clip; per-class support is small (`bird=1`, `dog=1`, `cow=2`), so metrics reflect this controlled benchmark rather than large-scale open-world generalization.
2. **Sparse Keyframe Video Annotations:** Video tracking MOTA/IDF1 metrics are computed at manually verified keyframes (`5–12` keyframes per clip) rather than dense per-frame annotations, and `tokyo_dogs_multi` is benchmarked for FPS/stability without dense GT MOTA.
3. **Overhead / Close-Up Occlusion Sensitivity:** Pretrained `yolo26n.pt` + ByteTrack with `exit_grace_frames = 5` struggles on overhead close-up interacting animals (`two_cats_crossing`), where brief detector dropouts cause both low recall (`MOTA = 0.0417`) and duplicate zone re-entry counts (`11` vs `2`).
4. **Synthetic Predictive & Z-Score Validation:** Production SQLite holds only 2 sessions, so walk-forward forecasting and Option A Z-score thresholds were evaluated on deterministic synthetic series rather than long multi-week field deployments.

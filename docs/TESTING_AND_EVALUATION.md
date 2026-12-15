# Testing, Evaluation, Limitations & Future Enhancements

This document summarizes all automated tests across Phases 0–8, presents the exact quantitative results from the Phase 8 evaluation (`src/evaluation.py` and `data/evaluation/phase8_results.json`), and documents known system limitations and future improvements.

---

## 1. Automated Test Suite (Phases 0–8)

Executed in Windows PowerShell using `.\.venv\Scripts\pytest.exe -v`:

- **Total Result:** **`58 passed in 77.04s (0:01:17)`** (`0` failed, `0` skipped)
- **Database Safety:** All unit/integration tests use isolated temporary SQLite databases (`tmp_path`) or read-only checks; the production database (`data/animal_monitoring.db`) was never modified.

| Phase | Test File | Tests Passed | Scope Verified |
| :---: | :--- | :---: | :--- |
| **0** | `tests/test_phase0_setup.py` | 4 | `config.yaml` schema, 5 target classes, directories, YOLO26 support & `yolo26n.pt` weights |
| **1** | `tests/test_phase1_image_detection.py` | 5 | Single/multi-class image detection, negative image, invalid inputs, CLI error handling |
| **2** | `tests/test_phase2_video_tracking.py` | 5 | MP4 & AVI ByteTrack tracking, negative video, CSV schema, invalid video & CLI handling |
| **3** | `tests/test_phase3_zone_counting.py` | 10 | Zone entry, stay-inside deduplication, exit/re-entry, multi-zone, IoU suppression, negative/real video, invalid configs |
| **4** | `tests/test_phase4_database.py` | 7 | Schema creation, duplicate suppression, filtered queries, invalid sessions, persistence, FK enforcement & cleanup |
| **5** | `tests/test_phase5_analytics.py` | 8 | Totals, class counts, tie handling, dual timelines, time blocks, zones, confidence stats, session comparison |
| **6** | `tests/test_phase6_dashboard.py` | 8 | KPI tie formatting, video lookup/scrubber, Plotly charts, review table, Streamlit `AppTest` (real & empty DB), H.264 preview |
| **7** | `tests/test_phase7_predictive.py` | 6 | Insufficient data blocking, trend directions, missing-period handling, `MAD=0` & spikes, peak ties, Tab 5 `AppTest` |
| **8** | `tests/test_phase8_evaluation.py` | 5 | Open-license media & GT bounds, IoU/MOTA/IDF1 math, real image eval, video/zone eval subset, synthetic/DB/walk-forward/Option A checks |

---

## 2. Phase 8 Evaluation Methodology & Ground Truth

Phase 8 strictly separates **real-world empirical evaluation** from **isolated deterministic software/statistical tests**:
- **Open-License Media & Attribution (`data/evaluation/MEDIA_SOURCES.md`):** Newly sourced media (`cows_eval.jpg`, `cat_laser_reentry.mp4`, `two_cats_crossing.mp4`, `tokyo_dogs_multi.mp4`) were obtained from Wikimedia Commons under Public Domain / CC BY 4.0 / CC BY-SA 3.0 / CC BY-SA 4.0, combined with the project's pre-existing sample images and videos.
- **Manually Verified Ground Truth:** Bounding boxes in `data/evaluation/image_ground_truth.json` and keyframe boxes/zone entries in `data/evaluation/video_ground_truth.json` were created by human visual inspection against coordinate grids—never generated from YOLO predictions.

---

## 3. Image Detection Metrics

Evaluated via `evaluate_image_detection()` across 6 images (12 ground-truth animal instances across `bird`, `cat`, `dog`, `horse`, `cow`, plus negative control `no_animals.jpg`) using 1-to-1 maximum-weight bipartite matching (Hungarian algorithm) at `IoU >= 0.50`.

### 3.1 Per-Class Results at Default Threshold (`conf = 0.35`)

| Class | Support | TP | FP | FN | Precision | Recall | F1 Score | Mean IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bird` | 1 | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.8909 |
| `cat` | 3 | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.8472 |
| `dog` | 1 | 1 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9798 |
| `horse` | 5 | 4 | 0 | 1 | 1.0000 | 0.8000 | 0.8889 | 0.8347 |
| `cow` | 2 | 2 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9807 |
| **Micro Overall** | **12** | **11** | **0** | **1** | **1.0000** | **0.9167** | **0.9565** | **0.8830** |
| **Macro Overall** | — | — | — | — | **1.0000** | **0.9600** | **0.9778** | — |

- **Negative Control (`no_animals.jpg`):** `0` false positives at `conf = 0.35` (and `0` across every tested threshold from `0.20` to `0.75`).
- **Per-Image Breakdown (`conf = 0.35`):** `dog_sample.jpg` (`1/1`, IoU `0.9798`), `cats_sample.jpg` (`2/2`, IoU `0.9686`), `cat_bird_sample.jpg` (`2/2`, IoU `0.7477`), `horses_sample.jpg` (`4/5`, `FN=1`, IoU `0.8347`), `no_animals.jpg` (`0/0`), `cows_eval.jpg` (`2/2`, IoU `0.9807`).

### 3.2 Confidence Threshold Sweep (`0.20` – `0.75`)

| Confidence | TP | FP | FN | Micro P | Micro R | Micro F1 | Macro F1 | Mean IoU | Neg Image FPs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` | 12 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8728 | 0 |
| `0.25` | 12 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8728 | 0 |
| `0.35` | 11 | 0 | 1 | 1.0000 | 0.9167 | 0.9565 | 0.9778 | 0.8830 | 0 |
| `0.50` | 10 | 0 | 2 | 1.0000 | 0.8333 | 0.9091 | 0.7778 | 0.8822 | 0 |
| `0.65` | 9 | 0 | 3 | 1.0000 | 0.7500 | 0.8571 | 0.7500 | 0.8909 | 0 |
| `0.75` | 8 | 0 | 4 | 1.0000 | 0.6667 | 0.8000 | 0.7100 | 0.9267 | 0 |

---

## 4. Video Tracking Metrics (ByteTrack)

Evaluated on manually verified keyframes (`IoU >= 0.50`) plus full-video throughput and track-ID assignment checks:

| Video | Frames | Source FPS | Proc FPS | Speedup | Keyframes | GT Obj | TP / FP / FN | IDSW | MOTA | IDF1 | Consistency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `multi_animals_sample` | 45 | 15.00 | 14.86 | 0.99x | 5 | 15 | 15 / 1 / 0 | 2 | 0.8000 | 0.9032 | 93.33% |
| `cat_laser_reentry` | 210 | 14.98 | 32.78 | 2.19x | 11 | 11 | 11 / 0 / 0 | 0 | 1.0000 | 1.0000 | 100.00% |
| `two_cats_crossing` | 220 | 17.54 | 38.28 | 2.18x | 12 | 24 | 4 / 2 / 20 | 1 | 0.0417 | 0.2000 | 12.50% |
| `no_animals_sample` | 30 | 15.00 | 18.20 | 1.21x | 3 | 0 | 0 / 0 / 0 | 0 | N/A | N/A | N/A |

- **Unassigned Track IDs:** `0` unassigned detection rows across all 4 annotated videos.
- **High-Density Stress Benchmark (`tokyo_dogs_multi`, 136 frames @ 15.00 FPS, ~10 dogs):** Processed at `27.38 FPS` (tracking) and `22.35 FPS` (zone counting), emitting `29` unique track IDs and `29` `dog` zone events without crashes or instability.

---

## 5. Zone Counting Results

### 5.1 Real-World Video Zone Counting

| Video | Zone Config | Actual Entries | Predicted Entries | Count Error | Duplicate Errors | Missed | Zone FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `multi_animals_sample` | `config/zones.json` | 3 | 3 | 0 | 0 | 0 | 22.29 |
| `cat_laser_reentry` | `data/evaluation/eval_zones_reentry.json` | 2 | 1 | -1 | 0 | 1 | 27.02 |
| `two_cats_crossing` | `config/zones.json` | 2 | 11 | +9 | 9 | 0 | 35.05 |
| `no_animals_sample` | `config/zones.json` | 0 | 0 | 0 | 0 | 0 | 19.20 |

### 5.2 Synthetic Deterministic Zone Logic (`5/5` Passed)
- `stay_inside_counted_once`: `expected=1`, `actual=1` (PASS)
- `brief_exit_grace_period` (`< 5` absent frames): `expected=1`, `actual=1` (PASS)
- `sustained_exit_and_reentry` (`>= 5` absent frames): `expected=2`, `actual=2` (PASS)
- `track_id_switch_iou_suppression` (`IoU >= 0.45`): `expected=1`, `actual=1` (PASS)
- `multi_zone_transition`: `expected=2`, `actual=2` (PASS)

---

## 6. Database Verification & Analytics Accuracy (`9/9` Passed)

Verified in an isolated temporary SQLite database (`evaluate_database_and_analytics`):
- `duplicate_events_ignored`: `True` (`(2, 0)` inserted on first pass, `(0, 2)` skipped on duplicate pass)
- `foreign_keys_enforced`: `True` (`sqlite3.IntegrityError` raised for invalid IDs)
- `persistence_verified`: `True` (`2` sessions, `4` events across re-instantiation)
- `total_appearances_exact`: `True` (`4`)
- `tie_handling_exact`: `True` (`tied_classes == ["cat", "dog"]`)
- `time_block_boundaries_exact`: `True` (`Morning=1, Afternoon=1, Evening=1, Night=1` across `05:59:59Z`, `06:00:01Z`, `12:00:00Z`, `18:00:00Z`)
- `zone_summary_exact`: `True` (`Zone A=3, Zone B=1`)
- `session_comparison_exact`: `True` (`2` sessions, `total_appearances` sum `= 4`)
- `windows_file_cleanup_zero_leak`: `True` (immediate `unlink()` succeeded with zero file-lock error)

---

## 7. Predictive Evaluation

### 7.1 Chronological Walk-Forward Backtest (`min_train = 6`, 6 out-of-sample folds per pattern)

| Regime | Folds | Model MAE | Model RMSE | Naive Last MAE | Naive Last RMSE | Naive Mean MAE | Naive Mean RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `increasing` | 6 | 2.3550 | 2.8538 | 1.0000 | 1.0000 | 4.7500 | 4.8261 |
| `decreasing` | 6 | 2.3550 | 2.8538 | 1.0000 | 1.0000 | 4.7500 | 4.8261 |
| `stable` | 6 | 0.7197 | 0.8499 | 1.1667 | 1.3540 | 0.7056 | 0.8657 |
| `irregular` | 6 | 3.3403 | 3.7342 | 6.0000 | 6.4291 | 3.3365 | 3.8208 |

### 7.2 Option A Small-Sample Z-Score & `MAD = 0` Verification (`z_threshold = 2.0`)
Tested on `[2, ..., 2, 20]` (producing `baseline_mad = 0.0`):

| `n` | Samuelson Bound `(n-1)/sqrt(n)` | Spike Z-Score | `is_sufficient` | Reliability Label | Flagged |
| :---: | :---: | :---: | :---: | :--- | :---: |
| `4` | 1.5000 | 1.5000 | `False` | `Insufficient Data` | `0` |
| `5` | 1.7889 | 1.7889 | `False` | `Insufficient Data` | `0` |
| `6` | 2.0412 | 2.0412 | `True` | `Experimental Anomaly Baseline (6 intervals; < 10 observations)` | `1` |
| `8` | 2.4749 | 2.4749 | `True` | `Experimental Anomaly Baseline (8 intervals; < 10 observations)` | `1` |
| `12` | 3.1754 | 3.1754 | `True` | `Statistical Anomaly Baseline (12 intervals)` | `1` |

---

## 8. Limitations

1. **Occlusion-Related Tracking Failures:** On `two_cats_crossing.mp4` (overhead close-up play with partial occlusion and non-standard top-down poses), pretrained `yolo26n.pt` missed `20/24` keyframe animal instances (`MOTA = 0.0417`, `IDF1 = 0.2000`) and emitted occasional class confusions (`dog`, `bird` at `0.36–0.61` confidence).
2. **Zone-Counting Errors Under Dropouts & Boundary Hovering:**
   - Because `exit_grace_frames = 5` expires whenever a tracked animal disappears for `>= 5` consecutive frames, detector dropouts in `two_cats_crossing.mp4` caused `ZoneCounter` to re-count the same animals repeatedly (`11` predicted vs `2` actual).
   - In `cat_laser_reentry.mp4`, hovering near the `x = 0.55` boundary during the first excursion prevented the initial entry from registering cleanly (`1` predicted vs `2` actual).
3. **Limited Evaluation Dataset:** The real-world ground-truth corpus consists of `6` images (`12` objects, with `support = 1` for `bird` and `dog`) and `4` annotated clips evaluated at sparse keyframes (`5–12` frames per clip) plus `1` unannotated stress clip (`tokyo_dogs_multi.mp4`).
4. **Insufficient Production Data for Real-World Forecasting Validation:** The production SQLite database (`data/animal_monitoring.db`) contains only `2` recorded sessions (`3` events), which triggers the built-in insufficiency safeguards (`< 4` sessions, `< 8` events). Consequently, Phase 7 forecasting and anomaly detection could only be backtested on synthetic regimes rather than long-term field recordings.

---

## 9. Future Enhancements

1. **Improved Tracking Under Occlusion:** Pair YOLO detection with appearance-based Re-ID trackers (e.g., BoT-SORT with Re-ID embeddings) and/or fine-tune `yolo26n.pt` on overhead, partially occluded animal imagery to reduce frame dropouts and class swaps.
2. **More Reliable Zone Counting:** Add spatial entry/exit hysteresis bands (separate inner/outer zone thresholds to prevent boundary jitter), class-stability smoothing across short windows, and configurable longer occlusion grace timers paired with IoU/appearance re-association.
3. **Larger Evaluation Datasets:** Expand ground-truth annotations across diverse lighting, camera angles, species densities, and dense frame-by-frame tracking labels so MOTA/IDF1 and per-class precision/recall carry higher statistical power.
4. **Improved Forecasting with Real Historical Data:** Collect multi-week continuous monitoring sessions to validate seasonal/diurnal models (e.g., Holt-Winters, SARIMA, or Poisson/negative-binomial count models) against real field data, and optionally add an in-app Streamlit upload/processing runner for end-to-end GUI ingestion.

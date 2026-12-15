# Final Comprehensive Testing Report

**System:** Animal Detection and Activity Monitoring System (Phases 0–9)  
**Test Coverage Matrix:** [`docs/TEST_COVERAGE_MATRIX.md`](TEST_COVERAGE_MATRIX.md)  
**Machine-Readable Results:** [`data/evaluation/final_testing_results.json`](../data/evaluation/final_testing_results.json) & [`data/evaluation/phase8_results.json`](../data/evaluation/phase8_results.json)  
**Production Database Safety:** `data/animal_monitoring.db` verified untouched (`45,056` bytes, `2026-12-10 20:46:15`)

---

## 1. Overall Test Execution Summary

| Test Suite | Phase | Executed | Passed | Failed | Skipped | Duration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Comprehensive Unit Tests (`tests/test_final_unit.py`)** | B | 12 | 12 | 0 | 0 | 23.66 s |
| **Cross-Module Integration (`tests/test_final_integration.py`)** | C | 4 | 4 | 0 | 0 | 18.18 s |
| **End-to-End System Scenarios (`tests/test_final_e2e.py`)** | D | 4 *(16 scenarios)* | 4 | 0 | 0 | 30.33 s |
| **Baseline Regression (`tests/test_phase0..8`)** | G | 58 | 58 | 0 | 0 | 51.60 s |
| **Complete Final Pytest Suite (`pytest -v`)** | **B–G** | **78** | **78** | **0** | **0** | **85.25 s** |

---

## 2. Unit Testing Results (Phase B — `tests/test_final_unit.py`)

**Result:** `12 passed, 0 failed` (`23.66 s`).

- **Passed (12/12):**
  1. `test_config_loader_errors_and_paths`: missing YAML, non-mapping YAML, missing sections, relative/absolute path resolution, `.ultralytics/` env config.
  2. `test_verify_setup_helpers`: package version inspection and `select_device` (`"cpu"`, `"cuda:1"`, mocked `"auto"`).
  3. `test_image_detector_mocked_pipeline_and_formatting`: mocked YOLO prediction, non-target class filtering, bbox clamping, and `format_detection_summary` (1 vs 0 detections).
  4. `test_image_detector_real_conf_boundary`: high threshold (`conf=0.999`) cleanly returns `0` detections.
  5. `test_video_tracker_utilities_and_mocked_unassigned_ids`: `_format_timestamp` edge cases, unsupported format error, `max_frames`, `_reset_tracker` cleanup, and unassigned `track_id=-1` CSV serialization.
  6. `test_zone_counter_anchors_clamping_min_entry_and_untracked`: `bottom_center` anchor, pixel clamping, `min_entry_frames=3` boundary, `None`/`-1` track ID filtering, collinear polygon rejection, and summary formatting.
  7. `test_database_edge_cases_cascade_and_cli`: invalid timestamp `ValueError`, unregistered zone `DatabaseError`, fallback zone lookup, `ON DELETE CASCADE`, and CLI `--info`/`--sessions`/`--events` execution.
  8. `test_analytics_edge_cases_validation_and_cli`: wrap-around time blocks `(22, 6)`, invalid mode/bins/threshold `ValueError`s, out-of-range confidence filtering, `generate_summary_report`, and CLI execution.
  9. `test_predictive_validation_unusual_drop_statistical_label_and_cli`: `horizon`/`smoothing_alpha`/`granularity` guards, `"Unusual Drop"` negative Z-score anomaly, `n>=10` `"Statistical Estimate"` label, `duration_s=0` fallback, and CLI execution.
  10. `test_dashboard_filters_components_charts_and_theme`: `_apply_scope_filters`, missing-video metadata/frame fallbacks, malformed `polygon_json`, `choose_confidence_chart_mode` boundary (`1` obs/class -> `bar`, `>=2` obs -> `box`), empty-DF chart safety, and `apply_plotly_layout`.
  11. `test_confidence_by_class_chart_empty_invalid_and_valid_cases`: regression tests confirming `build_confidence_by_class_chart()` safely returns an empty-state Plotly bar chart for empty `object`-dtype DataFrames, empty numeric-dtype DataFrames, missing required columns, and invalid non-numeric confidence values, while preserving `"bar"` and `"box"` chart behavior for valid non-empty numeric data.
  12. `test_evaluation_math_empty_and_unassigned`: `_safe_prf(0, 0, 0)`, empty bipartite matching, and negative `track_id` counting.

---

## 3. Integration Testing Results (Phase C — `tests/test_final_integration.py`)

**Result:** `4 passed, 0 failed` (`18.18 s`).

1. **Image -> YOLO -> Detection Results:** Preserved target classes, confidence bounds (`[0.35, 1.0]`), exact count sum (`total_count == sum(class_counts)`), and annotated output image creation.
2. **Video -> YOLO -> ByteTrack -> Zone Counter -> SQLite:** Verified exact field-by-field parity (`ts_s`, `class`, `track_id`, `confidence`, `zone_name`) between `ZoneCountingResult.events` and SQLite rows, plus duplicate suppression (`(0, 3)` on re-insert).
3. **SQLite -> Analytics -> Dashboard:** Verified `AnimalActivityAnalytics` totals/dominant class match Streamlit `AppTest` output, sidebar `Session Scope` & `Min Detection Confidence` filtering update metrics consistently, and Tab 4's `review_low_conf_threshold` stays independent (`0.60`).
4. **SQLite -> Predictive Analytics -> Forecast Dashboard:** Verified `PredictiveAnalyticsService` (`n=6`, Option A spike flagged) drives Tab 5 `AppTest` cleanly with `Experimental Estimate` and no `Insufficient Historical Data` fallback.

---

## 4. End-to-End System Testing Results (Phase D — `tests/test_final_e2e.py`)

**Result:** `4 passed` covering all **16 real-world & system scenarios** (`30.33 s`):

| # | Scenario | Verified Outcome | Status |
| :-: | :--- | :--- | :---: |
| 1 | Single-animal image (`dog_sample.jpg`) | `1` `dog` detected; annotated image written | PASS |
| 2 | Multiple-animal image (`horses_sample.jpg`) | `>=4` `horse` detections; annotated image written | PASS |
| 3 | Negative image (`no_animals.jpg`) | `0` detections (`[]`); annotated image written | PASS |
| 4 | Corrupted image (invalid JPEG bytes) | Raises `InvalidImageError` cleanly | PASS |
| 5 | Single-animal video (`cat_laser_reentry.mp4`, 30 frames) | `30` frames processed, `>=1` `cat` track ID | PASS |
| 6 | Multiple-animal video (`multi_animals_sample.mp4`, 45 frames) | `45` frames processed, `>=3` track IDs | PASS |
| 7 | Empty video (0-byte `.mp4`) | Raises `InvalidVideoError` (`empty`) | PASS |
| 8 | Corrupted video (invalid `.mp4` bytes) | Raises `InvalidVideoError` | PASS |
| 9 | Zone entry (`multi_animals_sample.mp4`) | `3` appearances persisted to session `1` | PASS |
| 10 | Zone exit and re-entry (`cat_laser_reentry.mp4`) | Processed end-to-end with `eval_zones_reentry.json`, session `2` saved | PASS |
| 11 | Multiple animals crossing (`two_cats_crossing.mp4`, 60 frames) | `60` frames processed & saved to session `3` without crash | PASS |
| 12 | Multiple sessions | `3` sessions persisted; combined analytics sum matches `r9 + r10 + r11` | PASS |
| 13 | Empty database | Dashboard renders `"0 recorded video sessions"` cleanly | PASS |
| 14 | Dashboard filters | Class multiselect, zone multiselect, and confidence slider run cleanly | PASS |
| 15 | CSV export | `"Download Filtered Events CSV"` rendered; CSV row count matches DB | PASS |
| 16 | Forecast & anomaly dashboard | Granularity, bucket freq (`1D`), horizon (`5`), and Z-threshold (`2.0`) work cleanly | PASS |

---

## 5. Model Performance Results (Phase E — `data/evaluation/phase8_results.json` & `final_testing_results.json`)

Evaluated strictly against manually verified ground truth (never generated from model predictions):

### 5.1 Image Detection (`yolo26n.pt`, `IoU >= 0.50`, 6 images / 12 GT objects)
- **Default (`conf = 0.35`):** `TP = 11`, `FP = 0`, `FN = 1`, `Micro Precision = 1.0000`, `Micro Recall = 0.9167`, `Micro F1 = 0.9565`, `Macro F1 = 0.9778`, `Mean Matched IoU = 0.8830`, `0` false positives on `no_animals.jpg`.
- **Per-Class (`conf = 0.35`):**
  - `bird` (`1/1`): P `1.0000`, R `1.0000`, F1 `1.0000`, IoU `0.8909`
  - `cat` (`3/3`): P `1.0000`, R `1.0000`, F1 `1.0000`, IoU `0.8472`
  - `dog` (`1/1`): P `1.0000`, R `1.0000`, F1 `1.0000`, IoU `0.9798`
  - `horse` (`4/5`, 1 occluded miss): P `1.0000`, R `0.8000`, F1 `0.8889`, IoU `0.8347`
  - `cow` (`2/2`): P `1.0000`, R `1.0000`, F1 `1.0000`, IoU `0.9807`
- **Confidence Sweep (`0.20` – `0.75`):** Precision `1.0000` across all thresholds (`0` negative-image FPs); Recall/Micro-F1: `1.0000 / 1.0000` (`0.20`, `0.25`), `0.9167 / 0.9565` (`0.35`), `0.8333 / 0.9091` (`0.50`), `0.7500 / 0.8571` (`0.65`), `0.6667 / 0.8000` (`0.75`).
- **Image Inference FPS (measured on RTX 4050):** Mean `173.53 ms/img` (`5.76 FPS` end-to-end with disk I/O), ranging from `51.54 ms` (`19.40 FPS` on `cats_sample.jpg`) to `285.24 ms` (`3.51 FPS` on 3500x2333 `cows_eval.jpg`).

### 5.2 Video Tracking & Zone Counting (Evaluated Separately)
- **Video Tracking (ByteTrack, keyframe `IoU >= 0.50`):**
  - `multi_animals_sample` (`45` frames): `14.86 FPS`, `MOTA = 0.8000`, `IDF1 = 0.9032`, `IDSW = 2`, `93.33%` consistency
  - `cat_laser_reentry` (`210` frames): `32.78 FPS`, `MOTA = 1.0000`, `IDF1 = 1.0000`, `IDSW = 0`, `100.00%` consistency
  - `two_cats_crossing` (`220` frames): `38.28 FPS`, `MOTA = 0.0417`, `IDF1 = 0.2000`, `FN = 20/24`, `IDSW = 1`, `12.50%` consistency
  - `no_animals_sample` (`30` frames): `18.20 FPS`, `0` detections, `0` track IDs
  - `tokyo_dogs_multi` stress test (`136` frames): `27.38 FPS` tracking, `29` unique IDs
- **Zone Counting (Software Logic vs. Model-Dependent Real Video):**
  - **Software Logic (`evaluate_synthetic_zone_counting_suite`):** `5/5` scenarios passed (`100%`).
  - **Real Videos:** `multi_animals_sample` (`3/3`, error `0`), `no_animals_sample` (`0/0`, error `0`), `cat_laser_reentry` (`1/2`, `-1` boundary miss near `x=0.55`), `two_cats_crossing` (`11/2`, `+9` duplicate/misclassified entries from detector occlusion dropouts exceeding `exit_grace_frames = 5`).

---

## 6. Resource and Stability Measurements (Phase F — `data/evaluation/final_testing_results.json`)

- **Hardware Environment:** `16` logical CPU cores, `15.71 GB` RAM, `NVIDIA GeForce RTX 4050 Laptop GPU` (`6141 MiB` VRAM, CUDA `12.1`).
- **Memory & Utilization:**
  - Process RSS RAM: `443.49 MB` (baseline) -> `1312.89 MB` (`cat_laser_reentry`) -> `1311.21 MB` (`two_cats_crossing`) -> `1311.87 MB` (`tokyo_dogs_multi`) -> `1319.57 / 1319.19 / 1320.40 MB` across 3 consecutive repeated runs (stable plateau, no unbounded leak).
  - System CPU utilization sample: `15.2%`.
  - GPU Memory & Utilization: Peak PyTorch allocated VRAM `68.15 MB` (`196.0 MB` reserved); `nvidia-smi` GPU utilization `36%–39%` during video runs and total process VRAM `318.0 MB` (up from `25.0 MB` idle).
- **Video Throughput Stability (Full Zone Counting + Annotation):**
  - `cat_laser_reentry.mp4` (`210` frames): `17.74 FPS` (`11.86 s`)
  - `two_cats_crossing.mp4` (`220` frames): `22.85 FPS` (`9.63 s`)
  - `tokyo_dogs_multi.mp4` (`136` frames, crowded): `17.70 FPS` (`7.71 s`)
- **Repeated Execution & Cleanup:** `3` consecutive runs of `multi_animals_sample.mp4` produced identical counts (`3` each; `15.53`, `16.45`, `17.30 FPS`), persisted `3` sessions / `9` events cleanly to temp SQLite, and verified `sqlite_unlink_zero_leak: true` and `temp_dir_cleaned: true`.

---

## 7. Regression Testing & Docs Integrity (Phase G)

- **Existing Phase 0–8 Suite:** `58 passed in 51.60 s` (`0` failed, `0` skipped — matches `58 passed` baseline).
- **Complete Final Suite (`pytest -v`):** `78 passed in 85.25 s` (`0` failed, `0` skipped).
- **Phase 9 Documentation Intact:** `README.md`, `docs/ARCHITECTURE.md`, `docs/USER_GUIDE.md`, and `docs/TESTING_AND_EVALUATION.md` verified present with zero broken links.
- **Production Database:** `data/animal_monitoring.db` unchanged (`45,056` bytes, `2026-12-10 20:46:15`).

---

## 8. Resolved Defects & Known Limitations

### Resolved Software Defect
1. **Empty `object`-dtype DataFrame in `build_confidence_by_class_chart()` (`app/ui/charts.py`):** Previously raised `TypeError: Expected numeric dtype, got object instead.` when passed an untyped empty DataFrame (`pd.DataFrame(columns=["class", "confidence"])`). Fixed by validating required columns, coercing `confidence` with `pd.to_numeric(..., errors="coerce")`, and returning an empty-state Plotly bar chart before numeric aggregations when `valid.empty` is true. Verified with regression tests covering object-dtype empty, numeric-dtype empty, missing/invalid columns, and valid non-empty data.

### Known Model & Dataset Limitations
1. **Model Occlusion & Boundary Sensitivity:** Real-world tracking/zone accuracy degrades on overhead close-up occluded animals (`two_cats_crossing`: `MOTA = 0.0417`, `11` vs `2` zone counts) and boundary-hovering paths (`cat_laser_reentry`: `1` vs `2` zone counts).
2. **Production Data Scarcity for Forecasting:** `data/animal_monitoring.db` holds only `2` sessions (`3` events), preventing real-world field validation of Phase 7 forecasting/anomaly models outside synthetic series.

### Remaining / Missing Coverage
- Live browser WebSocket/UI rendering via Playwright/Selenium (dashboard UI is verified via Streamlit's headless `AppTest` framework rather than a live browser DOM driver).
- `src/verify_setup.py:download_and_verify_model` live network download path and `main()` CLI entrypoint (intentionally not exercised to avoid re-downloading/modifying `models/yolo26n.pt`).
- `app/dashboard.py:main()` when `sessions_df.empty` with `video_player` browser codec failure fallback (`CAP_MSMF` unavailable path).

---

## 9. Final Testing Verdict

**PASS (`78/78` pytest tests passed; `58/58` Phase 0–8 regression tests passed; `16/16` E2E scenarios passed).**  
The `build_confidence_by_class_chart()` edge case in `app/ui/charts.py` is resolved and covered by regression tests, the Streamlit dashboard (`AppTest`) and all CLI pipelines work as expected, resource usage and SQLite cleanup are verified stable, and `data/animal_monitoring.db` remains untouched. Model occlusion/zone-boundary sensitivity remains a documented limitation of pretrained `yolo26n.pt` + ByteTrack.

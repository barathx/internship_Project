# System Architecture, Implementation & Database Documentation

This document describes the technical architecture, data flow, module responsibilities, implementation details across Phases 0–7, and the SQLite relational database design for the **Animal Detection and Activity Monitoring System**.

---

## 1. System Architecture

### 1.1 Overall Architecture Diagram

```mermaid
flowchart TB
    subgraph Config["Configuration & Models"]
        YAML["config/config.yaml"]
        ZJSON["config/zones.json"]
        YOLO["models/yolo26n.pt"]
    end

    subgraph Inputs["Input Media"]
        IMG["Static Images\n(.jpg, .png, .bmp, .webp, .tiff)"]
        VID["Video Streams\n(.mp4, .avi, .mov, .mkv)"]
    end

    subgraph CV["Computer Vision Pipeline (Phases 1-3)"]
        IDET["src/image_detector.py\nAnimalImageDetector"]
        VTRK["src/video_tracker.py\nAnimalVideoTracker (ByteTrack)"]
        ZCNT["src/zone_counter.py\nAnimalZoneMonitor + ZoneCounter"]
    end

    subgraph Outputs["Generated Artifacts (data/outputs/)"]
        OUTIMG["Annotated Images\n(*_annotated.jpg)"]
        OUTVID["Annotated Videos & Previews\n(*_tracked / *_counted + .previews/*_h264.mp4)"]
        OUTCSV["CSV Logs\n(*_tracks.csv, *_zone_events.csv)"]
    end

    subgraph Storage["Persistence Layer (Phase 4)"]
        DB["src/database.py\nAnimalMonitoringDB"]
        SQLITE[("data/animal_monitoring.db\nsessions | zones | events")]
    end

    subgraph Analytics["Analytics & Predictive Layer (Phases 5 & 7)"]
        ANA["src/analytics.py\nAnimalActivityAnalytics"]
        PRED["src/predictive.py\nPredictiveAnalyticsService"]
    end

    subgraph UI["Presentation Layer (Phase 6)"]
        DASH["app/dashboard.py\nStreamlit 5-Tab Dashboard"]
        CHARTS["app/ui/charts.py + components.py"]
    end

    subgraph Eval["Verification (Phase 8)"]
        EVAL["src/evaluation.py\nEvaluation Harness"]
        GT["data/evaluation/\nGround Truth & Phase 8 Report"]
    end

    YAML --> IDET & VTRK & ANA & PRED
    YOLO --> IDET & VTRK
    ZJSON --> ZCNT

    IMG --> IDET --> OUTIMG
    VID --> VTRK --> OUTVID & OUTCSV
    VID --> ZCNT --> OUTVID & OUTCSV

    ZCNT --> DB --> SQLITE
    SQLITE --> ANA --> DASH
    ANA --> PRED --> DASH
    OUTVID --> DASH
    DASH --> CHARTS

    GT --> EVAL
    IDET & VTRK & ZCNT & DB & ANA & PRED --> EVAL
```

### 1.2 Technologies and Frameworks

| Layer | Technology / Library | Version Spec (`requirements.txt`) | Purpose |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python | `3.11` (`3.11.9` verified) | Core execution runtime |
| **Deep Learning / Detection** | PyTorch, TorchVision, Ultralytics | `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121`, `ultralytics>=8.4.21,<8.5.0` | Pretrained `yolo26n.pt` inference & CUDA/CPU execution |
| **Multi-Object Tracking** | ByteTrack via Ultralytics + `lap` | `lap>=0.5.12` | Frame-to-frame bounding-box association (`bytetrack.yaml`) |
| **Computer Vision & Video I/O** | OpenCV, Pillow, NumPy | `opencv-python>=4.10.0.84,<4.12.0`, `pillow>=10.4.0`, `numpy>=1.26.4,<2.3.0` | Image/video decoding, polygon overlays, annotation, H.264 preview encoding |
| **Data & Statistics** | Pandas, SciPy | `pandas>=2.2.3,<2.4.0`, `scipy>=1.13.1,<1.17.0` | Aggregations, time-block grouping, linear regression, Hungarian matching |
| **Database** | SQLite (`sqlite3` stdlib) | Python stdlib (`3.45.x`) | Relational storage for sessions, zones, and deduplicated events |
| **Dashboard & Charts** | Streamlit, Plotly | `streamlit>=1.41.0,<1.56.0`, `plotly>=5.24.0,<6.1.0` | Interactive 5-tab web UI and dark-monochrome Plotly visualizations |
| **Configuration & Testing** | PyYAML, pytest | `pyyaml>=6.0.2`, `pytest>=8.3.0` | YAML config parsing and automated Phases 0–8 verification |

### 1.3 Data Flow
1. **Configuration & Model Init (`src/config_loader.py`):** Loads `config/config.yaml`, resolves relative paths against `PROJECT_ROOT`, sets `YOLO_CONFIG_DIR` to `.ultralytics/` so Ultralytics settings stay project-local, and resolves `"auto"` device to `"cuda:0"` if CUDA is available or `"cpu"` otherwise.
2. **Media Inference:**
   - For **images**, `AnimalImageDetector.detect()` predicts bounding boxes filtered to COCO IDs `{14, 15, 16, 17, 19}`, draws class-colored boxes and a summary header, and writes `data/outputs/<stem>_annotated.<ext>`.
   - For **videos**, `AnimalVideoTracker.process_video()` runs `model.track(..., tracker="bytetrack.yaml", persist=True)` frame-by-frame, producing an annotated video and `*_tracks.csv`.
3. **Zone Counting (`AnimalZoneMonitor.process_video`):** Wraps `AnimalVideoTracker`, runs `ZoneCounter.update()` on each frame's `TrackedDetection` list, emits `ZoneEntryEvent` objects only on qualifying zone entries, writes `*_counted.mp4` and `*_zone_events.csv`, and (when `save_to_db=True`) calls `AnimalMonitoringDB.save_zone_counting_result()`.
4. **Database -> Analytics -> Dashboard:** `AnimalActivityAnalytics.load_data()` queries `sessions`, `zones`, and `events`, attaches wall-clock `event_time` (`recorded_at + ts_s`), and feeds both descriptive analytics (`src/analytics.py`) and predictive analytics (`src/predictive.py`) into `app/dashboard.py`.

### 1.4 Module Descriptions

| Module | Phase | Primary Responsibility |
| :--- | :---: | :--- |
| `src/config_loader.py` | 0 | Loads `config/config.yaml`, resolves project paths, redirects Ultralytics config to `.ultralytics/`. |
| `src/verify_setup.py` | 0 | Verifies installed packages, YOLO26 support, `models/yolo26n.pt` weights, target class mapping, and dummy forward pass. |
| `src/image_detector.py` | 1 | `AnimalImageDetector` detects the 5 target classes in static images and writes annotated images. |
| `src/video_tracker.py` | 2 | `AnimalVideoTracker` runs ByteTrack tracking across video frames and logs frame-level tracks to CSV. |
| `src/zone_counter.py` | 3 | `ZoneCounter` and `AnimalZoneMonitor` track per-zone state machines to count unique zone entries. |
| `src/database.py` | 4 | `AnimalMonitoringDB` manages SQLite schema initialization, atomic writes, FK validation, and parameterized queries. |
| `src/analytics.py` | 5 | Computes 10 statistical metrics/tables (totals, class shares, ties, timelines, time blocks, zone stats, confidence stats, session comparison). |
| `app/dashboard.py` | 6 | 5-tab Streamlit dashboard (`Overview`, `Timeline`, `Zones`, `Review`, `Forecast & Anomalies`) with sidebar scope filters. |
| `app/ui/theme.py` | 6 | Dark monochrome CSS styling, color palette (`CLASS_PALETTE`), and Plotly layout helper. |
| `app/ui/components.py` | 6 | KPI cards, tie-aware KPI formatters, counting-rule banner, H.264 `.previews/` transcoder, OpenCV frame scrubber, review/zone tables. |
| `app/ui/charts.py` | 6–7 | Plotly figure builders for class bars/donuts, timelines, time blocks, zone heatmaps, confidence distributions, forecasts, and anomalies. |
| `src/predictive.py` | 7 | `PredictiveAnalyticsService`: trend forecasting (linear + SES), Z-score/MAD anomaly detection (Option A), and peak time-block estimation. |
| `src/evaluation.py` | 8 | Ground-truth image/video/zone evaluator (Hungarian matching, MOTA, IDF1), synthetic logic verifier, DB/analytics verifier, walk-forward & Z-score harness. |

---

## 2. Implementation Details (Phases 1–7)

### 2.1 Image Detection (`src/image_detector.py`)
- **Supported Formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`, `.tif`.
- **Defaults (`config/config.yaml`):** `confidence_threshold: 0.35`, `iou_threshold: 0.45`, `device: "auto"`.
- **Execution:** `AnimalImageDetector` loads `models/yolo26n.pt` once in `__init__` and runs `model.predict(..., classes=self.target_class_ids, conf=..., iou=...)`. Bounding boxes are clamped to image dimensions, rendered with class-specific BGR colors, and paired with a dark header banner showing total and per-class counts.

### 2.2 Video Detection & ByteTrack Tracking (`src/video_tracker.py`)
- **Supported Formats:** `.mp4`, `.avi`, `.mov`, `.mkv`.
- **Tracker:** `bytetrack.yaml` via `model.track(..., persist=True)` with an explicit `_reset_tracker()` before each video so predictor state does not leak across consecutive calls.
- **Outputs:**
  - Annotated video with a dark header bar displaying `Frame X/Y | Timestamp | Tracked Animals | Unique IDs`.
  - CSV (`*_tracks.csv`) with columns: `frame_number` (1-based), `timestamp` (`HH:MM:SS.mmm`), `animal_class`, `track_id` (`-1` if unassigned), `confidence`, `x1`, `y1`, `x2`, `y2`.
- **Limitation Notice:** ByteTrack IDs are temporary frame-association labels, not permanent animal identities.

### 2.3 Zone-Based Appearance Counting (`src/zone_counter.py`)
`ZonesConfig` loads polygon zones and counting rules from `config/zones.json` (or a custom `--zones` file):
- **Default Zones (`config/zones.json`):**
  - `zone_left` ("Left Monitoring Zone"): normalized polygon `[(0.02, 0.08), (0.47, 0.08), (0.47, 0.96), (0.02, 0.96)]`
  - `zone_right` ("Right Monitoring Zone"): normalized polygon `[(0.51, 0.08), (0.98, 0.08), (0.98, 0.96), (0.51, 0.96)]`
- **Counting Rules (`counting_rules`):**
  - `anchor: "center"` (supports `"center"` or `"bottom_center"`): Uses `cv2.pointPolygonTest(...) >= 0` on the detection's anchor point.
  - `min_entry_frames: 2`: An animal must remain inside the zone for at least 2 frames before emitting a `ZoneEntryEvent`, suppressing single-frame noise.
  - `exit_grace_frames: 5`: Temporary absence of `< 5` frames preserves the active visit state so brief tracking flickers do not create duplicate counts; leaving for `>= 5` frames expires the visit and allows a future re-entry to count as a new appearance.
  - `iou_suppression_threshold: 0.45`: If ByteTrack drops an ID and assigns a new `track_id` of the same class inside the same zone with bounding-box `IoU >= 0.45` (within the recent active window), the state transfers to the new `track_id` instead of double-counting.
- **Fallback for Unassigned Track IDs:** Detections with `track_id is None` or `< 0` are ignored by `ZoneCounter` (they cannot be tracked across frames).

### 2.4 SQLite Database (`src/database.py`)
- Default path: `data/animal_monitoring.db` (configurable via `config/config.yaml` or `ANIMAL_MONITOR_DB_PATH`).
- Connections use a `@contextmanager` (`_connect`) that enables `PRAGMA foreign_keys = ON`, sets `timeout=10.0`, commits/rolls back transactions, and deterministically calls `conn.close()` in `finally` to prevent Windows file locks.

### 2.5 Analytics (`src/analytics.py`)
Implements 10 functions wrapped by `AnimalActivityAnalytics`:
1. `total_appearances`
2. `appearances_by_class` (optionally including zero-count configured target classes)
3. `most_frequent_animal` (explicitly detects ties via `tied_classes`)
4. `activity_timeline` (supports `mode="wall_clock"` using `recorded_at + ts_s` and `mode="video_seconds"` using relative `ts_s`)
5. `activity_by_time_block` (`Morning` 06–12, `Afternoon` 12–18, `Evening` 18–24, `Night` 00–06 UTC)
6. `appearances_by_zone` (includes configured zero-event zones from `zones_df`)
7. `average_confidence` & `confidence_summary_stats` (`min`, `max`, `mean`, `median`, `std`)
8. `confidence_distribution` (histogram across `[0.0, 0.4, 0.6, 0.8, 1.0]`)
9. `low_confidence_events` (events strictly below threshold, default `0.60`)
10. `compare_sessions` (per-session appearances, unique classes, top class, avg confidence, and appearances/min)

### 2.6 Predictive Analytics (`src/predictive.py`)
`PredictiveAnalyticsService.run_all()` executes three analyses from SQLite history while **preserving recorded zero-event sessions and omitting unrecorded calendar gaps**:
1. **Activity Trend Forecasting (`forecast_activity`):**
   - Minimum safeguards: `MIN_SESSIONS_OR_BUCKETS = 4` and `MIN_EVENTS_FOR_FORECAST = 8`. Below these thresholds, `is_sufficient = False` and forecasts are suppressed.
   - Reliability labeling: `"Experimental Estimate"` for `< 10` intervals (`EXPERIMENTAL_OBSERVATION_CUTOFF = 10`); `"Statistical Estimate"` for `>= 10`.
   - Model: Fits OLS linear regression (`scipy.stats.linregress`) plus Simple Exponential Smoothing (`smoothing_alpha = 0.4`), blending `0.5 * ses_level + 0.5 * trend_proj` (clamped `>= 0.0`) with widening approximate uncertainty bands (`1.96 * resid_std * sqrt(1 + 0.15 * (step - 1))`).
   - Trend classification: `"Stable"` if `|slope| < 0.03 * max(1.0, mean(y))`, else `"Increasing"` or `"Decreasing"`.
2. **Statistical Anomaly Detection (`detect_anomalies`):**
   - Uses `analytics.anomaly_z_threshold` from `config/config.yaml` (default `2.0`).
   - **Option A Samuelson Guard:** Because sample Z-scores (`ddof=1`) are mathematically bounded by `(n - 1) / sqrt(n)` (Samuelson's inequality: `1.50` at `n=4`, `1.79` at `n=5`), `MIN_OBSERVATIONS_FOR_ANOMALY = 6` is enforced whenever `z_threshold >= 1.79`.
   - Computes both standard Z-score and Modified Z-score (`0.6745 * (x - median) / MAD`), safely setting `modified_z = 0.0` when `MAD <= 1e-12` (more than 50% identical baseline values) and returning no anomalies when `std <= 1e-12`.
3. **Peak Time-Block Estimation (`predict_peak_time_block`):**
   - Requires recordings in `>= 2` daily time blocks and `>= 8` total events. Ranks only blocks with `recorded_sessions > 0` by `events_per_session`, marking unrecorded blocks explicitly as `"No Recordings"`.

### 2.7 Streamlit Dashboard (`app/dashboard.py`)
Five tabs (`Overview`, `Timeline`, `Zones`, `Review`, `Forecast & Anomalies`) styled via `.streamlit/config.toml` and `app/ui/theme.py`, reading SQLite snapshots cached for 30 seconds (`@st.cache_data(ttl=30)`). Browser video playback automatically converts OpenCV `mp4v`/`XVID` outputs to H.264 `.mp4` files cached in `data/outputs/.previews/` (via `cv2.CAP_MSMF` + `H264`) and pairs them with a frame-by-frame OpenCV scrubber.

---

## 3. Database Documentation

### 3.1 Entity-Relationship Diagram

```mermaid
erDiagram
    SESSIONS ||--o{ ZONES : "defines (ON DELETE CASCADE)"
    SESSIONS ||--o{ EVENTS : "records (ON DELETE CASCADE)"
    ZONES ||--o{ EVENTS : "receives (ON DELETE CASCADE)"

    SESSIONS {
        INTEGER id PK "AUTOINCREMENT"
        TEXT source_file "NOT NULL"
        TEXT recorded_at "NOT NULL (UTC ISO-8601)"
        REAL duration_s "NOT NULL"
        TEXT model_version "NOT NULL"
    }

    ZONES {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER session_id FK "NOT NULL -> sessions(id)"
        TEXT name "NOT NULL"
        TEXT polygon_json "NOT NULL (JSON)"
    }

    EVENTS {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER session_id FK "NOT NULL -> sessions(id)"
        REAL ts_s "NOT NULL (seconds from video start)"
        TEXT class "NOT NULL (lowercase class name)"
        INTEGER track_id "NOT NULL (ByteTrack ID)"
        INTEGER zone_id FK "NOT NULL -> zones(id)"
        REAL confidence "NOT NULL"
    }
```

### 3.2 Table Definitions, Constraints, and Indexes

| Table | Constraints & Uniqueness | Indexes |
| :--- | :--- | :--- |
| `sessions` | `id INTEGER PRIMARY KEY AUTOINCREMENT`; all fields `NOT NULL`. | — |
| `zones` | `FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE`; `UNIQUE (session_id, name)`. | `idx_zones_session` on `zones(session_id)` |
| `events` | `FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE`; `FOREIGN KEY (zone_id) REFERENCES zones(id) ON DELETE CASCADE`; `UNIQUE (session_id, ts_s, class, track_id, zone_id)`. | `idx_events_session`, `idx_events_class`, `idx_events_zone` |

### 3.3 Event Storage & Deduplication Mechanism
1. **Atomic Session Persistence (`save_zone_counting_result`):** Inserts the `sessions` row, inserts each configured zone into `zones` (serializing `{"zone_id", "normalized", "polygon"}` into `polygon_json`) while building a `zone_id -> db_zone_id` lookup map, and inserts every `ZoneEntryEvent` into `events` inside a single SQLite transaction.
2. **Timestamp Conversion:** `timestamp_to_seconds("HH:MM:SS.mmm")` converts video-relative timestamps to `REAL` seconds rounded to 3 decimal places (`ts_s`). Wall-clock event times are reconstructed during analytics via `recorded_at + ts_s`.
3. **Duplicate Prevention:** `save_events()` uses `INSERT OR IGNORE INTO events (...)` backed by `UNIQUE (session_id, ts_s, class, track_id, zone_id)` and returns `(inserted_count, skipped_duplicates_count)`.
4. **Foreign-Key Integrity:** Every connection executes `PRAGMA foreign_keys = ON;`, raising `InvalidSessionError` (via `_ensure_session_exists`) or `sqlite3.IntegrityError` on invalid references.

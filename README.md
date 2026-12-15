# Animal Detection and Activity Monitoring System

An end-to-end computer vision, SQLite persistence, statistical analytics, and interactive dashboard application for detecting, tracking, zone-counting, and monitoring five target animal classes (**bird**, **cat**, **dog**, **horse**, and **cow**) in images and videos.

---

## 1. Project Overview

### Problem Statement
Manual review of wildlife, farm, or pet monitoring footage is slow, inconsistent, and error-prone. Raw object detectors count the same animal repeatedly on every video frame, lack spatial zone awareness, and provide no structured historical storage or trend/anomaly analysis across recording sessions.

### Objectives
1. Detect five target animal classes (`bird`, `cat`, `dog`, `horse`, `cow`) accurately in static images and video streams using pretrained `yolo26n.pt` weights.
2. Associate detections across consecutive frames with ByteTrack and convert frame-level tracks into **one appearance count per zone entry** rather than per-frame duplicates.
3. Persist sessions, monitoring zone geometries, and deduplicated appearance events in a relational SQLite database.
4. Provide statistical summaries, confidence review tools, short-horizon activity estimates, and anomaly detection through an interactive Streamlit dashboard.
5. Quantitatively evaluate detection, tracking, zone counting, database integrity, and forecasting on real open-license media and isolated synthetic suites.

### Proposed Solution
The system links a modular Python 3.11 pipeline:
1. **Detection & Tracking (`src/image_detector.py`, `src/video_tracker.py`):** Filters YOLO26n COCO detections to the 5 target classes and associates video frames using ByteTrack.
2. **Spatial Zone Counting (`src/zone_counter.py`):** Applies polygon-in-zone checks (`anchor="center"`), confirmation frames (`min_entry_frames=2`), exit grace periods (`exit_grace_frames=5`), and IoU-based duplicate suppression (`iou_suppression_threshold=0.45`).
3. **Persistence & Analytics (`src/database.py`, `src/analytics.py`, `src/predictive.py`):** Stores runs in SQLite (`sessions`, `zones`, `events`), computes Pandas/NumPy aggregations, and runs linear+SES forecasting and Samuelson-guarded Z-score anomaly detection.
4. **Interactive Dashboard (`app/dashboard.py`):** Visualizes SQLite records and annotated videos across five dark-themed tabs (`Overview`, `Timeline`, `Zones`, `Review`, and `Forecast & Anomalies`).

### Key Features
- **5-Class Target Filtering:** Supports COCO classes `bird` (14), `cat` (15), `dog` (16), `horse` (17), and `cow` (19).
- **One-Count-Per-Entry Zone Logic:** Prevents per-frame overcounting while supporting sustained exit/re-entry and multiple normalized or pixel-coordinate polygon zones.
- **Relational SQLite Storage:** Enforces foreign keys (`ON DELETE CASCADE`), unique event deduplication, and atomic session saving.
- **5-Tab Streamlit + Plotly Dashboard:** Includes global sidebar filtering, H.264 browser video playback with OpenCV frame scrubbing, CSV export, and low-confidence review.
- **Data-Sufficiency Safeguards:** Blocks misleading forecasts when `< 4` sessions/buckets or `< 8` events exist, and enforces Option A (`>= 6` intervals for `|z| >= 1.79`) via Samuelson's inequality.
- **Verified Test & Evaluation Suite:** `58` automated `pytest` tests passing across Phases 0–8 plus structured ground-truth evaluation in `src/evaluation.py`.

---

## 2. Documentation Index

| Document | Contents |
| :--- | :--- |
| [System Architecture & Database](docs/ARCHITECTURE.md) | Architecture diagram, tech stack, data flow, module reference, Phase 1–7 implementation details, and SQLite ER/schema documentation. |
| [User Guide & Troubleshooting](docs/USER_GUIDE.md) | Step-by-step guide to processing images/videos via CLI, configuring zones, navigating all 5 dashboard tabs, interpreting charts/metrics, and troubleshooting. |
| [Testing, Evaluation & Roadmap](docs/TESTING_AND_EVALUATION.md) | Complete Phase 0–8 `pytest` results (`58 passed`), Phase 8 measured metrics (detection, tracking, zones, DB, walk-forward, Z-score), limitations, and future enhancements. |
| [Phase 8 Evaluation Report](data/evaluation/PHASE8_EVALUATION_REPORT.md) | Full quantitative evaluation report backed by [`data/evaluation/phase8_results.json`](data/evaluation/phase8_results.json). |
| [Evaluation Media Sources](data/evaluation/MEDIA_SOURCES.md) | Open-license Wikimedia Commons attributions, licenses, and ground-truth verification methodology. |

---

## 3. Quick Start (Windows PowerShell)

### Prerequisites
- **OS:** Windows 10/11 (tested on Windows with PowerShell)
- **Python:** Python `3.11` (`3.11.9` verified)
- **GPU (optional):** NVIDIA CUDA 12.1-compatible GPU; automatically falls back to CPU (`device: "auto"` in `config/config.yaml`).

### 3.1 Environment & Dependency Installation
```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install pinned/compatible dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cu121` for `torch==2.5.1+cu121` and `torchvision==0.20.1+cu121`. If you are on a CPU-only machine without CUDA drivers, the installed build still executes cleanly on CPU.

### 3.2 Model & Environment Verification (Phase 0)
Downloads `models/yolo26n.pt` if missing, keeps Ultralytics config local in `.ultralytics/`, verifies the 5 target classes, and runs a dummy forward pass:
```powershell
python -m src.verify_setup
```

### 3.3 Process Sample Media & Launch the Dashboard
```powershell
# Phase 1: Image detection (outputs to data/outputs/<name>_annotated.jpg)
python -m src.image_detector data/images/cat_bird_sample.jpg

# Phase 2: Video tracking with ByteTrack (outputs tracked video + CSV)
python -m src.video_tracker data/videos/multi_animals_sample.mp4

# Phase 3 & 4: Zone counting + save session, zones, and events to SQLite
python -m src.zone_counter data/videos/multi_animals_sample.mp4

# Phase 5 & 7: Terminal analytics and predictive reports
python -m src.analytics
python -m src.predictive

# Phase 6: Launch the Streamlit Dashboard
streamlit run app/dashboard.py
```

### 3.4 Run Tests & Phase 8 Evaluation
```powershell
# Run the complete Phase 0-8 automated test suite (58 tests)
pytest -v

# Run the full Phase 8 ground-truth evaluation (outputs data/evaluation/phase8_results.json)
python -m src.evaluation
```

---

## 4. Project Structure

```text
internship project/
├── app/
│   ├── dashboard.py                 # Main 5-tab Streamlit dashboard (Phase 6-7)
│   └── ui/
│       ├── charts.py                # Plotly dark-monochrome chart builders
│       ├── components.py            # KPI cards, H.264 preview, frame scrubber, tables
│       └── theme.py                 # Dark monochrome CSS and Plotly layout theme
├── config/
│   ├── config.yaml                  # Model, target classes, paths, tracker, DB, analytics settings
│   └── zones.json                   # Default Left/Right normalized polygon zones & counting rules
├── data/
│   ├── animal_monitoring.db         # Production SQLite database (auto-created by Phase 4)
│   ├── images/                      # Sample input images (Phase 1)
│   ├── videos/                      # Sample input videos (Phase 2-3)
│   ├── outputs/                     # Annotated images, videos, CSVs, and .previews/ H.264 cache
│   └── evaluation/                  # Open-license media, manual GT JSONs, Phase 8 report & results
├── docs/
│   ├── ARCHITECTURE.md              # System architecture, implementation, and SQLite schema docs
│   ├── TESTING_AND_EVALUATION.md    # Phase 0-8 test & evaluation summary, limitations, roadmap
│   └── USER_GUIDE.md                # Installation, CLI ingestion, dashboard walkthrough, troubleshooting
├── models/                          # Pretrained yolo26n.pt weights (downloaded by verify_setup)
├── src/
│   ├── config_loader.py             # YAML loader, path resolver, local .ultralytics/ config
│   ├── verify_setup.py              # Phase 0 environment, dependency, and model verifier
│   ├── image_detector.py            # Phase 1 YOLO26n image detection
│   ├── video_tracker.py             # Phase 2 YOLO26n + ByteTrack video tracking
│   ├── zone_counter.py              # Phase 3 polygon zone appearance counter & monitor
│   ├── database.py                  # Phase 4 SQLite persistence & query layer
│   ├── analytics.py                 # Phase 5 Pandas/NumPy statistical analytics
│   ├── predictive.py                # Phase 7 forecasting, Z-score anomalies, peak time-block
│   └── evaluation.py                # Phase 8 ground-truth & synthetic evaluation harness
├── tests/                           # 58 pytest tests covering Phases 0 through 8
├── .streamlit/config.toml           # Streamlit dark theme configuration
└── requirements.txt                 # Python dependencies
```

---

## 5. Phase 8 Evaluation Snapshot

| Evaluation Area | Measured Outcome |
| :--- | :--- |
| **Automated Test Suite (`pytest -v`)** | **58 passed** in `77.04s` (Phases 0–8, `0` failed, `0` skipped) |
| **Image Detection (`conf=0.35`, 6 images)** | Micro Precision `1.0000`, Micro Recall `0.9167`, Micro F1 `0.9565`, Mean IoU `0.8830`, `0` negative FPs |
| **Video Tracking (`multi_animals_sample` / `cat_laser_reentry`)** | `MOTA = 0.8000` / `1.0000`, `IDF1 = 0.9032` / `1.0000` (`two_cats_crossing` occlusion stress: `MOTA = 0.0417`) |
| **Synthetic Zone Logic & DB/Analytics** | `5/5` zone scenarios passed; `9/9` isolated SQLite/analytics checks passed |
| **Predictive Walk-Forward & Option A Z-Score** | Outperforms naive mean MAE on ramps (`2.355` vs `4.750`); blocks `n=4, 5` and flags spikes for `n >= 6` |

See [`docs/TESTING_AND_EVALUATION.md`](docs/TESTING_AND_EVALUATION.md) for complete tables, failure-mode explanations, and limitations.

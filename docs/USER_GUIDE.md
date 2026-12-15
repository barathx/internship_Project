# User Guide & Troubleshooting

This guide explains how to set up, run, and operate the **Animal Detection and Activity Monitoring System** on Windows PowerShell, how to process images and videos, and how to use all five tabs of the Streamlit dashboard.

---

## 1. Launching the Application

Open Windows PowerShell in the project root (`internship project/`) and activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Launch the Streamlit dashboard:

```powershell
streamlit run app/dashboard.py
```

By default, Streamlit opens in your browser at `http://localhost:8501` and reads from `data/animal_monitoring.db` (configured in `config/config.yaml`).

### Optional: Point the Dashboard at a Different SQLite Database
Without modifying `config/config.yaml`, set `ANIMAL_MONITOR_DB_PATH` in your PowerShell session before launching:

```powershell
$env:ANIMAL_MONITOR_DB_PATH = "C:\path\to\custom_monitoring.db"
streamlit run app/dashboard.py
```

To clear it later:

```powershell
Remove-Item Env:ANIMAL_MONITOR_DB_PATH
```

---

## 2. How to Process ("Upload") Images and Videos

> **Important Note on Current Implementation:**  
> The Streamlit dashboard (`app/dashboard.py`) is an **analytics and review interface** that reads recorded sessions from SQLite and annotated videos from `data/outputs/`—it does **not** contain a browser file-upload widget. To add new images or videos to the system, place your media files in `data/images/` or `data/videos/` (or pass any valid local file path) and run the CLI processing modules below.

### 2.1 Processing Images (Phase 1)
Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`, `.tif`.

```powershell
# Run detection with default config/config.yaml confidence (0.35)
python -m src.image_detector data/images/cat_bird_sample.jpg

# Optional: custom output path and confidence threshold
python -m src.image_detector --image "C:\path\to\photo.jpg" --output data/outputs/photo_annotated.jpg --conf 0.40
```

- Output is saved to `data/outputs/<name>_annotated.<ext>` with bounding boxes, confidence scores, and a summary header.

### 2.2 Tracking Videos Without Zones (Phase 2)
Supported extensions: `.mp4`, `.avi`, `.mov`, `.mkv`.

```powershell
python -m src.video_tracker data/videos/multi_animals_sample.mp4

# Optional flags: --output-video, --output-csv, --conf, --max-frames
python -m src.video_tracker data/videos/multi_animals_sample.mp4 --conf 0.35 --max-frames 30
```

- Outputs `data/outputs/<name>_tracked.mp4` (or `.avi`) and `data/outputs/<name>_tracks.csv`.
- Note: Phase 2 tracking **does not** write to the SQLite database.

### 2.3 Counting Zone Appearances & Saving to the Dashboard Database (Phase 3 + 4)
To make a video appear in the Streamlit dashboard, run `src.zone_counter` (with SQLite saving enabled by default):

```powershell
# Process video using config/zones.json and persist session + zones + events to SQLite
python -m src.zone_counter data/videos/multi_animals_sample.mp4

# Use a custom zone config JSON file
python -m src.zone_counter "C:\path\to\my_video.mp4" --zones config/zones.json

# Dry run without writing to SQLite
python -m src.zone_counter data/videos/multi_animals_sample.mp4 --no-db
```

- Generates `data/outputs/<name>_counted.mp4` and `data/outputs/<name>_zone_events.csv`.
- Persists the session, zone polygons, and zone-entry events to `data/animal_monitoring.db`.
- Click **Refresh Data** in the dashboard sidebar (or wait up to 30 seconds for cache TTL expiry) to view the newly processed video.

### 2.4 Customizing Monitoring Zones (`config/zones.json`)
Edit `config/zones.json` to define normalized (`[0.0, 1.0]`) or pixel-coordinate polygons (`"normalized": true/false`) and counting rules (`anchor`, `min_entry_frames`, `exit_grace_frames`, `iou_suppression_threshold`). Ensure every polygon has at least 3 vertices and a unique `zone_id` and `name`.

---

## 3. Navigating the Dashboard

### 3.1 Global Sidebar Controls
Located on the left panel of the dashboard:
- **Database Status:** Displays the resolved SQLite path, total `Sessions`, and total `Events`, plus a **Refresh Data** button that clears Streamlit's 30-second cache.
- **Global Filters:**
  - **Session Scope:** Select `"All Sessions"` or an individual session (`#<id> — <filename>`).
  - **Animal Classes:** Multi-select across `bird`, `cat`, `dog`, `horse`, `cow` (plus any other classes present in SQLite).
  - **Monitoring Zones:** Multi-select across zone names stored in SQLite.
  - **Min Detection Confidence:** Slider (`0.00` to `1.00`, default `0.00`) filtering all tabs *except* Tab 4's Low-Confidence Review table (which stays independent).

### 3.2 Tab 1: `Overview`
- **KPI Cards:**
  - *Total Animal Appearances* across the scoped session(s).
  - *Most Observed Animal* (displays ties explicitly as `Cat / Dog (Tie)`).
  - *Busiest Time Block* (`Morning`, `Afternoon`, `Evening`, `Night` UTC, or tie).
  - *Average Confidence* with min–max range.
- **Counting Rule Callout:** Explains one-count-per-zone-entry semantics and ByteTrack ID caveats.
- **Charts:** *Appearances by Animal Class* (bar chart) and *Animal Class Share (%)* (donut chart).
- **Annotated Video Preview:**
  - Automatically selects the counted/tracked video matching your sidebar **Session Scope** (or lets you pick any file in `data/outputs/`).
  - **Preview Mode:** Switch between `Video Player + Frame Scrubber` (auto-transcoding OpenCV `mp4v`/`XVID` videos to H.264 in `data/outputs/.previews/`) and `Frame Scrubber Only`.
  - **Frame Scrubber:** Slider to inspect individual frames in RGB with bounding boxes, temporary Track IDs, and zone polygons alongside session metadata and per-zone event counts.

### 3.3 Tab 2: `Timeline`
- **Controls:** *Timeline Session Filter*, *Timeline Animal Class Filter*, *Time Axis* (`Wall-Clock Time` vs. `Video Seconds (ts_s)`), and bin/interval selector (`1min`, `15min`, `1h`, `1D` for wall-clock; `1s`, `5s`, `15s`, `30s` for video seconds).
- **Important Separation Rule:** Relative `ts_s` video timelines belong to individual recordings and are never merged across sessions—selecting `Video Seconds (ts_s)` while `"All Sessions"` is active prompts you to pick a single session.
- **Charts & Tables:** *Appearances Over Time* (bar chart highlighting the peak interval) and *Daily Time-Block Breakdown* (bar chart + UTC hour-range table).

### 3.4 Tab 3: `Zones`
- **KPI Cards:** *Most Active Zone* (handles ties), *Monitoring Zones* count, and *Overall Zone Avg Confidence*.
- **Charts:** *Appearances by Monitoring Zone* bar chart, *Zone vs. Animal Class* grouped bar chart, and an interactive *Heatmap* toggling between `Zone x Animal Class` and `Zone x Time Block`.
- **Zone Details Table:** Displays `Zone Name`, `Appearances`, `Share (%)`, `Avg Confidence`, `Coord Mode` (`Normalized` or `Pixel`), and `Vertices`.

### 3.5 Tab 4: `Review`
- **Independent Threshold Slider:** `Low-Confidence Review Threshold` (`0.35` to `0.95`, default `0.60`). Because it operates independently of the sidebar `Min Detection Confidence`, lowering/raising the sidebar slider does not hide low-confidence detections you want to audit.
- **Confidence Plots:** *Confidence Distribution* histogram across `[0.00–0.40, 0.40–0.60, 0.60–0.80, 0.80–1.00]` and an adaptive *Confidence by Class* chart (switches automatically between a bar chart when each class has `< 2` observations and a box plot when at least one class has `>= 2` observations).
- **Low-Confidence Event Review Table:** Sortable by `Confidence`, `Animal Class`, or `Session` (ascending or descending).
- **Session History & Export:** Session-wise comparison table, an *Inspect Individual Session Details* expander (showing configured zones and all events for any chosen session), and a **Download Filtered Events CSV** button.

### 3.6 Tab 5: `Forecast & Anomalies`
- **Controls:** *Analysis Granularity* (`Session Sequence (Rate/min)` vs. `Recorded Time Buckets`), *Time Bucket Size* (`1h`, `1D`, `15min`), *Forecast Horizon* (`1–7` steps), and *Anomaly Z-Score Threshold* (`1.0–3.5`, default `2.0`).
- **Forecast Section:** When `< 4` sessions/buckets or `< 8` events are recorded (such as the initial 2-session database), forecasts are suppressed with an *Insufficient Historical Data* card. When sufficient, displays `Activity Trend`, `Next-Step Estimate`, `Peak Window Estimate`, `Anomalies Flagged`, a chart separating solid *Historical (Observed)* from dashed *Estimated Forecast* with an *Approximate Uncertainty Range*, and a values table.
- **Anomaly Detection Section:** Enforces Option A (`>= 6` intervals required when `|z| >= 1.79` due to Samuelson's inequality). Plots normal vs. flagged intervals around the baseline mean and lists Z-score, Modified Z-score, anomaly type (`High Spike` / `Unusual Drop`), and plain-English explanations.
- **Daily Time-Block Recording Coverage & Peak Estimate:** Ranks only blocks with actual recordings (`recorded_sessions > 0`) by events per session and explicitly labels unrecorded blocks as `No Recordings` instead of `0`.

---

## 4. Interpreting Charts and Metrics

- **Appearance vs. Detection:** An *appearance* is one confirmed entry of a tracked animal into a monitoring zone (`min_entry_frames = 2`), not a raw frame count.
- **Temporary Track IDs:** A new `track_id` after occlusion or re-entry after `>= 5` absent frames produces a new event; it does not prove a different physical animal arrived.
- **Zero vs. No Recordings:** Recorded sessions/days with zero animal detections appear as `0` (`Recorded (0 events)`), whereas days or time blocks with no video recorded at all are omitted from time-series fitting and marked `No Recordings`.
- **Forecast Disclaimers:** Trend curves and shaded uncertainty bands are statistical extrapolations from past SQLite records—not guaranteed future counts.

---

## 5. Troubleshooting (Windows PowerShell)

| Issue | Cause & Resolution |
| :--- | :--- |
| **`Activate.ps1 cannot be loaded because running scripts is disabled`** | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` in PowerShell, then re-run `.\.venv\Scripts\Activate.ps1`. |
| **`Model weights not found at '.../models/yolo26n.pt'`** | Run `python -m src.verify_setup` with internet access so Ultralytics downloads `yolo26n.pt` into `models/`. |
| **Slow processing / CPU mode used instead of GPU** | Check GPU availability via `python -m src.verify_setup`. If `CUDA Available: False`, ensure an NVIDIA driver supporting CUDA 12.1 is installed; otherwise `device: "auto"` safely runs on CPU. |
| **Annotated video does not play in browser** | OpenCV writes `mp4v` by default; `app/ui/components.py` transcodes to H.264 in `data/outputs/.previews/` using Windows Media Foundation (`CAP_MSMF`). If codec support is unavailable, switch Preview Mode to **Frame Scrubber Only**. |
| **`Insufficient Historical Data` on Tab 5 (`Forecast & Anomalies`)** | Expected when SQLite has `< 4` sessions or `< 8` events (or `< 6` intervals for Z-score `>= 1.79`). Process more videos with `python -m src.zone_counter <video_path>`. |
| **SQLite `PermissionError` / locked file on Windows** | Ensure no external DB browser holds an open lock on `data/animal_monitoring.db`. All project modules close SQLite connections deterministically in `finally`. |

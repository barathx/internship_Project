"""Phase 3: Configurable monitoring zones and animal appearance counting."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config_loader import PROJECT_ROOT
from src.database import AnimalMonitoringDB
from src.image_detector import CLASS_COLORS_BGR, DEFAULT_COLOR_BGR
from src.video_tracker import (
    AnimalVideoTracker,
    InvalidVideoError,
    TrackedDetection,
    _format_timestamp,
)

DEFAULT_ZONES_CONFIG_PATH = PROJECT_ROOT / "config" / "zones.json"
DEFAULT_ZONE_PALETTE_BGR: list[tuple[int, int, int]] = [
    (255, 180, 0),
    (80, 200, 120),
    (0, 165, 255),
    (210, 120, 255),
    (255, 255, 0),
]

EVENT_CSV_FIELDNAMES = [
    "event_id",
    "zone_id",
    "zone_name",
    "animal_class",
    "track_id",
    "frame_number",
    "timestamp",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]


class InvalidZoneConfigError(ValueError):
    """Raised when zones.json is missing, malformed, or contains invalid polygons."""


@dataclass(frozen=True)
class ZoneDefinition:
    """Validated monitoring zone definition."""

    zone_id: str
    name: str
    polygon: list[tuple[float, float]]
    normalized: bool
    color_bgr: tuple[int, int, int]

    def to_pixel_polygon(self, frame_width: int, frame_height: int) -> np.ndarray:
        """Convert polygon vertices into an OpenCV-ready int32 array for a frame."""
        pts: list[list[int]] = []
        for x, y in self.polygon:
            if self.normalized:
                px = int(round(x * (frame_width - 1)))
                py = int(round(y * (frame_height - 1)))
            else:
                px = int(round(x))
                py = int(round(y))
            px = max(0, min(frame_width - 1, px))
            py = max(0, min(frame_height - 1, py))
            pts.append([px, py])
        return np.array(pts, dtype=np.int32)


@dataclass(frozen=True)
class ZonesConfig:
    """Loaded zone configuration and counting parameters."""

    zones: list[ZoneDefinition]
    anchor: str
    min_entry_frames: int
    exit_grace_frames: int
    iou_suppression_threshold: float


@dataclass(frozen=True)
class ZoneEntryEvent:
    """Single animal appearance event triggered upon entering a monitoring zone."""

    event_id: int
    zone_id: str
    zone_name: str
    animal_class: str
    track_id: int
    frame_number: int
    timestamp: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class ZoneCountingResult:
    """Summary of zone-based appearance counting for a processed video."""

    input_path: Path
    zones_config_path: Path
    output_video_path: Path
    output_events_csv_path: Path
    duration_sec: float
    total_frames: int
    processed_frames: int
    source_fps: float
    processing_fps: float
    events: list[ZoneEntryEvent]
    counts_by_zone: dict[str, int]
    counts_by_class: dict[str, int]
    total_appearances: int
    unique_track_ids_seen: list[int]
    session_id: int | None = None


@dataclass
class _TrackZoneState:
    """Internal per-(track_id, zone_id) state machine for visit tracking."""

    track_id: int
    zone_id: str
    animal_class: str
    first_frame: int
    first_timestamp: str
    first_confidence: float
    last_frame: int
    last_bbox: tuple[int, int, int, int]
    frames_inside: int = 1
    frames_absent: int = 0
    counted: bool = False


def _polygon_signed_area(points: list[tuple[float, float]]) -> float:
    """Compute polygon area using the shoelace formula to reject degenerate shapes."""
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def _get_anchor_point(bbox: tuple[int, int, int, int], anchor: str) -> tuple[float, float]:
    """Extract bounding-box reference point ('center' or 'bottom_center')."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    if anchor == "bottom_center":
        return (cx, float(y2))
    return (cx, (y1 + y2) / 2.0)


def load_zones_config(zones_path: Path | str | None = None) -> ZonesConfig:
    """Load and strictly validate a JSON monitoring zones configuration file.

    Raises:
        InvalidZoneConfigError: If the file is missing, malformed JSON, or any
            zone definition violates schema/geometry requirements.
    """
    path = Path(zones_path) if zones_path else DEFAULT_ZONES_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists() or not path.is_file():
        raise InvalidZoneConfigError(f"Zone configuration file not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidZoneConfigError(f"Invalid JSON in zone configuration '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise InvalidZoneConfigError("Zone configuration root must be a JSON object.")

    anchor = str(raw.get("anchor", "center"))
    if anchor not in {"center", "bottom_center"}:
        raise InvalidZoneConfigError(
            f"Unsupported anchor '{anchor}'. Expected 'center' or 'bottom_center'."
        )

    rules = raw.get("counting_rules", {})
    if not isinstance(rules, dict):
        raise InvalidZoneConfigError("'counting_rules' must be a JSON object.")

    min_entry_frames = int(rules.get("min_entry_frames", 2))
    exit_grace_frames = int(rules.get("exit_grace_frames", 5))
    iou_suppression_threshold = float(rules.get("iou_suppression_threshold", 0.45))

    if min_entry_frames < 1:
        raise InvalidZoneConfigError("'min_entry_frames' must be >= 1.")
    if exit_grace_frames < 1:
        raise InvalidZoneConfigError("'exit_grace_frames' must be >= 1.")
    if not (0.0 <= iou_suppression_threshold <= 1.0):
        raise InvalidZoneConfigError("'iou_suppression_threshold' must be between 0.0 and 1.0.")

    raw_zones = raw.get("zones")
    if not isinstance(raw_zones, list) or len(raw_zones) == 0:
        raise InvalidZoneConfigError("'zones' must be a non-empty list of zone objects.")

    seen_ids: set[str] = set()
    parsed_zones: list[ZoneDefinition] = []

    for idx, item in enumerate(raw_zones):
        if not isinstance(item, dict):
            raise InvalidZoneConfigError(f"Zone entry at index {idx} must be a JSON object.")

        zone_id = str(item.get("zone_id", "")).strip()
        name = str(item.get("name", "")).strip()
        if not zone_id:
            raise InvalidZoneConfigError(f"Zone at index {idx} is missing a non-empty 'zone_id'.")
        if zone_id in seen_ids:
            raise InvalidZoneConfigError(f"Duplicate zone_id found: '{zone_id}'.")
        seen_ids.add(zone_id)

        if not name:
            raise InvalidZoneConfigError(f"Zone '{zone_id}' is missing a non-empty 'name'.")

        normalized = bool(item.get("normalized", False))
        raw_polygon = item.get("polygon")
        if not isinstance(raw_polygon, list) or len(raw_polygon) < 3:
            raise InvalidZoneConfigError(
                f"Zone '{zone_id}' polygon must be a list of at least 3 [x, y] points."
            )

        polygon: list[tuple[float, float]] = []
        for p_idx, pt in enumerate(raw_polygon):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise InvalidZoneConfigError(
                    f"Zone '{zone_id}' point {p_idx} must be a [x, y] pair."
                )
            try:
                px, py = float(pt[0]), float(pt[1])
            except (TypeError, ValueError) as exc:
                raise InvalidZoneConfigError(
                    f"Zone '{zone_id}' point {p_idx} has non-numeric coordinates: {pt}"
                ) from exc

            if normalized:
                if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                    raise InvalidZoneConfigError(
                        f"Zone '{zone_id}' normalized point {pt} must be within [0.0, 1.0]."
                    )
            else:
                if px < 0.0 or py < 0.0:
                    raise InvalidZoneConfigError(
                        f"Zone '{zone_id}' pixel point {pt} cannot be negative."
                    )
            polygon.append((px, py))

        if _polygon_signed_area(polygon) <= 1e-6:
            raise InvalidZoneConfigError(
                f"Zone '{zone_id}' polygon has zero area (collinear or degenerate vertices)."
            )

        raw_color = item.get("color_bgr", DEFAULT_ZONE_PALETTE_BGR[idx % len(DEFAULT_ZONE_PALETTE_BGR)])
        if not isinstance(raw_color, (list, tuple)) or len(raw_color) != 3:
            raise InvalidZoneConfigError(
                f"Zone '{zone_id}' color_bgr must be a 3-element [B, G, R] list."
            )
        color_bgr = tuple(max(0, min(255, int(c))) for c in raw_color)

        parsed_zones.append(
            ZoneDefinition(
                zone_id=zone_id,
                name=name,
                polygon=polygon,
                normalized=normalized,
                color_bgr=(color_bgr[0], color_bgr[1], color_bgr[2]),
            )
        )

    return ZonesConfig(
        zones=parsed_zones,
        anchor=anchor,
        min_entry_frames=min_entry_frames,
        exit_grace_frames=exit_grace_frames,
        iou_suppression_threshold=iou_suppression_threshold,
    )


class ZoneCounter:
    """Tracks zone occupancy per Track ID and emits unique zone-entry events.

    Counting rules:
      1. An animal is counted once when its tracked position enters a zone and
         persists for at least ``min_entry_frames`` frames.
      2. Remaining inside the zone never produces additional counts.
      3. Leaving the zone for at least ``exit_grace_frames`` closes the visit so
         a later re-entry counts as a new event.
      4. Tracking interruptions (brief missing frames or temporary Track ID
         switches with high spatial IoU inside the same zone) are suppressed so
         they do not create duplicate appearance events.
    """

    def __init__(
        self,
        zones_config: ZonesConfig,
        frame_width: int,
        frame_height: int,
        target_class_names: list[str] | None = None,
    ) -> None:
        self.zones_config = zones_config
        self.frame_width = frame_width
        self.frame_height = frame_height

        self.zone_polygons: dict[str, np.ndarray] = {
            zone.zone_id: zone.to_pixel_polygon(frame_width, frame_height)
            for zone in zones_config.zones
        }
        self.zone_by_id: dict[str, ZoneDefinition] = {
            zone.zone_id: zone for zone in zones_config.zones
        }

        self.counts_by_zone: dict[str, int] = {zone.zone_id: 0 for zone in zones_config.zones}
        self.counts_by_class: dict[str, int] = (
            {name: 0 for name in target_class_names} if target_class_names else {}
        )
        self.events: list[ZoneEntryEvent] = []
        self._next_event_id = 1

        # Active or in-grace-window visits keyed by (track_id, zone_id)
        self._active_visits: dict[tuple[int, str], _TrackZoneState] = {}

    def is_bbox_in_zone(self, bbox: tuple[int, int, int, int], zone_id: str) -> bool:
        """Return True if the detection anchor point lies inside or on the zone polygon."""
        point = _get_anchor_point(bbox, self.zones_config.anchor)
        polygon = self.zone_polygons[zone_id]
        return cv2.pointPolygonTest(polygon, point, False) >= 0

    def _find_interrupted_visit(
        self,
        zone_id: str,
        bbox: tuple[int, int, int, int],
        seen_keys_this_frame: set[tuple[int, str]],
    ) -> _TrackZoneState | None:
        """Detect if a new Track ID overlaps an absent/recent visit in the same zone.

        When ByteTrack temporarily drops an ID and assigns a new ID to the same
        stationary or slowly moving animal inside a zone, the new box has high
        IoU with the previously active visit that was not matched this frame.
        """
        threshold = self.zones_config.iou_suppression_threshold
        if threshold <= 0.0:
            return None

        best_match: _TrackZoneState | None = None
        best_iou = threshold

        for key, state in self._active_visits.items():
            if state.zone_id != zone_id or key in seen_keys_this_frame:
                continue
            iou = _bbox_iou(bbox, state.last_bbox)
            if iou >= best_iou:
                best_iou = iou
                best_match = state
        return best_match

    def _is_overlapping_active_visit(
        self,
        zone_id: str,
        bbox: tuple[int, int, int, int],
        seen_keys_this_frame: set[tuple[int, str]],
    ) -> bool:
        """Check if a new Track ID heavily overlaps an already-seen visit in this frame."""
        same_frame_threshold = max(0.65, self.zones_config.iou_suppression_threshold)
        for key in seen_keys_this_frame:
            if key[1] != zone_id:
                continue
            state = self._active_visits.get(key)
            if state is not None and _bbox_iou(bbox, state.last_bbox) >= same_frame_threshold:
                return True
        return False

    def _emit_event(self, state: _TrackZoneState, zone: ZoneDefinition) -> ZoneEntryEvent:
        """Record a confirmed zone entry event and increment counters."""
        event = ZoneEntryEvent(
            event_id=self._next_event_id,
            zone_id=zone.zone_id,
            zone_name=zone.name,
            animal_class=state.animal_class,
            track_id=state.track_id,
            frame_number=state.first_frame,
            timestamp=state.first_timestamp,
            confidence=round(state.first_confidence, 4),
            bbox=state.last_bbox,
        )
        self._next_event_id += 1
        self.events.append(event)
        self.counts_by_zone[zone.zone_id] = self.counts_by_zone.get(zone.zone_id, 0) + 1
        self.counts_by_class[state.animal_class] = (
            self.counts_by_class.get(state.animal_class, 0) + 1
        )
        state.counted = True
        return event

    def update(
        self,
        frame_number: int,
        timestamp: str,
        detections: list[TrackedDetection],
    ) -> list[ZoneEntryEvent]:
        """Process one frame's tracked detections and return any new entry events."""
        newly_triggered: list[ZoneEntryEvent] = []
        seen_keys_this_frame: set[tuple[int, str]] = set()

        for det in detections:
            if det.track_id is None or det.track_id < 0:
                continue

            for zone in self.zones_config.zones:
                if not self.is_bbox_in_zone(det.bbox, zone.zone_id):
                    continue

                key = (det.track_id, zone.zone_id)

                if key in self._active_visits:
                    state = self._active_visits[key]
                    state.last_frame = frame_number
                    state.last_bbox = det.bbox
                    state.frames_inside += 1
                    state.frames_absent = 0
                else:
                    # Guard 1: Suppress same-frame duplicate class-flicker boxes on same animal
                    if self._is_overlapping_active_visit(
                        zone.zone_id, det.bbox, seen_keys_this_frame
                    ):
                        continue

                    # Guard 2: Adopt ByteTrack ID-switch interruptions inside the same zone
                    interrupted = self._find_interrupted_visit(
                        zone.zone_id, det.bbox, seen_keys_this_frame
                    )
                    if interrupted is not None:
                        old_key = (interrupted.track_id, zone.zone_id)
                        del self._active_visits[old_key]
                        interrupted.track_id = det.track_id
                        interrupted.last_frame = frame_number
                        interrupted.last_bbox = det.bbox
                        interrupted.frames_inside += 1
                        interrupted.frames_absent = 0
                        self._active_visits[key] = interrupted
                        state = interrupted
                    else:
                        state = _TrackZoneState(
                            track_id=det.track_id,
                            zone_id=zone.zone_id,
                            animal_class=det.animal_class,
                            first_frame=frame_number,
                            first_timestamp=timestamp,
                            first_confidence=det.confidence,
                            last_frame=frame_number,
                            last_bbox=det.bbox,
                        )
                        self._active_visits[key] = state

                seen_keys_this_frame.add(key)

                if (
                    not state.counted
                    and state.frames_inside >= self.zones_config.min_entry_frames
                ):
                    newly_triggered.append(self._emit_event(state, zone))

        # Advance absence counters and expire visits once an animal has left the zone
        expired_keys: list[tuple[int, str]] = []
        for key, state in self._active_visits.items():
            if key not in seen_keys_this_frame:
                state.frames_absent += 1
                if state.frames_absent >= self.zones_config.exit_grace_frames:
                    expired_keys.append(key)

        for key in expired_keys:
            del self._active_visits[key]

        return newly_triggered


class AnimalZoneMonitor:
    """Runs Phase 2 video tracking combined with Phase 3 zone appearance counting."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        zones_path: Path | str | None = None,
        db_path: Path | str | None = None,
        save_to_db: bool = True,
    ) -> None:
        self.video_tracker = AnimalVideoTracker(config_path=config_path)
        self.zones_path = Path(zones_path) if zones_path else DEFAULT_ZONES_CONFIG_PATH
        if not self.zones_path.is_absolute():
            self.zones_path = PROJECT_ROOT / self.zones_path
        self.zones_config = load_zones_config(self.zones_path)
        self.save_to_db = save_to_db
        self.db_path = db_path
        self.db = AnimalMonitoringDB(db_path=db_path) if save_to_db else None

    def _build_output_paths(
        self,
        input_path: Path,
        output_video_path: Path | str | None,
        output_csv_path: Path | str | None,
    ) -> tuple[Path, Path]:
        """Resolve Phase 3 output video and event CSV paths inside data/outputs/."""
        outputs_dir = self.video_tracker.directories["outputs_dir"]

        if output_video_path is not None:
            video_out = Path(output_video_path)
        else:
            ext = input_path.suffix.lower()
            if ext not in {".mp4", ".avi"}:
                ext = ".mp4"
            video_out = outputs_dir / f"{input_path.stem}_counted{ext}"
        video_out.parent.mkdir(parents=True, exist_ok=True)

        if output_csv_path is not None:
            csv_out = Path(output_csv_path)
        else:
            csv_out = outputs_dir / f"{input_path.stem}_zone_events.csv"
        csv_out.parent.mkdir(parents=True, exist_ok=True)

        return video_out, csv_out

    def _draw_zones_and_detections(
        self,
        frame: np.ndarray,
        counter: ZoneCounter,
        frame_detections: list[TrackedDetection],
        frame_number: int,
        total_frames: int,
        timestamp_str: str,
        header_height: int,
        banner_scale: float,
    ) -> np.ndarray:
        """Render monitoring zones, tracked detections, and live counts onto a frame."""
        annotated = frame.copy()
        overlay = frame.copy()
        height, width = annotated.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw translucent polygon fills and crisp zone borders/titles
        for zone in counter.zones_config.zones:
            pts = counter.zone_polygons[zone.zone_id]
            cv2.fillPoly(overlay, [pts], zone.color_bgr)

        cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0, annotated)

        for zone in counter.zones_config.zones:
            pts = counter.zone_polygons[zone.zone_id]
            cv2.polylines(annotated, [pts], isClosed=True, color=zone.color_bgr, thickness=2)

            # Place zone name and live entry count near the top-left vertex of the polygon
            top_x = int(pts[:, 0].min()) + 6
            top_y = max(22, int(pts[:, 1].min()) + 24)
            zone_label = f"{zone.name} [{zone.zone_id}]: {counter.counts_by_zone[zone.zone_id]}"
            (zw, zh), zbase = cv2.getTextSize(zone_label, font, 0.55, 2)
            cv2.rectangle(
                annotated,
                (top_x - 4, top_y - zh - 6),
                (min(width - 2, top_x + zw + 4), top_y + zbase + 2),
                (20, 20, 20),
                -1,
            )
            cv2.putText(
                annotated,
                zone_label,
                (top_x, top_y),
                font,
                0.55,
                zone.color_bgr,
                2,
                cv2.LINE_AA,
            )

        # 2. Draw tracked animal bounding boxes + anchor point
        thickness = max(2, int(round(min(width, height) / 350)))
        font_scale = max(0.50, min(0.85, min(width, height) / 950))
        for det in frame_detections:
            x1, y1, x2, y2 = det.bbox
            color = CLASS_COLORS_BGR.get(det.animal_class, DEFAULT_COLOR_BGR)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            ax, ay = _get_anchor_point(det.bbox, counter.zones_config.anchor)
            cv2.circle(annotated, (int(round(ax)), int(round(ay))), 5, color, -1)

            id_prefix = f"ID:{det.track_id} " if det.track_id is not None else "ID:? "
            label = f"{id_prefix}{det.animal_class} {det.confidence:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 2)
            label_top = max(0, y1 - th - baseline - 6)
            label_bottom = label_top + th + baseline + 6
            cv2.rectangle(
                annotated,
                (x1, label_top),
                (min(width, x1 + tw + 8), label_bottom),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, label_bottom - baseline - 3),
                font,
                font_scale,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        # 3. Draw non-overlapping top header bar with live total appearance count
        total_label = str(total_frames) if total_frames > 0 else "?"
        zone_parts = " | ".join(
            f"{z.zone_id}: {counter.counts_by_zone[z.zone_id]}"
            for z in counter.zones_config.zones
        )
        status_text = (
            f"Frame {frame_number}/{total_label} | {timestamp_str} | "
            f"Entries: {len(counter.events)} ({zone_parts})"
        )
        # Shrink font scale if many zones make the status banner wider than the frame
        fit_scale = banner_scale
        (sw, _), _ = cv2.getTextSize(status_text, font, fit_scale, 2)
        if sw > width - 28 and sw > 0:
            fit_scale = max(0.38, fit_scale * (width - 28) / sw)

        header = np.full((header_height, width, 3), (24, 24, 24), dtype=np.uint8)
        cv2.putText(
            header,
            status_text,
            (14, header_height - 12),
            font,
            fit_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return np.vstack([header, annotated])

    def process_video(
        self,
        video_path: Path | str,
        output_video_path: Path | str | None = None,
        output_csv_path: Path | str | None = None,
        conf: float | None = None,
        max_frames: int | None = None,
    ) -> ZoneCountingResult:
        """Detect, track, and count unique zone-entry appearances across a video."""
        vt = self.video_tracker
        validated_path, cap, source_fps, reported_total_frames, width, height = (
            vt.validate_and_open_video(video_path)
        )
        video_out_path, csv_out_path = self._build_output_paths(
            validated_path, output_video_path, output_csv_path
        )
        conf_threshold = vt.confidence_threshold if conf is None else float(conf)

        vt._reset_tracker()
        counter = ZoneCounter(
            zones_config=self.zones_config,
            frame_width=width,
            frame_height=height,
            target_class_names=list(vt.target_classes.keys()),
        )

        header_height, banner_scale = vt._compute_header_height(width)
        out_height = height + header_height
        writer: cv2.VideoWriter | None = None

        unique_ids_seen: set[int] = set()
        processed_frames = 0
        start_time = time.perf_counter()

        try:
            writer = vt._create_video_writer(video_out_path, source_fps, width, out_height)

            while True:
                if max_frames is not None and processed_frames >= max_frames:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                processed_frames += 1
                timestamp_str = _format_timestamp((processed_frames - 1) / source_fps)

                results = vt.model.track(
                    source=frame,
                    tracker=vt.tracker_config,
                    persist=True,
                    classes=vt.target_class_ids,
                    conf=conf_threshold,
                    iou=vt.iou_threshold,
                    device=vt.device,
                    verbose=False,
                )

                frame_detections: list[TrackedDetection] = []
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    track_ids = boxes.id
                    for i in range(len(boxes)):
                        cls_id = int(boxes.cls[i].item())
                        if cls_id not in vt.id_to_name:
                            continue

                        animal_class = vt.id_to_name[cls_id]
                        confidence = float(boxes.conf[i].item())
                        x1, y1, x2, y2 = [int(round(v)) for v in boxes.xyxy[i].tolist()]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width - 1, x2), min(height - 1, y2)

                        track_id = int(track_ids[i].item()) if track_ids is not None else None
                        if track_id is not None:
                            unique_ids_seen.add(track_id)

                        frame_detections.append(
                            TrackedDetection(
                                frame_number=processed_frames,
                                timestamp=timestamp_str,
                                animal_class=animal_class,
                                track_id=track_id,
                                confidence=confidence,
                                bbox=(x1, y1, x2, y2),
                            )
                        )

                counter.update(
                    frame_number=processed_frames,
                    timestamp=timestamp_str,
                    detections=frame_detections,
                )

                annotated_frame = self._draw_zones_and_detections(
                    frame=frame,
                    counter=counter,
                    frame_detections=frame_detections,
                    frame_number=processed_frames,
                    total_frames=reported_total_frames or processed_frames,
                    timestamp_str=timestamp_str,
                    header_height=header_height,
                    banner_scale=banner_scale,
                )
                writer.write(annotated_frame)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if processed_frames == 0:
            if video_out_path.exists():
                video_out_path.unlink()
            raise InvalidVideoError(f"Video contains zero readable frames: {validated_path}")

        with csv_out_path.open("w", newline="", encoding="utf-8") as csv_file:
            dict_writer = csv.DictWriter(csv_file, fieldnames=EVENT_CSV_FIELDNAMES)
            dict_writer.writeheader()
            for ev in counter.events:
                dict_writer.writerow(
                    {
                        "event_id": ev.event_id,
                        "zone_id": ev.zone_id,
                        "zone_name": ev.zone_name,
                        "animal_class": ev.animal_class,
                        "track_id": ev.track_id,
                        "frame_number": ev.frame_number,
                        "timestamp": ev.timestamp,
                        "confidence": ev.confidence,
                        "x1": ev.bbox[0],
                        "y1": ev.bbox[1],
                        "x2": ev.bbox[2],
                        "y2": ev.bbox[3],
                    }
                )

        elapsed = max(1e-6, time.perf_counter() - start_time)
        total_frames = reported_total_frames if reported_total_frames > 0 else processed_frames

        result = ZoneCountingResult(
            input_path=validated_path,
            zones_config_path=self.zones_path,
            output_video_path=video_out_path,
            output_events_csv_path=csv_out_path,
            duration_sec=total_frames / source_fps,
            total_frames=total_frames,
            processed_frames=processed_frames,
            source_fps=source_fps,
            processing_fps=processed_frames / elapsed,
            events=counter.events,
            counts_by_zone=counter.counts_by_zone,
            counts_by_class=counter.counts_by_class,
            total_appearances=len(counter.events),
            unique_track_ids_seen=sorted(unique_ids_seen),
        )

        if self.save_to_db:
            db = self.db if self.db is not None else AnimalMonitoringDB(db_path=self.db_path)
            model_version = str(vt.config["model"].get("name", "yolo26n.pt"))
            session_id = db.save_zone_counting_result(
                result=result,
                zones_config=self.zones_config,
                model_version=model_version,
            )
            result = ZoneCountingResult(
                input_path=result.input_path,
                zones_config_path=result.zones_config_path,
                output_video_path=result.output_video_path,
                output_events_csv_path=result.output_events_csv_path,
                duration_sec=result.duration_sec,
                total_frames=result.total_frames,
                processed_frames=result.processed_frames,
                source_fps=result.source_fps,
                processing_fps=result.processing_fps,
                events=result.events,
                counts_by_zone=result.counts_by_zone,
                counts_by_class=result.counts_by_class,
                total_appearances=result.total_appearances,
                unique_track_ids_seen=result.unique_track_ids_seen,
                session_id=session_id,
            )

        return result


def format_zone_counting_summary(result: ZoneCountingResult) -> str:
    """Create a readable Phase 3 terminal summary of zone entry events and counts."""
    lines = [
        "=" * 70,
        "PHASE 3: ANIMAL APPEARANCE COUNTING & MONITORING ZONES",
        "=" * 70,
        f"Input Video      : {result.input_path}",
        f"Zones Config     : {result.zones_config_path}",
        f"Annotated Video  : {result.output_video_path}",
        f"Event CSV Report : {result.output_events_csv_path}",
        f"SQLite Session ID: {result.session_id if result.session_id is not None else 'not saved'}",
        f"Duration / FPS   : {result.duration_sec:.2f} s | source={result.source_fps:.2f} fps | proc={result.processing_fps:.2f} fps",
        f"Processed Frames : {result.processed_frames} / {result.total_frames}",
        f"Total Appearances: {result.total_appearances}",
        "",
        "Counts by Monitoring Zone:",
    ]
    for zone_id, count in result.counts_by_zone.items():
        lines.append(f"  - {zone_id:<14}: {count}")

    lines.append("")
    lines.append("Counts by Animal Class:")
    for class_name, count in result.counts_by_class.items():
        lines.append(f"  - {class_name.capitalize():<14}: {count}")

    lines.append("")
    if not result.events:
        lines.append("Zone Entry Events: None")
    else:
        lines.append("Zone Entry Events:")
        for ev in result.events:
            lines.append(
                f"  #{ev.event_id} | {ev.timestamp} (frame {ev.frame_number}) | "
                f"zone={ev.zone_id} | class={ev.animal_class} | temp_track_id={ev.track_id} | conf={ev.confidence:.2f}"
            )

    lines.extend(
        [
            "",
            "Tracking Limitations Notice:",
            "  - ByteTrack IDs are temporary association labels, not permanent animal identities.",
            "  - Extended occlusion or leaving/re-entering past the grace window triggers a new entry.",
            "=" * 70,
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 3 zone-based animal counting."""
    parser = argparse.ArgumentParser(
        description="Count animal zone-entry appearances in a video using YOLO26n + ByteTrack."
    )
    parser.add_argument("video_pos", nargs="?", help="Path to input video (.mp4, .avi).")
    parser.add_argument("--video", dest="video_opt", help="Path to input video file.")
    parser.add_argument(
        "--zones",
        default=None,
        help="Path to zones JSON config (defaults to config/zones.json).",
    )
    parser.add_argument("--output-video", default=None, help="Optional annotated video output path.")
    parser.add_argument("--output-csv", default=None, help="Optional event CSV output path.")
    parser.add_argument("--conf", type=float, default=None, help="Optional confidence override.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames limit.")
    parser.add_argument("--db", default=None, help="Optional SQLite DB path override.")
    parser.add_argument("--no-db", action="store_true", help="Skip saving session/events to SQLite.")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for Phase 3 zone counting."""
    args = _parse_args()
    video_arg = args.video_opt or args.video_pos
    if not video_arg:
        print("[ERROR] Please provide an input video path, e.g.:")
        print("        python -m src.zone_counter data/videos/multi_animals_sample.mp4")
        return 1

    try:
        monitor = AnimalZoneMonitor(
            zones_path=args.zones,
            db_path=args.db,
            save_to_db=not args.no_db,
        )
        result = monitor.process_video(
            video_path=video_arg,
            output_video_path=args.output_video,
            output_csv_path=args.output_csv,
            conf=args.conf,
            max_frames=args.max_frames,
        )
        print(format_zone_counting_summary(result))
        return 0
    except (InvalidZoneConfigError, InvalidVideoError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    except Exception as exc:
        print(f"[ERROR] Zone counting failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

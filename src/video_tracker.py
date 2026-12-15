"""Phase 2: Animal detection and ByteTrack tracking in videos using YOLO26n."""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config_loader import (
    configure_ultralytics_env,
    ensure_project_directories,
    load_config,
    resolve_project_path,
)
from src.image_detector import CLASS_COLORS_BGR, DEFAULT_COLOR_BGR, _select_device

# Ensure Ultralytics settings stay project-local before importing YOLO
configure_ultralytics_env()
from ultralytics import YOLO  # noqa: E402

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
CSV_FIELDNAMES = [
    "frame_number",
    "timestamp",
    "animal_class",
    "track_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]


class InvalidVideoError(ValueError):
    """Raised when an input video path is missing, unsupported, or unreadable."""


@dataclass(frozen=True)
class TrackedDetection:
    """Single tracked animal detection in one video frame."""

    frame_number: int
    timestamp: str
    animal_class: str
    track_id: int | None
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class VideoTrackingResult:
    """Summary metrics and output paths returned after processing a video."""

    input_path: Path
    output_video_path: Path
    output_csv_path: Path
    duration_sec: float
    total_frames: int
    processed_frames: int
    source_fps: float
    processing_fps: float
    unique_track_ids: list[int]
    unique_track_ids_by_class: dict[str, list[int]]
    total_detection_rows: int
    frame_width: int
    frame_height: int


def _format_timestamp(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS.mmm for readable video logs."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, remainder_ms = divmod(total_ms, 3_600_000)
    minutes, remainder_ms = divmod(remainder_ms, 60_000)
    secs, ms = divmod(remainder_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


class AnimalVideoTracker:
    """Detects and tracks five target animal classes in videos using ByteTrack."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        """Load configuration, verify model weights, and initialize YOLO26n."""
        self.config: dict[str, Any] = load_config(config_path)
        self.directories = ensure_project_directories(self.config)

        model_cfg = self.config["model"]
        self.weights_path = resolve_project_path(model_cfg["weights_path"])
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{self.weights_path}'. "
                "Please run Phase 0 verification first: python -m src.verify_setup"
            )

        self.confidence_threshold = float(model_cfg.get("confidence_threshold", 0.35))
        self.iou_threshold = float(model_cfg.get("iou_threshold", 0.45))
        self.device = _select_device(str(model_cfg.get("device", "auto")))
        self.tracker_config = str(
            self.config.get("tracking", {}).get("tracker_config", "bytetrack.yaml")
        )

        self.target_classes: dict[str, int] = {
            str(name): int(cid) for name, cid in self.config["target_classes"].items()
        }
        self.target_class_ids: list[int] = list(self.target_classes.values())
        self.id_to_name: dict[int, str] = {
            cid: name for name, cid in self.target_classes.items()
        }

        self.model = YOLO(str(self.weights_path))

    def _reset_tracker(self) -> None:
        """Reset Ultralytics' internal ByteTrack state between independent videos."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            delattr(predictor, "trackers")

    def validate_and_open_video(
        self, video_path: Path | str
    ) -> tuple[Path, cv2.VideoCapture, float, int, int, int]:
        """Validate the video path and open an OpenCV VideoCapture stream.

        Raises:
            InvalidVideoError: If the file does not exist, has an unsupported
                extension, is empty, or cannot be opened by OpenCV.
        """
        path = Path(video_path)
        if not path.exists():
            raise InvalidVideoError(f"Video file not found: {path}")
        if not path.is_file():
            raise InvalidVideoError(f"Input path is not a file: {path}")
        if path.stat().st_size == 0:
            raise InvalidVideoError(f"Video file is empty (0 bytes): {path}")

        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
            raise InvalidVideoError(
                f"Unsupported video format '{suffix}'. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}."
            )

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise InvalidVideoError(f"Could not open video file with OpenCV: {path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or np.isnan(fps):
            fps = 25.0  # Safe fallback if container metadata omits FPS

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if width <= 0 or height <= 0:
            cap.release()
            raise InvalidVideoError(f"Invalid or unreadable video stream dimensions: {path}")

        return path, cap, fps, total_frames, width, height

    def _build_output_paths(
        self,
        input_path: Path,
        output_video_path: Path | str | None,
        output_csv_path: Path | str | None,
    ) -> tuple[Path, Path]:
        """Resolve output paths for the annotated video and CSV log in data/outputs/."""
        outputs_dir = self.directories["outputs_dir"]

        if output_video_path is not None:
            video_out = Path(output_video_path)
        else:
            ext = input_path.suffix.lower()
            if ext not in {".mp4", ".avi"}:
                ext = ".mp4"
            video_out = outputs_dir / f"{input_path.stem}_tracked{ext}"
        video_out.parent.mkdir(parents=True, exist_ok=True)

        if output_csv_path is not None:
            csv_out = Path(output_csv_path)
        else:
            csv_out = outputs_dir / f"{input_path.stem}_tracks.csv"
        csv_out.parent.mkdir(parents=True, exist_ok=True)

        return video_out, csv_out

    def _create_video_writer(
        self, output_path: Path, fps: float, width: int, height: int
    ) -> cv2.VideoWriter:
        """Create an OpenCV VideoWriter, preferring browser-playable H.264 for MP4."""
        ext = output_path.suffix.lower()
        if ext == ".avi":
            writer = cv2.VideoWriter(
                str(output_path), cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height)
            )
            if not writer.isOpened():
                raise OSError(f"Failed to initialize VideoWriter for '{output_path}' (codec=XVID).")
            return writer

        # Try Windows Media Foundation H.264 first when dimensions are even (browser-native MP4)
        if width % 2 == 0 and height % 2 == 0 and hasattr(cv2, "CAP_MSMF"):
            h264_writer = cv2.VideoWriter(
                str(output_path),
                cv2.CAP_MSMF,
                cv2.VideoWriter_fourcc(*"H264"),
                fps,
                (width, height),
            )
            if h264_writer.isOpened():
                return h264_writer
            h264_writer.release()

        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise OSError(f"Failed to initialize VideoWriter for '{output_path}' (codec=mp4v).")
        return writer

    def _compute_header_height(self, width: int) -> tuple[int, float]:
        """Compute consistent even header height and font scale for all video frames."""
        banner_scale = max(0.50, min(0.80, width / 1100))
        (_, text_h), baseline = cv2.getTextSize(
            "Frame: 0000 | Active: 0", cv2.FONT_HERSHEY_SIMPLEX, banner_scale, 2
        )
        header_h = text_h + baseline + 22
        if header_h % 2 == 1:
            header_h += 1
        return header_h, banner_scale

    def _annotate_frame(
        self,
        frame: np.ndarray,
        frame_detections: list[TrackedDetection],
        frame_number: int,
        total_frames: int,
        timestamp_str: str,
        unique_ids_count: int,
        header_height: int,
        banner_scale: float,
    ) -> np.ndarray:
        """Draw tracked bounding boxes, IDs, and a top status header on a frame."""
        annotated = frame.copy()
        height, width = annotated.shape[:2]

        thickness = max(2, int(round(min(width, height) / 350)))
        font_scale = max(0.50, min(0.90, min(width, height) / 950))
        font = cv2.FONT_HERSHEY_SIMPLEX

        for det in frame_detections:
            x1, y1, x2, y2 = det.bbox
            color = CLASS_COLORS_BGR.get(det.animal_class, DEFAULT_COLOR_BGR)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            id_prefix = f"ID:{det.track_id} " if det.track_id is not None else "ID:? "
            label = f"{id_prefix}{det.animal_class} {det.confidence:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 2)
            label_top = max(0, y1 - text_h - baseline - 6)
            label_bottom = label_top + text_h + baseline + 6

            cv2.rectangle(
                annotated,
                (x1, label_top),
                (min(width, x1 + text_w + 8), label_bottom),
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

        total_label = str(total_frames) if total_frames > 0 else "?"
        status_text = (
            f"Frame: {frame_number}/{total_label} | {timestamp_str} | "
            f"Active: {len(frame_detections)} | Unique Temp IDs: {unique_ids_count}"
        )
        header = np.full((header_height, width, 3), (24, 24, 24), dtype=np.uint8)
        cv2.putText(
            header,
            status_text,
            (14, header_height - 12),
            font,
            banner_scale,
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
    ) -> VideoTrackingResult:
        """Detect and track target animals across all frames of a video.

        Args:
            video_path: Path to the input MP4/AVI video file.
            output_video_path: Optional path for the annotated output video.
            output_csv_path: Optional path for the tracking CSV output.
            conf: Optional confidence threshold override.
            max_frames: Optional cap on processed frames (useful for quick checks).

        Returns:
            VideoTrackingResult summarizing video stats and saved output paths.
        """
        validated_path, cap, source_fps, reported_total_frames, width, height = (
            self.validate_and_open_video(video_path)
        )
        video_out_path, csv_out_path = self._build_output_paths(
            validated_path, output_video_path, output_csv_path
        )
        conf_threshold = self.confidence_threshold if conf is None else float(conf)

        self._reset_tracker()
        header_height, banner_scale = self._compute_header_height(width)
        out_height = height + header_height

        writer: cv2.VideoWriter | None = None
        csv_rows: list[dict[str, Any]] = []
        unique_ids: set[int] = set()
        unique_ids_by_class: dict[str, set[int]] = {name: set() for name in self.target_classes}

        processed_frames = 0
        start_time = time.perf_counter()

        try:
            writer = self._create_video_writer(video_out_path, source_fps, width, out_height)

            while True:
                if max_frames is not None and processed_frames >= max_frames:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                processed_frames += 1
                timestamp_sec = (processed_frames - 1) / source_fps
                timestamp_str = _format_timestamp(timestamp_sec)

                # Run YOLO26n detection + ByteTrack tracking on the current frame
                results = self.model.track(
                    source=frame,
                    tracker=self.tracker_config,
                    persist=True,
                    classes=self.target_class_ids,
                    conf=conf_threshold,
                    iou=self.iou_threshold,
                    device=self.device,
                    verbose=False,
                )

                frame_detections: list[TrackedDetection] = []
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    track_ids = boxes.id
                    for i in range(len(boxes)):
                        cls_id = int(boxes.cls[i].item())
                        if cls_id not in self.id_to_name:
                            continue

                        animal_class = self.id_to_name[cls_id]
                        confidence = float(boxes.conf[i].item())
                        x1, y1, x2, y2 = [int(round(v)) for v in boxes.xyxy[i].tolist()]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width - 1, x2), min(height - 1, y2)

                        track_id = int(track_ids[i].item()) if track_ids is not None else None
                        if track_id is not None:
                            unique_ids.add(track_id)
                            unique_ids_by_class[animal_class].add(track_id)

                        det = TrackedDetection(
                            frame_number=processed_frames,
                            timestamp=timestamp_str,
                            animal_class=animal_class,
                            track_id=track_id,
                            confidence=confidence,
                            bbox=(x1, y1, x2, y2),
                        )
                        frame_detections.append(det)

                        csv_rows.append(
                            {
                                "frame_number": processed_frames,
                                "timestamp": timestamp_str,
                                "animal_class": animal_class,
                                "track_id": track_id if track_id is not None else -1,
                                "confidence": round(confidence, 4),
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                            }
                        )

                annotated_frame = self._annotate_frame(
                    frame=frame,
                    frame_detections=frame_detections,
                    frame_number=processed_frames,
                    total_frames=reported_total_frames or processed_frames,
                    timestamp_str=timestamp_str,
                    unique_ids_count=len(unique_ids),
                    header_height=header_height,
                    banner_scale=banner_scale,
                )
                writer.write(annotated_frame)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if processed_frames == 0:
            # Remove empty output video if the input had zero readable frames
            if video_out_path.exists():
                video_out_path.unlink()
            raise InvalidVideoError(f"Video contains zero readable frames: {validated_path}")

        # Write tracking records to CSV (always write header even if zero detections)
        with csv_out_path.open("w", newline="", encoding="utf-8") as csv_file:
            dict_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
            dict_writer.writeheader()
            dict_writer.writerows(csv_rows)

        elapsed = max(1e-6, time.perf_counter() - start_time)
        total_frames = reported_total_frames if reported_total_frames > 0 else processed_frames
        duration_sec = total_frames / source_fps

        return VideoTrackingResult(
            input_path=validated_path,
            output_video_path=video_out_path,
            output_csv_path=csv_out_path,
            duration_sec=duration_sec,
            total_frames=total_frames,
            processed_frames=processed_frames,
            source_fps=source_fps,
            processing_fps=processed_frames / elapsed,
            unique_track_ids=sorted(unique_ids),
            unique_track_ids_by_class={
                name: sorted(ids) for name, ids in unique_ids_by_class.items()
            },
            total_detection_rows=len(csv_rows),
            frame_width=width,
            frame_height=height,
        )


def format_video_summary(result: VideoTrackingResult) -> str:
    """Build a human-readable Phase 2 processing summary for terminal display."""
    lines = [
        "=" * 68,
        "PHASE 2: ANIMAL DETECTION & BYTETRACK VIDEO TRACKING",
        "=" * 68,
        f"Input Video     : {result.input_path} ({result.frame_width}x{result.frame_height})",
        f"Annotated Video : {result.output_video_path}",
        f"Tracking CSV    : {result.output_csv_path}",
        f"Video Duration  : {result.duration_sec:.2f} s",
        f"Total Frames    : {result.total_frames}",
        f"Processed Frames: {result.processed_frames}",
        f"Source FPS      : {result.source_fps:.2f}",
        f"Processing FPS  : {result.processing_fps:.2f}",
        f"CSV Log Rows    : {result.total_detection_rows}",
        f"Unique Track IDs: {result.unique_track_ids} (count={len(result.unique_track_ids)})",
        "",
        "Unique Temporary Track IDs by Class:",
    ]
    for class_name, ids in result.unique_track_ids_by_class.items():
        lines.append(f"  - {class_name.capitalize():<8}: {ids} (count={len(ids)})")

    lines.extend(
        [
            "",
            "Note: Track IDs are temporary ByteTrack IDs (not proof of animal identity).",
            "      Appearance counting and zones will be implemented in Phase 3.",
            "=" * 68,
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 2 video tracking."""
    parser = argparse.ArgumentParser(
        description="Detect and track five target animal classes in a video using YOLO26n + ByteTrack."
    )
    parser.add_argument("video_pos", nargs="?", help="Path to input video (.mp4, .avi).")
    parser.add_argument("--video", dest="video_opt", help="Path to input video file.")
    parser.add_argument("--output-video", default=None, help="Optional annotated video output path.")
    parser.add_argument("--output-csv", default=None, help="Optional CSV output path.")
    parser.add_argument("--conf", type=float, default=None, help="Optional confidence override.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames limit.")
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for Phase 2 video detection and ByteTrack tracking."""
    args = _parse_args()
    video_arg = args.video_opt or args.video_pos
    if not video_arg:
        print("[ERROR] Please provide an input video path, e.g.:")
        print("        python -m src.video_tracker data/videos/multi_animals_sample.mp4")
        return 1

    try:
        tracker = AnimalVideoTracker()
        result = tracker.process_video(
            video_path=video_arg,
            output_video_path=args.output_video,
            output_csv_path=args.output_csv,
            conf=args.conf,
            max_frames=args.max_frames,
        )
        print(format_video_summary(result))
        return 0
    except InvalidVideoError as exc:
        print(f"[ERROR] Invalid video input: {exc}")
        return 1
    except Exception as exc:
        print(f"[ERROR] Video tracking failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

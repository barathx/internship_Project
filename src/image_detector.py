"""Phase 1: Animal detection in images using pretrained YOLO26n and OpenCV."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.config_loader import (
    configure_ultralytics_env,
    ensure_project_directories,
    load_config,
    resolve_project_path,
)

# Redirect Ultralytics settings to project-local .ultralytics/ before importing YOLO
configure_ultralytics_env()
from ultralytics import YOLO  # noqa: E402

# BGR colors for OpenCV drawing (one distinct color per target animal class)
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "bird": (255, 191, 0),    # Deep sky blue
    "cat": (180, 105, 255),   # Pink/magenta
    "dog": (50, 205, 50),     # Lime green
    "horse": (0, 165, 255),   # Orange
    "cow": (255, 255, 0),     # Cyan
}
DEFAULT_COLOR_BGR: tuple[int, int, int] = (0, 255, 255)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


class InvalidImageError(ValueError):
    """Raised when an input image path is missing, unreadable, or invalid."""


@dataclass(frozen=True)
class Detection:
    """Single detected animal instance in an image."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class ImageDetectionResult:
    """Structured output returned after running detection on one image."""

    input_path: Path
    output_path: Path
    detections: list[Detection]
    class_counts: dict[str, int]
    total_count: int
    image_width: int
    image_height: int


def _select_device(configured_device: str) -> str:
    """Resolve 'auto' to CUDA GPU if available, otherwise CPU."""
    if configured_device != "auto":
        return configured_device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class AnimalImageDetector:
    """Detects five target animal classes in images and saves annotated outputs."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        """Load configuration, verify directories, and initialize the YOLO model."""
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

        # Map between target animal names and COCO integer class IDs
        self.target_classes: dict[str, int] = {
            str(name): int(cid) for name, cid in self.config["target_classes"].items()
        }
        self.target_class_ids: list[int] = list(self.target_classes.values())
        self.id_to_name: dict[int, str] = {
            cid: name for name, cid in self.target_classes.items()
        }

        # Load the pretrained YOLO model once so repeated calls stay fast
        self.model = YOLO(str(self.weights_path))

    def validate_and_load_image(self, image_path: Path | str) -> tuple[Path, np.ndarray]:
        """Validate the input file path and decode the image with OpenCV.

        Raises:
            InvalidImageError: If the path does not exist, is a directory, has an
                empty size, or cannot be decoded as an image.
        """
        path = Path(image_path)
        if not path.exists():
            raise InvalidImageError(f"Image file not found: {path}")
        if not path.is_file():
            raise InvalidImageError(f"Input path is not a file: {path}")
        if path.stat().st_size == 0:
            raise InvalidImageError(f"Image file is empty (0 bytes): {path}")

        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            raise InvalidImageError(
                f"Could not decode '{path}' as a valid image. "
                "Ensure the file is a non-corrupted image (e.g., .jpg, .png)."
            )
        return path, image

    def _build_output_path(self, input_path: Path, output_path: Path | str | None) -> Path:
        """Determine where to save the annotated image inside data/outputs/."""
        if output_path is not None:
            resolved = Path(output_path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            return resolved

        outputs_dir = self.directories["outputs_dir"]
        suffix = input_path.suffix.lower()
        if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            suffix = ".jpg"
        return outputs_dir / f"{input_path.stem}_annotated{suffix}"

    def _annotate_image(
        self,
        image: np.ndarray,
        detections: list[Detection],
        class_counts: dict[str, int],
        total_count: int,
    ) -> np.ndarray:
        """Draw bounding boxes, class/confidence labels, and summary HUD on a copy."""
        annotated = image.copy()
        height, width = annotated.shape[:2]

        # Scale thickness and text size gently with image dimensions
        thickness = max(2, int(round(min(width, height) / 350)))
        font_scale = max(0.55, min(1.0, min(width, height) / 900))
        font = cv2.FONT_HERSHEY_SIMPLEX

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = CLASS_COLORS_BGR.get(det.class_name, DEFAULT_COLOR_BGR)

            # Draw bounding box around the detected animal
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Draw filled label background so text stays readable on any background
            label = f"{det.class_name} {det.confidence:.2f}"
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

        # Draw a compact summary banner at the top-left corner
        if total_count == 0:
            summary_text = "Total Animals: 0 | No target animals detected"
        else:
            active_counts = ", ".join(
                f"{name}: {count}" for name, count in class_counts.items() if count > 0
            )
            summary_text = f"Total Animals: {total_count} ({active_counts})"

        # Build a dedicated top header bar so the summary never overlaps detections/labels
        banner_scale = max(0.55, min(0.85, width / 1000))
        (sum_w, sum_h), sum_base = cv2.getTextSize(summary_text, font, banner_scale, 2)
        header_height = sum_h + sum_base + 24

        header = np.full((header_height, width, 3), (24, 24, 24), dtype=np.uint8)
        cv2.putText(
            header,
            summary_text,
            (16, 12 + sum_h),
            font,
            banner_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return np.vstack([header, annotated])

    def detect(
        self,
        image_path: Path | str,
        output_path: Path | str | None = None,
        conf: float | None = None,
    ) -> ImageDetectionResult:
        """Run target-animal detection on an image and save the annotated result.

        Args:
            image_path: Path to the input image file.
            output_path: Optional path to save the annotated image. Defaults to
                ``data/outputs/<stem>_annotated<ext>``.
            conf: Optional confidence threshold override (0.0 to 1.0).

        Returns:
            ImageDetectionResult with detections, class counts, total count, and
            output path.
        """
        validated_path, image = self.validate_and_load_image(image_path)
        height, width = image.shape[:2]
        conf_threshold = self.confidence_threshold if conf is None else float(conf)

        # Filter directly at inference time to only the 5 target COCO animal classes
        results = self.model.predict(
            source=image,
            classes=self.target_class_ids,
            conf=conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        # Initialize counts to 0 for all 5 configured animal classes
        class_counts: dict[str, int] = {name: 0 for name in self.target_classes}
        detections: list[Detection] = []

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                if cls_id not in self.id_to_name:
                    continue

                class_name = self.id_to_name[cls_id]
                confidence = float(boxes.conf[i].item())
                x1, y1, x2, y2 = [int(round(v)) for v in boxes.xyxy[i].tolist()]
                # Clamp coordinates within image bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width - 1, x2), min(height - 1, y2)

                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox=(x1, y1, x2, y2),
                    )
                )
                class_counts[class_name] += 1

        total_count = len(detections)
        annotated_image = self._annotate_image(image, detections, class_counts, total_count)

        save_path = self._build_output_path(validated_path, output_path)
        if not cv2.imwrite(str(save_path), annotated_image):
            raise OSError(f"Failed to save annotated image to: {save_path}")

        return ImageDetectionResult(
            input_path=validated_path,
            output_path=save_path,
            detections=detections,
            class_counts=class_counts,
            total_count=total_count,
            image_width=width,
            image_height=height,
        )


def format_detection_summary(result: ImageDetectionResult) -> str:
    """Create a human-readable summary report for terminal output."""
    lines = [
        "=" * 64,
        "PHASE 1: ANIMAL DETECTION IN IMAGE",
        "=" * 64,
        f"Input Image : {result.input_path} ({result.image_width}x{result.image_height})",
        f"Output Image: {result.output_path}",
        f"Total Count : {result.total_count}",
        "",
        "Class-wise Counts:",
    ]
    for class_name, count in result.class_counts.items():
        lines.append(f"  - {class_name.capitalize():<8}: {count}")

    lines.append("")
    if result.total_count == 0:
        lines.append("Detections  : No target animals detected.")
    else:
        lines.append("Detections  :")
        for idx, det in enumerate(result.detections, start=1):
            lines.append(
                f"  {idx}. {det.class_name.capitalize():<6} | conf={det.confidence:.2f} | bbox={det.bbox}"
            )
    lines.append("=" * 64)
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for Phase 1 image detection."""
    parser = argparse.ArgumentParser(
        description="Detect five target animal classes (bird, cat, dog, horse, cow) in an image."
    )
    parser.add_argument(
        "image_pos",
        nargs="?",
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--image",
        dest="image_opt",
        help="Path to the input image file (alternative to positional argument).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional custom output path (defaults to data/outputs/<name>_annotated.<ext>).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional confidence threshold override (e.g., 0.35).",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint for running image animal detection."""
    args = _parse_args()
    image_arg = args.image_opt or args.image_pos
    if not image_arg:
        print("[ERROR] Please provide an input image path, e.g.:")
        print("        python -m src.image_detector data/images/sample.jpg")
        return 1

    try:
        detector = AnimalImageDetector()
        result = detector.detect(
            image_path=image_arg,
            output_path=args.output,
            conf=args.conf,
        )
        print(format_detection_summary(result))
        return 0
    except InvalidImageError as exc:
        print(f"[ERROR] Invalid image input: {exc}")
        return 1
    except Exception as exc:
        print(f"[ERROR] Detection failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

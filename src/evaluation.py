"""Phase 8: Comprehensive evaluation suite for Phases 0-7.

This module strictly separates:
1. Real-world empirical performance measurements against manually verified
   ground-truth annotations (detection IoU/Precision/Recall/F1, video tracking
   IDF1/MOTA/consistency/IDSW/FPS, and zone counting accuracy).
2. Deterministic software & statistical evaluations in isolated temporary
   environments (synthetic zone counting edge cases, SQLite integrity/FK/cleanup,
   analytics boundary accuracy, chronological walk-forward forecast backtesting,
   and small-sample Z-score anomaly behavior).

Production records in ``data/animal_monitoring.db`` are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.analytics import (
    AnimalActivityAnalytics,
    activity_by_time_block,
    appearances_by_class,
    appearances_by_zone,
    compare_sessions,
    most_frequent_animal,
    total_appearances,
)
from src.config_loader import PROJECT_ROOT
from src.database import AnimalMonitoringDB, DatabaseError
from src.image_detector import AnimalImageDetector
from src.predictive import (
    EXPERIMENTAL_OBSERVATION_CUTOFF,
    MIN_OBSERVATIONS_FOR_ANOMALY,
    detect_anomalies,
    forecast_activity,
    predict_peak_time_block,
)
from src.video_tracker import AnimalVideoTracker, TrackedDetection
from src.zone_counter import AnimalZoneMonitor, ZoneCounter, ZoneDefinition, ZonesConfig

DEFAULT_IMAGE_GT_PATH = PROJECT_ROOT / "data" / "evaluation" / "image_ground_truth.json"
DEFAULT_VIDEO_GT_PATH = PROJECT_ROOT / "data" / "evaluation" / "video_ground_truth.json"
TARGET_CLASSES = ("bird", "cat", "dog", "horse", "cow")


def compute_iou(box_a: tuple[float, float, float, float] | list[float], box_b: tuple[float, float, float, float] | list[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def maximum_bipartite_match(
    gt_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.50,
    require_same_class: bool = True,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Solve 1-to-1 maximum-weight bipartite matching via the Hungarian algorithm.

    Maximizes total IoU across valid (GT, Prediction) pairs exceeding ``iou_threshold``.
    """
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)
    if n_gt == 0 or n_pred == 0:
        return [], list(range(n_gt)), list(range(n_pred))

    # Build padded cost matrix so unmatched edges are cleanly rejected
    invalid_cost = 1e6
    cost = np.full((n_gt, n_pred), invalid_cost, dtype=float)
    iou_mat = np.zeros((n_gt, n_pred), dtype=float)

    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(pred_boxes):
            if require_same_class and str(gt["class"]) != str(pred["class"]):
                continue
            iou = compute_iou(gt["bbox"], pred["bbox"])
            iou_mat[gi, pi] = iou
            if iou >= iou_threshold:
                # Maximize (1.0 + iou) so any valid match strongly outweighs unmatched penalty
                cost[gi, pi] = -(1.0 + iou)

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[tuple[int, int, float]] = []
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if cost[r, c] < 0.0:
            matches.append((r, c, float(iou_mat[r, c])))
            matched_gt.add(r)
            matched_pred.add(c)

    unmatched_gt = [i for i in range(n_gt) if i not in matched_gt]
    unmatched_pred = [i for i in range(n_pred) if i not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


def _safe_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute Precision, Recall, and F1 safely handling zero denominators."""
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def evaluate_image_detection(
    gt_path: Path | str = DEFAULT_IMAGE_GT_PATH,
    *,
    iou_threshold: float = 0.50,
    thresholds: tuple[float, ...] = (0.20, 0.25, 0.35, 0.50, 0.65, 0.75),
    detector: AnimalImageDetector | None = None,
) -> dict[str, Any]:
    """Evaluate YOLO26n image detection against manually verified ground truth."""
    gt_data = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    image_entries = gt_data["images"]
    det = detector or AnimalImageDetector()
    default_conf = float(det.confidence_threshold)

    sweep_rows: list[dict[str, Any]] = []
    default_summary: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        eval_thresholds = list(dict.fromkeys([*thresholds, default_conf]))

        for conf_val in sorted(eval_thresholds):
            per_class: dict[str, dict[str, Any]] = {
                cls_name: {"tp": 0, "fp": 0, "fn": 0, "ious": []}
                for cls_name in TARGET_CLASSES
            }
            per_image_records: list[dict[str, Any]] = []
            neg_fp = 0

            for entry in image_entries:
                rel_img = entry["image_path"]
                img_path = PROJECT_ROOT / rel_img
                out_path = tmp_root / f"{Path(rel_img).stem}_{conf_val:.2f}.jpg"
                res = det.detect(img_path, output_path=out_path, conf=conf_val)

                gt_boxes = [
                    {"class": a["class"], "bbox": a["bbox"]}
                    for a in entry.get("annotations", [])
                ]
                pred_boxes = [
                    {
                        "class": d.class_name,
                        "bbox": list(d.bbox),
                        "confidence": float(d.confidence),
                    }
                    for d in res.detections
                ]

                matches, un_gt, un_pred = maximum_bipartite_match(
                    gt_boxes,
                    pred_boxes,
                    iou_threshold=iou_threshold,
                    require_same_class=True,
                )

                for gi, pi, iou in matches:
                    cls_name = gt_boxes[gi]["class"]
                    per_class[cls_name]["tp"] += 1
                    per_class[cls_name]["ious"].append(iou)
                for gi in un_gt:
                    cls_name = gt_boxes[gi]["class"]
                    per_class[cls_name]["fn"] += 1
                for pi in un_pred:
                    cls_name = pred_boxes[pi]["class"]
                    if cls_name in per_class:
                        per_class[cls_name]["fp"] += 1

                if len(gt_boxes) == 0:
                    neg_fp += len(pred_boxes)

                per_image_records.append(
                    {
                        "image_path": rel_img,
                        "gt_count": len(gt_boxes),
                        "pred_count": len(pred_boxes),
                        "tp": len(matches),
                        "fp": len(un_pred),
                        "fn": len(un_gt),
                        "mean_matched_iou": (
                            round(float(np.mean([m[2] for m in matches])), 4) if matches else None
                        ),
                    }
                )

            class_rows: list[dict[str, Any]] = []
            tot_tp = tot_fp = tot_fn = 0
            all_ious: list[float] = []
            for cls_name in TARGET_CLASSES:
                c_tp = per_class[cls_name]["tp"]
                c_fp = per_class[cls_name]["fp"]
                c_fn = per_class[cls_name]["fn"]
                c_ious = per_class[cls_name]["ious"]
                tot_tp += c_tp
                tot_fp += c_fp
                tot_fn += c_fn
                all_ious.extend(c_ious)
                p, r, f1 = _safe_prf(c_tp, c_fp, c_fn)
                class_rows.append(
                    {
                        "class": cls_name,
                        "support": c_tp + c_fn,
                        "tp": c_tp,
                        "fp": c_fp,
                        "fn": c_fn,
                        "precision": p,
                        "recall": r,
                        "f1_score": f1,
                        "mean_iou": round(float(np.mean(c_ious)), 4) if c_ious else None,
                    }
                )

            micro_p, micro_r, micro_f1 = _safe_prf(tot_tp, tot_fp, tot_fn)
            present_classes = [row for row in class_rows if (row["support"] > 0 or row["fp"] > 0)]
            macro_p = round(float(np.mean([row["precision"] for row in present_classes])), 4) if present_classes else 0.0
            macro_r = round(float(np.mean([row["recall"] for row in present_classes])), 4) if present_classes else 0.0
            macro_f1 = round(float(np.mean([row["f1_score"] for row in present_classes])), 4) if present_classes else 0.0

            row_summary = {
                "confidence_threshold": round(conf_val, 2),
                "tp": tot_tp,
                "fp": tot_fp,
                "fn": tot_fn,
                "micro_precision": micro_p,
                "micro_recall": micro_r,
                "micro_f1": micro_f1,
                "macro_precision": macro_p,
                "macro_recall": macro_r,
                "macro_f1": macro_f1,
                "mean_matched_iou": round(float(np.mean(all_ious)), 4) if all_ious else None,
                "negative_image_fps": neg_fp,
            }
            sweep_rows.append(row_summary)

            if math.isclose(conf_val, default_conf, abs_tol=1e-6):
                default_summary = {
                    **row_summary,
                    "per_class": class_rows,
                    "per_image": per_image_records,
                }

    return {
        "evaluation_type": "Real-World Ground-Truth Measurement",
        "gt_path": str(gt_path),
        "iou_threshold": iou_threshold,
        "matching_method": "Maximum-weight 1-to-1 bipartite matching (Hungarian / linear_sum_assignment)",
        "image_count": len(image_entries),
        "default_threshold_results": default_summary,
        "confidence_sweep": sweep_rows,
    }


def evaluate_tracking_on_keyframes(
    keyframes_gt: dict[int, list[dict[str, Any]]],
    pred_by_frame: dict[int, list[dict[str, Any]]],
    *,
    iou_threshold: float = 0.50,
    frame_offset: int = 1,
) -> dict[str, Any]:
    """Compute standard keyframe-level MOTA & IDF1 plus track consistency metrics.

    ``frame_offset=1`` aligns 0-based ground-truth frame indices with
    ``AnimalVideoTracker``'s 1-based CSV ``frame_number`` column.
    """
    sorted_kf = sorted(int(k) for k in keyframes_gt.keys())

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0
    unassigned_track_id_count = 0

    last_pred_id_for_gt: dict[int, int] = {}
    gt_track_history: dict[int, list[int | None]] = {}
    cooccurrence: dict[tuple[int, int], int] = {}
    gt_totals: dict[int, int] = {}
    pred_totals: dict[int, int] = {}

    for kf_idx in sorted_kf:
        gt_objs = keyframes_gt[kf_idx]
        pred_frame_num = kf_idx + frame_offset
        pred_objs = pred_by_frame.get(pred_frame_num, [])

        total_gt += len(gt_objs)
        for gt in gt_objs:
            gid = int(gt["gt_id"])
            gt_totals[gid] = gt_totals.get(gid, 0) + 1

        for pr in pred_objs:
            pid = pr.get("track_id")
            if pid is None or int(pid) < 0:
                unassigned_track_id_count += 1
            else:
                pid_int = int(pid)
                pred_totals[pid_int] = pred_totals.get(pid_int, 0) + 1

        matches, un_gt, un_pred = maximum_bipartite_match(
            gt_objs,
            pred_objs,
            iou_threshold=iou_threshold,
            require_same_class=True,
        )

        total_tp += len(matches)
        total_fp += len(un_pred)
        total_fn += len(un_gt)

        for gi, pi, _ in matches:
            gid = int(gt_objs[gi]["gt_id"])
            raw_pid = pred_objs[pi].get("track_id")
            pid = int(raw_pid) if (raw_pid is not None and int(raw_pid) >= 0) else None
            gt_track_history.setdefault(gid, []).append(pid)

            if pid is not None:
                if gid in last_pred_id_for_gt and last_pred_id_for_gt[gid] != pid:
                    id_switches += 1
                last_pred_id_for_gt[gid] = pid
                cooccurrence[(gid, pid)] = cooccurrence.get((gid, pid), 0) + 1

        for gi in un_gt:
            gid = int(gt_objs[gi]["gt_id"])
            gt_track_history.setdefault(gid, []).append(None)

    # Standard CLEAR MOTA (defined when total_gt > 0)
    mota: float | None = None
    if total_gt > 0:
        mota = round(1.0 - (total_fn + total_fp + id_switches) / float(total_gt), 4)

    # Standard IDF1 via global maximum bipartite matching between GT IDs and Pred IDs
    gt_ids = sorted(gt_totals.keys())
    pred_ids = sorted(pred_totals.keys())
    idf1: float | None = None
    idp: float | None = None
    idr: float | None = None
    idtp = 0
    if gt_ids and pred_ids:
        score_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=float)
        for r, gid in enumerate(gt_ids):
            for c, pid in enumerate(pred_ids):
                score_mat[r, c] = -float(cooccurrence.get((gid, pid), 0))
        r_ind, c_ind = linear_sum_assignment(score_mat)
        for r, c in zip(r_ind.tolist(), c_ind.tolist()):
            idtp += cooccurrence.get((gt_ids[r], pred_ids[c]), 0)
        denom_p = sum(pred_totals.values())
        denom_r = sum(gt_totals.values())
        idp = round(idtp / float(denom_p), 4) if denom_p > 0 else 0.0
        idr = round(idtp / float(denom_r), 4) if denom_r > 0 else 0.0
        idf1 = round((2.0 * idtp) / float(denom_p + denom_r), 4) if (denom_p + denom_r) > 0 else 0.0
    elif total_gt > 0:
        idp = 0.0
        idr = 0.0
        idf1 = 0.0

    # Custom Track ID Consistency: % of GT frames matching dominant assigned track ID
    dominant_hits = 0
    dominant_total = 0
    for gid, seq in gt_track_history.items():
        valid_ids = [x for x in seq if x is not None]
        dominant_total += len(seq)
        if valid_ids:
            counts: dict[int, int] = {}
            for x in valid_ids:
                counts[x] = counts.get(x, 0) + 1
            dominant_hits += max(counts.values())
    track_consistency_pct = (
        round((dominant_hits / float(dominant_total)) * 100.0, 2)
        if dominant_total > 0
        else None
    )

    return {
        "annotated_keyframes": len(sorted_kf),
        "standard_metrics": {
            "total_gt_objects": total_gt,
            "tp": total_tp,
            "fp": total_fp,
            "fn_missed": total_fn,
            "id_switches": id_switches,
            "mota": mota,
            "idf1": idf1,
            "idp": idp,
            "idr": idr,
        },
        "custom_metrics": {
            "track_id_consistency_pct": track_consistency_pct,
            "unassigned_track_id_detections": unassigned_track_id_count,
            "distinct_gt_ids": len(gt_ids),
        },
    }


def _load_tracks_csv_by_frame(csv_path: Path) -> tuple[dict[int, list[dict[str, Any]]], int, int]:
    """Read Phase 2 tracking CSV grouped by 1-based frame number."""
    by_frame: dict[int, list[dict[str, Any]]] = {}
    total_rows = 0
    unassigned_rows = 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            fnum = int(row["frame_number"])
            tid = int(row["track_id"])
            if tid < 0:
                unassigned_rows += 1
            by_frame.setdefault(fnum, []).append(
                {
                    "class": row["animal_class"],
                    "track_id": tid,
                    "confidence": float(row["confidence"]),
                    "bbox": [int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])],
                }
            )
    return by_frame, total_rows, unassigned_rows


def evaluate_video_tracking_and_zones(
    video_gt_path: Path | str = DEFAULT_VIDEO_GT_PATH,
    *,
    iou_threshold: float = 0.50,
    tracker: AnimalVideoTracker | None = None,
) -> dict[str, Any]:
    """Run real-world video tracking and zone counting evaluation on ground-truth clips."""
    vgt = json.loads(Path(video_gt_path).read_text(encoding="utf-8"))
    vt = tracker or AnimalVideoTracker()

    tracking_results: list[dict[str, Any]] = []
    zone_results: list[dict[str, Any]] = []
    stress_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)

        for vid in vgt.get("videos", []):
            vid_id = vid["id"]
            vpath = PROJECT_ROOT / vid["video_path"]
            zcfg_path = PROJECT_ROOT / vid["zones_config"]

            # 1. Phase 2 ByteTrack evaluation
            tr_res = vt.process_video(
                vpath,
                output_video_path=tmp_root / f"{vid_id}_tracked.mp4",
                output_csv_path=tmp_root / f"{vid_id}_tracks.csv",
            )
            by_frame, total_rows, unassigned_rows = _load_tracks_csv_by_frame(tr_res.output_csv_path)
            keyframes_gt = {int(k): v for k, v in vid.get("keyframes", {}).items()}
            kf_eval = evaluate_tracking_on_keyframes(
                keyframes_gt,
                by_frame,
                iou_threshold=iou_threshold,
                frame_offset=1,
            )
            tracking_results.append(
                {
                    "video_id": vid_id,
                    "scenario": vid.get("scenario", ""),
                    "processed_frames": tr_res.processed_frames,
                    "source_fps": round(tr_res.source_fps, 2),
                    "processing_fps": round(tr_res.processing_fps, 2),
                    "realtime_speedup": round(tr_res.processing_fps / max(0.01, tr_res.source_fps), 2),
                    "unique_track_ids_observed": len(tr_res.unique_track_ids),
                    "total_detection_rows": total_rows,
                    "full_video_unassigned_id_rows": unassigned_rows,
                    **kf_eval,
                }
            )

            # 2. Phase 3 Zone Counting evaluation (production DB untouched: save_to_db=False)
            zm = AnimalZoneMonitor(zones_path=zcfg_path, save_to_db=False)
            # Reuse initialized YOLO model to avoid reloading weights repeatedly
            zm.video_tracker = vt
            zc_res = zm.process_video(
                vpath,
                output_video_path=tmp_root / f"{vid_id}_counted.mp4",
                output_csv_path=tmp_root / f"{vid_id}_zone_events.csv",
            )

            expected_entries = vid.get("expected_zone_entries", [])
            actual_total = len(expected_entries)
            pred_total = zc_res.total_appearances

            # Per (zone_id, class) comparison
            actual_pair_counts: dict[tuple[str, str], int] = {}
            for ev in expected_entries:
                key = (str(ev["zone_id"]), str(ev["class"]))
                actual_pair_counts[key] = actual_pair_counts.get(key, 0) + 1

            pred_pair_counts: dict[tuple[str, str], int] = {}
            for ev in zc_res.events:
                key = (str(ev.zone_id), str(ev.animal_class))
                pred_pair_counts[key] = pred_pair_counts.get(key, 0) + 1

            all_keys = sorted(set(actual_pair_counts.keys()) | set(pred_pair_counts.keys()))
            duplicate_errors = 0
            missed_errors = 0
            breakdown: list[dict[str, Any]] = []
            for z_id, cls_name in all_keys:
                a_cnt = actual_pair_counts.get((z_id, cls_name), 0)
                p_cnt = pred_pair_counts.get((z_id, cls_name), 0)
                if p_cnt > a_cnt:
                    duplicate_errors += p_cnt - a_cnt
                elif a_cnt > p_cnt:
                    missed_errors += a_cnt - p_cnt
                breakdown.append(
                    {
                        "zone_id": z_id,
                        "class": cls_name,
                        "actual": a_cnt,
                        "predicted": p_cnt,
                        "diff": p_cnt - a_cnt,
                    }
                )

            zone_results.append(
                {
                    "video_id": vid_id,
                    "scenario": vid.get("scenario", ""),
                    "zones_config": vid["zones_config"],
                    "actual_appearances": actual_total,
                    "predicted_appearances": pred_total,
                    "count_error": pred_total - actual_total,
                    "abs_count_error": abs(pred_total - actual_total),
                    "duplicate_counting_errors": duplicate_errors,
                    "missed_appearances": missed_errors,
                    "processing_fps": round(zc_res.processing_fps, 2),
                    "breakdown": breakdown,
                    "predicted_events": [
                        {
                            "zone_id": e.zone_id,
                            "class": e.animal_class,
                            "track_id": e.track_id,
                            "frame": e.frame_number,
                            "timestamp": e.timestamp,
                            "confidence": round(e.confidence, 3),
                        }
                        for e in zc_res.events
                    ],
                }
            )

        # 3. High-density multi-dog stress video (FPS and detection stability)
        for svid in vgt.get("stress_videos", []):
            sv_id = svid["id"]
            spath = PROJECT_ROOT / svid["video_path"]
            sz_path = PROJECT_ROOT / svid["zones_config"]
            s_tr = vt.process_video(
                spath,
                output_video_path=tmp_root / f"{sv_id}_tracked.mp4",
                output_csv_path=tmp_root / f"{sv_id}_tracks.csv",
            )
            zm = AnimalZoneMonitor(zones_path=sz_path, save_to_db=False)
            zm.video_tracker = vt
            s_zc = zm.process_video(
                spath,
                output_video_path=tmp_root / f"{sv_id}_counted.mp4",
                output_csv_path=tmp_root / f"{sv_id}_zone_events.csv",
            )
            stress_results.append(
                {
                    "video_id": sv_id,
                    "scenario": svid.get("scenario", ""),
                    "processed_frames": s_tr.processed_frames,
                    "source_fps": round(s_tr.source_fps, 2),
                    "tracking_fps": round(s_tr.processing_fps, 2),
                    "zone_counting_fps": round(s_zc.processing_fps, 2),
                    "unique_track_ids": len(s_tr.unique_track_ids),
                    "zone_events_emitted": s_zc.total_appearances,
                    "counts_by_class": s_zc.counts_by_class,
                }
            )

    return {
        "evaluation_type": "Real-World Video & Zone Evaluation",
        "tracking_videos": tracking_results,
        "zone_counting_videos": zone_results,
        "stress_videos": stress_results,
    }


def evaluate_synthetic_zone_counting_suite() -> dict[str, Any]:
    """Verify deterministic ZoneCounter rules using controlled synthetic track sequences."""
    cfg = ZonesConfig(
        zones=[
            ZoneDefinition(
                zone_id="z_left",
                name="Left",
                polygon=[(0.0, 0.0), (0.45, 0.0), (0.45, 1.0), (0.0, 1.0)],
                normalized=True,
                color_bgr=(255, 0, 0),
            ),
            ZoneDefinition(
                zone_id="z_right",
                name="Right",
                polygon=[(0.55, 0.0), (1.0, 0.0), (1.0, 1.0), (0.55, 1.0)],
                normalized=True,
                color_bgr=(0, 255, 0),
            ),
        ],
        anchor="center",
        min_entry_frames=2,
        exit_grace_frames=5,
        iou_suppression_threshold=0.45,
    )

    def _run_frames(frame_specs: list[list[tuple[int, str, tuple[int, int, int, int]]]]) -> list[Any]:
        counter = ZoneCounter(cfg, frame_width=1000, frame_height=500)
        for f_idx, items in enumerate(frame_specs, start=1):
            dets = [
                TrackedDetection(
                    frame_number=f_idx,
                    timestamp=f"00:00:{f_idx:02d}.000",
                    animal_class=cls_name,
                    track_id=tid,
                    confidence=0.85,
                    bbox=bbox,
                )
                for tid, cls_name, bbox in items
            ]
            counter.update(f_idx, f"00:00:{f_idx:02d}.000", dets)
        return counter.events

    left_box = (100, 100, 300, 300)    # center (200, 200) -> inside z_left
    mid_box = (460, 100, 540, 300)     # center (500, 200) -> gap outside both zones
    right_box = (650, 100, 850, 300)   # center (750, 200) -> inside z_right

    scenarios: dict[str, dict[str, Any]] = {}

    # 1. Stay inside 20 frames -> counted once
    stay_ev = _run_frames([[(1, "dog", left_box)] for _ in range(20)])
    scenarios["stay_inside_counted_once"] = {"expected": 1, "actual": len(stay_ev), "passed": len(stay_ev) == 1}

    # 2. Brief <5-frame absence -> grace period prevents duplicate
    grace_seq = (
        [[(1, "cat", left_box)] for _ in range(4)]
        + [[(1, "cat", mid_box)] for _ in range(4)]
        + [[(1, "cat", left_box)] for _ in range(4)]
    )
    grace_ev = _run_frames(grace_seq)
    scenarios["brief_exit_grace_period"] = {"expected": 1, "actual": len(grace_ev), "passed": len(grace_ev) == 1}

    # 3. Genuine >=5-frame exit then re-entry -> counted twice
    reentry_seq = (
        [[(1, "cat", left_box)] for _ in range(4)]
        + [[(1, "cat", mid_box)] for _ in range(6)]
        + [[(1, "cat", left_box)] for _ in range(4)]
    )
    reentry_ev = _run_frames(reentry_seq)
    scenarios["sustained_exit_and_reentry"] = {"expected": 2, "actual": len(reentry_ev), "passed": len(reentry_ev) == 2}

    # 4. Track ID switch in same spot (IoU >= 0.45) -> suppressed
    id_switch_seq = [[(10, "cow", left_box)] for _ in range(4)] + [[(99, "cow", left_box)] for _ in range(4)]
    switch_ev = _run_frames(id_switch_seq)
    scenarios["track_id_switch_iou_suppression"] = {"expected": 1, "actual": len(switch_ev), "passed": len(switch_ev) == 1}

    # 5. Multi-zone transition
    cross_seq = (
        [[(5, "horse", left_box)] for _ in range(3)]
        + [[(5, "horse", mid_box)] for _ in range(6)]
        + [[(5, "horse", right_box)] for _ in range(3)]
    )
    cross_ev = _run_frames(cross_seq)
    scenarios["multi_zone_transition"] = {"expected": 2, "actual": len(cross_ev), "passed": len(cross_ev) == 2}

    return {
        "evaluation_type": "Synthetic Deterministic Logic Verification",
        "scenarios": scenarios,
        "all_passed": all(s["passed"] for s in scenarios.values()),
    }


def evaluate_database_and_analytics(tmp_dir: Path | None = None) -> dict[str, Any]:
    """Verify SQLite FK constraints, persistence, cleanup, and analytics exactness."""
    ctx = tempfile.TemporaryDirectory() if tmp_dir is None else None
    root = Path(ctx.name) if ctx is not None else Path(tmp_dir)

    try:
        db_file = root / "eval_db_analytics.db"
        db = AnimalMonitoringDB(db_path=db_file)

        # Build controlled multi-session dataset covering ALL 4 time-block boundaries
        zones = [
            ZoneDefinition("z_a", "Zone A", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)], True, (255, 0, 0)),
            ZoneDefinition("z_b", "Zone B", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)], True, (0, 255, 0)),
        ]
        # Session timestamps on boundaries:
        # S1: 05:59:59Z (Night) + ts_s=2.0 -> 06:00:01Z (Morning!)
        s1 = db.create_session("s1.mp4", duration_s=60.0, model_version="yolo26n.pt", recorded_at="2026-12-01T05:59:59Z")
        zmap1 = db.save_zones(s1, zones)
        db.save_events(
            s1,
            [
                {"ts_s": 0.0, "class": "dog", "track_id": 1, "zone_id": "z_a", "confidence": 0.90},   # 05:59:59 -> Night
                {"ts_s": 2.0, "class": "cat", "track_id": 2, "zone_id": "z_b", "confidence": 0.80},   # 06:00:01 -> Morning
            ],
            zone_id_map=zmap1,
        )
        # S2: 12:00:00Z (Afternoon) and 18:00:00Z offset (Evening)
        s2 = db.create_session("s2.mp4", duration_s=100.0, model_version="yolo26n.pt", recorded_at="2026-12-01T12:00:00Z")
        zmap2 = db.save_zones(s2, zones)
        ev_payload2 = [
            {"ts_s": 0.0, "class": "dog", "track_id": 3, "zone_id": "z_a", "confidence": 0.50},       # 12:00:00 -> Afternoon
            {"ts_s": 21600.0, "class": "cat", "track_id": 4, "zone_id": "z_a", "confidence": 0.70},   # 18:00:00 -> Evening
        ]
        inserted_first, skipped_first = db.save_events(s2, ev_payload2, zone_id_map=zmap2)
        inserted_dup, skipped_dup = db.save_events(s2, ev_payload2, zone_id_map=zmap2)

        # Foreign-key enforcement check using raw sqlite3
        fk_enforced = False
        raw_conn: sqlite3.Connection | None = None
        try:
            raw_conn = sqlite3.connect(str(db_file))
            raw_conn.execute("PRAGMA foreign_keys = ON;")
            raw_conn.execute(
                "INSERT INTO events (session_id, ts_s, class, track_id, zone_id, confidence) VALUES (?, ?, ?, ?, ?, ?)",
                (9999, 1.0, "dog", 1, 9999, 0.9),
            )
            raw_conn.commit()
        except sqlite3.IntegrityError:
            fk_enforced = True
        finally:
            if raw_conn is not None:
                raw_conn.close()

        # Persistence across DB re-instantiation
        db_reopened = AnimalMonitoringDB(db_path=db_file)
        sessions_df = db_reopened.get_sessions()
        events_df = db_reopened.get_events()

        # Analytics verification
        svc = AnimalActivityAnalytics(db_path=db_file)
        loaded_sessions, loaded_zones, loaded_events = svc.load_data()
        tot = total_appearances(loaded_events)
        by_cls = appearances_by_class(loaded_events, include_zero_classes=True)
        freq = most_frequent_animal(loaded_events)
        tblocks = activity_by_time_block(loaded_events)
        by_zone = appearances_by_zone(loaded_events, zones_df=loaded_zones)
        comp = compare_sessions(loaded_sessions, loaded_events)

        block_map = {row["time_block"]: int(row["count"]) for _, row in tblocks.iterrows()}
        zone_map = {row["zone_name"]: int(row["count"]) for _, row in by_zone.iterrows()}

        # Connection cleanup check: unlink DB file immediately
        del svc, db, db_reopened
        db_file.unlink()
        cleanup_verified = not db_file.exists()

        checks = {
            "duplicate_events_ignored": (
                inserted_first == 2
                and skipped_first == 0
                and inserted_dup == 0
                and skipped_dup == 2
            ),
            "foreign_keys_enforced": fk_enforced,
            "persistence_verified": (len(sessions_df) == 2 and len(events_df) == 4),
            "total_appearances_exact": (tot == 4),
            "tie_handling_exact": (
                len(freq["tied_classes"]) == 2 and set(freq["tied_classes"]) == {"cat", "dog"}
            ),
            "time_block_boundaries_exact": (
                block_map == {"Morning": 1, "Afternoon": 1, "Evening": 1, "Night": 1}
            ),
            "zone_summary_exact": (zone_map.get("Zone A") == 3 and zone_map.get("Zone B") == 1),
            "session_comparison_exact": (
                len(comp) == 2 and int(comp["total_appearances"].sum()) == 4
            ),
            "windows_file_cleanup_zero_leak": cleanup_verified,
        }

        return {
            "evaluation_type": "Isolated SQLite & Analytics Verification",
            "checks": checks,
            "all_passed": all(checks.values()),
            "class_counts": by_cls.to_dict(orient="records"),
            "time_blocks": block_map,
        }
    finally:
        if ctx is not None:
            ctx.cleanup()


def _build_synthetic_series_db(
    db_path: Path,
    counts: list[int],
    *,
    duration_s: float = 60.0,
) -> AnimalMonitoringDB:
    """Populate an isolated temp DB with deterministic chronological 60s sessions."""
    db = AnimalMonitoringDB(db_path=db_path)
    zones = [ZoneDefinition("zone_a", "Zone A", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], True, (0, 255, 0))]
    for idx, cnt in enumerate(counts, start=1):
        sid = db.create_session(
            source_file=f"wf_{idx:02d}.mp4",
            duration_s=duration_s,
            model_version="yolo26n.pt",
            recorded_at=f"2026-12-{idx:02d}T10:00:00Z",
        )
        zmap = db.save_zones(sid, zones)
        if cnt > 0:
            payload = [
                {
                    "ts_s": float(i + 1),
                    "class": "dog",
                    "track_id": i + 1,
                    "zone_id": "zone_a",
                    "confidence": 0.85,
                }
                for i in range(cnt)
            ]
            db.save_events(sid, payload, zone_id_map=zmap)
    return db


def evaluate_predictive_walk_forward(min_train: int = 6) -> dict[str, Any]:
    """Evaluate Phase 7 forecasting with strict chronological walk-forward validation.

    Trains only on ``sessions[:t]`` and predicts ``sessions[t]`` (zero leakage),
    comparing ``forecast_activity`` against a naive last-value baseline and
    expanding historical mean baseline using MAE and RMSE.
    """
    patterns: dict[str, list[int]] = {
        "increasing": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        "decreasing": [14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3],
        "stable": [6, 6, 7, 5, 6, 6, 7, 5, 6, 6, 7, 5],
        "irregular": [3, 9, 2, 11, 4, 8, 3, 12, 5, 7, 2, 10],
    }

    pattern_metrics: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for name, series in patterns.items():
            db = _build_synthetic_series_db(tmp_root / f"{name}.db", series)
            sessions_df = db.get_sessions()
            events_df = db.get_events()

            errs_model: list[float] = []
            errs_naive_last: list[float] = []
            errs_naive_mean: list[float] = []
            folds: list[dict[str, float]] = []

            for split_idx in range(min_train, len(series)):
                train_sessions = sessions_df.iloc[:split_idx].copy()
                allowed_ids = set(train_sessions["id"].astype(int).tolist())
                train_events = events_df[events_df["session_id"].isin(allowed_ids)].copy()

                fc = forecast_activity(train_sessions, train_events, granularity="session", horizon=1)
                if not fc.is_sufficient:
                    continue
                fut = fc.series_df[fc.series_df["series_type"] == "Estimated Forecast"]
                pred = float(fut.iloc[0]["value"])
                actual = float(series[split_idx])
                naive_last = float(series[split_idx - 1])
                naive_mean = float(np.mean(series[:split_idx]))

                errs_model.append(actual - pred)
                errs_naive_last.append(actual - naive_last)
                errs_naive_mean.append(actual - naive_mean)
                folds.append(
                    {
                        "step": float(split_idx + 1),
                        "actual": actual,
                        "predicted": round(pred, 3),
                        "naive_last": naive_last,
                    }
                )

            m_arr = np.array(errs_model, dtype=float)
            l_arr = np.array(errs_naive_last, dtype=float)
            mn_arr = np.array(errs_naive_mean, dtype=float)
            model_mae = round(float(np.mean(np.abs(m_arr))), 4)
            model_rmse = round(float(np.sqrt(np.mean(m_arr ** 2))), 4)
            naive_last_mae = round(float(np.mean(np.abs(l_arr))), 4)
            naive_last_rmse = round(float(np.sqrt(np.mean(l_arr ** 2))), 4)
            naive_mean_mae = round(float(np.mean(np.abs(mn_arr))), 4)
            naive_mean_rmse = round(float(np.sqrt(np.mean(mn_arr ** 2))), 4)

            pattern_metrics.append(
                {
                    "pattern": name,
                    "folds": len(folds),
                    "model_mae": model_mae,
                    "model_rmse": model_rmse,
                    "naive_last_mae": naive_last_mae,
                    "naive_last_rmse": naive_last_rmse,
                    "naive_mean_mae": naive_mean_mae,
                    "naive_mean_rmse": naive_mean_rmse,
                    "beats_naive_mean_mae": model_mae <= naive_mean_mae,
                    "sample_folds": folds[-3:],
                }
            )

    return {
        "evaluation_type": "Chronological Walk-Forward Backtest (Synthetic Regimes)",
        "min_train_sessions": min_train,
        "patterns": pattern_metrics,
    }


def evaluate_small_sample_zscore() -> dict[str, Any]:
    """Empirically verify Z-score anomaly behavior across sample sizes n = 4, 5, 6, 8, 12."""
    sample_sizes = [4, 5, 6, 8, 12]
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for n in sample_sizes:
            # All baseline values = 2 except final spike = 20 -> produces MAD = 0 edge case too
            counts = [2] * (n - 1) + [20]
            db = _build_synthetic_series_db(tmp_root / f"z_{n}.db", counts)
            s_df = db.get_sessions()
            e_df = db.get_events()

            anom = detect_anomalies(s_df, e_df, granularity="session", z_threshold=2.0)
            theoretical_max_z = round((n - 1) / math.sqrt(n), 4)
            arr = np.array(counts, dtype=float)
            raw_z_spike = round(float((arr[-1] - np.mean(arr)) / np.std(arr, ddof=1)), 4)

            results.append(
                {
                    "n": n,
                    "samuelson_max_z": theoretical_max_z,
                    "raw_sample_z_of_spike": raw_z_spike,
                    "is_sufficient": anom.is_sufficient,
                    "reliability_label": anom.reliability_label,
                    "baseline_mad": anom.baseline_mad,
                    "flagged_count": len(anom.anomalies_df),
                    "reason": anom.reason,
                }
            )

    return {
        "evaluation_type": "Small-Sample Z-Score & MAD=0 Behavior",
        "z_threshold": 2.0,
        "min_observations_required": MIN_OBSERVATIONS_FOR_ANOMALY,
        "experimental_cutoff": EXPERIMENTAL_OBSERVATION_CUTOFF,
        "cases": results,
    }


def run_full_evaluation(
    *,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Execute the complete Phase 8 evaluation suite across Phases 1-7."""
    report: dict[str, Any] = {
        "image_detection": evaluate_image_detection(),
        "video_and_zones": evaluate_video_tracking_and_zones(),
        "synthetic_zone_counting": evaluate_synthetic_zone_counting_suite(),
        "database_and_analytics": evaluate_database_and_analytics(),
        "predictive_walk_forward": evaluate_predictive_walk_forward(),
        "small_sample_zscore": evaluate_small_sample_zscore(),
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    """CLI entrypoint for Phase 8 testing and evaluation."""
    parser = argparse.ArgumentParser(description="Run Phase 8 quantitative evaluation across Phases 1-7.")
    parser.add_argument(
        "--out-json",
        default=str(PROJECT_ROOT / "data" / "evaluation" / "phase8_results.json"),
        help="Path to save structured JSON evaluation results.",
    )
    args = parser.parse_args()

    res = run_full_evaluation(output_json=Path(args.out_json))
    img_def = res["image_detection"]["default_threshold_results"]
    print("=" * 72)
    print("PHASE 8 QUANTITATIVE EVALUATION SUMMARY")
    print("=" * 72)
    print(
        f"Images (conf={img_def['confidence_threshold']}): "
        f"Micro P={img_def['micro_precision']:.4f} R={img_def['micro_recall']:.4f} "
        f"F1={img_def['micro_f1']:.4f} | Neg FPs={img_def['negative_image_fps']}"
    )
    print("\nVideo Tracking (Keyframe MOTA/IDF1) & Zone Counting:")
    for tv, zv in zip(res["video_and_zones"]["tracking_videos"], res["video_and_zones"]["zone_counting_videos"]):
        sm = tv["standard_metrics"]
        print(
            f"  - {tv['video_id']}: TrackFPS={tv['processing_fps']} | MOTA={sm['mota']} "
            f"IDF1={sm['idf1']} IDSW={sm['id_switches']} | "
            f"Zone Actual={zv['actual_appearances']} Pred={zv['predicted_appearances']}"
        )
    print(f"\nSynthetic Zone Logic : {res['synthetic_zone_counting']['all_passed']}")
    print(f"DB & Analytics Checks: {res['database_and_analytics']['all_passed']}")
    print(f"Saved JSON results to: {args.out_json}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 8 tests for real-world evaluation metrics, ground truth, and statistical validation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from src.config_loader import PROJECT_ROOT
from src.evaluation import (
    DEFAULT_IMAGE_GT_PATH,
    DEFAULT_VIDEO_GT_PATH,
    TARGET_CLASSES,
    compute_iou,
    evaluate_database_and_analytics,
    evaluate_image_detection,
    evaluate_predictive_walk_forward,
    evaluate_small_sample_zscore,
    evaluate_synthetic_zone_counting_suite,
    evaluate_tracking_on_keyframes,
    evaluate_video_tracking_and_zones,
    maximum_bipartite_match,
)

MEDIA_SOURCES_PATH = PROJECT_ROOT / "data" / "evaluation" / "MEDIA_SOURCES.md"
PROD_DB_PATH = PROJECT_ROOT / "data" / "animal_monitoring.db"


def test_evaluation_media_sources_and_ground_truth_valid() -> None:
    """Verify open-license attribution, media readability, and ground-truth bounds."""
    assert MEDIA_SOURCES_PATH.exists()
    sources_text = MEDIA_SOURCES_PATH.read_text(encoding="utf-8")
    for required_file in (
        "cows_eval.jpg",
        "cat_laser_reentry.mp4",
        "two_cats_crossing.mp4",
        "tokyo_dogs_multi.mp4",
    ):
        assert required_file in sources_text

    # Image ground truth checks
    img_gt = json.loads(DEFAULT_IMAGE_GT_PATH.read_text(encoding="utf-8"))
    assert len(img_gt["images"]) == 6
    for entry in img_gt["images"]:
        img_path = PROJECT_ROOT / entry["image_path"]
        assert img_path.exists(), f"Missing evaluation image: {img_path}"
        img = cv2.imread(str(img_path))
        assert img is not None, f"Unreadable evaluation image: {img_path}"
        h, w = img.shape[:2]
        assert w == entry["width"] and h == entry["height"]
        for ann in entry["annotations"]:
            assert ann["class"] in TARGET_CLASSES
            x1, y1, x2, y2 = ann["bbox"]
            assert 0 <= x1 < x2 <= w
            assert 0 <= y1 < y2 <= h

    # Video ground truth & stress video checks
    vid_gt = json.loads(DEFAULT_VIDEO_GT_PATH.read_text(encoding="utf-8"))
    assert len(vid_gt["videos"]) == 4
    assert len(vid_gt.get("stress_videos", [])) == 1
    for vid in vid_gt["videos"] + vid_gt.get("stress_videos", []):
        vpath = PROJECT_ROOT / vid["video_path"]
        zpath = PROJECT_ROOT / vid["zones_config"]
        assert vpath.exists(), f"Missing evaluation video: {vpath}"
        assert zpath.exists(), f"Missing zone config: {zpath}"
        cap = cv2.VideoCapture(str(vpath))
        assert cap.isOpened(), f"Unreadable evaluation video: {vpath}"
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert w == vid["width"] and h == vid["height"]

        for kf_str, boxes in vid.get("keyframes", {}).items():
            kf_idx = int(kf_str)
            assert 0 <= kf_idx < vid["total_frames"]
            for ann in boxes:
                assert ann["class"] in TARGET_CLASSES
                x1, y1, x2, y2 = ann["bbox"]
                assert 0 <= x1 < x2 <= w
                assert 0 <= y1 < y2 <= h


def test_iou_matching_and_tracking_metrics_exactness() -> None:
    """Verify IoU, 1-to-1 Hungarian matching, MOTA, IDF1, and IDSW calculations."""
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    assert compute_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1.0 / 3.0)

    gt = [
        {"class": "cat", "bbox": [0, 0, 100, 100]},
        {"class": "dog", "bbox": [200, 0, 300, 100]},
    ]
    pred = [
        {"class": "dog", "bbox": [0, 0, 100, 100]},    # wrong class -> must not match cat
        {"class": "dog", "bbox": [205, 5, 295, 95]},   # matches dog
    ]
    matches, un_gt, un_pred = maximum_bipartite_match(gt, pred, iou_threshold=0.50, require_same_class=True)
    assert len(matches) == 1
    assert matches[0][0] == 1 and matches[0][1] == 1
    assert un_gt == [0]
    assert un_pred == [0]

    # Keyframe tracking metrics: 1 GT object across 3 keyframes, 1 ID switch on frame index 2 (1-based frame 3)
    kf_gt = {
        0: [{"gt_id": 1, "class": "cat", "bbox": [10, 10, 110, 110]}],
        1: [{"gt_id": 1, "class": "cat", "bbox": [10, 10, 110, 110]}],
        2: [{"gt_id": 1, "class": "cat", "bbox": [10, 10, 110, 110]}],
    }
    pred_by_frame = {
        1: [{"class": "cat", "track_id": 7, "bbox": [10, 10, 110, 110]}],
        2: [{"class": "cat", "track_id": 7, "bbox": [10, 10, 110, 110]}],
        3: [{"class": "cat", "track_id": 8, "bbox": [10, 10, 110, 110]}],
    }
    m = evaluate_tracking_on_keyframes(kf_gt, pred_by_frame, iou_threshold=0.50, frame_offset=1)
    sm = m["standard_metrics"]
    assert sm["total_gt_objects"] == 3
    assert sm["tp"] == 3
    assert sm["fp"] == 0
    assert sm["fn_missed"] == 0
    assert sm["id_switches"] == 1
    assert sm["mota"] == pytest.approx(round(1.0 - 1.0 / 3.0, 4))
    assert sm["idf1"] == pytest.approx(round((2 * 2) / 6.0, 4))
    assert m["custom_metrics"]["track_id_consistency_pct"] == pytest.approx(66.67)


def test_real_image_detection_evaluation_and_prod_db_untouched() -> None:
    """Run real YOLO26n image evaluation at default threshold without altering prod DB."""
    prod_stat_before = PROD_DB_PATH.stat()

    res = evaluate_image_detection(thresholds=(0.35,))
    assert res["image_count"] == 6
    default = res["default_threshold_results"]
    assert default["confidence_threshold"] == pytest.approx(0.35)
    assert 0.0 <= default["micro_precision"] <= 1.0
    assert 0.0 <= default["micro_recall"] <= 1.0
    assert 0.0 <= default["micro_f1"] <= 1.0
    assert default["tp"] > 0
    assert default["negative_image_fps"] == 0

    prod_stat_after = PROD_DB_PATH.stat()
    assert prod_stat_after.st_mtime_ns == prod_stat_before.st_mtime_ns
    assert prod_stat_after.st_size == prod_stat_before.st_size


def test_real_video_tracking_and_zone_evaluation_subset(tmp_path: Path) -> None:
    """Verify end-to-end video tracking and zone evaluation on fast sample & negative clips."""
    prod_stat_before = PROD_DB_PATH.stat()

    full_vgt = json.loads(DEFAULT_VIDEO_GT_PATH.read_text(encoding="utf-8"))
    subset = {
        "videos": [
            v for v in full_vgt["videos"] if v["id"] in {"multi_animals_sample", "no_animals_sample"}
        ],
        "stress_videos": [],
    }
    subset_path = tmp_path / "subset_video_gt.json"
    subset_path.write_text(json.dumps(subset), encoding="utf-8")

    out = evaluate_video_tracking_and_zones(video_gt_path=subset_path)
    assert len(out["tracking_videos"]) == 2
    assert len(out["zone_counting_videos"]) == 2

    neg_zone = next(z for z in out["zone_counting_videos"] if z["video_id"] == "no_animals_sample")
    assert neg_zone["actual_appearances"] == 0
    assert neg_zone["predicted_appearances"] == 0

    multi_track = next(t for t in out["tracking_videos"] if t["video_id"] == "multi_animals_sample")
    assert multi_track["processed_frames"] == 45
    assert multi_track["standard_metrics"]["mota"] is not None
    assert multi_track["standard_metrics"]["idf1"] is not None

    prod_stat_after = PROD_DB_PATH.stat()
    assert prod_stat_after.st_mtime_ns == prod_stat_before.st_mtime_ns
    assert prod_stat_after.st_size == prod_stat_before.st_size


def test_deterministic_zone_db_analytics_and_predictive_evaluations(tmp_path: Path) -> None:
    """Verify synthetic zone rules, isolated SQLite/analytics checks, walk-forward, and Option A Z-score."""
    synth = evaluate_synthetic_zone_counting_suite()
    assert synth["all_passed"] is True

    db_eval = evaluate_database_and_analytics(tmp_dir=tmp_path)
    assert db_eval["all_passed"] is True
    assert all(db_eval["checks"].values())

    wf = evaluate_predictive_walk_forward(min_train=6)
    assert len(wf["patterns"]) == 4
    for pat in wf["patterns"]:
        assert pat["folds"] == 6
        assert pat["model_mae"] >= 0.0
        assert pat["model_rmse"] >= pat["model_mae"]

    zs = evaluate_small_sample_zscore()
    assert zs["min_observations_required"] == 6
    by_n = {case["n"]: case for case in zs["cases"]}
    assert by_n[4]["is_sufficient"] is False and by_n[4]["flagged_count"] == 0
    assert by_n[5]["is_sufficient"] is False and by_n[5]["flagged_count"] == 0
    assert by_n[6]["is_sufficient"] is True and by_n[6]["flagged_count"] == 1
    assert by_n[8]["is_sufficient"] is True and by_n[8]["flagged_count"] == 1
    assert by_n[12]["is_sufficient"] is True and by_n[12]["flagged_count"] == 1

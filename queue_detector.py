"""
queue_detector.py - Core engine for SmartCanteen Queue Monitor
Handles: YOLO inference → centroid tracking → per-queue counting.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

import config
from utils import (
    bbox_foot_point,
    draw_hud,
    draw_person_box,
    draw_queue_region,
    point_in_polygon,
    QueueLogger,
)


# ─── Centroid Tracker ─────────────────────────────────────────────────────────

class CentroidTracker:
    """
    Lightweight centroid-based tracker.
    Assigns persistent IDs to detected objects across frames by matching
    the nearest centroid from the previous frame.
    """

    def __init__(self, max_distance: int = config.MAX_TRACK_DISTANCE,
                 max_missing: int = config.MAX_FRAMES_MISSING):
        self.next_id    = 0
        self.objects: OrderedDict[int, np.ndarray] = OrderedDict()   # id → centroid
        self.missing:  Dict[int, int]               = {}              # id → frames unseen
        self.max_dist  = max_distance
        self.max_miss  = max_missing

    # ------------------------------------------------------------------
    def update(self, detections: List[Tuple[int, int, int, int]]) \
            -> Dict[int, Tuple[int, int, int, int]]:
        """
        Update tracker with new detections.

        Args:
            detections: list of (x1, y1, x2, y2) bounding boxes.

        Returns:
            Dict mapping track_id → (x1, y1, x2, y2).
        """
        if not detections:
            # Mark all existing as missing
            for tid in list(self.objects):
                self.missing[tid] = self.missing.get(tid, 0) + 1
                if self.missing[tid] > self.max_miss:
                    del self.objects[tid]
                    del self.missing[tid]
            return {}

        # Compute centroids for current detections
        input_centroids = np.array(
            [((x1 + x2) // 2, (y1 + y2) // 2) for x1, y1, x2, y2 in detections],
            dtype=np.float32,
        )

        if not self.objects:
            for c in input_centroids:
                self._register(c)
        else:
            existing_ids = list(self.objects.keys())
            existing_cents = np.array(list(self.objects.values()), dtype=np.float32)

            # Distance matrix (existing × new)
            D = np.linalg.norm(existing_cents[:, None] - input_centroids[None], axis=2)
            # Greedy assignment: sort by min distance
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for r, c in zip(rows, cols):
                if r in used_rows or c in used_cols:
                    continue
                if D[r, c] > self.max_dist:
                    continue
                tid = existing_ids[r]
                self.objects[tid] = input_centroids[c]
                self.missing[tid] = 0
                used_rows.add(r)
                used_cols.add(c)

            # Register unmatched detections as new tracks
            for c in set(range(len(input_centroids))) - used_cols:
                self._register(input_centroids[c])

            # Increment missing counter for unmatched existing tracks
            for r in set(range(len(existing_ids))) - used_rows:
                tid = existing_ids[r]
                self.missing[tid] = self.missing.get(tid, 0) + 1
                if self.missing[tid] > self.max_miss:
                    del self.objects[tid]
                    self.missing.pop(tid, None)

        # Build return dict: id → bbox (matched by centroid proximity)
        result: Dict[int, Tuple[int, int, int, int]] = {}
        for tid, cent in self.objects.items():
            # Find detection whose centroid is closest to the tracked centroid
            dists = np.linalg.norm(input_centroids - cent, axis=1)
            best  = int(dists.argmin())
            if dists[best] <= self.max_dist:
                result[tid] = detections[best]
        return result

    def _register(self, centroid: np.ndarray):
        self.objects[self.next_id] = centroid
        self.missing[self.next_id] = 0
        self.next_id += 1


# ─── Queue Detector Engine ────────────────────────────────────────────────────

class QueueDetector:
    """
    Main detection pipeline:
      1. Run YOLOv8 on each frame.
      2. Track persons with CentroidTracker.
      3. Check each track's foot-point against queue polygons.
      4. Annotate frame and return counts.
    """

    def __init__(self):
        print(f"[INFO] Loading YOLO model: {config.MODEL_PATH}")
        self.model   = YOLO(config.MODEL_PATH)
        self.tracker = CentroidTracker()
        self.logger  = QueueLogger()

        # Pre-build polygon arrays for speed
        self.polygons = [
            np.array(q["points"], dtype=np.int32)
            for q in config.QUEUES
        ]

        # FPS tracking
        self._fps_deque: List[float] = []
        self._prev_time = time.time()

    # ------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray) \
            -> Tuple[np.ndarray, List[int], int]:
        """
        Run full pipeline on a single BGR frame.

        Returns:
            annotated_frame : Frame with all overlays.
            queue_counts    : Person count per queue (same order as config.QUEUES).
            total_count     : Total unique persons detected on frame.
        """
        # ── 1. YOLO inference ──────────────────────────────────────────
        results = self.model(
            frame,
            conf=config.CONFIDENCE_THRESHOLD,
            iou=config.IOU_THRESHOLD,
            classes=[config.PERSON_CLASS_ID],
            verbose=False,
            device=config.DEVICE,
        )[0]

        detections: List[Tuple[int, int, int, int]] = []
        confidences: Dict[int, float] = {}   # bbox_index → confidence

        for i, box in enumerate(results.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append((x1, y1, x2, y2))
            confidences[i] = float(box.conf[0])

        # ── 2. Update tracker ──────────────────────────────────────────
        tracked = self.tracker.update(detections)   # {tid: (x1,y1,x2,y2)}

        # ── 3. Per-queue counting ──────────────────────────────────────
        queue_counts = [0] * len(config.QUEUES)

        for tid, (x1, y1, x2, y2) in tracked.items():
            foot_x, foot_y = bbox_foot_point(x1, y1, x2, y2)
            for qi, poly in enumerate(self.polygons):
                if point_in_polygon(foot_x, foot_y, poly):
                    queue_counts[qi] += 1
                    break   # count each person in at most one queue

        total_count = len(tracked)

        # ── 4. Draw queue regions ──────────────────────────────────────
        for qi, (queue, count) in enumerate(zip(config.QUEUES, queue_counts)):
            draw_queue_region(frame, queue, count)

        # ── 5. Draw bounding boxes ─────────────────────────────────────
        for idx, (tid, (x1, y1, x2, y2)) in enumerate(tracked.items()):
            conf = confidences.get(idx, 0.0)
            draw_person_box(frame, x1, y1, x2, y2, tid, conf)

        # ── 6. HUD overlay ─────────────────────────────────────────────
        fps = self._calc_fps()
        draw_hud(frame, fps, total_count, queue_counts)

        # ── 7. Logging ─────────────────────────────────────────────────
        self.logger.log(total_count, queue_counts)

        return frame, queue_counts, total_count

    # ------------------------------------------------------------------
    def _calc_fps(self) -> float:
        """Return a smoothed FPS estimate."""
        now  = time.time()
        self._fps_deque.append(1.0 / max(now - self._prev_time, 1e-6))
        self._prev_time = now
        if len(self._fps_deque) > 30:
            self._fps_deque.pop(0)
        return float(np.mean(self._fps_deque))

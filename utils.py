"""
utils.py - Helper utilities for SmartCanteen Queue Monitor
Covers: drawing, logging, wait-time estimation, colour alerts.
"""

import csv
import os
import time
from datetime import datetime
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np

import config


# ─── Drawing Helpers ──────────────────────────────────────────────────────────

def draw_queue_region(frame: np.ndarray, queue: Dict, count: int) -> np.ndarray:
    """
    Draw a semi-transparent filled polygon for a queue ROI and overlay stats.

    Args:
        frame : BGR frame to draw on (modified in-place).
        queue : Queue config dict (name, color, points).
        count : Current person count inside the region.

    Returns:
        Annotated frame.
    """
    pts = np.array(queue["points"], dtype=np.int32)
    color = queue["color"]
    alert_color = get_alert_color(count)

    # Semi-transparent fill
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], alert_color)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # Polygon border
    cv2.polylines(frame, [pts], isClosed=True, color=alert_color, thickness=2)

    # Label background + text
    label = f"{queue['name']}: {count} {'person' if count == 1 else 'people'}"
    wait  = estimate_wait_time(count)
    sub   = f"~{wait}s wait"

    cx, cy = centroid_of_poly(pts)
    draw_label_box(frame, label, (cx, cy - 14), alert_color)
    draw_label_box(frame, sub,   (cx, cy + 14), (40, 40, 40))

    return frame


def draw_label_box(frame: np.ndarray, text: str, pos: Tuple[int, int],
                   bg_color: Tuple[int, int, int], font_scale: float = 0.55,
                   thickness: int = 1) -> None:
    """Draw a filled rectangle behind text for readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = int(pos[0] - tw // 2), int(pos[1])
    cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2),
                  bg_color, cv2.FILLED)
    # Pick contrasting text colour
    lum = 0.299 * bg_color[2] + 0.587 * bg_color[1] + 0.114 * bg_color[0]
    txt_color = (0, 0, 0) if lum > 128 else (255, 255, 255)
    cv2.putText(frame, text, (x, y), font, font_scale, txt_color, thickness,
                cv2.LINE_AA)


def draw_person_box(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                    track_id: int, conf: float) -> None:
    """Draw a bounding box and tracker ID for a detected person."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
    label = f"#{track_id} {conf:.0%}"
    cv2.putText(frame, label, (x1, max(y1 - 6, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, fps: float, total: int,
             queue_counts: List[int]) -> np.ndarray:
    """
    Draw the heads-up display (FPS, total count, overall alert) in the top bar.
    """
    h, w = frame.shape[:2]
    bar_h = 44
    cv2.rectangle(frame, (0, 0), (w, bar_h), (20, 20, 20), cv2.FILLED)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2, cv2.LINE_AA)

    total_txt = f"Total in canteen: {total}"
    cv2.putText(frame, total_txt, (w // 2 - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    ts = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, ts, (w - 110, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1, cv2.LINE_AA)

    # Canteen-full alert
    if total > config.TOTAL_CAPACITY_ALERT:
        cv2.putText(frame, "⚠ CANTEEN FULL", (w // 2 - 100, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)

    return frame


# ─── Geometry Helpers ─────────────────────────────────────────────────────────

def point_in_polygon(px: int, py: int, polygon: np.ndarray) -> bool:
    """Return True if point (px, py) lies inside the given polygon."""
    result = cv2.pointPolygonTest(polygon, (float(px), float(py)), measureDist=False)
    return result >= 0


def centroid_of_poly(pts: np.ndarray) -> Tuple[int, int]:
    """Return the integer centroid of a polygon."""
    M = cv2.moments(pts)
    if M["m00"] == 0:
        return int(pts[:, 0].mean()), int(pts[:, 1].mean())
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return cx, cy


def bbox_foot_point(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int]:
    """Return the bottom-centre point of a bounding box (foot of person)."""
    return (x1 + x2) // 2, y2


# ─── Alert & Wait-Time ────────────────────────────────────────────────────────

def get_alert_color(count: int) -> Tuple[int, int, int]:
    """Map count to BGR alert colour (green / yellow / red)."""
    if count <= config.QUEUE_ALERT_LOW:
        return (0, 200, 80)        # Green
    elif count <= config.QUEUE_ALERT_MEDIUM:
        return (0, 200, 220)       # Yellow (BGR)
    else:
        return (0, 60, 220)        # Red


def get_status_label(count: int) -> str:
    """Human-readable queue status string."""
    if count <= config.QUEUE_ALERT_LOW:
        return "🟢 Short"
    elif count <= config.QUEUE_ALERT_MEDIUM:
        return "🟡 Medium"
    else:
        return "🔴 Long – Alert!"


def estimate_wait_time(count: int) -> int:
    """Estimate wait time in seconds based on queue length."""
    return count * config.AVG_SERVICE_TIME_SECONDS


# ─── CSV Logging ──────────────────────────────────────────────────────────────

class QueueLogger:
    """Periodically write queue counts to a CSV file."""

    def __init__(self):
        os.makedirs(config.LOG_DIR, exist_ok=True)
        self.filepath = os.path.join(config.LOG_DIR, config.LOG_FILENAME)
        self._last_log = time.time()
        self._init_csv()

    def _init_csv(self):
        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", newline="") as f:
                headers = ["timestamp", "total"] + \
                          [f"queue_{i+1}" for i in range(len(config.QUEUES))]
                csv.writer(f).writerow(headers)

    def log(self, total: int, queue_counts: List[int]):
        """Write a row if LOG_INTERVAL_SECONDS have elapsed."""
        now = time.time()
        if now - self._last_log >= config.LOG_INTERVAL_SECONDS:
            with open(self.filepath, "a", newline="") as f:
                row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                       total] + queue_counts
                csv.writer(f).writerow(row)
            self._last_log = now

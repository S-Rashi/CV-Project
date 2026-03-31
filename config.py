"""
config.py - Central configuration for SmartCanteen Queue Monitor
Modify ROI points, thresholds, and model settings here.
"""

# ─── Model Settings ───────────────────────────────────────────────────────────
MODEL_PATH = "yolov8n.pt"          # Lightweight model; swap to yolov8s.pt for accuracy
CONFIDENCE_THRESHOLD = 0.45        # Minimum detection confidence (0–1)
IOU_THRESHOLD = 0.45               # NMS IoU threshold
PERSON_CLASS_ID = 0                # COCO class ID for 'person'
DEVICE = "cpu"                     # 'cpu' or '0' for GPU (CUDA)

# ─── Video Source ─────────────────────────────────────────────────────────────
# 0 = default webcam | "path/to/video.mp4" | "rtsp://..." for IP cam
VIDEO_SOURCE = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# ─── Queue Region Definitions ─────────────────────────────────────────────────
# Each queue is a dict with:
#   name  : display label
#   color : BGR tuple for drawing
#   points: list of (x, y) polygon vertices defining the ROI
#
# These defaults assume a 1280x720 frame.
# Adjust coordinates to match your actual camera view.

QUEUES = [
    {
        "name": "Queue 1 (Veg Counter)",
        "color": (0, 200, 80),       # Green
        "points": [
            (50,  200),
            (380, 200),
            (380, 680),
            (50,  680),
        ],
    },
    {
        "name": "Queue 2 (Non-Veg Counter)",
        "color": (0, 120, 255),      # Orange
        "points": [
            (420, 200),
            (750, 200),
            (750, 680),
            (420, 680),
        ],
    },
    {
        "name": "Queue 3 (Beverages)",
        "color": (200, 0, 200),      # Purple
        "points": [
            (790,  200),
            (1100, 200),
            (1100, 680),
            (790,  680),
        ],
    },
]

# ─── Crowd & Alert Thresholds ─────────────────────────────────────────────────
QUEUE_ALERT_LOW    = 5    # ≤ this → Green  (short queue)
QUEUE_ALERT_MEDIUM = 10   # ≤ this → Yellow (medium queue)
# > QUEUE_ALERT_MEDIUM    → Red    (long queue / alert)

TOTAL_CAPACITY_ALERT = 50  # Trigger canteen-full alert

# ─── Wait-Time Estimation ─────────────────────────────────────────────────────
AVG_SERVICE_TIME_SECONDS = 20   # Average seconds served per person

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_INTERVAL_SECONDS = 30       # Write to CSV every N seconds
LOG_DIR = "logs"
LOG_FILENAME = "queue_log.csv"

# ─── Tracking ─────────────────────────────────────────────────────────────────
# Simple centroid tracker: max distance (px) to associate detections across frames
MAX_TRACK_DISTANCE = 80
MAX_FRAMES_MISSING = 15         # Frames before a track is dropped

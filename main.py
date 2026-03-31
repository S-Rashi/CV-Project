"""
main.py - SmartCanteen Queue Monitor (OpenCV window mode)
Run: python main.py [--source 0] [--source path/to/video.mp4]

Press 'q' to quit, 's' to save a screenshot.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

import config
from queue_detector import QueueDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SmartCanteen Queue Monitor – OpenCV window mode"
    )
    parser.add_argument(
        "--source",
        default=str(config.VIDEO_SOURCE),
        help="Video source: 0 (webcam), path to video file, or RTSP URL",
    )
    parser.add_argument(
        "--width",  type=int, default=config.FRAME_WIDTH,  help="Frame width"
    )
    parser.add_argument(
        "--height", type=int, default=config.FRAME_HEIGHT, help="Frame height"
    )
    return parser.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    """Open a VideoCapture from webcam index, file path, or RTSP URL."""
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        sys.exit(1)
    return cap


def main():
    args   = parse_args()
    cap    = open_source(args.source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    detector = QueueDetector()

    print("[INFO] Starting… Press 'q' to quit, 's' to save screenshot.")
    screenshot_dir = Path("screenshots")
    screenshot_dir.mkdir(exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream or frame read error.")
            break

        annotated, queue_counts, total = detector.process_frame(frame)

        # Console summary every 5 seconds (non-blocking, rough)
        for qi, (q, cnt) in enumerate(zip(config.QUEUES, queue_counts)):
            pass  # Detailed stats visible on-screen; suppress console spam

        cv2.imshow("SmartCanteen Queue Monitor", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("[INFO] Quit requested.")
            break
        elif key == ord("s"):
            fname = screenshot_dir / f"snap_{int(time.time())}.jpg"
            cv2.imwrite(str(fname), annotated)
            print(f"[INFO] Screenshot saved → {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Resources released. Goodbye!")


if __name__ == "__main__":
    main()

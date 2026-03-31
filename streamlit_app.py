"""
streamlit_app.py - SmartCanteen Queue Monitor Web Dashboard
Run: streamlit run streamlit_app.py

The dashboard streams live video from webcam / video file and displays
per-queue stats, wait-time estimates, and alert indicators.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from queue_detector import QueueDetector
from utils import estimate_wait_time, get_status_label


# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartCanteen Queue Monitor",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Sidebar Controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://img.icons8.com/emoji/96/fork-and-knife-with-plate.png",
        width=64,
    )
    st.title("SmartCanteen")
    st.markdown("**Queue Monitor Dashboard**")
    st.divider()

    source_opt = st.radio("Video Source", ["Webcam (0)", "Video File"])
    if source_opt == "Video File":
        video_path = st.text_input("Video file path", "data/sample.mp4")
        video_src  = video_path
    else:
        video_src = "0"

    st.divider()
    st.markdown("### ⚙️ Thresholds")
    alert_low  = st.slider("Green ≤", 1, 20, config.QUEUE_ALERT_LOW)
    alert_med  = st.slider("Yellow ≤", alert_low + 1, 30, config.QUEUE_ALERT_MEDIUM)
    svc_time   = st.slider("Avg. service time (s)", 5, 60, config.AVG_SERVICE_TIME_SECONDS)
    # Override config at runtime
    config.QUEUE_ALERT_LOW         = alert_low
    config.QUEUE_ALERT_MEDIUM      = alert_med
    config.AVG_SERVICE_TIME_SECONDS = svc_time

    st.divider()
    run_btn  = st.button("▶ Start", use_container_width=True, type="primary")
    stop_btn = st.button("⏹ Stop",  use_container_width=True)

    st.divider()
    log_path = Path(config.LOG_DIR) / config.LOG_FILENAME
    if log_path.exists():
        with open(log_path) as f:
            st.download_button("📥 Download Logs (CSV)", f, file_name="queue_log.csv",
                               use_container_width=True)


# ─── Main Layout ──────────────────────────────────────────────────────────────
st.title("🍽️ SmartCanteen Queue Monitor")
st.caption("Real-time crowd & queue management using Computer Vision (YOLOv8)")

# Video feed column + stats column
vid_col, stat_col = st.columns([3, 1])

video_placeholder = vid_col.empty()
alert_placeholder = vid_col.empty()

with stat_col:
    st.subheader("📊 Live Stats")
    metric_placeholders = [
        st.empty() for _ in config.QUEUES
    ]
    st.divider()
    total_placeholder = st.empty()
    st.divider()
    st.subheader("📈 History (last 60 readings)")
    chart_placeholder = st.empty()


# ─── Session State ────────────────────────────────────────────────────────────
if "running" not in st.session_state:
    st.session_state["running"] = False

if run_btn:
    st.session_state["running"] = True
if stop_btn:
    st.session_state["running"] = False


# ─── Stream Loop ──────────────────────────────────────────────────────────────
if st.session_state["running"]:
    src = int(video_src) if video_src.isdigit() else video_src
    cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        st.error(f"❌ Cannot open video source: {video_src}")
        st.session_state["running"] = False
    else:
        detector = QueueDetector()
        history: list[dict] = []

        while st.session_state["running"]:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ End of stream or read error.")
                break

            annotated, queue_counts, total = detector.process_frame(frame)

            # Convert BGR → RGB for Streamlit
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb, channels="RGB", use_column_width=True)

            # Alert banner
            long_queues = [
                config.QUEUES[i]["name"]
                for i, c in enumerate(queue_counts)
                if c > config.QUEUE_ALERT_MEDIUM
            ]
            if long_queues:
                alert_placeholder.error(
                    "🔴 ALERT: Long queues at → " + ", ".join(long_queues)
                )
            else:
                alert_placeholder.empty()

            # Per-queue metrics
            for i, (ph, cnt) in enumerate(zip(metric_placeholders, queue_counts)):
                label  = config.QUEUES[i]["name"].split("(")[0].strip()
                status = get_status_label(cnt)
                wait   = estimate_wait_time(cnt)
                ph.metric(
                    label=label,
                    value=f"{cnt} people",
                    delta=f"~{wait}s wait | {status}",
                )

            total_placeholder.metric("👥 Total in Canteen", total)

            # History chart (last 60 readings)
            row = {"total": total}
            for i, cnt in enumerate(queue_counts):
                row[f"Q{i+1}"] = cnt
            history.append(row)
            if len(history) > 60:
                history.pop(0)
            chart_placeholder.line_chart(pd.DataFrame(history))

            # Small sleep to keep UI responsive
            time.sleep(0.03)

        cap.release()

else:
    video_placeholder.info("👆 Press **Start** in the sidebar to begin monitoring.")

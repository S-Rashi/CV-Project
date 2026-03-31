# 🍽️ SmartCanteen Queue Monitor

> **Real-time Queue Detection & Crowd Management System for College Canteens**
> Built with Python · YOLOv8 · OpenCV · Streamlit

---

## 🚀 Overview

SmartCanteen Queue Monitor uses computer vision to solve a very real, everyday problem:
*Which canteen queue is shortest right now?*

A camera feed is processed in real time to:
- **Detect** every person in the frame using YOLOv8
- **Track** individuals across frames to avoid double-counting
- **Count** people inside each configurable queue region
- **Estimate** approximate waiting time per queue
- **Alert** staff when any queue gets too long
- **Log** data to CSV for operations analytics

---

## 🎯 Problem Statement

In college canteens, long queues during peak hours (lunch / dinner) cause frustration,
overcrowding, and inefficient space usage. Students waste time standing in the wrong queue.
A camera-based system that detects multiple queues, counts people in each queue in real time,
estimates wait time, and shows crowd density helps students choose the shortest queue and
helps canteen staff manage operations better.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 👁️ YOLOv8 Detection | Fast, accurate person detection |
| 🎯 Centroid Tracking | Persistent IDs across frames, no double-counting |
| 📐 Polygon ROI Queues | Define any shape/number of queue regions in `config.py` |
| ⏱️ Wait-Time Estimation | Count × avg. service time |
| 🚦 Density Alerts | Green / Yellow / Red per queue |
| 📊 Streamlit Dashboard | Live video + metrics + chart in browser |
| 🪟 OpenCV Window Mode | Lightweight alternative to dashboard |
| 📝 CSV Logging | Auto-logs every 30 s for later analysis |
| 📸 Screenshot Save | Press `s` in OpenCV mode |
| ⚡ FPS Counter | On-screen performance indicator |

---

## 🗂️ Project Structure

```
SmartCanteen-Queue-Monitor/
├── main.py               # OpenCV window entry point
├── streamlit_app.py      # Streamlit web dashboard
├── queue_detector.py     # YOLO inference + tracking + counting
├── utils.py              # Drawing, logging, alert helpers
├── config.py             # ← Edit this to set your queue regions & thresholds
├── requirements.txt
├── README.md
├── .gitignore
├── models/               # Place yolov8n.pt here (downloaded automatically)
├── data/                 # Place test videos here
├── logs/                 # Auto-generated CSV logs
└── report/               # Project report template
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)** – person detection
- **OpenCV** – video I/O, drawing
- **NumPy** – array operations
- **Pandas** – log analysis
- **Streamlit** – web dashboard

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/SmartCanteen-Queue-Monitor.git
cd SmartCanteen-Queue-Monitor

# 2. Create & activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. The YOLO model downloads automatically on first run.
#    Or manually place yolov8n.pt inside the models/ folder.
```

---

## ▶️ How to Run

### Option A – OpenCV Window (simple)

```bash
# Webcam
python main.py --source 0

# Video file
python main.py --source data/sample.mp4

# Custom resolution
python main.py --source 0 --width 1280 --height 720
```

**Controls:**
- `q` – quit
- `s` – save screenshot to `screenshots/`

---

### Option B – Streamlit Dashboard (recommended)

```bash
streamlit run streamlit_app.py
```

Open your browser at `http://localhost:8501`.
Select webcam or video file in the sidebar and click **▶ Start**.

---

## 📐 Defining Your Own Queue Regions

Open `config.py` and edit the `QUEUES` list:

```python
QUEUES = [
    {
        "name": "Queue 1 (Veg Counter)",
        "color": (0, 200, 80),        # BGR colour for border
        "points": [                    # Polygon vertices (x, y) for 1280×720
            (50,  200),
            (380, 200),
            (380, 680),
            (50,  680),
        ],
    },
    # Add more queues here ...
]
```

**Tips:**
1. Open your video in any player and note pixel coordinates of queue boundaries.
2. Or run `python main.py` and press `s` to capture a frame, then use an image editor
   to find the exact coordinates.
3. Add as many queue dicts as you have counters.

---

## 📊 CSV Log Format

Logs are written to `logs/queue_log.csv`:

```
timestamp,total,queue_1,queue_2,queue_3
2024-11-15 13:01:30,18,12,4,2
2024-11-15 13:02:00,21,14,5,2
...
```

---

## 📸 Screenshots

*(Add screenshots / GIFs of your running system here)*

---

## ⚠️ Limitations

- Accuracy drops in very low light or with heavy occlusion
- Best results with an overhead or 45° angled camera
- Centroid tracker may swap IDs in very dense crowds (use ByteTrack for production)

---

## 🔮 Future Improvements

- Multi-camera support with homography stitching
- Replace centroid tracker with ByteTrack / DeepSORT
- Mobile push notifications (Telegram bot)
- Predictive queue modelling using past CSV data
- Edge deployment on Raspberry Pi / Jetson Nano (ONNX/TensorRT)

---

## 📚 Course Concepts Applied

Object Detection · Bounding Box Regression · Non-Maximum Suppression ·
Object Tracking · Region-of-Interest Analysis · Real-Time Video Processing ·
Confidence Thresholding · Crowd Density Estimation

---

## 📄 License

MIT – free to use and modify for academic purposes.

---

*Made with ❤️ for Computer Vision BYOP*

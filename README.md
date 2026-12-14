# SignBridge

Real-time web studio for **static and dynamic sign language recognition**, built with **FastAPI**, **WebSockets**, **MediaPipe**, **scikit-learn**, and the **Web Speech API**.

## Key Capabilities

- **Browser-Native Real-Time Studio:** Captures webcam video via `getUserMedia`, streams frames over WebSocket (`/ws/stream`), and renders hand skeletons and live telemetry (FPS, latency, confidence, hold-to-commit progress, and motion energy sparkline) on an HTML5 canvas.
- **Hybrid Static + Dynamic Recognition:**
  - **25 single-hand static gestures** and **21 two-hand words** out of the box.
  - **8 dynamic motion gestures** (`WAVE`, `SWIPE LEFT`, `SWIPE RIGHT`, `SCROLL UP`, `SCROLL DOWN`, `CIRCLE`, `NOD YES`, `SHAKE UP-DOWN`) analyzed over a 24-frame sliding temporal window.
- **In-Browser Sequence Trainer:** Record custom 24-frame motion gestures directly from the UI and train a `RandomForest` or `MLP` sequence classifier on keyframes, pose statistics, displacement, and wrist velocity features.
- **Accessible Output:** Browser-native text-to-speech (`Web Speech API`) with voice selection, auto-speak toggle, transcript builder, clipboard copy, and `.txt` export.
- **Production Packaging:** REST API (`/api/health`, `/api/gestures`, `/api/dataset`, `/api/train`, `/api/model/metrics`), unit/API tests, `Dockerfile`, and `pyproject.toml`.

## Architecture

```text
Browser (WebRTC + Canvas + Web Speech API)
   │  JPEG frames / control messages over WebSocket (/ws/stream)
   ▼
FastAPI Backend (backend/app.py)
   ├── HandTracker (MediaPipe Tasks HandLandmarker, up to 2 hands)
   ├── Static Pose Classifier (single-hand + two-hand geometric rules)
   ├── Dynamic Motion Classifier (24-frame wrist trajectory & velocity)
   ├── Custom Sequence ML Classifier (RandomForest / MLP pipeline)
   └── PredictionStabilizer (majority vote + hold-to-commit debounce)
```

## Project Structure

```text
.
├── backend/
│   └── app.py              # FastAPI server, REST endpoints & WebSocket stream
├── frontend/
│   ├── index.html          # Studio UI (Live, Library, Sequence Trainer tabs)
│   ├── styles.css
│   └── app.js              # WebRTC capture, canvas renderer & Web Speech TTS
├── signbridge/
│   ├── config.py
│   ├── dynamic_rules.py    # Temporal motion gesture rules
│   ├── features.py         # Canonical landmark & sequence feature extractor
│   ├── hand_tracker.py     # MediaPipe HandLandmarker wrapper
│   ├── sequence_model.py   # JSONL dataset I/O, RF/MLP trainer & metrics
│   ├── stabilizer.py       # Prediction smoothing & hold-to-commit logic
│   └── static_rules.py     # Single- and two-hand pose classifiers
├── tests/
│   └── test_signbridge.py
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── start.bat
```

## Quick Start

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
uvicorn backend.app:app --reload
```

Open `http://127.0.0.1:8000` in your browser. On Windows, you can also double-click `start.bat`.

### Docker

```bash
docker build -t signbridge .
docker run -p 8000:8000 signbridge
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, gesture counts, and model readiness |
| `GET` | `/api/gestures` | Static, two-hand, dynamic, and custom ML catalogs |
| `GET` | `/api/dataset` | Recorded sequence counts per label |
| `POST` | `/api/dataset/record` | Append a labeled 24-frame sequence sample |
| `POST` | `/api/train` | Train `rf` or `mlp` sequence classifier and reload |
| `GET` | `/api/model/metrics` | Latest hold-out accuracy, 5-fold CV, and confusion matrix |
| `WS` | `/ws/stream` | Bidirectional real-time frame recognition stream |

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)

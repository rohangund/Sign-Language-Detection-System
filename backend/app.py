from collections import Counter, deque
import json
import logging
import time
from typing import Deque, Dict, List, Literal, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from signbridge.config import (
    FRONTEND_DIR,
    METRICS_PATH,
    MOTION_ENERGY_THRESHOLD,
    SEQUENCE_LENGTH,
    SEQUENCES_PATH,
)
from signbridge.dynamic_rules import classify_dynamic_motion, dynamic_catalog
from signbridge.features import compute_motion_energy, normalize_landmarks
from signbridge.hand_tracker import HandTracker, decode_jpeg_bytes
from signbridge.sequence_model import (
    SequenceClassifier,
    append_sequence_sample,
    count_dataset_samples,
    train_sequence_model,
)
from signbridge.stabilizer import PredictionStabilizer
from signbridge.static_rules import classify_static, classify_two_hand, static_catalog

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="SignBridge", version="1.0.0")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_classifier = SequenceClassifier()
_tracker: Optional[HandTracker] = None
_session_stats: Dict[str, object] = {
    "total_committed": 0,
    "confidence_sum": 0.0,
    "latency_sum": 0.0,
    "frame_count": 0,
    "by_kind": Counter(),
    "by_label": Counter(),
}

SIGN_GUIDE: Dict[str, str] = {
    "HELLO": "Open hand, wave wrist side-to-side (WAVE_HELLO)",
    "HI": "Open hand, wave wrist side-to-side (WAVE_HELLO)",
    "YES": "Thumb up (AFFIRM) or nod closed fist up/down",
    "NO": "Thumb down (DECLINE)",
    "HELP": "Closed fist resting against open palm (ASSISTANCE)",
    "STOP": "Flat open palm with fingers together (HALT)",
    "TIME": "Index finger pointing near closed fist (SCHEDULE_TIME)",
    "WAIT": "Closed fist held still (PAUSE)",
    "OK": "Thumb and index circle, 3 fingers up (APPROVE)",
    "NEXT": "Sweep hand smoothly to the right (SWIPE_NEXT)",
    "BACK": "Sweep hand smoothly to the left (SWIPE_PREV)",
    "UP": "Sweep hand upward (SCROLL_UP)",
    "DOWN": "Sweep hand downward (SCROLL_DOWN)",
    "CONFIRM": "Draw a circle in the air with hand (CONFIRM_CIRCLE)",
    "CALL": "Thumb and pinky extended (CALL_SUPPORT)",
    "LOVE": "Thumb, index, and pinky extended (CARE_SIGN)",
    "THANK": "Open palm moving gently forward from chin",
    "PLEASE": "Open palm in circular motion near chest",
    "NAMASTE": "Both open palms pressed together (GREETING_BOW)",
    "ZOOM": "Two pinched hands moving closer or apart",
}


def get_tracker() -> HandTracker:
    global _tracker
    if _tracker is None:
        _tracker = HandTracker()
    return _tracker


class SequenceSampleRequest(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    frames: List[List[float]] = Field(min_length=4)
    wrist_path: List[List[float]] = Field(min_length=4)


class TrainRequest(BaseModel):
    model_type: Literal["rf", "mlp"] = "rf"
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)


@app.get("/")
def index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend assets missing")
    return FileResponse(index_path)


@app.get("/api/health")
def health() -> dict:
    static_cat = static_catalog()
    dynamic_cat = dynamic_catalog()
    return {
        "status": "ok",
        "model_ready": _classifier.is_ready,
        "model_type": _classifier.model_type,
        "model_classes": _classifier.classes,
        "dataset_counts": count_dataset_samples(SEQUENCES_PATH),
        "static_single_count": len(static_cat["single_hand"]),
        "static_two_hand_count": len(static_cat["two_hand"]),
        "dynamic_count": len(dynamic_cat),
    }


@app.get("/api/gestures")
def gestures() -> dict:
    return {
        "static": static_catalog(),
        "dynamic": dynamic_catalog(),
        "custom_ml": _classifier.classes,
    }


@app.get("/api/dataset")
def dataset_summary() -> dict:
    counts = count_dataset_samples(SEQUENCES_PATH)
    return {"counts": counts, "total": sum(counts.values())}


@app.post("/api/dataset/record")
def record_sequence(payload: SequenceSampleRequest) -> dict:
    try:
        count = append_sequence_sample(
            label=payload.label,
            frames=payload.frames,
            wrist_path=payload.wrist_path,
            dataset_path=SEQUENCES_PATH,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"label": payload.label.strip().upper(), "count": count, "counts": count_dataset_samples(SEQUENCES_PATH)}


@app.post("/api/train")
def train(payload: TrainRequest) -> dict:
    try:
        metrics = train_sequence_model(
            dataset_path=SEQUENCES_PATH,
            model_type=payload.model_type,
            test_size=payload.test_size,
        )
        _classifier.load()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return metrics


@app.get("/api/model/metrics")
def model_metrics() -> JSONResponse:
    if not METRICS_PATH.exists():
        return JSONResponse({"ready": False, "metrics": None})
    return JSONResponse({"ready": True, "metrics": json.loads(METRICS_PATH.read_text(encoding="utf-8"))})


@app.get("/api/analytics")
def analytics() -> dict:
    total = int(_session_stats["total_committed"])
    frames = int(_session_stats["frame_count"])
    by_label: Counter = _session_stats["by_label"]
    by_kind: Counter = _session_stats["by_kind"]
    return {
        "total_committed": total,
        "frames_processed": frames,
        "avg_confidence": round(float(_session_stats["confidence_sum"]) / total, 3) if total else 0.0,
        "avg_latency_ms": round(float(_session_stats["latency_sum"]) / frames, 1) if frames else 0.0,
        "by_kind": dict(by_kind),
        "top_signs": [{"label": lbl, "count": cnt} for lbl, cnt in by_label.most_common(8)],
    }


@app.get("/api/translate")
def translate_text(text: str = "") -> dict:
    words = [w.strip(".,!?").upper() for w in text.split() if w.strip(".,!?")]
    cards = []
    for word in words[:16]:
        if word in SIGN_GUIDE:
            cards.append({"token": word, "type": "word", "instruction": SIGN_GUIDE[word]})
        else:
            letters = " · ".join(ch for ch in word if ch.isalpha())
            cards.append(
                {
                    "token": word,
                    "type": "fingerspell",
                    "instruction": f"Fingerspell in ASL: {letters or word}",
                }
            )
    return {"query": text, "cards": cards}


@app.websocket("/ws/stream")
async def stream_recognition(websocket: WebSocket) -> None:
    await websocket.accept()
    tracker = get_tracker()
    stabilizer = PredictionStabilizer()
    frame_buffer: Deque[np.ndarray] = deque(maxlen=SEQUENCE_LENGTH)
    wrist_buffer: Deque[Tuple[float, float]] = deque(maxlen=SEQUENCE_LENGTH)
    mode = "hybrid"

    try:
        while True:
            message = await websocket.receive()
            if "text" in message and message["text"]:
                ctrl = json.loads(message["text"])
                if ctrl.get("type") == "mode":
                    mode = str(ctrl.get("mode", "hybrid"))
                    stabilizer.reset()
                elif ctrl.get("type") == "reset":
                    stabilizer.reset()
                    frame_buffer.clear()
                    wrist_buffer.clear()
                elif ctrl.get("type") == "reload_model":
                    _classifier.load()
                continue

            raw_bytes = message.get("bytes")
            if not raw_bytes:
                continue

            t0 = time.perf_counter()
            frame = decode_jpeg_bytes(raw_bytes)
            if frame is None:
                continue

            hands = tracker.detect(frame)
            raw_label: Optional[str] = None
            confidence = 0.0
            gesture_kind = "none"
            motion_energy = 0.0

            if hands:
                primary = hands[0]
                norm_vec = normalize_landmarks(primary.landmarks, primary.handedness)
                wrist_xy = (float(primary.landmarks[0][0]), float(primary.landmarks[0][1]))
                frame_buffer.append(norm_vec)
                wrist_buffer.append(wrist_xy)
                motion_energy = compute_motion_energy(wrist_buffer)

                pose_hint, pose_conf = classify_static(primary.landmarks)

                if mode == "ml" and _classifier.is_ready:
                    if len(frame_buffer) >= 8:
                        raw_label, confidence = _classifier.predict(list(frame_buffer), list(wrist_buffer))
                        gesture_kind = "ml-sequence"
                else:
                    if len(hands) >= 2:
                        two_lbl, two_conf = classify_two_hand([hands[0].landmarks, hands[1].landmarks])
                        if two_lbl is not None:
                            raw_label, confidence = two_lbl, two_conf
                            gesture_kind = "two-hand"

                    if raw_label is None and mode in ("hybrid", "dynamic") and motion_energy >= MOTION_ENERGY_THRESHOLD:
                        dyn_lbl, dyn_conf = classify_dynamic_motion(list(wrist_buffer), pose_hint=pose_hint)
                        if dyn_lbl is not None:
                            raw_label, confidence = dyn_lbl, dyn_conf
                            gesture_kind = "dynamic"

                    if raw_label is None and mode in ("hybrid", "static") and pose_hint is not None:
                        raw_label, confidence = pose_hint, pose_conf
                        gesture_kind = "static"
            else:
                if len(frame_buffer) > 0:
                    frame_buffer.clear()
                    wrist_buffer.clear()

            stable_label, hold_progress, committed = stabilizer.update(raw_label, confidence)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            _session_stats["frame_count"] = int(_session_stats["frame_count"]) + 1
            _session_stats["latency_sum"] = float(_session_stats["latency_sum"]) + latency_ms
            if committed:
                _session_stats["total_committed"] = int(_session_stats["total_committed"]) + 1
                _session_stats["confidence_sum"] = float(_session_stats["confidence_sum"]) + confidence
                _session_stats["by_kind"][gesture_kind] += 1
                _session_stats["by_label"][committed] += 1

            hands_payload = [
                {
                    "handedness": h.handedness,
                    "score": round(h.score, 3),
                    "landmarks": [[round(x, 4), round(y, 4), round(z, 4)] for x, y, z in h.landmarks],
                }
                for h in hands
            ]

            await websocket.send_json(
                {
                    "hands": hands_payload,
                    "hand_count": len(hands),
                    "label": raw_label,
                    "stable_label": stable_label,
                    "confidence": round(confidence, 3),
                    "kind": gesture_kind,
                    "hold_progress": round(hold_progress, 3),
                    "committed": committed,
                    "motion_energy": round(motion_energy, 4),
                    "buffer_fill": len(frame_buffer),
                    "buffer_max": SEQUENCE_LENGTH,
                    "latency_ms": latency_ms,
                    "norm_frame": [round(float(v), 5) for v in frame_buffer[-1]] if frame_buffer else None,
                    "wrist": [round(wrist_buffer[-1][0], 5), round(wrist_buffer[-1][1], 5)] if wrist_buffer else None,
                }
            )
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")

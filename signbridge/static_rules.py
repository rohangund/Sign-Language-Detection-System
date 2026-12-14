import math
from typing import Dict, List, Optional, Sequence, Tuple

Landmark = Tuple[float, float, float]


def _dist(a: Landmark, b: Landmark) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _hand_scale(landmarks: Sequence[Landmark]) -> float:
    scale = _dist(landmarks[0], landmarks[9])
    return scale if scale > 1e-6 else 1.0


def get_finger_states(landmarks: Sequence[Landmark]) -> Dict[str, bool]:
    scale = _hand_scale(landmarks)
    wrist = landmarks[0]

    def extended(tip: int, pip: int, margin: float = 0.08) -> bool:
        return _dist(landmarks[tip], wrist) > _dist(landmarks[pip], wrist) + margin * scale

    return {
        "thumb": _dist(landmarks[4], landmarks[17]) > _dist(landmarks[3], landmarks[17]) + 0.12 * scale,
        "index": extended(8, 6),
        "middle": extended(12, 10),
        "ring": extended(16, 14),
        "pinky": extended(20, 18),
    }


def _palm_center(landmarks: Sequence[Landmark]) -> Landmark:
    pts = (landmarks[0], landmarks[5], landmarks[9], landmarks[13], landmarks[17])
    n = len(pts)
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def _is_open_hand(landmarks: Sequence[Landmark]) -> bool:
    f = get_finger_states(landmarks)
    return f["index"] and f["middle"] and f["ring"] and f["pinky"]


def _is_fist(landmarks: Sequence[Landmark]) -> bool:
    f = get_finger_states(landmarks)
    if any(f.values()):
        return False
    scale = _hand_scale(landmarks)
    wrist = landmarks[0]
    return all(_dist(landmarks[t], wrist) < 1.35 * scale for t in (8, 12, 16, 20))


def classify_static(landmarks: Sequence[Landmark]) -> Tuple[Optional[str], float]:
    if len(landmarks) != 21:
        return None, 0.0

    scale = _hand_scale(landmarks)
    f = get_finger_states(landmarks)
    thumb, index, middle, ring, pinky = f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"]
    thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip = (
        landmarks[4], landmarks[8], landmarks[12], landmarks[16], landmarks[20]
    )
    wrist = landmarks[0]

    pinch = _dist(thumb_tip, index_tip) / scale
    spread = _dist(index_tip, middle_tip) / scale

    if pinch < 0.35 and middle and ring and pinky:
        return "APPROVE", 0.90
    if pinch < 0.35 and not middle and not ring and not pinky:
        return "PINCH_SELECT", 0.87

    if thumb and index and not middle and not ring and pinky:
        return "CARE_SIGN", 0.92
    if thumb and not index and not middle and not ring and pinky:
        return "CALL_SUPPORT", 0.90
    if not thumb and index and not middle and not ring and pinky:
        return "ENERGY", 0.88
    if not thumb and not index and not middle and not ring and pinky:
        return "COMMITMENT", 0.88

    if thumb and index and middle and ring and pinky:
        pinky_ring = _dist(pinky_tip, ring_tip) / scale
        return ("HALT", 0.86) if (spread < 0.32 and pinky_ring < 0.30) else ("ATTENTION", 0.90)

    if not thumb and index and middle and ring and pinky:
        return "COUNT_4", 0.86
    if not thumb and index and middle and ring and not pinky:
        return "COUNT_3", 0.86
    if not thumb and index and middle and not ring and not pinky:
        return ("VICTORY_SIGN", 0.90) if spread >= 0.30 else ("COUNT_2", 0.82)

    if not thumb and index and not middle and not ring and not pinky:
        dx = index_tip[0] - landmarks[5][0]
        dy = index_tip[1] - landmarks[5][1]
        if abs(dx) > abs(dy) * 1.15 and abs(dx) > 0.25 * scale:
            return ("NAV_RIGHT" if dx > 0 else "NAV_LEFT"), 0.87
        if dy > 0.25 * scale:
            return "NAV_DOWN", 0.87
        return "SELECT_ONE", 0.88

    if thumb and not index and not middle and not ring and not pinky:
        dy = thumb_tip[1] - landmarks[2][1]
        dx = abs(thumb_tip[0] - landmarks[2][0])
        if dy < -0.25 * scale and abs(dy) > dx * 0.7:
            return "AFFIRM", 0.92
        if dy > 0.25 * scale and abs(dy) > dx * 0.7:
            return "DECLINE", 0.92
        return "NEUTRAL", 0.75

    if not any(f.values()) and all(_dist(landmarks[t], wrist) < 1.35 * scale for t in (8, 12, 16, 20)):
        return "PAUSE", 0.84

    if thumb and index and not middle and not ring and not pinky:
        return "ASL_L", 0.84

    return None, 0.0


def classify_two_hand(hands: Sequence[Sequence[Landmark]]) -> Tuple[Optional[str], float]:
    if len(hands) < 2:
        return None, 0.0

    h1, h2 = hands[0], hands[1]
    if len(h1) != 21 or len(h2) != 21:
        return None, 0.0

    g1, _ = classify_static(h1)
    g2, _ = classify_static(h2)
    scale = max(1e-6, 0.5 * (_hand_scale(h1) + _hand_scale(h2)))
    palm_dist = _dist(_palm_center(h1), _palm_center(h2)) / scale
    tip_dist = _dist(h1[12], h2[12]) / scale
    open1, open2 = _is_open_hand(h1), _is_open_hand(h2)
    fist1, fist2 = _is_fist(h1), _is_fist(h2)

    symmetric = {
        "AFFIRM": ("CONFIRMED", 0.94),
        "DECLINE": ("REJECTED", 0.94),
        "VICTORY_SIGN": ("SUCCESS", 0.92),
        "APPROVE": ("VERIFIED", 0.92),
        "ASL_L": ("FRAME_CAPTURE", 0.89),
    }
    if g1 == g2 and g1 in symmetric:
        return symmetric[g1]

    if g1 == "PINCH_SELECT" and g2 == "PINCH_SELECT":
        return ("ZOOM_IN" if palm_dist < 1.35 else "ZOOM_OUT"), 0.89
    if g1 == "SELECT_ONE" and g2 == "SELECT_ONE":
        return ("ALIGN" if palm_dist < 1.50 else "COMPARE"), 0.88
    if ((g1 == "SELECT_ONE" and fist2) or (g2 == "SELECT_ONE" and fist1)) and palm_dist < 1.75:
        return "SCHEDULE_TIME", 0.90
    if open1 and open2 and palm_dist < 1.10 and tip_dist < 0.95:
        return "GREETING_BOW", 0.92
    if ((fist1 and open2) or (fist2 and open1)) and palm_dist < 1.65:
        return "ASSISTANCE", 0.91
    if fist1 and fist2 and palm_dist < 1.35:
        return "CONNECT", 0.90
    if open1 and open2 and palm_dist > 2.8:
        return "EXPAND", 0.88

    return None, 0.0


def static_catalog() -> Dict[str, List[str]]:
    return {
        "single_hand": [
            "ATTENTION", "HALT", "AFFIRM", "DECLINE", "NEUTRAL", "APPROVE",
            "PINCH_SELECT", "CARE_SIGN", "CALL_SUPPORT", "ENERGY", "COMMITMENT",
            "PAUSE", "SELECT_ONE", "COUNT_2", "COUNT_3", "COUNT_4",
            "VICTORY_SIGN", "NAV_LEFT", "NAV_RIGHT", "NAV_DOWN", "ASL_L",
        ],
        "two_hand": [
            "GREETING_BOW", "ASSISTANCE", "SCHEDULE_TIME", "CONFIRMED",
            "REJECTED", "CONNECT", "EXPAND", "SUCCESS", "VERIFIED",
            "FRAME_CAPTURE", "ZOOM_IN", "ZOOM_OUT", "ALIGN", "COMPARE",
        ],
    }

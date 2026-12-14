from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
FRONTEND_DIR = ROOT_DIR / "frontend"

SEQUENCES_PATH = DATA_DIR / "sequences.jsonl"
MODEL_PATH = MODELS_DIR / "sequence_classifier.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
HAND_LANDMARKER_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.65
MIN_TRACKING_CONFIDENCE = 0.6

SEQUENCE_LENGTH = 24
KEYFRAME_COUNT = 6
MOTION_ENERGY_THRESHOLD = 0.018

SMOOTHING_WINDOW = 8
MIN_STABLE_RATIO = 0.6
MIN_CONFIDENCE = 0.55
HOLD_TO_COMMIT_SECONDS = 1.0
COMMIT_COOLDOWN_SECONDS = 0.9

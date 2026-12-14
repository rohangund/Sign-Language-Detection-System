from collections import Counter
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import METRICS_PATH, MODEL_PATH, SEQUENCES_PATH
from .features import extract_sequence_features


def append_sequence_sample(
    label: str,
    frames: Sequence[Sequence[float]],
    wrist_path: Sequence[Sequence[float]],
    dataset_path: Path = SEQUENCES_PATH,
) -> int:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "label": label.strip().upper(),
        "frames": [[round(float(v), 5) for v in f] for f in frames],
        "wrist_path": [[round(float(x), 5), round(float(y), 5)] for x, y in wrist_path],
    }
    with dataset_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return count_dataset_samples(dataset_path).get(record["label"], 0)


def count_dataset_samples(dataset_path: Path = SEQUENCES_PATH) -> Dict[str, int]:
    if not dataset_path.exists():
        return {}
    counts: Counter[str] = Counter()
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            counts[json.loads(line)["label"]] += 1
    return dict(sorted(counts.items()))


def load_sequences(dataset_path: Path = SEQUENCES_PATH) -> Tuple[np.ndarray, np.ndarray]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Sequence dataset not found: {dataset_path}")

    features: List[np.ndarray] = []
    labels: List[str] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            vec = extract_sequence_features(item["frames"], item["wrist_path"])
            features.append(vec)
            labels.append(item["label"])

    if not features:
        raise ValueError("Dataset contains no sequence samples")

    return np.asarray(features, dtype=np.float32), np.asarray(labels)


def _build_pipeline(model_type: str, random_state: int = 42):
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    if model_type == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(160, 80),
                        activation="relu",
                        max_iter=500,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def train_sequence_model(
    dataset_path: Path = SEQUENCES_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    model_type: str = "rf",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    X, y = load_sequences(dataset_path)
    counts = Counter(y)
    classes = sorted(counts.keys())
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 distinct labels to train, found: {classes}")

    min_count = min(counts.values())
    stratify = y if min_count >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    estimator = _build_pipeline(model_type, random_state)
    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    holdout_acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    cv_acc = None
    cv_std = None
    if min_count >= 5:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        scores = cross_val_score(_build_pipeline(model_type, random_state), X, y, cv=cv)
        cv_acc = float(scores.mean())
        cv_std = float(scores.std())

    final_model = _build_pipeline(model_type, random_state)
    final_model.fit(X, y)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "classes": classes, "model_type": model_type}, model_path)

    metrics = {
        "model_type": model_type,
        "num_samples": int(len(y)),
        "classes": classes,
        "class_counts": {k: int(counts[k]) for k in classes},
        "holdout_accuracy": round(holdout_acc, 4),
        "cv_accuracy": round(cv_acc, 4) if cv_acc is not None else None,
        "cv_std": round(cv_std, 4) if cv_std is not None else None,
        "confusion_matrix": cm,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class SequenceClassifier:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.model = None
        self.classes: List[str] = []
        self.model_type: str = "none"
        self.load()

    @property
    def is_ready(self) -> bool:
        return self.model is not None and len(self.classes) > 0

    def load(self) -> bool:
        if not self.model_path.exists():
            self.model = None
            self.classes = []
            return False
        payload = joblib.load(self.model_path)
        self.model = payload["model"]
        self.classes = list(payload["classes"])
        self.model_type = str(payload.get("model_type", "unknown"))
        return self.is_ready

    def predict(
        self,
        frames: Sequence[np.ndarray],
        wrist_path: Sequence[Tuple[float, float]],
    ) -> Tuple[Optional[str], float]:
        if not self.is_ready:
            return None, 0.0
        vec = extract_sequence_features(frames, wrist_path).reshape(1, -1)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vec)[0]
            idx = int(np.argmax(probs))
            return str(self.model.classes_[idx]), float(probs[idx])
        return str(self.model.predict(vec)[0]), 1.0

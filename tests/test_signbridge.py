import math
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np

from backend.app import app
from signbridge.dynamic_rules import classify_dynamic_motion, dynamic_catalog
from signbridge.features import compute_motion_energy, extract_sequence_features, normalize_landmarks
from signbridge.sequence_model import SequenceClassifier, append_sequence_sample, train_sequence_model
from signbridge.stabilizer import PredictionStabilizer
from signbridge.static_rules import classify_static, classify_two_hand, static_catalog


def _make_hand(thumb=False, index=False, middle=False, ring=False, pinky=False, spread=0.08):
    pts = [(0.5, 0.8, 0.0)] * 21
    pts[0] = (0.50, 0.80, 0.0)
    pts[1] = (0.43, 0.72, 0.0)
    pts[2] = (0.39, 0.64, 0.0)
    pts[5] = (0.43, 0.56, 0.0)
    pts[9] = (0.50, 0.54, 0.0)
    pts[13] = (0.57, 0.56, 0.0)
    pts[17] = (0.63, 0.60, 0.0)

    if thumb:
        pts[2] = (0.39, 0.62, 0.0)
        pts[3] = (0.32, 0.53, 0.0)
        pts[4] = (0.28, 0.42, 0.0)
    else:
        pts[3] = (0.49, 0.63, 0.0)
        pts[4] = (0.54, 0.62, 0.0)

    def set_finger(mcp, pip, dip, tip, xb, xo, ext):
        ym = pts[mcp][1]
        if ext:
            pts[pip] = (xb + xo * 0.4, ym - 0.10, 0.0)
            pts[dip] = (xb + xo * 0.7, ym - 0.19, 0.0)
            pts[tip] = (xb + xo, ym - 0.28, 0.0)
        else:
            pts[pip] = (xb, ym - 0.04, 0.0)
            pts[dip] = (xb, ym + 0.03, 0.0)
            pts[tip] = (xb, ym + 0.07, 0.0)

    set_finger(5, 6, 7, 8, 0.43, -spread, index)
    set_finger(9, 10, 11, 12, 0.50, 0.0, middle)
    set_finger(13, 14, 15, 16, 0.57, spread, ring)
    set_finger(17, 18, 19, 20, 0.63, spread * 1.4, pinky)
    return pts


class TestFeatures(unittest.TestCase):
    def test_normalization_invariance(self):
        h = _make_hand(index=True, middle=True)
        v1 = normalize_landmarks(h, "Right")
        scaled = [(x * 1.8 + 0.2, y * 1.8 - 0.1, z * 1.8) for x, y, z in h]
        self.assertTrue(np.allclose(v1, normalize_landmarks(scaled, "Right"), atol=1e-5))

    def test_sequence_feature_shape(self):
        v = normalize_landmarks(_make_hand(index=True), "Right")
        frames = [v for _ in range(24)]
        path = [(0.3 + i * 0.01, 0.5) for i in range(24)]
        feat = extract_sequence_features(frames, path, num_keyframes=6)
        self.assertEqual(feat.shape, (6 * 63 + 3 * 63 + 7,))
        self.assertGreater(compute_motion_energy(path), 0.0)


class TestStaticAndDynamicRules(unittest.TestCase):
    def test_static_catalog_unique(self):
        cat = static_catalog()
        self.assertEqual(len(cat["single_hand"]), len(set(cat["single_hand"])))
        self.assertEqual(len(cat["two_hand"]), len(set(cat["two_hand"])))

    def test_static_and_two_hand(self):
        self.assertEqual(classify_static(_make_hand(True, True, True, True, True))[0], "ATTENTION")
        h1 = _make_hand(thumb=True)
        h2 = [(x + 0.3, y, z) for x, y, z in _make_hand(thumb=True)]
        self.assertEqual(classify_two_hand([h1, h2])[0], "CONFIRMED")

    def test_dynamic_wave(self):
        path = [(0.5 + 0.12 * math.sin(i * 0.9), 0.5) for i in range(24)]
        self.assertEqual(classify_dynamic_motion(path, pose_hint="ATTENTION")[0], "WAVE_HELLO")

    def test_dynamic_swipe_next(self):
        path = [(0.25 + i * 0.02, 0.5) for i in range(20)]
        self.assertEqual(classify_dynamic_motion(path)[0], "SWIPE_NEXT")

    def test_dynamic_circle(self):
        path = [(0.5 + 0.12 * math.cos(i * 2 * math.pi / 23), 0.5 + 0.12 * math.sin(i * 2 * math.pi / 23)) for i in range(24)]
        self.assertEqual(classify_dynamic_motion(path)[0], "CONFIRM_CIRCLE")

    def test_dynamic_catalog(self):
        self.assertGreaterEqual(len(dynamic_catalog()), 6)


class TestSequenceModel(unittest.TestCase):
    def test_record_train_predict(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            ds = tp / "seq.jsonl"
            mdl = tp / "model.joblib"
            met = tp / "metrics.json"

            f_a = normalize_landmarks(_make_hand(index=True), "Right")
            f_b = normalize_landmarks(_make_hand(thumb=True, index=True, pinky=True), "Right")
            path_a = [[0.2 + i * 0.02, 0.5] for i in range(16)]
            path_b = [[0.5, 0.3 + 0.1 * math.sin(i * 0.8)] for i in range(16)]

            for _ in range(10):
                append_sequence_sample("SWIPE_A", [(f_a + rng.normal(0, 0.01, 63)).tolist() for _ in range(16)], path_a, ds)
                append_sequence_sample("WAVE_B", [(f_b + rng.normal(0, 0.01, 63)).tolist() for _ in range(16)], path_b, ds)

            metrics = train_sequence_model(ds, mdl, met, model_type="rf", test_size=0.25)
            self.assertGreaterEqual(metrics["holdout_accuracy"], 0.9)
            self.assertTrue(met.exists())

            clf = SequenceClassifier(mdl)
            self.assertTrue(clf.is_ready)
            pred, conf = clf.predict([f_a for _ in range(16)], [(0.2 + i * 0.02, 0.5) for i in range(16)])
            self.assertEqual(pred, "SWIPE_A")
            self.assertGreater(conf, 0.6)


class TestStabilizer(unittest.TestCase):
    def test_commit(self):
        st = PredictionStabilizer(window_size=4, min_stable_ratio=0.5, min_confidence=0.5, hold_seconds=1.0, cooldown_seconds=0.5)
        st.update("WAVE", 0.9, now=0.0)
        st.update("WAVE", 0.9, now=0.2)
        _, _, committed = st.update("WAVE", 0.9, now=1.2)
        self.assertEqual(committed, "WAVE")


class TestAPI(unittest.TestCase):
    def test_endpoints(self):
        client = TestClient(app)
        r = client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreaterEqual(body["dynamic_count"], 6)

        g = client.get("/api/gestures")
        self.assertEqual(g.status_code, 200)
        self.assertIn("dynamic", g.json())

        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("SignBridge", page.text)

        tr = client.get("/api/translate?text=hello%20help%20rohan")
        self.assertEqual(tr.status_code, 200)
        cards = tr.json()["cards"]
        self.assertEqual(len(cards), 3)
        self.assertEqual(cards[0]["type"], "word")
        self.assertEqual(cards[2]["type"], "fingerspell")

        an = client.get("/api/analytics")
        self.assertEqual(an.status_code, 200)
        self.assertIn("frames_processed", an.json())


if __name__ == "__main__":
    unittest.main()

import os
import pickle

import numpy as np

from config import settings


FEATURE_NAMES = [
    "confidence",
    "amount",
    "signal_buy",
    "signal_sell",
    "state_buy_votes",
    "state_sell_votes",
    "state_neutral_votes",
    "state_high_conf",
    "state_mid_conf",
    "state_low_conf",
]


class PredictionAgent:
    def __init__(self, model_dir: str | None = None):
        self.model_dir = model_dir or settings.MODEL_DIR
        self.model_path = os.path.join(self.model_dir, "ensemble.pkl")
        self.models = []
        self.trained = self._load()

    def train(self, rows: list[dict]) -> bool:
        valid_rows = [row for row in rows if "label" in row]
        if len(valid_rows) < 20:
            return False

        X = np.array(
            [[float(row.get(name, 0.0) or 0.0) for name in FEATURE_NAMES] for row in valid_rows],
            dtype=np.float32,
        )
        y = np.array([int(row["label"]) for row in valid_rows], dtype=np.int32)

        if len(set(y.tolist())) < 2:
            return False

        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
        )
        gb = GradientBoostingClassifier(random_state=42)
        model = VotingClassifier(
            estimators=[("rf", rf), ("gb", gb)],
            voting="soft",
        )
        pipeline = make_pipeline(StandardScaler(), model)
        pipeline.fit(X, y)

        os.makedirs(self.model_dir, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(pipeline, f)

        self.models = [pipeline]
        self.trained = True
        return True

    def predict(self, features) -> dict:
        if not self.models:
            return {"p_up": 0.5, "p_down": 0.5}

        X = np.asarray(features, dtype=np.float32).reshape(1, -1)
        proba = self.models[0].predict_proba(X)[0]
        classes = list(self.models[0].classes_)
        p_up = float(proba[classes.index(1)]) if 1 in classes else 0.0
        return {"p_up": p_up, "p_down": 1.0 - p_up}

    def _load(self) -> bool:
        if not os.path.exists(self.model_path):
            return False
        try:
            with open(self.model_path, "rb") as f:
                self.models = [pickle.load(f)]
            return True
        except Exception:
            self.models = []
            return False

"""
train_ml.py  —  Train XGBoost + LightGBM on collected trade data
Run: python train_ml.py
"""
import sys, os, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))

from agents.agent5_prediction import PredictionAgent, FEATURE_NAMES
from agents.agent6_knowledge  import KnowledgeBase
from core.logger import rotate_and_setup, get_logger
from config import settings

rotate_and_setup(settings.LOG_DIR, settings.LOG_ARCHIVE_DIR)
log = get_logger("TrainML")


def main():
    kb   = KnowledgeBase()
    rows = kb.get_training_data(FEATURE_NAMES)

    print(f"\n{'='*50}")
    print(f"  ML TRAINING — FTT Agentic System")
    print(f"{'='*50}")
    print(f"  Training samples : {len(rows)}")

    if len(rows) < 20:
        print(f"\n  ❌ Need at least 20 samples. Only have {len(rows)}.")
        print(f"  Run paper trading first:  python multi_agent_orchestrator.py --paper")
        return

    # Label distribution
    labels = [r["label"] for r in rows]
    up   = sum(labels)
    down = len(labels) - up
    print(f"  Label dist       : UP={up} ({up/len(labels):.0%})  DOWN={down} ({down/len(labels):.0%})")

    if min(up, down) < 5:
        print("  ⚠  Very imbalanced labels — need more diverse trades")

    # Recent performance
    perf = kb.performance_report(last_n=len(rows))
    print(f"\n  Win rate         : {perf.get('win_rate_pct', 0):.1f}%")
    print(f"  Profit factor    : {perf.get('profit_factor', 0):.2f}")
    print(f"  Total PnL        : ${perf.get('total_pnl', 0):.2f}")

    print(f"\n  Training model...")
    pred = PredictionAgent()
    ok   = pred.train(rows)

    if ok:
        print(f"\n  ✅ Model trained and saved to models/ensemble.pkl")
        print(f"  Models: {len(pred.models)}")

        # Quick sanity check on last 10 samples
        correct = 0
        for row in rows[-10:]:
            feat = np.array([row.get(n, 0.0) for n in FEATURE_NAMES], dtype=np.float32)
            out  = pred.predict(feat)
            pred_up = out["p_up"] > 0.5
            actual  = row["label"] == 1
            if pred_up == actual:
                correct += 1
        print(f"  Last-10 accuracy : {correct}/10")
    else:
        print(f"\n  ❌ Training failed — check logs")

    print(f"\n{'='*50}\n")


if __name__ == "__main__":
    main()
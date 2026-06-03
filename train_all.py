"""
train_all.py  —  Full training pipeline + status dashboard
Run: python train_all.py
Shows what stage you're at and what to do next.
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

from agents.agent5_prediction import PredictionAgent, FEATURE_NAMES
from agents.agent2_rl         import RLFeedbackAgent
from agents.agent6_knowledge  import KnowledgeBase
from core.logger import rotate_and_setup, get_logger
from config import settings

rotate_and_setup(settings.LOG_DIR, settings.LOG_ARCHIVE_DIR)
log = get_logger("TrainAll")

STAGES = {
    0:   "🔴 No data yet       — run paper mode first",
    20:  "🟡 Early data        — ML can attempt first training",
    50:  "🟠 Decent data       — ML model trains reliably",
    100: "🟢 Good data         — ML+RL both useful",
    200: "🔵 Strong data       — Q-table states filling up",
    500: "⭐ Excellent data    — system at full learning capacity",
}


def get_stage(n: int) -> str:
    stage = 0
    for threshold in sorted(STAGES.keys()):
        if n >= threshold:
            stage = threshold
    return STAGES[stage]


def print_header():
    print(f"\n{'═'*60}")
    print(f"  FTT TRAINING PIPELINE  —  Full Status & Training")
    print(f"{'═'*60}")


def section(title: str):
    print(f"\n  ── {title} {'─'*(50-len(title))}")


def main():
    print_header()

    kb     = KnowledgeBase()
    trades = kb.get_all_trades()
    n      = len(trades)
    perf   = kb.performance_report()

    # ── STATUS ──────────────────────────────────────────────────────
    section("CURRENT STATUS")
    print(f"  Total trades collected : {n}")
    print(f"  Stage                  : {get_stage(n)}")

    if n > 0:
        print(f"\n  Performance (all time):")
        print(f"    Win rate      : {perf.get('win_rate_pct', 0):.1f}%")
        print(f"    Profit factor : {perf.get('profit_factor', 0):.2f}  (>1.0 = profitable)")
        print(f"    Total PnL     : ${perf.get('total_pnl', 0):.2f}")
        print(f"    Max drawdown  : ${perf.get('max_drawdown', 0):.2f}")

        # Asset breakdown
        asset_wins = {}
        asset_total = {}
        for t in trades:
            a = t.get("asset", "?")
            asset_total[a] = asset_total.get(a, 0) + 1
            if t.get("win"): asset_wins[a] = asset_wins.get(a, 0) + 1
        if asset_total:
            print(f"\n  Per-asset win rates:")
            for a, tot in sorted(asset_total.items(), key=lambda x: -x[1]):
                w  = asset_wins.get(a, 0)
                wr = w / tot * 100
                bar = "█" * int(wr / 5)
                print(f"    {a:18s}: {wr:5.1f}% ({w}/{tot})  {bar}")

    # ── ML TRAINING ──────────────────────────────────────────────────
    section("ML MODEL (XGBoost / LightGBM)")
    rows = kb.get_training_data(FEATURE_NAMES)
    print(f"  Training samples : {len(rows)}")

    pred = PredictionAgent()
    if pred.trained:
        print(f"  Status           : ✅ Model loaded ({len(pred.models)} model(s))")
    else:
        print(f"  Status           : ❌ No model trained yet")

    if len(rows) >= 20:
        print(f"\n  Training ML model...")
        ok = pred.train(rows)
        if ok:
            print(f"  ✅ ML model trained and saved → models/ensemble.pkl")
            if len(rows) >= 10:
                correct = 0
                test_rows = rows[-min(20, len(rows)):]
                for row in test_rows:
                    feat = np.array([row.get(nm, 0.0) for nm in FEATURE_NAMES], dtype=np.float32)
                    out  = pred.predict(feat)
                    if (out["p_up"] > 0.5) == (row["label"] == 1):
                        correct += 1
                acc = correct / len(test_rows) * 100
                print(f"  Last-{len(test_rows)} accuracy : {acc:.1f}%  "
                      f"({'🟢 Good' if acc>=55 else '🟡 Fair' if acc>=50 else '🔴 Poor'})")
        else:
            print(f"  ❌ ML training failed (need more samples)")
    else:
        remaining = 20 - len(rows)
        print(f"  ⏳ Need {remaining} more trades before ML can train")

    # ── RL TRAINING ──────────────────────────────────────────────────
    section("RL AGENT (Q-Table)")
    rl = RLFeedbackAgent()

    before_states = rl.q.total_states()
    print(f"  Q-table states (before) : {before_states}")
    print(f"  Replaying journal...")
    rl.replay_journal(kb.get_journal_path())
    after_states = rl.q.total_states()
    print(f"  Q-table states (after)  : {after_states}  (+{after_states - before_states} new)")

    if after_states > 0:
        visited = {s: v for s, v in rl.q.visits.items() if sum(v) >= 3}
        print(f"  States with 3+ visits   : {len(visited)}  (these are reliable)")
        experienced = len(visited)
        if experienced < 10:
            print(f"  ⏳ Q-table needs more visits — keep running paper mode")
        else:
            print(f"  ✅ Q-table has {experienced} reliable states")

    # ── WHAT TO DO NEXT ──────────────────────────────────────────────
    section("NEXT STEPS")
    if n < 20:
        print(f"""
  1. Lower thresholds in config/settings.py temporarily:
       CONFIDENCE_THRESHOLD = 0.45
       CONSENSUS_MIN        = 0.33
       DECISION_INTERVAL    = 2.0

  2. Run paper mode to collect trades:
       python multi_agent_orchestrator.py --paper

  3. Once you have 50+ trades, come back and run:
       python train_all.py
""")
    elif n < 50:
        print(f"""
  ✅ ML model has been trained on {n} samples (early stage)
  
  1. Keep running paper mode for more data:
       python multi_agent_orchestrator.py --paper

  2. Retrain every 20-30 new trades:
       python train_all.py

  3. Once you have 50+ trades, raise thresholds back:
       CONFIDENCE_THRESHOLD = 0.62
       CONSENSUS_MIN        = 0.50
""")
    elif n < 200:
        print(f"""
  ✅ Good dataset ({n} trades). System is learning.

  1. Raise thresholds back to production values:
       CONFIDENCE_THRESHOLD = 0.62
       CONSENSUS_MIN        = 0.50

  2. Start live trading on demo account:
       python multi_agent_orchestrator.py

  3. Retrain weekly or every 50 trades:
       python train_all.py
""")
    else:
        print(f"""
  ⭐ Strong dataset ({n} trades). System fully trained.

  1. Monitor live performance:
       python multi_agent_orchestrator.py --report

  2. Retrain monthly or after major market regime changes:
       python train_all.py

  3. Check Q-table is accumulating wins in profitable states.
""")

    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
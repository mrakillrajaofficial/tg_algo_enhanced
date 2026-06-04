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
from agents.agent_trade_backtracker import TradeBacktrackingAgent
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


def print_asset_time_table(kb: KnowledgeBase, min_trades: int = 3):
    report = kb.asset_time_report(min_trades=min_trades)
    csv_path = kb.save_asset_time_report(min_trades=min_trades)
    best_rows = report.get("best_by_hour", [])

    print(f"  Full table saved      : {csv_path}")
    print(f"  Minimum sample/hour   : {min_trades} finalized trades")

    if not best_rows:
        print("  Not enough finalized trades per hour yet.")
        return

    print(f"\n  {'Time':<13} {'Best asset':<18} {'Win%':>6} {'Trades':>7} {'W/L':>9} {'PnL':>10}  Use")
    print(f"  {'-'*80}")
    for row in best_rows:
        win_rate = row.get("win_rate_pct", 0.0)
        trades = row.get("trades", 0)
        use = "TRADE" if win_rate >= 60 and trades >= min_trades else "WATCH"
        wl = f"{row.get('wins', 0)}/{row.get('losses', 0)}"
        print(
            f"  {row.get('hour', ''):<13} "
            f"{row.get('asset', '')[:18]:<18} "
            f"{win_rate:>5.1f}% "
            f"{trades:>7} "
            f"{wl:>9} "
            f"${row.get('pnl', 0.0):>+9.2f}  "
            f"{use}"
        )


def main():
    print_header()

    kb     = KnowledgeBase()
    journal_paths = kb.get_all_journal_paths()
    combined_journal_path = kb.get_combined_journal_path()
    trades = kb.get_all_trades()
    n      = len(trades)
    perf   = kb.performance_report()

    # ── STATUS ──────────────────────────────────────────────────────
    section("CURRENT STATUS")
    print(f"  Total trades collected : {n}")
    print(f"  Journal files loaded   : {len(journal_paths)}")
    print(f"  Combined journal       : {combined_journal_path}")
    if trades:
        print(f"  Oldest trade           : {trades[0].get('timestamp', '')}")
        print(f"  Latest trade           : {trades[-1].get('timestamp', '')}")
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

    # ── ASSET / TIME SELECTION TABLE ────────────────────────────────
    section("ASSET TIME TABLE")
    print_asset_time_table(kb, min_trades=3)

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
    print(f"  Replaying full log history...")
    rl.replay_journal(combined_journal_path)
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

    # ── BACKTRACKING AGENT ──────────────────────────────────────────
    section("BACKTRACKING AGENT")
    backtracker = TradeBacktrackingAgent()
    tracking_report = backtracker.build_report(save=True)
    tracking_summary = tracking_report.get("summary", {})
    tracking_model = tracking_report.get("tracking_model", {})
    print(f"  Tracked trades      : {tracking_summary.get('total_trades', 0)}")
    print(f"  Finalized trades    : {tracking_summary.get('finalized_trades', 0)}")
    print(f"  Tracking win rate   : {tracking_summary.get('win_rate_pct', 0):.1f}%")
    print(f"  Report saved        : {backtracker.report_path}")
    print(f"  RL tracking model   : {tracking_model.get('states', 0)} states → {tracking_model.get('model_path')}")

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

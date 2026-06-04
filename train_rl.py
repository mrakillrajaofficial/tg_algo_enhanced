"""
train_rl.py  —  Train Q-table RL agent from trade journal
Run: python train_rl.py
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

from agents.agent2_rl        import RLFeedbackAgent
from agents.agent6_knowledge import KnowledgeBase
from agents.agent_trade_backtracker import TradeBacktrackingAgent
from core.logger import rotate_and_setup, get_logger
from config import settings

rotate_and_setup(settings.LOG_DIR, settings.LOG_ARCHIVE_DIR)
log = get_logger("TrainRL")


def main():
    kb  = KnowledgeBase()
    rl  = RLFeedbackAgent()

    trades = kb.get_all_trades()
    journal_path = kb.get_combined_journal_path()

    print(f"\n{'='*50}")
    print(f"  RL Q-TABLE TRAINING — FTT Agentic System")
    print(f"{'='*50}")
    print(f"  Total trades in all logs: {len(trades)}")

    if len(trades) < 5:
        print(f"\n  ❌ Need at least 5 trades. Run paper mode first.")
        return

    # Replay journal to populate Q-table
    print(f"\n  Replaying full log history into Q-table...")
    rl.replay_journal(journal_path)

    backtracker = TradeBacktrackingAgent()
    tracking_report = backtracker.build_report(save=True)
    tracking_summary = tracking_report.get("summary", {})
    tracking_model = tracking_report.get("tracking_model", {})

    states = rl.q.total_states()
    print(f"  Q-table states learned  : {states}")

    # Show top states by visit count
    if rl.q.visits:
        sorted_states = sorted(
            rl.q.visits.items(),
            key=lambda x: sum(x[1]),
            reverse=True
        )[:10]

        print(f"\n  Top {len(sorted_states)} most-visited states:")
        print(f"  {'State':<45} {'Visits':>7}  {'Q(BUY)':>8}  {'Q(SELL)':>8}  {'Pref':>6}")
        print(f"  {'-'*80}")
        for state, visits in sorted_states:
            total = sum(visits)
            qvals = rl.q.get(state)
            pref  = "BUY " if qvals[0] > qvals[1] else "SELL"
            print(f"  {state[:45]:<45} {total:>7}  {qvals[0]:>+8.3f}  {qvals[1]:>+8.3f}  {pref:>6}")

    # Win/loss breakdown
    wins   = [t for t in trades if t.get("win")]
    losses = [t for t in trades if not t.get("win")]
    wr     = len(wins) / len(trades) * 100 if trades else 0
    print(f"\n  Win rate   : {wr:.1f}%  ({len(wins)}W / {len(losses)}L)")
    print(f"  Backtracked trades : {tracking_summary.get('total_trades', 0)}")
    print(f"  Tracking model     : {tracking_model.get('states', 0)} states → {tracking_model.get('model_path')}")

    # Analyze which states are profitable
    if states >= 3:
        print(f"\n  Profitable states (Q(BUY)>0 or Q(SELL)>0):")
        profitable = {
            s: v for s, v in rl.q.q.items()
            if max(v) > 0.1 and sum(rl.q.visits.get(s, [0,0])) >= 2
        }
        print(f"  → {len(profitable)} / {states} states have positive Q-values")

    print(f"\n  ✅ Q-table saved → models/rl_qtable.json")
    print(f"\n  NOTE: Q-table is most useful after 200+ trades.")
    print(f"  Keep running paper mode to accumulate more data.")
    print(f"\n{'='*50}\n")


if __name__ == "__main__":
    main()

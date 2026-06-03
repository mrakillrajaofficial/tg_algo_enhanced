import csv
import os

from config import settings


class KnowledgeBase:
    def __init__(self, journal_path: str | None = None):
        self.journal_path = journal_path or os.path.join(settings.LOG_DIR, "trade_journal.csv")

    def get_journal_path(self) -> str:
        return self.journal_path

    def get_all_trades(self) -> list[dict]:
        if not os.path.exists(self.journal_path):
            return []

        with open(self.journal_path, newline="", encoding="utf-8") as f:
            return [self._normalize_trade(row) for row in csv.DictReader(f)]

    def get_training_data(self, feature_names: list[str]) -> list[dict]:
        rows = []
        for trade in self.get_all_trades():
            result = str(trade.get("result", "")).upper()
            if result not in ("WIN", "LOSS"):
                continue

            row = {name: self._feature_value(trade, name) for name in feature_names}
            row["label"] = 1 if result == "WIN" else 0
            rows.append(row)
        return rows

    def performance_report(self, last_n: int | None = None) -> dict:
        trades = [
            t for t in self.get_all_trades()
            if str(t.get("result", "")).upper() in ("WIN", "LOSS")
        ]
        if last_n:
            trades = trades[-last_n:]

        wins = [t for t in trades if t.get("win")]
        losses = [t for t in trades if not t.get("win")]
        total_pnl = sum(float(t.get("pnl", 0.0) or 0.0) for t in trades)
        gross_profit = sum(max(float(t.get("pnl", 0.0) or 0.0), 0.0) for t in trades)
        gross_loss = abs(sum(min(float(t.get("pnl", 0.0) or 0.0), 0.0) for t in trades))

        running = 0.0
        peak = 0.0
        max_drawdown = 0.0
        for trade in trades:
            running += float(trade.get("pnl", 0.0) or 0.0)
            peak = max(peak, running)
            max_drawdown = min(max_drawdown, running - peak)

        return {
            "total_trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": (len(wins) / len(trades) * 100.0) if trades else 0.0,
            "profit_factor": (gross_profit / gross_loss) if gross_loss else (gross_profit or 0.0),
            "total_pnl": total_pnl,
            "max_drawdown": abs(max_drawdown),
        }

    def _normalize_trade(self, row: dict) -> dict:
        out = dict(row)
        result = str(out.get("result", "")).upper()
        out["win"] = result == "WIN"
        for key in ("confidence", "amount", "pnl"):
            try:
                out[key] = float(out.get(key, 0.0) or 0.0)
            except ValueError:
                out[key] = 0.0
        return out

    def _feature_value(self, trade: dict, name: str) -> float:
        signal = str(trade.get("signal", "")).upper()
        state_key = str(trade.get("state_key", ""))
        parts = [part for part in state_key.split("|") if part]

        if name == "confidence":
            return float(trade.get("confidence", 0.0) or 0.0)
        if name == "amount":
            return float(trade.get("amount", 0.0) or 0.0)
        if name == "signal_buy":
            return 1.0 if signal == "BUY" else 0.0
        if name == "signal_sell":
            return 1.0 if signal == "SELL" else 0.0
        if name == "state_buy_votes":
            return float(sum(1 for part in parts if "B" in part))
        if name == "state_sell_votes":
            return float(sum(1 for part in parts if "S" in part))
        if name == "state_neutral_votes":
            return float(sum(1 for part in parts if "N" in part))
        if name == "state_high_conf":
            return float(sum(1 for part in parts if part.endswith("H")))
        if name == "state_mid_conf":
            return float(sum(1 for part in parts if part.endswith("M")))
        if name == "state_low_conf":
            return float(sum(1 for part in parts if part.endswith("L")))
        return 0.0

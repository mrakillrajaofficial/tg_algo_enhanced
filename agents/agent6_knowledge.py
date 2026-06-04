import csv
import glob
import os
from collections import defaultdict
from datetime import datetime

from config import settings


class KnowledgeBase:
    def __init__(self, journal_path: str | None = None):
        self.journal_path = journal_path or os.path.join(settings.LOG_DIR, "trade_journal.csv")

    def get_journal_path(self) -> str:
        return self.journal_path

    def get_all_journal_paths(self) -> list[str]:
        """Return archived journals plus the active journal in chronological order."""
        candidates = []
        archive_dir = getattr(settings, "JOURNAL_ARCHIVE_DIR", os.path.join(settings.LOG_DIR, "archive"))
        candidates.extend(glob.glob(os.path.join(archive_dir, "trade_journal*.csv")))
        candidates.append(self.journal_path)

        existing = []
        seen = set()
        for path in candidates:
            if os.path.exists(path) and path not in seen:
                existing.append(path)
                seen.add(path)

        return sorted(existing, key=self._journal_sort_key)

    def get_combined_journal_path(self) -> str:
        """Build a training journal from the start of archived logs through today."""
        out_path = os.path.join(settings.LOG_DIR, "combined_trade_journal.csv")
        rows = []
        fieldnames = None

        for path in self.get_all_journal_paths():
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    continue
                if fieldnames is None:
                    fieldnames = list(reader.fieldnames)
                for row in reader:
                    if not any((value or "").strip() for value in row.values()):
                        continue
                    rows.append(row)

        rows.sort(key=lambda row: row.get("timestamp", ""))
        fieldnames = fieldnames or [
            "timestamp", "asset", "mode", "signal",
            "confidence", "amount", "result", "pnl", "state_key",
        ]
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return out_path

    def get_all_trades(self) -> list[dict]:
        rows = []
        for path in self.get_all_journal_paths():
            with open(path, newline="", encoding="utf-8") as f:
                rows.extend(self._normalize_trade(row) for row in csv.DictReader(f))
        return sorted(rows, key=lambda row: row.get("timestamp", ""))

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

    def asset_time_report(self, min_trades: int = 3) -> dict:
        """
        Aggregate finalized trades by hour-of-day and asset.
        Times are taken directly from journal timestamps.
        """
        buckets = defaultdict(lambda: {
            "asset": "",
            "hour": "",
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "pnl": 0.0,
        })

        for trade in self.get_all_trades():
            result = str(trade.get("result", "")).upper()
            if result not in ("WIN", "LOSS"):
                continue
            asset = trade.get("asset") or "UNKNOWN"
            hour = self._trade_hour(trade.get("timestamp", ""))
            if hour is None:
                continue

            key = (hour, asset)
            row = buckets[key]
            row["asset"] = asset
            row["hour"] = f"{hour:02d}:00-{hour:02d}:59"
            row["trades"] += 1
            row["wins"] += 1 if result == "WIN" else 0
            row["losses"] += 1 if result == "LOSS" else 0
            row["pnl"] += float(trade.get("pnl", 0.0) or 0.0)

        rows = []
        for row in buckets.values():
            trades = row["trades"]
            row["win_rate_pct"] = (row["wins"] / trades * 100.0) if trades else 0.0
            row["avg_pnl"] = (row["pnl"] / trades) if trades else 0.0
            row["sample_ok"] = trades >= min_trades
            rows.append(row)

        rows.sort(key=lambda r: (r["hour"], -r["win_rate_pct"], -r["trades"], -r["pnl"]))
        best_by_hour = []
        for hour in range(24):
            hour_rows = [
                row for row in rows
                if row["hour"].startswith(f"{hour:02d}:") and row["sample_ok"]
            ]
            if hour_rows:
                best_by_hour.append(hour_rows[0])

        return {
            "min_trades": min_trades,
            "rows": rows,
            "best_by_hour": best_by_hour,
        }

    def save_asset_time_report(self, path: str | None = None, min_trades: int = 3) -> str:
        path = path or os.path.join(settings.LOG_DIR, "asset_time_winrate.csv")
        report = self.asset_time_report(min_trades=min_trades)
        fieldnames = [
            "hour", "asset", "trades", "wins", "losses",
            "win_rate_pct", "pnl", "avg_pnl", "sample_ok",
        ]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in report["rows"]:
                out = dict(row)
                out["win_rate_pct"] = f"{out['win_rate_pct']:.2f}"
                out["pnl"] = f"{out['pnl']:.4f}"
                out["avg_pnl"] = f"{out['avg_pnl']:.4f}"
                writer.writerow(out)
        return path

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

    def _trade_hour(self, timestamp: str) -> int | None:
        try:
            return datetime.strptime(timestamp[:19], "%Y-%m-%d %H:%M:%S").hour
        except Exception:
            return None

    def _journal_sort_key(self, path: str) -> tuple[str, str]:
        try:
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    ts = row.get("timestamp")
                    if ts:
                        return ts, path
        except Exception:
            pass
        return os.path.basename(path), path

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

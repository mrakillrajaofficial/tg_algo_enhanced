"""
agents/agent_trade_backtracker.py

Historical trade backtracking and tracking-model builder.

This agent is observational: it reads journals/system logs, reconstructs trade
open/close details when available, summarizes strategy/trend/status, and trains
a small Q-table from the complete trade history. It does not alter live signal
selection or risk logic.
"""

from __future__ import annotations

import csv
import glob
import json
import logging
import os
import re
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Iterable, Optional

from agents.agent_rl_learning import QTable, RLFeedbackAgent
from config import settings

log = logging.getLogger("trade_backtracker")


@dataclass
class TrackedTrade:
    timestamp: str
    asset: str
    mode: str
    signal: str
    confidence: float
    amount: float
    result: str
    pnl: float
    state_key: str
    strategy_used: str
    market_trend_moved: str
    status: str
    opened_at: str
    closed_at: str = ""
    open_price: Optional[float] = None
    close_price: Optional[float] = None
    close_reason: str = ""
    tracking_quality: str = "journal"


class TradeBacktrackingAgent:
    OPEN_RE = re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .* FTT tracked \| "
        r"entry=(?P<entry>[-+]?\d+(?:\.\d+)?) \| (?P<signal>BUY|SELL)"
    )
    CLOSE_RE = re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .* "
        r"(?P<signal>BUY|SELL) (?P<entry>[-+]?\d+(?:\.\d+)?)\D+(?P<exit>[-+]?\d+(?:\.\d+)?) "
        r"(?P<result>WIN|LOSS) PnL=\$(?P<pnl>[-+]?\d+(?:\.\d+)?)"
    )
    EARLY_RE = re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .* "
        r"\[(?P<reason>TP|SL)\] Early close (?P<signal>BUY|SELL) "
        r"entry=(?P<entry>[-+]?\d+(?:\.\d+)?) now=(?P<exit>[-+]?\d+(?:\.\d+)?) "
        r"PnL=\$(?P<pnl>[-+]?\d+(?:\.\d+)?)"
    )

    def __init__(
        self,
        log_dir: str | None = None,
        model_dir: str | None = None,
        report_path: str | None = None,
    ):
        self.log_dir = log_dir or settings.LOG_DIR
        self.model_dir = model_dir or settings.MODEL_DIR
        self.report_path = report_path or os.path.join(self.log_dir, "trade_backtracking_report.json")
        self.model_path = os.path.join(self.model_dir, "trade_backtracking_model.json")
        self.q = QTable()

    def journal_paths(self) -> list[str]:
        archive_dir = getattr(settings, "JOURNAL_ARCHIVE_DIR", os.path.join(self.log_dir, "archive"))
        paths = glob.glob(os.path.join(archive_dir, "trade_journal*.csv"))
        paths.append(os.path.join(self.log_dir, "trade_journal.csv"))
        return self._sort_existing(paths)

    def system_log_paths(self) -> list[str]:
        archive_dir = getattr(settings, "LOG_ARCHIVE_DIR", os.path.join(self.log_dir, "archive"))
        paths = glob.glob(os.path.join(archive_dir, "multi_agent_system*.log"))
        paths.append(os.path.join(self.log_dir, "multi_agent_system.log"))
        return self._sort_existing(paths)

    def build_report(self, save: bool = True) -> dict:
        rows = self._read_journal_rows(self.journal_paths())
        traces = self._parse_system_traces(self.system_log_paths())
        tracked = self._merge_rows_with_traces(rows, traces)
        summary = self._summarize(tracked)
        model_summary = self.train_tracking_model(tracked)

        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": {
                "journal_paths": self.journal_paths(),
                "system_log_paths": self.system_log_paths(),
            },
            "summary": summary,
            "tracking_model": model_summary,
            "trades": [asdict(t) for t in tracked],
        }
        if save:
            os.makedirs(os.path.dirname(self.report_path), exist_ok=True)
            with open(self.report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            log.info("[Backtrack] report saved to %s", self.report_path)
        return report

    def train_tracking_model(self, tracked: Iterable[TrackedTrade]) -> dict:
        prev_state = None
        prev_action = None
        n = 0
        wins = 0
        rl_reward = RLFeedbackAgent(self.model_dir)

        for trade in tracked:
            if trade.result not in ("WIN", "LOSS"):
                continue
            state = self._tracking_state(trade)
            action = 0 if trade.signal == "BUY" else 1
            reward = rl_reward._shape_reward(trade.pnl, trade.result == "WIN")
            if prev_state is not None:
                self.q.update(prev_state, prev_action, reward, state)
            prev_state = state
            prev_action = action
            n += 1
            wins += 1 if trade.result == "WIN" else 0

        os.makedirs(self.model_dir, exist_ok=True)
        self.q.save(self.model_path)
        return {
            "model_path": self.model_path,
            "trained_trades": n,
            "win_rate_pct": round((wins / n * 100.0) if n else 0.0, 2),
            "states": len(self.q.table),
        }

    def observe_open(self, trade: dict) -> None:
        self._append_live_event({
            "event": "OPEN",
            "timestamp": trade.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            "signal": trade.get("signal", ""),
            "entry_price": trade.get("entry_price"),
            "state_key": trade.get("state_key", ""),
            "status": "OPEN",
        })

    def observe_close(self, trade: dict, result: str, pnl: float, exit_price: float, reason: str = "duration") -> None:
        self._append_live_event({
            "event": "CLOSE",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "opened_at": trade.get("timestamp", ""),
            "signal": trade.get("signal", ""),
            "entry_price": trade.get("entry_price"),
            "exit_price": exit_price,
            "result": result,
            "pnl": pnl,
            "reason": reason,
            "state_key": trade.get("state_key", ""),
            "status": "CLOSED",
        })

    def _read_journal_rows(self, paths: Iterable[str]) -> list[dict]:
        rows = []
        for path in paths:
            try:
                with open(path, newline="", encoding="utf-8") as f:
                    rows.extend(row for row in csv.DictReader(f) if row.get("timestamp"))
            except Exception as e:
                log.warning("[Backtrack] unable to read %s: %s", path, e)
        return sorted(rows, key=lambda row: row.get("timestamp", ""))

    def _parse_system_traces(self, paths: Iterable[str]) -> dict[str, deque[dict]]:
        opens: deque[dict] = deque()
        matched = defaultdict(deque)

        for path in paths:
            try:
                with open(path, encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        open_match = self.OPEN_RE.search(line)
                        if open_match:
                            opens.append({
                                "timestamp": open_match.group("ts"),
                                "signal": open_match.group("signal"),
                                "open_price": float(open_match.group("entry")),
                            })
                            continue

                        close_match = self.CLOSE_RE.search(line)
                        reason = "duration"
                        if not close_match:
                            close_match = self.EARLY_RE.search(line)
                            reason = "early_tp_sl"
                        if close_match:
                            self._match_close(opens, matched, close_match, reason)
            except Exception as e:
                log.warning("[Backtrack] unable to parse %s: %s", path, e)

        return matched

    def _match_close(self, opens: deque[dict], matched: dict[str, deque[dict]], close_match, reason: str) -> None:
        signal = close_match.group("signal")
        entry = float(close_match.group("entry"))
        selected = None
        for candidate in list(opens):
            if candidate["signal"] == signal and abs(candidate["open_price"] - entry) <= 0.00005:
                selected = candidate
                break
        if selected is None:
            return
        opens.remove(selected)
        selected.update({
            "closed_at": close_match.group("ts"),
            "close_price": float(close_match.group("exit")),
            "result": close_match.groupdict().get("result") or ("WIN" if float(close_match.group("pnl")) > 0 else "LOSS"),
            "pnl": float(close_match.group("pnl")),
            "close_reason": reason,
        })
        matched[selected["timestamp"]].append(selected)

    def _merge_rows_with_traces(self, rows: Iterable[dict], traces: dict[str, deque[dict]]) -> list[TrackedTrade]:
        tracked = []
        for row in rows:
            signal = (row.get("signal") or "").upper()
            result = (row.get("result") or "").upper()
            opened_at = row.get("timestamp", "")
            trace = self._pop_nearest_trace(opened_at, traces)
            open_price = trace.get("open_price") if trace else None
            close_price = trace.get("close_price") if trace else None
            closed_at = trace.get("closed_at", "") if trace else ""

            tracked.append(TrackedTrade(
                timestamp=opened_at,
                asset=row.get("asset", ""),
                mode=row.get("mode", ""),
                signal=signal,
                confidence=self._float(row.get("confidence")),
                amount=self._float(row.get("amount")),
                result=result,
                pnl=self._float(row.get("pnl")),
                state_key=row.get("state_key", ""),
                strategy_used=self._strategy_from_state(row.get("state_key", ""), signal, self._float(row.get("confidence"))),
                market_trend_moved=self._market_move(signal, result, open_price, close_price),
                status=self._status_from_result(result),
                opened_at=opened_at,
                closed_at=closed_at or self._estimated_close_time(opened_at, row.get("mode", "")),
                open_price=open_price,
                close_price=close_price,
                close_reason=(trace.get("close_reason") if trace else self._close_reason(result)),
                tracking_quality="log_trace" if trace else "journal_estimate",
            ))
        return tracked

    def _pop_nearest_trace(self, timestamp: str, traces: dict[str, deque[dict]]) -> Optional[dict]:
        if timestamp in traces and traces[timestamp]:
            return traces[timestamp].popleft()
        row_dt = self._parse_dt(timestamp)
        if row_dt is None:
            return None
        for key in sorted(traces):
            key_dt = self._parse_dt(key)
            if key_dt and abs((key_dt - row_dt).total_seconds()) <= 8 and traces[key]:
                return traces[key].popleft()
        return None

    def _summarize(self, tracked: list[TrackedTrade]) -> dict:
        finalized = [t for t in tracked if t.result in ("WIN", "LOSS")]
        wins = sum(1 for t in finalized if t.result == "WIN")
        by_strategy = Counter(t.strategy_used for t in finalized)
        by_status = Counter(t.status for t in tracked)
        by_trend = Counter(t.market_trend_moved for t in finalized)
        return {
            "total_trades": len(tracked),
            "finalized_trades": len(finalized),
            "wins": wins,
            "losses": len(finalized) - wins,
            "win_rate_pct": round((wins / len(finalized) * 100.0) if finalized else 0.0, 2),
            "total_pnl": round(sum(t.pnl for t in finalized), 4),
            "strategy_usage": dict(by_strategy),
            "status": dict(by_status),
            "market_trend_moved": dict(by_trend),
            "oldest_trade": tracked[0].timestamp if tracked else "",
            "latest_trade": tracked[-1].timestamp if tracked else "",
        }

    def _strategy_from_state(self, state_key: str, signal: str, confidence: float) -> str:
        if not state_key:
            return f"{signal}_NO_STATE"
        parts = [part for part in state_key.split("|") if part]
        direction_code = "B" if signal == "BUY" else "S"
        aligned = sum(1 for part in parts if direction_code in part)
        high = sum(1 for part in parts if part.endswith("H"))
        ratio = aligned / len(parts) if parts else 0.0

        if ratio >= 0.75 and high >= 2:
            return f"{signal}_STRONG_TREND_FOLLOWING"
        if ratio >= 0.50:
            return f"{signal}_CONSENSUS_CONTINUATION"
        if confidence >= 0.75:
            return f"{signal}_HIGH_CONFIDENCE_REVERSAL"
        return f"{signal}_LOW_CONSENSUS"

    def _market_move(self, signal: str, result: str, open_price: Optional[float], close_price: Optional[float]) -> str:
        if open_price is not None and close_price is not None:
            if close_price > open_price:
                return "UP"
            if close_price < open_price:
                return "DOWN"
            return "FLAT"
        if result == "WIN" and signal == "BUY":
            return "UP_INFERRED"
        if result == "WIN" and signal == "SELL":
            return "DOWN_INFERRED"
        if result == "LOSS" and signal == "BUY":
            return "DOWN_INFERRED"
        if result == "LOSS" and signal == "SELL":
            return "UP_INFERRED"
        return "UNKNOWN"

    def _tracking_state(self, trade: TrackedTrade) -> str:
        return "|".join([
            trade.state_key or "NO_STATE",
            trade.strategy_used,
            trade.market_trend_moved,
            self._confidence_bucket(trade.confidence),
        ])

    def _confidence_bucket(self, confidence: float) -> str:
        if confidence >= 0.75:
            return "CONF_HIGH"
        if confidence >= 0.60:
            return "CONF_MID"
        return "CONF_LOW"

    def _status_from_result(self, result: str) -> str:
        if result in ("WIN", "LOSS"):
            return "CLOSED"
        if result == "PENDING":
            return "OPEN"
        if result == "FAILED":
            return "FAILED"
        return result or "UNKNOWN"

    def _close_reason(self, result: str) -> str:
        if result in ("WIN", "LOSS"):
            return "journal_finalized"
        if result == "PENDING":
            return "still_open_or_unresolved"
        return result.lower() if result else "unknown"

    def _estimated_close_time(self, timestamp: str, mode: str) -> str:
        if mode != "ftt":
            return ""
        opened = self._parse_dt(timestamp)
        if opened is None:
            return ""
        return (opened + timedelta(seconds=settings.FTT_DURATION)).strftime("%Y-%m-%d %H:%M:%S")

    def _append_live_event(self, event: dict) -> None:
        path = os.path.join(self.log_dir, "trade_tracking_events.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def _sort_existing(self, paths: Iterable[str]) -> list[str]:
        existing = sorted({path for path in paths if os.path.exists(path)})
        return sorted(existing, key=lambda path: (self._first_timestamp(path), path))

    def _first_timestamp(self, path: str) -> str:
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    match = re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", line)
                    if match:
                        return match.group(0)
        except Exception:
            pass
        return os.path.basename(path)

    def _parse_dt(self, value: str) -> Optional[datetime]:
        try:
            return datetime.strptime(value[:19], "%Y-%m-%d %H:%M:%S")
        except Exception:
            return None

    def _float(self, value) -> float:
        try:
            return float(value or 0.0)
        except Exception:
            return 0.0

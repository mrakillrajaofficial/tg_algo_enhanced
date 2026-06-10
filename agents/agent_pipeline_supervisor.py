"""
agents/agent_pipeline_supervisor.py
════════════════════════════════════════════════════════════════════
Agent 3 — Pipeline Supervisor & Automation Guard

Responsibilities:
  • Pre-flight health checks on browser, data feed and model.
  • Wraps every trade execution with retry logic and timeout guard.
  • Detects asset closure / low-payout and switches to the best
    available 24/7 asset automatically.
  • Enforces circuit-breaker: stops trading if win-rate drops
    below the target threshold.
  • Recovers browser session on crash without restarting the loop.
════════════════════════════════════════════════════════════════════
"""

import asyncio
import logging
import os
import time
from collections import deque
from typing import Optional, Tuple

try:
    from notifications.telegram import send_telegram
except Exception:
    def send_telegram(msg):
        return False

log = logging.getLogger("agent3_supervisor")

# Assets tried in order when the current one is unavailable
from agents.asset_names import (
    PREFERRED_ASSETS_ORDERED,
    normalize_asset_display_name,
    same_asset,
)


class CircuitBreaker:
    """
    Stops trading when the recent win-rate falls below the target.
    Auto-resets after a cooldown period.
    """

    def __init__(self, target_win_rate: float = 0.90,
                 min_trades: int = 5,
                 cooldown_s: float = 300.0):
        self.target          = target_win_rate
        self.min_trades      = min_trades
        self.cooldown_s      = cooldown_s
        self._tripped_at: Optional[float] = None
        # Use a rolling buffer of recent outcomes for a stable win-rate
        self._window_size = max(1, min_trades)
        self._outcomes = deque(maxlen=self._window_size)  # True=win, False=loss

    def record(self, win: bool):
        """Record a trade outcome into the rolling window."""
        self._outcomes.append(bool(win))

    @property
    def win_rate(self) -> float:
        if not self._outcomes:
            return 1.0
        return sum(1 for v in self._outcomes if v) / len(self._outcomes)

    def should_stop(self) -> Tuple[bool, str]:
        """Returns (True, reason) if trading should pause."""
        if self._tripped_at is not None:
            elapsed = time.time() - self._tripped_at
            if elapsed < self.cooldown_s:
                remaining = int(self.cooldown_s - elapsed)
                return True, f"Circuit breaker cooling down — {remaining}s left"
            else:
                log.info("[CB] Cooldown complete — resetting circuit breaker")
                self._tripped_at = None
                self._outcomes.clear()

        if len(self._outcomes) >= self.min_trades and self.win_rate < self.target:
            self._tripped_at = time.time()
            return True, (f"Win-rate {self.win_rate:.0%} below target {self.target:.0%} "
                          f"— pausing {self.cooldown_s:.0f}s")
        return False, ""


class PipelineSupervisorAgent:
    """
    Pipeline Supervisor — Agent 3.

    Wraps trade execution and health monitoring.
    """

    MAX_TRADE_RETRIES        = 3
    TRADE_TIMEOUT_S          = 15.0
    MAX_CONSECUTIVE_FAILURES = 5
    ASSET_CHANGE_TIMEOUT_S   = 12.0

    def __init__(self, bot, risk_manager, agent1, agent2, asset_selector=None):
        self.bot   = bot
        self.risk  = risk_manager
        self.a1    = agent1
        self.a2    = agent2
        self.asset_selector = asset_selector
        # Use realistic CB: 45% target over a 10-trade rolling window
        self.cb    = CircuitBreaker(target_win_rate=0.45,
                                    min_trades=10,
                                    cooldown_s=300.0)
        self.consecutive_failures = 0
        self.max_consecutive_failures = self.MAX_CONSECUTIVE_FAILURES
        self._current_asset: Optional[str] = None
        # Trade placement guards
        self._last_trade_placed_at: Optional[float] = None
        self._pending_trade: bool = False
        self._consecutive_losses: int = 0

    # ── Health Checks ────────────────────────────────────────────

    async def verify_pipeline_health(self) -> Tuple[bool, str, bool]:
        """Quick health pulse — browser alive, data feed flowing.

        Returns (healthy, reason, recoverable).
        recoverable=False means the failure is due to risk or circuit breaker
        conditions and should not trigger browser recovery attempts.
        """
        # 1. Browser alive?
        try:
            ok = await asyncio.wait_for(self.bot.is_alive(), timeout=3.0)
            if not ok:
                reason = "Browser not alive"
                log.warning(f"[Supervisor] {reason}")
                return False, reason, True
        except Exception as e:
            reason = f"Browser health check error: {e}"
            log.warning(f"[Supervisor] {reason}")
            return False, reason, True

        # 2. Risk manager not halted?
        status = self.risk.status()
        if status.get("halted"):
            detail = status.get("halt_reason") or (
                f"daily P&L ${status.get('daily_pnl', 0.0):+.2f}"
            )
            reason = f"Risk manager has halted trading for today ({detail})"
            log.warning(f"[Supervisor] {reason}")
            return False, reason, False

        # 3. Circuit breaker?
        stop, reason = self.cb.should_stop()
        if stop:
            log.warning(f"[Supervisor] Circuit breaker active: {reason}")
            try:
                send_telegram(f"[Supervisor] Circuit breaker active: {reason}")
            except Exception:
                pass
            return False, reason, False

        return True, "", True

    def handle_tick_outcome(self, success: bool):
        if success:
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1

    async def recover_pipeline(self) -> bool:
        """Attempt to recover a broken browser session."""
        log.warning("[Supervisor] Attempting pipeline recovery...")
        try:
            await self.bot.stop()
        except Exception:
            pass
        await asyncio.sleep(3)
        try:
            await self.bot.start()
            ok = await self.bot.login()
            if ok:
                await self.bot.select_asset(
                    self._current_asset or self.a1.asset
                )
                self.consecutive_failures = 0
                log.info("[Supervisor] Pipeline recovered successfully.")
                return True
        except Exception as e:
            log.error(f"[Supervisor] Recovery failed: {e}")
        return False

    # ── Asset Management ─────────────────────────────────────────

    async def ensure_best_asset(self) -> str:
        """
        Verify the current asset is open, then scan FTT candidates.
        If a stronger asset is available, switch to it.
        Returns the asset that is now active.
        """
        from config import settings

        current_asset = normalize_asset_display_name(self._current_asset or settings.ASSET)
        current_score = await self._score_asset(current_asset)
        payout = await self._get_payout(current_asset)
        best_asset = current_asset
        best_score = current_score if current_score is not None else 0.0

        if payout and payout >= 70:
            log.info(f"[Supervisor] Current asset {current_asset} payout={payout}%")
            best_score = max(best_score, 0.0)
        else:
            log.info(f"[Supervisor] Current asset {current_asset} payout={payout}% — scanning alternatives")

        if self.asset_selector is not None:
            pos_info = self.asset_selector.analyze_position(current_asset)
            if pos_info.get("has_open_position") and not pos_info.get("should_add"):
                log.info(f"[Supervisor] Current asset {current_asset} has open position and is not suitable for adding")
                best_score = -1.0

        # Use asset selector agent to score candidate assets if available
        if self.asset_selector is not None:
            selection_asset, selection_score, selection_reason = self.asset_selector.select_best_asset(
                available_assets=PREFERRED_ASSETS_ORDERED,
                current_asset=current_asset,
                exclude_current=False,
            )
            if selection_asset and selection_score is not None:
                log.info(f"[Supervisor] Selector proposed {selection_asset} score={selection_score:.2%} | {selection_reason}")
                selection_asset = normalize_asset_display_name(selection_asset)
                if not same_asset(selection_asset, current_asset) and selection_score >= 0.45:
                    log.info(f"[Supervisor] AUTO asset change requested by selector: {current_asset} -> {selection_asset}")
                    if await self._switch_to_asset(selection_asset, selection_score):
                        return selection_asset
                    log.warning(f"[Supervisor] Selector asset switch failed; scanning fallback assets")

        for asset in PREFERRED_ASSETS_ORDERED:
            asset = normalize_asset_display_name(asset)
            if same_asset(asset, current_asset):
                continue
            score = await self._score_asset(asset)
            if score is None or abs(score) < 0.25:
                continue
            asset_payout = await self._get_payout(asset)
            if not asset_payout or asset_payout < 70:
                continue
            if abs(score) > abs(best_score) + 0.12:
                log.info(f"[Supervisor] Found stronger asset {asset} score={score:.3f} payout={asset_payout}%")
                best_asset = asset
                best_score = score

        best_asset = normalize_asset_display_name(best_asset)
        if not same_asset(best_asset, current_asset):
            if await self._switch_to_asset(best_asset, best_score):
                return best_asset
            log.warning(f"[Supervisor] Failed to select {best_asset}; keeping {current_asset}")

        self._current_asset = current_asset
        return current_asset

    async def _switch_to_asset(self, asset: str, score: float) -> bool:
        asset = normalize_asset_display_name(asset)
        log.info(f"[Supervisor] Switching chart to selected best asset {asset} | score={score:.3f}")
        if await self.bot.select_asset(asset):
            self._current_asset = asset
            try:
                self.a1.reset(asset)
            except Exception:
                pass
            log.info(f"[Supervisor] Active chart asset changed automatically to {asset}")
            return True
        return False

    async def _score_asset(self, asset: str) -> Optional[float]:
        """Estimate the asset's current FTT momentum from 1m/5m chart patterns."""
        try:
            from data.fetcher import fetch_multi_timeframe
            dfs = await asyncio.to_thread(fetch_multi_timeframe, asset, ["M1", "M5"])
        except Exception:
            return None

        if not dfs:
            return None

        total = 0.0
        weight = 0.0
        for tf, df in dfs.items():
            if df.empty or len(df) < 8:
                continue
            last = df.iloc[-1]
            start = df.iloc[-5] if len(df) >= 5 else df.iloc[0]
            momentum = (last.close - start.close) / max(abs(start.close), 1e-9)
            trend = 0.0
            if last.macd > last.macd_signal:
                trend += 0.6
            elif last.macd < last.macd_signal:
                trend -= 0.6
            if last.rsi < 40:
                trend += 0.35
            elif last.rsi > 60:
                trend -= 0.35
            bb_mid = float(last.bb_mid)
            if last.close > bb_mid:
                trend += 0.15
            else:
                trend -= 0.15

            tf_weight = 1.0 if tf == "M1" else 1.3
            total += tf_weight * (momentum * 40 + trend)
            weight += tf_weight

        if weight == 0:
            return None

        score = total / weight
        return float(score)

    async def _get_payout(self, asset: str) -> Optional[int]:
        """Try to read the payout percentage for an asset from the UI."""
        try:
            payout = await asyncio.wait_for(
                self.bot.get_asset_payout(asset), timeout=5.0
            )
            return payout
        except Exception:
            return None

    # ── Trade Execution ──────────────────────────────────────────

    async def safe_execute_trade(self, signal, confidence: float, mode: str) -> bool:
        """
        Execute a trade with:
          • Risk-manager approval gate
          • Up to 3 retries with back-off
          • Per-attempt timeout
          • Circuit-breaker recording
        """
        from config import settings

        # Gate 1: Risk approval (fetch payout, estimate trade risk, pass training override)
        from config import settings
        trade_amt = getattr(settings, 'TRADE_AMOUNT', None)
        payout = None
        try:
            # try to fetch payout for the current asset (best-effort)
            payout = await asyncio.wait_for(self._get_payout(self._current_asset or self.a1.asset), timeout=3.0)
        except Exception:
            payout = None

        approved, reason = self.risk.approve(
            signal, confidence, mode,
            trade_amount=trade_amt,
            allow_during_training=getattr(settings, 'TRAINING_MODE', False),
        )
        if not approved:
            log.info(f"[Supervisor] Risk blocked: {reason}")
            return False

        # Gate: Do not place new trades if previous trade still pending
        now = time.time()
        if self._pending_trade:
            log.info("[Supervisor] Skip: previous trade still pending")
            return False
        # Enforce 60s cooldown between placed trades
        if self._last_trade_placed_at and (now - self._last_trade_placed_at) < 60:
            remaining = int(60 - (now - self._last_trade_placed_at))
            log.info(f"[Supervisor] Skip: cooldown {remaining}s remaining since last trade")
            return False

        # Gate 2: Confidence minimum (hard floor)
        if confidence < settings.CONFIDENCE_THRESHOLD:
            log.info(f"[Supervisor] Confidence {confidence:.2%} < threshold — skip")
            return False

        # Gate 3: Circuit breaker
        stop, cb_reason = self.cb.should_stop()
        if stop:
            log.info(f"[Supervisor] CB skip: {cb_reason}")
            return False

        # Execute with retries
        for attempt in range(1, self.MAX_TRADE_RETRIES + 1):
            try:
                if not await self._ensure_trade_asset_ready():
                    log.warning("[Supervisor] Active chart asset not ready; waiting before retry")
                    await asyncio.sleep(1.5 * attempt)
                    continue

                log.info(f"[Supervisor] Execute attempt {attempt}/{self.MAX_TRADE_RETRIES} "
                         f"— {signal.value} {mode.upper()}")

                if mode == "ftt":
                    result = await asyncio.wait_for(
                        self.bot.place_ftt_trade(signal, settings.FTT_DURATION),
                        timeout=self.TRADE_TIMEOUT_S,
                    )
                else:
                    result = await asyncio.wait_for(
                        self.bot.place_forex_trade(signal),
                        timeout=self.TRADE_TIMEOUT_S,
                    )

                if result:
                    log.info(f"[Supervisor] Trade placed successfully (attempt {attempt})")
                    # Mark last placed time and set pending flag
                    self._last_trade_placed_at = time.time()
                    self._pending_trade = True
                    return True

                log.warning(f"[Supervisor] Attempt {attempt} returned False")
            except asyncio.TimeoutError:
                log.warning(f"[Supervisor] Attempt {attempt} timed out after {self.TRADE_TIMEOUT_S}s")
            except Exception as e:
                log.error(f"[Supervisor] Attempt {attempt} exception: {e}")

            if attempt < self.MAX_TRADE_RETRIES:
                await asyncio.sleep(0.5 * attempt)   # 0.5s, 1.0s back-off

        log.error("[Supervisor] All trade attempts failed")
        return False

    async def _ensure_trade_asset_ready(self) -> bool:
        target_asset = normalize_asset_display_name(self._current_asset or self.a1.asset)
        if not target_asset:
            return True

        if hasattr(self.bot, "ensure_active_asset"):
            log.info(f"[Supervisor] Verifying active chart before trade: {target_asset}")
            return await self.bot.ensure_active_asset(
                target_asset,
                timeout_s=self.ASSET_CHANGE_TIMEOUT_S,
            )

        if hasattr(self.bot, "wait_for_active_asset"):
            return await self.bot.wait_for_active_asset(
                target_asset,
                timeout_s=self.ASSET_CHANGE_TIMEOUT_S,
            )

        return True

    def record_outcome(self, win: bool):
        """Update circuit breaker after a trade resolves."""
        # Clear pending flag when any trade outcome is recorded
        self._pending_trade = False
        self.cb.record(win)
        wr = self.cb.win_rate
        total = len(self.cb._outcomes) if hasattr(self.cb, '_outcomes') else 0
        log.info(f"[Supervisor] CB win-rate={wr:.0%} | window={total}")
        # Track consecutive losses and enforce hard stop after 3
        if win:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            log.warning(f"[Supervisor] Consecutive losses: {self._consecutive_losses}")
            if self._consecutive_losses >= 3:
                try:
                    self.risk._halted = True
                    self.risk._halt_reason = "3 consecutive losses — session halted"
                    log.warning("[Supervisor] 3 consecutive losses — halting trading for the session")
                    try:
                        send_telegram("[Supervisor] 3 consecutive losses — halting trading for the session")
                    except Exception:
                        pass
                except Exception:
                    pass

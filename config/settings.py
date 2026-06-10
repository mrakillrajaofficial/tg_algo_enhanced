"""config/settings.py — v3"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env', override=True)

DATA_DIR = os.getenv("DATA_DIR", "data")
OLYMPTRADE_URL = os.getenv("OLYMPTRADE_URL", "https://olymptrade.com/platform")
EMAIL    = os.getenv("OLYMPTRADE_EMAIL", "mrakillraja@gmail.com")
PASSWORD = os.getenv("OLYMPTRADE_PASSWORD", "jANUAKILL@123")
ASSET    = os.getenv("ASSET", "EUR/USD OTC")
TRADE_AMOUNT  = float(os.getenv("TRADE_AMOUNT", "10"))
TRADE_MODE    = os.getenv("TRADE_MODE", "ftt").lower()
FTT_DURATION  = int(os.getenv("FTT_DURATION", "60"))
ASSET_SCAN_INTERVAL = int(os.getenv("ASSET_SCAN_INTERVAL_SECONDS", "120"))

# ✓ FIX: Lowered from 0.62 → 0.50 to START TRADING ASAP during first 2 hours
# Once system is profitable, raise gradually to 0.65+
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.66"))
# Minimum consensus ratio required to place a live trade (e.g., 0.66 = 4/6 or 2/3)
CONSENSUS_THRESHOLD = float(os.getenv("CONSENSUS_THRESHOLD", "0.66"))
MODEL_TYPE           = os.getenv("MODEL_TYPE", "ensemble")
LOOKBACK_CANDLES     = int(os.getenv("LOOKBACK_CANDLES", "200"))
CANDLE_TIMEFRAME     = os.getenv("CANDLE_TIMEFRAME", "M1")

MAX_DAILY_TRADES   = int(os.getenv("MAX_DAILY_TRADES", "50"))
MAX_DAILY_LOSS_USD = float(os.getenv("MAX_DAILY_LOSS_USD", "10"))
STOP_LOSS_PCT      = float(os.getenv("STOP_LOSS_PCT", "0.02"))
POLL_INTERVAL      = int(os.getenv("POLL_INTERVAL_SECONDS", "30"))
HEADLESS           = os.getenv("HEADLESS", "true").lower() in ("1","true","yes")
AUTO_ASSET_SWITCH  = os.getenv("AUTO_ASSET_SWITCH", "true").lower() in ("1", "true", "yes")
LOG_DIR            = os.getenv("LOG_DIR",   "logs")
LOG_DATE_FORMAT            = os.getenv("LOG_DATE_FORMAT", "%Y%m%d")
LOG_ARCHIVE_DIR            = os.getenv("LOG_ARCHIVE_DIR", os.path.join(LOG_DIR, "archive"))
JOURNAL_ARCHIVE_DIR        = os.getenv("JOURNAL_ARCHIVE_DIR", os.path.join(LOG_DIR, "archive"))
RESET_TODAY_LOGS_ON_STARTUP = os.getenv("RESET_TODAY_LOGS_ON_STARTUP", "false").lower() in ("1", "true", "yes")
RL_USE_IN_LIVE_TRADING     = os.getenv("RL_USE_IN_LIVE_TRADING", "false").lower() in ("1", "true", "yes")
MODEL_DIR                  = os.getenv("MODEL_DIR", "models")
# Target profit settings (used by RL and risk heuristics)
TARGET_PROFIT_PER_TRADE_USD = float(os.getenv("TARGET_PROFIT_PER_TRADE_USD", "100.0"))
# Soft cap for individual trade loss to encourage smaller losses
MAX_TRADE_LOSS_USD = float(os.getenv("MAX_TRADE_LOSS_USD", "500.0"))
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "8709590457:AAEkRgWVajur5DemISlvC4fXyi807F14egk")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "1054045565")
# When true, allow trades during training runs but enforce per-trade risk limits
TRAINING_MODE = os.getenv("TRAINING_MODE", "false").lower() in ("1", "true", "yes")

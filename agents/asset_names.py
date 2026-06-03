"""
Shared asset display names.

The browser needs the same labels shown in Olymptrade's asset picker, while
older logs and env files may still contain compact names such as EURUSD-OTC.
"""

PREFERRED_ASSETS_ORDERED = [
    "EUR/USD OTC", "GBP/USD OTC", "USD/JPY OTC", "AUD/USD OTC",
    "EUR/GBP OTC", "USD/CAD OTC", "NZD/USD OTC",
    "BTC/USD OTC", "ETH/USD OTC", "LTC/USD OTC",
    "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD",
]

ASSET_DISPLAY_NAME_MAP = {
    "EURUSD-OTC": "EUR/USD OTC",
    "GBPUSD-OTC": "GBP/USD OTC",
    "USDJPY-OTC": "USD/JPY OTC",
    "AUDUSD-OTC": "AUD/USD OTC",
    "EURGBP-OTC": "EUR/GBP OTC",
    "USDCAD-OTC": "USD/CAD OTC",
    "NZDUSD-OTC": "NZD/USD OTC",
    "BTCUSD-OTC": "BTC/USD OTC",
    "ETHUSD-OTC": "ETH/USD OTC",
    "LTCUSD-OTC": "LTC/USD OTC",
    "EURUSD": "EUR/USD",
    "GBPUSD": "GBP/USD",
    "USDJPY": "USD/JPY",
    "AUDUSD": "AUD/USD",
    "EURGBP": "EUR/GBP",
    "USDCAD": "USD/CAD",
    "NZDUSD": "NZD/USD",
    "BTCUSD": "BTC/USD",
    "ETHUSD": "ETH/USD",
    "LTCUSD": "LTC/USD",
}


def normalize_asset_display_name(asset: str) -> str:
    asset = (asset or "").strip()
    return ASSET_DISPLAY_NAME_MAP.get(asset.upper(), asset)


def same_asset(left: str, right: str) -> bool:
    return normalize_asset_display_name(left) == normalize_asset_display_name(right)

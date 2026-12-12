"""Live XAUUSD market data ingestion package."""

from backend.market_data.candle_buffer import CandleBuffer
from backend.market_data.models import Candle, PriceTick, ProviderMetadata
from backend.market_data.providers import (
    AuthenticationError,
    BaseMarketDataProvider,
    FinnhubProvider,
    MarketDataError,
    OandaProvider,
    RateLimitError,
    SwissquoteProvider,
    TwelveDataProvider,
    WebSocketPlanRestrictedError,
    create_provider,
    list_available_providers,
)
from backend.market_data.service import MarketDataService

__all__ = [
    "Candle",
    "PriceTick",
    "ProviderMetadata",
    "CandleBuffer",
    "MarketDataError",
    "RateLimitError",
    "AuthenticationError",
    "BaseMarketDataProvider",
    "TwelveDataProvider",
    "FinnhubProvider",
    "OandaProvider",
    "SwissquoteProvider",
    "create_provider",
    "list_available_providers",
    "MarketDataService",
]

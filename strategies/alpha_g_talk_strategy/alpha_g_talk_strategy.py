"""AlphaG with one extra line per flagged coin: how much was it talked about?

Daily mention counts come from the AssetFeed market data API and need
ASSETFEED_API_KEY. Signals and orders are the same as in AlphaG.
"""
import os
import statistics
from datetime import date, datetime, timezone
from typing import Any, Optional

import requests

from logging_utils import logger
from strategies.alpha_g_strategy.alpha_g_strategy import AlphaGStrategy, ReversalSignal

ASSETFEED_URL = "https://api.assetfeed.com/api/v2"
DEFAULT_DAYS = 7
ALLOWED_DAYS = (3, 7, 14, 30, 90, 180, 365)  # what the API accepts
REFUSALS = {
    401: "AssetFeed: the API key was not accepted. Check ASSETFEED_API_KEY.",
    403: "AssetFeed: this key does not include that many days. Set ASSETFEED_DAYS to 7 or fewer.",
    429: "AssetFeed: this key has no requests left for now.",
}


def _today() -> date:
    return datetime.now(timezone.utc).date()


def _days_from_env() -> int:
    raw = os.getenv("ASSETFEED_DAYS", "").strip()
    if not raw:
        return DEFAULT_DAYS
    if raw.isdigit() and int(raw) in ALLOWED_DAYS:
        return int(raw)
    logger.warning(f"ASSETFEED_DAYS must be one of {ALLOWED_DAYS}, using {DEFAULT_DAYS}")
    return DEFAULT_DAYS


class AlphaGTalkStrategy(AlphaGStrategy):
    """AlphaG strategy with mention counts in the reversal message."""

    MAX_COINS = 10
    TELEGRAM_LIMIT = 4096
    MIN_COMPARISON_DAYS = 3

    def __init__(self) -> None:
        super().__init__()
        self._api_key = os.getenv("ASSETFEED_API_KEY", "")
        self._names: dict[str, str] = {}
        self._days = _days_from_env()
        # One value per day, so a coin is asked about once a day
        self._charts: dict[tuple[str, date], Any] = {}

    def _build_reversal_lines(self, reversals: list[ReversalSignal]) -> list[str]:  # type: ignore[override]
        lines = AlphaGStrategy._build_reversal_lines(reversals)
        if not self._api_key:
            return lines

        # Same order as AlphaG: one entry per coin after the two header lines
        ordered = sorted(
            reversals,
            key=lambda x: (abs(x.full_candles_change_pct), abs(x.current_change_pct)),
            reverse=True,
        )
        length = len("\n".join(lines))
        refusal = None
        for index, reversal in enumerate(ordered[:self.MAX_COINS], start=2):
            try:
                talk = self._talk_line(reversal)
            except (requests.ConnectionError, requests.Timeout) as e:
                logger.warning(f"AssetFeed is unreachable, no more lookups: {e}")
                break
            except requests.HTTPError as e:
                logger.warning(f"AssetFeed request for {reversal.symbol} failed: {e}")
                status = e.response.status_code if e.response is not None else None
                if status in REFUSALS:
                    refusal = REFUSALS[status]
                    break
                continue
            except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as e:
                logger.warning(f"Unexpected AssetFeed answer for {reversal.symbol}: {e}")
                continue

            if talk is None:
                continue
            length += len(talk)
            if length > self.TELEGRAM_LIMIT:
                break
            lines[index] += talk

        if refusal and len("\n".join(lines)) + len(refusal) + 3 <= self.TELEGRAM_LIMIT:
            lines.append(f"⚠️ {refusal}")
        return lines

    def _talk_line(self, reversal: ReversalSignal) -> Optional[str]:
        """Describe the newest full day of mentions, or return None if there is none."""
        coin = self._find_coin(reversal)
        if coin is None:
            return None
        symbol, name = coin

        today = _today()
        data = self._charts.get((symbol, today))
        if data is None:
            data = self._get(
                "get_chart_data",
                {"class": "crypto", "identifier": symbol, "kind": "mentions", "days": self._days},
            )
            self._charts = {key: value for key, value in self._charts.items() if key[1] == today}
            self._charts[(symbol, today)] = data
        # A ticker gets the data of its best ranked coin, which may not be this one
        if data["asset"]["name"].casefold() != name.casefold():
            return None
        counts: dict[date, int] = {}
        for point in data["series"]:
            day = date.fromisoformat(point["date"])
            # A missing value is not zero, and today is not over yet
            if point["value"] is not None and day < today:
                counts[day] = int(point["value"])
        if not counts:
            return None

        latest = max(counts)
        weekend = latest.weekday() >= 5
        # Weekends are quieter, so a day is only compared with days of the same kind
        others = [day for day in sorted(counts) if day != latest and (day.weekday() >= 5) == weekend]
        text = f" • Talk on {latest:%a} {latest.isoformat()} (AssetFeed): {counts[latest]:,} mentions"

        if weekend:
            if others:
                text += f" ({others[-1]:%a}: {counts[others[-1]]:,})"
        elif len(others) >= self.MIN_COMPARISON_DAYS:
            usual = statistics.median(counts[day] for day in others)
            if usual > 0:
                text += f", {counts[latest] / usual:.1f}x a usual weekday"
        return text + "\n"

    def _find_coin(self, reversal: ReversalSignal) -> Optional[tuple[str, str]]:
        """Find the AssetFeed symbol and name of a Hyperliquid coin."""
        symbol = reversal.symbol
        if symbol.startswith("k") and symbol[1:].isupper():  # kPEPE is 1000 PEPE
            symbol = symbol[1:]
        if symbol in self._names:
            return symbol, self._names[symbol]

        coins = self._get("search_cryptos", {"query": reversal.name})
        matches = [c for c in coins if c["symbol"].upper() == symbol.upper()]
        named = [c for c in matches if c["name"].casefold() == reversal.name.casefold()]
        # Several coins can share a ticker: take the one with the same name, or the only one
        if named:
            matches = named
        elif len(matches) != 1:
            return None
        name = str(matches[0]["name"])
        self._names[symbol] = name
        return symbol, name

    def _get(self, endpoint: str, params: dict[str, Any]) -> Any:
        response = requests.get(
            f"{ASSETFEED_URL}/{endpoint}",
            params=params,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()["data"]

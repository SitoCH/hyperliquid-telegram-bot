from datetime import date, timedelta
from typing import Any, Optional, Sequence
from unittest.mock import MagicMock, patch

import pytest
import requests

from strategies.alpha_g_strategy.alpha_g_strategy import AlphaGStrategy, ReversalSignal
from strategies.alpha_g_talk_strategy.alpha_g_talk_strategy import AlphaGTalkStrategy

MODULE = "strategies.alpha_g_talk_strategy.alpha_g_talk_strategy"
TODAY = date(2026, 12, 17)  # Thursday; the newest mocked point is Tuesday 2026-12-15


def _signal(symbol: str = "SOL", name: str = "Solana", change: float = 30.0) -> ReversalSignal:
    return ReversalSignal(symbol=symbol, name=name, movement_type="surge",
                          full_candles_change_pct=change, current_change_pct=-2.0, current_price=100.0)


def _week(values: Sequence[Optional[int]], last: date) -> list[dict[str, Any]]:
    return [{"date": (last - timedelta(days=len(values) - 1 - i)).isoformat(), "value": value}
            for i, value in enumerate(values)]


def _response(data: Any, status: int = 200) -> MagicMock:
    response = MagicMock(status_code=status)
    response.json.return_value = {"success": True, "data": data}
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(response=response)
    return response


def _api(series: list[dict[str, Any]], statuses: Optional[dict[str, int]] = None,
         best: Optional[dict[str, str]] = None) -> Any:
    coins = {"Solana": "SOL", "Sui": "SUI", "Pepe": "PEPE"}
    # The coin the chart data belongs to when asked by ticker
    charted = {symbol: name for name, symbol in coins.items()} | (best or {})

    def get(url: str, params: dict[str, Any], **_: Any) -> MagicMock:
        if url.endswith("/search_cryptos"):
            if params["query"] not in coins:
                return _response([])
            symbol = coins[params["query"]]
            return _response([{"symbol": symbol, "name": params["query"] + " Classic"},
                              {"symbol": symbol, "name": params["query"]}])
        symbol = params["identifier"]
        status = (statuses or {}).get(symbol, 200)
        asset = {"class": "crypto", "identifier": charted[symbol].lower(), "name": charted[symbol]}
        return _response({"asset": asset, "series": series}, status)

    return get


@pytest.fixture(autouse=True)
def links() -> Any:
    # get_link needs a running bot
    target = "strategies.alpha_g_strategy.alpha_g_strategy.telegram_utils.get_link"
    with patch(target, side_effect=lambda text, params: text):
        yield


@pytest.fixture
def strategy(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    with patch(f"{MODULE}._today", return_value=TODAY):
        yield AlphaGTalkStrategy()


def test_without_key_the_message_is_the_alpha_g_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    with patch(f"{MODULE}.requests.get") as get:
        lines = AlphaGTalkStrategy()._build_reversal_lines([_signal()])
    assert lines == AlphaGStrategy._build_reversal_lines([_signal()])
    get.assert_not_called()


def test_weekday_is_compared_with_the_other_weekdays(strategy: AlphaGTalkStrategy) -> None:
    # Wed Dec 9 .. Tue Dec 15; Saturday and Sunday are quiet
    series = _week([900, 1000, 1100, 200, 300, 1000, 3000], date(2026, 12, 15))
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)) as get:
        lines = strategy._build_reversal_lines([_signal()])

    assert lines[2].endswith(" • Talk on Tue 2026-12-15 (AssetFeed): 3,000 mentions, 3.0x a usual weekday\n")
    chart = get.call_args_list[-1]
    assert chart.args[0] == "https://api.assetfeed.com/api/v2/get_chart_data"
    assert chart.kwargs["params"] == {"class": "crypto", "identifier": "SOL", "kind": "mentions", "days": 7}
    assert chart.kwargs["headers"] == {"Authorization": "Bearer test-key"}
    assert chart.kwargs["timeout"] == 10


@pytest.mark.parametrize("offset", range(7))
def test_quiet_weekends_do_not_look_like_news(strategy: AlphaGTalkStrategy, offset: int) -> None:
    last = date(2026, 12, 9) + timedelta(days=offset)
    values = [250 if (last - timedelta(days=6 - i)).weekday() >= 5 else 1000 for i in range(7)]
    with patch(f"{MODULE}._today", return_value=last + timedelta(days=2)), \
            patch(f"{MODULE}.requests.get", side_effect=_api(_week(values, last))):
        line = strategy._build_reversal_lines([_signal()])[2].splitlines()[-1]

    if last.weekday() >= 5:
        other = "Sun" if last.weekday() == 5 else "Sat"
        assert line.endswith(f"250 mentions ({other}: 250)")
    else:
        assert line.endswith("1,000 mentions, 1.0x a usual weekday")


def test_no_ratio_when_there_are_too_few_days_to_compare(strategy: AlphaGTalkStrategy) -> None:
    series = _week([None, None, None, None, None, 1000, 3000], date(2026, 12, 15))
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)):
        lines = strategy._build_reversal_lines([_signal()])
    assert lines[2].endswith("Talk on Tue 2026-12-15 (AssetFeed): 3,000 mentions\n")


def test_missing_latest_day_is_not_zero(strategy: AlphaGTalkStrategy) -> None:
    series = _week([1000, 1000, 1000, 200, 300, 2000, None], date(2026, 12, 15))
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)):
        lines = strategy._build_reversal_lines([_signal()])
    assert lines[2].endswith("Talk on Mon 2026-12-14 (AssetFeed): 2,000 mentions, 2.0x a usual weekday\n")


def test_unfinished_today_is_ignored(strategy: AlphaGTalkStrategy) -> None:
    series = _week([1000, 200, 300, 1000, 2000, 1000, 5], TODAY)
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)):
        lines = strategy._build_reversal_lines([_signal()])
    assert "Talk on Wed 2026-12-16" in lines[2]


def test_each_coin_gets_its_own_line_and_one_failure_is_skipped(strategy: AlphaGTalkStrategy) -> None:
    series = _week([1000] * 7, date(2026, 12, 15))
    signals = [_signal("SUI", "Sui", 25.0), _signal("SOL", "Solana", 40.0)]
    with patch(f"{MODULE}.requests.get", side_effect=_api(series, {"SOL": 422})):
        lines = strategy._build_reversal_lines(signals)
    assert lines[2] == AlphaGStrategy._build_reversal_lines([signals[1]])[2]
    assert "Sui" in lines[3] and "Talk on" in lines[3]


@pytest.mark.parametrize("status, words", [
    (401, "was not accepted"),
    (403, "does not include that many days"),
    (429, "no requests left"),
])
def test_rejected_key_or_limit_stops_the_lookups(
    strategy: AlphaGTalkStrategy, status: int, words: str
) -> None:
    series = _week([1000] * 7, date(2026, 12, 15))
    signals = [_signal("SOL", "Solana", 40.0), _signal("SUI", "Sui", 25.0)]
    with patch(f"{MODULE}.requests.get", side_effect=_api(series, {"SOL": status})) as get:
        lines = strategy._build_reversal_lines(signals)
    assert lines[:-1] == AlphaGStrategy._build_reversal_lines(signals)
    assert words in lines[-1]
    assert get.call_count == 2


@pytest.mark.parametrize("raw, days", [("", 7), ("30", 30), ("365", 365), ("10", 7), ("x", 7)])
def test_days_setting(monkeypatch: pytest.MonkeyPatch, raw: str, days: int) -> None:
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    monkeypatch.setenv("ASSETFEED_DAYS", raw)
    series = _week([1000] * 7, date(2026, 12, 15))
    with patch(f"{MODULE}._today", return_value=TODAY), patch(f"{MODULE}.requests.get", side_effect=_api(series)) as get:
        AlphaGTalkStrategy()._build_reversal_lines([_signal()])
    assert get.call_args_list[-1].kwargs["params"]["days"] == days


def test_a_coin_is_charted_once_a_day(strategy: AlphaGTalkStrategy) -> None:
    series = _week([1000] * 7, date(2026, 12, 15))
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)) as get:
        first = strategy._build_reversal_lines([_signal()])
        second = strategy._build_reversal_lines([_signal()])
    assert first == second
    assert sum(call.args[0].endswith("/get_chart_data") for call in get.call_args_list) == 1


def test_network_error_keeps_the_alpha_g_message(strategy: AlphaGTalkStrategy) -> None:
    signals = [_signal(), _signal("SUI", "Sui", 25.0)]
    with patch(f"{MODULE}.requests.get", side_effect=requests.Timeout()) as get:
        lines = strategy._build_reversal_lines(signals)
    assert lines == AlphaGStrategy._build_reversal_lines(signals)
    assert get.call_count == 1


def test_k_prefixed_symbol_and_coin_cache(strategy: AlphaGTalkStrategy) -> None:
    series = _week([1000] * 7, date(2026, 12, 15))
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)) as get:
        first = strategy._build_reversal_lines([_signal("kPEPE", "Pepe")])
        strategy._build_reversal_lines([_signal("kPEPE", "Pepe")])
    assert "Talk on" in first[2]
    urls = [call.args[0].rsplit("/", 1)[1] for call in get.call_args_list]
    assert urls == ["search_cryptos", "get_chart_data"]


def test_ticker_that_charts_another_coin_gets_no_line(strategy: AlphaGTalkStrategy) -> None:
    series = _week([1000] * 7, date(2026, 12, 15))
    signal = _signal()
    with patch(f"{MODULE}.requests.get", side_effect=_api(series, best={"SOL": "Solana Classic"})):
        lines = strategy._build_reversal_lines([signal])
    assert lines == AlphaGStrategy._build_reversal_lines([signal])


def test_unknown_coin_gets_no_line(strategy: AlphaGTalkStrategy) -> None:
    signal = _signal("NOPE", "Nope")
    with patch(f"{MODULE}.requests.get", side_effect=_api([])) as get:
        lines = strategy._build_reversal_lines([signal])
    assert lines == AlphaGStrategy._build_reversal_lines([signal])
    assert get.call_count == 1


def test_only_the_first_coins_are_looked_up_and_message_fits_telegram(strategy: AlphaGTalkStrategy) -> None:
    series = _week([1000] * 7, date(2026, 12, 15))
    signals = [_signal("SOL", "Solana", 30.0 + i) for i in range(15)]
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)):
        lines = strategy._build_reversal_lines(signals)
    assert sum("Talk on" in line for line in lines) == AlphaGTalkStrategy.MAX_COINS

    room = len("\n".join(AlphaGStrategy._build_reversal_lines(signals))) + 200
    strategy.TELEGRAM_LIMIT = room
    with patch(f"{MODULE}.requests.get", side_effect=_api(series)):
        lines = strategy._build_reversal_lines(signals)
    assert len("\n".join(lines)) <= room
    assert 0 < sum("Talk on" in line for line in lines) < AlphaGTalkStrategy.MAX_COINS


def test_bot_loads_it_by_name() -> None:
    from hyperliquid_bot import load_strategy

    assert type(load_strategy("alpha_g_talk_strategy")).__name__ == "AlphaGTalkStrategy"

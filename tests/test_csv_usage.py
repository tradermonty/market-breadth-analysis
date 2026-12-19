"""Protect the public description of the price selection policy."""

from types import SimpleNamespace

import pandas as pd
import pytest

import market_breadth as mb
from scripts.publish_market_breadth import render_llms_txt


@pytest.mark.parametrize(
    'fields,expected',
    [
        ({'adjClose': 91, 'adjusted_close': 92, 'close': 100}, 91),
        ({'adjusted_close': 92, 'close': 100}, 92),
        ({'close': 100}, 100),
    ],
)
def test_price_field_precedence(monkeypatch, fields, expected):
    rows = [{'date': '2026-01-02', **fields}, {'date': '2026-01-05', 'close': 101}]
    client = SimpleNamespace(get_historical_price_data=lambda *_: rows)
    monkeypatch.setattr(mb, '_fmp_fetcher', client)
    prices = mb.fetch_price_data_fmp('SPY', '2026-01-02', '2026-01-05')
    assert prices.iloc[0] == expected
    if expected == 100:
        assert prices.iloc[1] == 101
    else:
        assert pd.isna(prices.iloc[1])


def test_feed_dictionary_warns_about_fallback_and_revisions():
    guide = render_llms_txt(['S&P500_Price'], short_ma=8, latest='2026-01-05')
    assert 'adjusted close preferred, close fallback' in guide
    assert 'Previously published dates can change' in guide
    assert 'docs/csv_usage.md' in guide

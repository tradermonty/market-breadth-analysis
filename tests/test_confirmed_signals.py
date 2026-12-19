"""Tests for point-of-observation dates on identical, append-only inputs."""

import numpy as np
import pandas as pd
import pytest

import market_breadth as mb
from backtest.backtest import Backtest
from backtest.pivot_detection import confirmed_pivots
from scripts.publish_market_breadth import render_llms_txt

COLUMNS = ['TV_Peak_Confirmed', 'TV_Long_Trough_Confirmed', 'TV_Short_Trough_Confirmed']


def _sample():
    # Smooth breadth above .70, then below .40. Drop the raw series below
    # .20 in time for the short entry and finish with a sharp reversal.
    values = np.repeat([0.8, 1.0, 0.1, 0.9], [22, 26, 140, 32])
    return pd.Series(values, index=pd.bdate_range('2020-01-02', periods=len(values)))


def _signals(raw):
    bt = Backtest(short_ma=8)
    bt.breadth_index = raw
    bt.long_ma_line = raw.ewm(span=200, adjust=False).mean()
    bt.short_ma_line = raw.ewm(span=8, adjust=False).mean()
    bt._precompute_tv_signals()
    return bt._tv_peak_signals, bt._tv_long_trough_signals, bt._tv_short_trough_signals


def test_every_prefix_keeps_earlier_confirmations():
    raw = _sample()
    full = _signals(raw)
    for signals, (pivot, confirmation) in zip(full, [(47, 67), (187, 207), (187, 197)], strict=True):
        assert list(signals) == [raw.index[confirmation]]
        assert signals[raw.index[confirmation]][0] == raw.index[pivot]
    for size in range(1, len(raw) + 1):
        for short, complete in zip(_signals(raw.iloc[:size]), full, strict=True):
            assert short == {day: event for day, event in complete.items() if day <= raw.index[size - 1]}


def test_export_separates_hindsight_from_confirmation(monkeypatch, tmp_path):
    monkeypatch.setattr(mb, 'reports_dir', tmp_path)
    raw = _sample()
    chart = mb.extract_chart_data(raw.to_frame(), pd.Series(100.0, index=raw.index), short_ma_period=8)
    path, _ = mb.export_chart_data_to_csv(chart, 8)
    assert path.read_bytes() == (tmp_path / 'market_breadth_data.csv').read_bytes()
    frame = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
    assert frame['Is_Peak'].iloc[47]
    assert not frame['TV_Peak_Confirmed'].iloc[47]
    for column, signals in zip(COLUMNS, _signals(raw), strict=True):
        assert frame.index[frame[column]].tolist() == list(signals)
    text = render_llms_txt(frame.columns, short_ma=8, latest=str(frame.index[-1].date()))
    assert 'retrospective' in text and 'confirmation date' in text
    assert 'undocumented' not in text


def test_invalid_time_axes_cannot_produce_confirmations():
    raw = _sample()
    with pytest.raises(ValueError, match='sorted'):
        _signals(raw.iloc[::-1])
    with pytest.raises(ValueError, match='unique'):
        _signals(pd.concat([raw, raw.tail(1)]))
    with pytest.raises(ValueError, match='share'):
        confirmed_pivots(raw, raw, raw.iloc[1:])
    with pytest.raises(ValueError, match='positive'):
        confirmed_pivots(raw, raw, raw, pivot_len_short=0)


def test_newest_first_prices_are_sorted_before_ma_and_ema(monkeypatch):
    raw = _sample()
    prices = pd.DataFrame({'adjusted_close': np.arange(len(raw)) + 100.0}, index=raw.index)
    above = mb.calculate_above_ma(prices.iloc[::-1], window=3)
    pd.testing.assert_frame_equal(above, mb.calculate_above_ma(prices, window=3))
    with pytest.raises(ValueError, match='one stock price'):
        mb.calculate_above_ma(pd.concat([prices, prices.tail(1)]), window=3)

    bt = Backtest(
        tv_price_csv='mock',
        tv_breadth_csv='mock',
        short_ma=8,
        start_date=str(raw.index[0].date()),
        end_date=str(raw.index[-1].date()),
    )
    monkeypatch.setattr(bt, '_load_tv_price_data', lambda: prices.iloc[::-1].copy())
    monkeypatch.setattr(bt, '_load_tv_breadth_index', lambda: raw.copy())
    monkeypatch.setattr(bt, 'execute_trades', lambda: None)
    monkeypatch.setattr(bt, 'calculate_performance', lambda: None)
    monkeypatch.setattr(bt, 'visualize_results', lambda **kwargs: None)
    bt.run()
    pd.testing.assert_series_equal(bt.long_ma_line, raw.ewm(span=200, adjust=False).mean(), check_freq=False)
    assert bt._tv_peak_signals == _signals(raw)[0]

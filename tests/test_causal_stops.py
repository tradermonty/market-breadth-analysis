"""Deterministic execution-order checks for issue #20."""

import math

import pandas as pd
import pytest

from backtest.backtest import Backtest


def make_backtest(bars, *, entry=0, **kwargs):
    """Supply (adjusted open, low, close) and an already confirmed signal."""
    options = dict(stop_loss_pct=0.10, commission=0, slippage=0, use_saved_data=True, tv_breadth_csv='fixture')
    options.update(kwargs)
    bt = Backtest(**options)
    dates = pd.bdate_range('2024-02-05', periods=len(bars))
    bt.price_data = pd.DataFrame(bars, index=dates, columns=['adjusted_open', 'adjusted_low', 'adjusted_close'])
    # Unadjusted prices would miss the stops on this fixture.
    bt.price_data['open'] = bt.price_data['adjusted_open'] * 2
    bt.price_data['low'] = bt.price_data['adjusted_low'] * 2
    bt.short_ma_bottoms = []
    bt.long_ma_bottoms = []
    bt.peaks = []
    bt._tv_peak_signals = {}
    bt._tv_short_trough_signals = {dates[entry]: (dates[entry], 0.1)}
    bt._tv_long_trough_signals = {}
    return bt


@pytest.mark.parametrize(('next_open', 'expected_fill'), [(125, 108), (100, 100)])
def test_close_entry_and_trailing_update_only_protect_subsequent_bars(next_open, expected_fill):
    # Entry day's low precedes the fill. On day two the active stop is 90,
    # even though the rally to 120 will lift tomorrow's stop to 108.
    bt = make_backtest(
        [(100, 50, 100), (100, 95, 120), (next_open, 99, 130)],
        use_trailing_stop=True,
        trailing_stop_pct=0.10,
    )
    bt.execute_trades()
    (trade,) = bt.trade_log
    assert trade['entry_date'] == bt.price_data.index[0]
    assert trade['exit_date'] == bt.price_data.index[2]
    assert trade['exit_reason'] == 'stop loss'
    assert trade['exit_price'] == pytest.approx(expected_fill)


@pytest.mark.parametrize('current_close', [95, 120])
@pytest.mark.parametrize('trailing', [False, True])
def test_intraday_volatility_fill_is_independent_of_current_close(current_close, trailing):
    bt = make_backtest(
        [(100, 99, 100), (100, 99, 110), (110, 99, 100), (95, 85, current_close)],
        entry=2,
        use_volatility_stop=True,
        vol_trailing_mode=trailing,
        vol_atr_period=2,
        vol_atr_multiplier=1,
    )
    bt.execute_trades()
    # Only the prior +10% and -9.09% returns were available at the open.
    prior_sample_std = abs(0.10 - (100 / 110 - 1)) / math.sqrt(2)
    (trade,) = bt.trade_log
    assert trade['exit_reason'] == 'stop loss'
    assert trade['exit_price'] == pytest.approx(100 * (1 - prior_sample_std))


def test_scale_in_does_not_reset_the_highest_close():
    bt = make_backtest(
        [(100, 99, 100), (100, 99, 120), (115, 110, 112), (112, 105, 115)],
        no_pyramiding=False,
        use_trailing_stop=True,
        trailing_stop_pct=0.10,
    )
    date = bt.price_data.index[2]
    bt._tv_long_trough_signals[date] = (date, 0.1)
    bt.execute_trades()
    assert len(bt.trade_log) == 2
    for trade in bt.trade_log:
        assert trade['exit_reason'] == 'stop loss'
        assert trade['exit_price'] == pytest.approx(108)


def test_fixed_stop_uses_actual_cost_basis_and_charges_each_side_once():
    # Additive cost sizing would request 10 shares, causing the entire buy to fail.
    bt = make_backtest([(100, 80, 100), (98, 90, 95)], initial_capital=1020.05, slippage=0.01, commission=0.01)
    bt.execute_trades()
    buy, sell = bt.trades
    assert buy['shares'] == sell['shares'] == 9
    basis = 100 * 1.01 * 1.01
    assert buy['total_cost'] == pytest.approx(9 * basis)
    assert sell['reason'] == 'stop loss'
    assert sell['price'] == pytest.approx(basis * 0.90 * 0.99)
    net_proceeds = 9 * basis * 0.90 * 0.99 * 0.99
    assert bt.current_capital == pytest.approx(bt.initial_capital - 9 * basis + net_proceeds)
    assert bt.equity_curve[-1]['equity'] == pytest.approx(bt.current_capital)


def test_close_only_stop_does_not_infer_an_intraday_fill_from_raw_prices():
    bt = make_backtest([(100, 95, 100), (97, 80, 95), (96, 80, 85)])
    del bt.price_data['adjusted_open']
    bt.execute_trades()
    (trade,) = bt.trade_log
    assert trade['exit_reason'] == 'stop loss'
    assert trade['exit_date'] == bt.price_data.index[2]
    assert trade['exit_price'] == 85


def test_pine_delays_entry_and_skips_stop_only_on_the_fill_bar():
    bt = make_backtest([(110, 90, 110), (100, 50, 95), (80, 70, 105)], tv_pine_compat=True)
    bt.execute_trades()
    (trade,) = bt.trade_log
    assert trade['entry_date'] == bt.price_data.index[1]
    assert trade['entry_price'] == 100
    assert trade['exit_reason'] == 'stop loss'
    assert trade['exit_date'] == bt.price_data.index[2]
    assert trade['exit_price'] == 80


@pytest.mark.parametrize('invalid_open', [None, float('nan'), 0, float('inf')])
def test_pine_never_substitutes_raw_open_or_future_close_for_next_open(invalid_open):
    bt = make_backtest([(100, 95, 100), (100, 90, 110)], tv_pine_compat=True)
    if invalid_open is None:
        del bt.price_data['adjusted_open']
    else:
        bt.price_data['adjusted_open'] = [100.0, invalid_open]
    with pytest.raises(ValueError, match='adjusted_open'):
        bt.execute_trades()
    assert not bt.trades


def test_pine_discards_stale_buy_when_already_long_without_a_pending_exit():
    bt = make_backtest([(100, 95, 100), (80, 75, 90)], tv_pine_compat=True)
    date = bt.price_data.index[0]
    assert bt._execute_entry(date - pd.Timedelta(days=3), 100, 10, 'carried position')
    bt._pending_entry = ('long_ma_bottom', 1.0)
    bt.execute_trades()
    buy, sell = bt.trades
    assert buy['shares'] == sell['shares'] == 10
    assert sell['reason'] == 'stop loss'
    assert bt._pending_entry is None

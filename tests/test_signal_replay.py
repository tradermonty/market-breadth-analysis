"""Compare both production decision paths against complete, independent fill ledgers."""

from typing import NamedTuple
from unittest.mock import Mock

import pandas as pd
import pytest

from backtest.backtest import Backtest
from trade.run_market_breadth_trade import MarketBreadthTrader


class Fill(NamedTuple):
    side: str
    qty: int
    date: str
    price: float
    reason: str
    signal_date: str


SETTINGS = dict(
    long_ma=1,
    pivot_len_long=1,
    disable_short_ma_entry=True,
    initial_capital=1000,
    stop_loss_pct=0.10,
    slippage=0,
    commission=0,
)
ENTRY = Fill('BUY', 10, '2026-05-06', 100, 'long_trough', '2026-05-06')
PEAK = Fill('SELL', 10, '2026-05-11', 105, 'peak', '2026-05-11')
STOP = Fill('SELL', 10, '2026-05-07', 90, 'stop', '2026-05-07')


def _backtest(prices, breadth):
    bt = Backtest(tv_mode=True, **SETTINGS)
    bt.price_data = prices.copy()
    bt.breadth_index = breadth
    bt.long_ma_line = breadth  # EMA(1)
    bt.short_ma_line = breadth.ewm(span=bt.short_ma, adjust=False).mean()
    bt.short_ma_bottoms, bt.long_ma_bottoms, bt.peaks = [], [], []
    bt._precompute_tv_signals()
    bt.execute_trades()

    reasons = {'long_ma_bottom': 'long_trough', 'peak exit': 'peak', 'stop loss': 'stop'}
    fills = []
    for trade in bt.trades:
        day = trade['date'].date().isoformat()
        reason = reasons[trade['reason']]
        fills.append(Fill(trade['action'], trade['shares'], day, trade['price'], reason, day))
    assert bt.current_position == 0
    return fills


def _replay(prices, breadth, state_dir, miss_entry):
    # The injected interface cannot submit orders. Use real test-mode state, decisions and fill accounting.
    api = Mock(spec=['get_position', 'get_latest_bar', 'get_account'])
    api.get_account.return_value.cash = SETTINGS['initial_capital']
    trader = MarketBreadthTrader(testmode=True, alpaca_api=api, state_dir=state_dir, **SETTINGS)
    trader._apply_fill_repair = Mock(wraps=trader._apply_fill_repair)
    fills = []
    for date, price in prices['adjusted_close'].items():
        day = date.date().isoformat()
        if miss_entry and day == ENTRY.date:
            continue
        trader.test_date = day
        trader.test_dt = None
        api.get_position.return_value.qty = trader.current_position
        api.get_latest_bar.return_value.c = price
        trader.breadth_index = breadth.loc[:date]
        trader.long_ma_line = trader.breadth_index
        trader._detect_signals()
        trader.check_signals_and_trade()

        records = trader._read_order_state()['records']
        calls = trader._apply_fill_repair.call_args_list
        assert len(records) == len(calls)
        for record, call in zip(records[len(fills) :], calls[len(fills) :], strict=True):
            _, qty, reason, signal_date, fill_price = call.args
            signal = pd.Timestamp(signal_date).date().isoformat()
            assert (record['qty'], record['signal_type'], record['signal_date']) == (qty, reason, signal)
            side = {'B': 'BUY', 'S': 'SELL'}[record['side']]
            fills.append(Fill(side, qty, day, fill_price, reason, signal))
        assert trader.current_position == sum(f.qty if f.side == 'BUY' else -f.qty for f in fills)
    assert trader.current_position == 0
    return fills


@pytest.mark.parametrize(
    ('scenario', 'thursday', 'expected_bt', 'expected_replay'),
    [
        ('aligned', (100, 96, 103), [ENTRY, PEAK], [ENTRY, PEAK]),
        ('recovery', (100, 89, 103), [ENTRY, STOP], [ENTRY, PEAK]),
        ('gap', (84, 83, 88), [ENTRY, STOP._replace(price=84)], [ENTRY, STOP._replace(price=88)]),
        (
            'missed',
            (100, 96, 103),
            [ENTRY, PEAK],
            [ENTRY._replace(qty=9, date='2026-05-07', price=103), PEAK._replace(qty=9)],
        ),
    ],
)
def test_tv_vs_close_window(tmp_path, scenario, thursday, expected_bt, expected_replay):
    dates = pd.bdate_range('2026-05-04', periods=6)
    breadth = pd.Series([0.50, 0.30, 0.45, 0.62, 0.82, 0.60], index=dates)
    prices = pd.DataFrame(
        [(100, 99, 100)] * 3 + [thursday, (103, 102, 104), (104, 103, 105)],
        columns=['adjusted_open', 'adjusted_low', 'adjusted_close'],
        index=dates,
    )
    model = _backtest(prices, breadth)
    replay = _replay(prices, breadth, tmp_path, miss_entry=scenario == 'missed')
    # Require exact ordered fills on BOTH paths. A shared regression must fail even if both paths still agree.
    assert model == expected_bt
    assert replay == expected_replay
    assert (model == replay) == (scenario == 'aligned')

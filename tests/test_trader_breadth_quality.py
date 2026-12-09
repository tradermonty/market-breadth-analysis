"""Live trading must not derive signals from a breadth index built on a handful of tickers."""

import tempfile
import unittest
from datetime import datetime
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import market_breadth as mb
from trade.run_market_breadth_trade import ExecutionBlocked, MarketBreadthTrader

MODULE = 'trade.run_market_breadth_trade'
TICKERS = [f'T{i:02d}' for i in range(20)]
TODAY = pd.Timestamp('2026-12-09')  # Wednesday
SUNDAY = pd.Timestamp('2026-12-06')


class TestDropNonSessionRows(unittest.TestCase):
    def test_01_weekend_and_holiday_rows_are_dropped(self):
        days = pd.to_datetime(['2026-11-25', '2026-11-26', '2026-11-27', '2026-11-29', '2026-11-30'])
        kept = mb.drop_non_session_rows(pd.DataFrame({'A': range(5)}, index=days))
        self.assertEqual([d.day for d in kept.index], [25, 27, 30])  # Thanksgiving and Sunday removed

    def test_02_weekends_are_dropped_without_a_calendar(self):
        days = pd.to_datetime(['2026-12-04', '2026-12-06', '2026-12-07'])
        with patch.object(mb, '_session_calendar', side_effect=RuntimeError('unavailable')):
            kept = mb.drop_non_session_rows(pd.DataFrame({'A': range(3)}, index=days))
        self.assertEqual([d.day for d in kept.index], [4, 7])

    def test_03_empty_frame_is_returned_unchanged(self):
        self.assertTrue(mb.drop_non_session_rows(pd.DataFrame()).empty)


class TestTraderBreadthQuality(unittest.TestCase):
    def setUp(self):
        self.trader = MarketBreadthTrader(
            symbol='SSO', long_ma=200, alpaca_api=Mock(), state_dir=tempfile.mkdtemp(), short_ma=8
        )
        self.trader._acted_signals = set()
        sessions = mb._session_calendar().sessions_in_range('2025-01-02', '2026-12-08')
        rng = np.random.default_rng(1)
        walk = 100 + rng.normal(0, 1, (len(sessions), len(TICKERS))).cumsum(axis=0)
        self.history = pd.DataFrame(walk, index=sessions, columns=TICKERS)
        self.today = pd.DataFrame([self.history.iloc[-1].to_numpy()], index=[TODAY], columns=TICKERS)

    def _analyze(self, history, today):
        with (
            patch(f'{MODULE}._now_et', return_value=datetime(2026, 12, 9, 15, 45, tzinfo=ZoneInfo('US/Eastern'))),
            patch(f'{MODULE}.get_sp500_tickers_from_fmp', return_value=TICKERS),
            patch(f'{MODULE}.get_multiple_stock_data', return_value=history),
            patch.object(self.trader, '_get_latest_prices_from_alpaca', return_value=today),
        ):
            self.trader.analyze_market()

    def _set_stale_signals(self):
        self.trader.peaks = [TODAY]
        self.trader.long_ma_bottoms = [TODAY]
        self.trader.short_ma_bottoms = [TODAY]

    def _assert_no_signals(self):
        self.assertEqual((self.trader.peaks, self.trader.long_ma_bottoms, self.trader.short_ma_bottoms), ([], [], []))

    def test_04_stray_sunday_row_does_not_change_breadth(self):
        self._analyze(self.history, self.today)
        expected = self.trader.breadth_index.copy()

        stray_row = pd.DataFrame({'T00': [1.0], 'T01': [1.0]}, index=[SUNDAY])
        self._analyze(pd.concat([self.history, stray_row]).sort_index(), self.today)

        pd.testing.assert_series_equal(self.trader.breadth_index, expected, check_freq=False)

    def test_05_full_coverage_runs_signal_detection(self):
        self.trader._detect_signals = Mock()
        self._analyze(self.history, self.today)
        self.trader._detect_signals.assert_called_once()

    def test_06_low_coverage_clears_signals(self):
        # A real session missing for most tickers leaves 2 of 20 eligible.
        self.history.loc['2026-11-30', TICKERS[2:]] = np.nan
        self.trader._detect_signals = Mock()
        self._set_stale_signals()
        self._analyze(self.history, self.today)
        self.trader._detect_signals.assert_not_called()
        self._assert_no_signals()

    def test_07_missing_prices_today_clears_signals(self):
        # Yesterday is complete, but breadth cannot be computed for the trading day itself.
        self._set_stale_signals()
        self.trader._detect_signals = Mock()
        self._analyze(self.history, pd.DataFrame(index=[TODAY]))
        self.trader._detect_signals.assert_not_called()
        self._assert_no_signals()

    def test_08_tickers_absent_from_every_source_count_against_coverage(self):
        self._set_stale_signals()
        self._analyze(self.history[TICKERS[:10]], self.today[TICKERS[:10]])
        self._assert_no_signals()

    def test_09_coverage_at_threshold_is_accepted(self):
        self.today[TICKERS[:2]] = np.nan  # 18 of 20 = 90%
        self.trader._detect_signals = Mock()
        self._analyze(self.history, self.today)
        self.trader._detect_signals.assert_called_once()

    def test_10_run_still_applies_stop_loss_when_coverage_is_low(self):
        trader = self.trader
        self.history.loc['2026-11-30', TICKERS[2:]] = np.nan
        trader.reconcile_pending_orders = Mock()
        trader.is_market_open = Mock(return_value=True)
        trader.is_closing_time_range = Mock(return_value=True)
        trader._sync_position_from_broker = Mock()
        trader.get_current_price = Mock(return_value=80.0)
        trader.execute_sell = Mock(return_value=None)
        trader.execute_buy = Mock()
        trader.current_position = 10
        trader.entry_lots = [{'price': 100.0, 'shares': 10}]
        with (
            patch(f'{MODULE}._now_et', return_value=datetime(2026, 12, 9, 15, 45, tzinfo=ZoneInfo('US/Eastern'))),
            patch(f'{MODULE}.get_sp500_tickers_from_fmp', return_value=TICKERS),
            patch(f'{MODULE}.get_multiple_stock_data', return_value=self.history),
            patch(f'{MODULE}.signal.signal'),
            patch.object(trader, '_get_latest_prices_from_alpaca', return_value=self.today),
        ):
            trader.run()
        trader.execute_sell.assert_called_once()
        self.assertEqual(trader.execute_sell.call_args.kwargs['signal_type'], 'stop')
        trader.execute_buy.assert_not_called()

    def test_11_low_coverage_places_no_signal_orders(self):
        trader = self.trader
        trader._detect_signals = Mock(side_effect=self._set_stale_signals)
        self.history.loc['2026-11-30', TICKERS[2:]] = np.nan
        self._analyze(self.history, self.today)
        trader._sync_position_from_broker = Mock()
        trader.get_current_price = Mock(return_value=100.0)
        trader.execute_sell = Mock()
        trader.execute_buy = Mock()
        for position in (0, 10):
            trader.current_position = position
            trader.check_signals_and_trade()
        trader.execute_sell.assert_not_called()
        trader.execute_buy.assert_not_called()


class TestStopLossSurvivesAnalysisFailure(unittest.TestCase):
    """An outage while analyzing breadth must never leave an open position without its stop loss."""

    def setUp(self):
        trader = MarketBreadthTrader(symbol='SSO', alpaca_api=Mock(), state_dir=tempfile.mkdtemp(), stop_loss_pct=0.08)
        trader._acted_signals = set()
        trader.reconcile_pending_orders = Mock()
        trader.is_market_open = Mock(return_value=True)
        trader.is_closing_time_range = Mock(return_value=True)
        trader._sync_position_from_broker = Mock()
        trader.execute_sell = Mock(return_value=None)
        trader.execute_buy = Mock(return_value=None)
        trader.current_position = 10
        trader.entry_lots = [{'price': 100.0, 'shares': 10}]
        self.trader = trader

    def _run(self, price):
        self.trader.get_current_price = Mock(return_value=price)
        with (
            patch(f'{MODULE}._now_et', return_value=datetime(2026, 12, 9, 15, 45, tzinfo=ZoneInfo('US/Eastern'))),
            patch(f'{MODULE}.signal.signal'),
        ):
            self.trader.run()

    def test_12_ticker_list_failure_still_applies_stop_loss(self):
        with patch(f'{MODULE}.get_sp500_tickers_from_fmp', side_effect=RuntimeError('FMP down')):
            self._run(price=80.0)
        self.trader.execute_sell.assert_called_once()
        self.assertEqual(self.trader.execute_sell.call_args.args[0], 10)
        self.assertEqual(self.trader.execute_sell.call_args.kwargs['signal_type'], 'stop')
        self.trader.execute_buy.assert_not_called()

    def test_13_signals_left_by_a_failed_analysis_are_not_traded(self):
        def fail_midway():
            for name in ('peaks', 'long_ma_bottoms', 'short_ma_bottoms'):
                setattr(self.trader, name, [TODAY])
            raise RuntimeError('detection failed')

        self.trader.analyze_market = Mock(side_effect=fail_midway)
        for position in (0, 10):
            self.trader.current_position = position
            self._run(price=100.0)
        self.trader.execute_sell.assert_not_called()
        self.trader.execute_buy.assert_not_called()

    def test_14_failure_with_open_position_alerts(self):
        self.trader.analyze_market = Mock(side_effect=RuntimeError('FMP down'))
        with self.assertLogs('market_breadth_trade', level='CRITICAL') as logs:
            self._run(price=100.0)
        self.assertTrue(any('only the stop loss' in line for line in logs.output))

    def test_15_execution_blocked_still_aborts(self):
        self.trader.analyze_market = Mock(side_effect=ExecutionBlocked('state'))
        with self.assertRaises(ExecutionBlocked):
            self._run(price=80.0)
        self.trader.execute_sell.assert_not_called()


if __name__ == '__main__':
    unittest.main()

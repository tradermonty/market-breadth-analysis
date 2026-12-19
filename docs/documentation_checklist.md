# Bilingual documentation checks

Use this checklist when changing a public option, file, signal or recovery path. The two columns refer to the [English](../README.md) and [Japanese](../README-ja.md) guides. A check records agreement with the implementation. Record actual command results, the tested revision and external checks separately in the PR.

| English | 日本語 | Check against source and fixtures |
|---|---|---|
| First run | 初回実行 | Check the clone directory, CPython 3.11, uv 0.12.17 and core-only smoke against [the lock guide](dependencies.md). Help must render without API keys, browser, broker SDK or cached data. |
| Analysis and saved data | 分析と保存データ | Check `market_breadth.py` for default start (today minus 3,650 days), observed end, 30-minute grace, short EMA 8, optional SMA50 panel and minimum eligible fraction 0.9. |
| Caches | キャッシュ | Check the ticker header, preserved symbol punctuation, SPY proxy and symbol OHLC/close files. Verify missing cache failure, first-available metadata and the two-year constituent lookback for backtests. |
| Reading the output | 出力の読み方 | Compare `export_chart_data_to_csv` and `scripts/publish_market_breadth.py`. Keep local dated files separate from stable names, and the run date separate from the last session. Check the eligibility denominator, optional 50-day columns, summary `Metric,Value` and [confirmation dates](signal_timing.md). |
| Backtesting and execution | バックテストと執行条件 | Reconcile [CLI defaults](../backtest/cli.py) with [engine overrides](../backtest/backtest.py). Verify normal TV vs Pine fees and execution, Chart exclusion, weekly compatibility and the return standard deviation used by the legacy `vol_atr_*` arguments. |
| Trade logs | 取引ログ | Check [FIFO fields and units](trade_logging_design.md), partial vs full exits, conditional CSV creation, per-symbol PNG and multi-ETF summary paths. Distinguish implemented export from proposed features. |
| Trader | 自動取引 | Check [account modes](../trade/design_market_breadth_trade.md), Alpaca access in test mode, broker cash sizing, close-window stop checks and [recovery](../trade/recovery_runbook.md). Review lost replies, cancellations, partial fills and restart idempotence using mocks. |
| Feed operations | フィードの運用 | Compare `--fetch-only`, auto mode, `--trigger-only`, content freshness and dispatch deduplication against `trigger_market_breadth.py`. Check [publication](publication_gate.md) and [incident recovery](feed_monitoring.md) against workflow configuration. |
| Research | 研究 | Read the dates in both checked-in HTML reports. They are copied as static assets by the publisher. Check the [RSP setup boundary](rsp-breadth-strategy-design.md) and [research manifest](research_provenance.md) separately. |

## Verification from a clean checkout

1. Run the first command block of either README. The synthetic smoke blocks sockets, writes temporary output and verifies HTML and both CSVs. Run it in the core profile before adding extras.
2. Use the test profile below for the remaining checks. The E2E fixture builds the caches for both saved-data examples. The tests call the trader CLI with `--help` and inject broker doubles when exercising order recovery. No provider credentials or workflow dispatch are required.

```sh
uv sync --locked --extra trading --group test
SKIP_API_TESTS=true python -m pytest -q \
  tests/test_documentation_contract.py tests/test_critical_e2e.py \
  tests/test_offline_contract.py tests/test_market_breadth_coverage.py \
  tests/test_publication_gate.py tests/test_llms_txt.py tests/test_feed_monitor.py \
  tests/test_weekly_trailing.py tests/test_tv_pine_compat.py tests/test_trade_logging.py \
  tests/test_order_reconciliation.py tests/test_market_breadth_trader.py
```

3. For a release, separately check [critical validation](critical_validation.md) and the full CI runs. A fixture result cannot establish live feed freshness, provider coverage, paper execution or live account recovery.

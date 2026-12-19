# Market Breadth Trader

The trader makes **one decision per run in the closing window**. In paper and live mode it submits Alpaca day market orders. A stop is a local price check during that decision. No protective order rests at the broker, and a price breach earlier in the session can go unnoticed.

## Install and inspect without placing orders

Use the [locked CPython 3.11 environment](../docs/dependencies.md). From the repository root, the following commands display the CLI and exercise injected broker fixtures without credentials.

```sh
uv sync --locked --extra trading --group test
. .venv/bin/activate
python trade/run_market_breadth_trade.py --help
SKIP_API_TESTS=true python -m pytest -q tests/test_market_breadth_trader.py tests/test_trader_breadth_quality.py tests/test_order_reconciliation.py
```

## Execution modes

The CLI reads `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` and `ALPACA_BASE_URL` from the environment or `.env`. Use separate working directories and state for each account and for simulation. The on-disk identity includes the symbol only. Always check the full endpoint and account before starting.

| Mode | Order and data behavior |
|---|---|
| Paper (default URL `https://paper-api.alpaca.markets`) | Sends orders to the configured paper account using its cash, positions and fills. |
| Live | A URL without the substring `paper` requires `ALPACA_LIVE_CONFIRMED=true`. Real orders are possible. The substring check cannot authenticate the endpoint. |
| `--testmode --test_date YYYY-MM-DD` | Simulates submissions and fills. Still initializes Alpaca, reads its calendar, latest bars, positions and potentially account cash, and can write local state. Its simulated clock starts at 15:30 ET and advances by minutes until a closing window. Use a regular full session. Current quotes labeled with the selected date cannot reproduce historical prices. |
| `--reconcile_only` or `--reconcile-only` | Checks pending records and exits before analysis. May update local records and cancel a broker order after a timeout. Never submits a new order. See [recovery](recovery_runbook.md). |

Without `--use_saved_data`, FMP supplies constituent history and normally requires `FMP_API_KEY`. With it, historical input comes from `data/sp500_all_stocks.csv`. **This flag does not disable Alpaca calls or order submission.** Use the fixture tests above for API-free verification.

## Decision sequence

1. Acquire a per-symbol lock, load state and reconcile pending orders, including before the market-hours check. In normal operation a closed Alpaca clock ends the run. Otherwise the loop polls for the closing window, starting 20 minutes before the Alpaca calendar close by default and excluding the close itself. This checks when analysis starts. Data collection and order processing can extend past that window.
2. Fetch the current index universe and prices from 365 calendar days ago through yesterday, then append latest Alpaca bars. The latest bar is a snapshot and may differ from the final close. Drop non-session rows and compute the fraction of eligible stocks above their 200-session SMA. The trader requires at least 90% eligible coverage for the trade date. If coverage or ordinary analysis fails, discard signal trades and attempt the fixed stop check. A blocking state error halts trading.
3. Smooth the breadth fraction and find pivots with [the shared detector](../backtest/pivot_detection.py). A pivot at bar `j` can first be known at `j + pivot_len`. Use confirmation dates and ignore retrospective `Is_Peak` / `Is_Trough` chart labels. For each type, select the newest unacted confirmation from today through five **calendar** days ago, inclusive.
4. Sync the position and get the latest target bar. If held, first test `latest_price <= weighted_average_entry_price × (1 − stop_loss_pct)`. A triggered stop requests the full position and ends this decision. A missing quote or failed broker sync can leave the position unprotected. Check the broker and [recovery procedure](recovery_runbook.md).
5. Otherwise consider a full peak exit while held, then a long-MA trough entry, then a short-MA trough entry. Only one branch is selected. By default an open position prevents buying more. Both entry types size from available account cash, using `int(cash / (price × (1 + slippage + commission)))` for positive inputs. Actual fills can differ.

## CLI defaults

| Parameters | Default and meaning |
|---|---|
| `--symbol`, `--closing_time_minutes` | `SSO`, `20` |
| `--short_ma`, `--long_ma`, `--ma_type` | `5`, `200`, `ema`. Use `sma` for rolling means of breadth. |
| `--pivot_len_long`, `--pivot_len_short` | `20`, `10` bars on each side of the pivot |
| `--prom_thresh_long`, `--prom_thresh_short` | `0.005`, `0.03` minimum prominence |
| `--peak_level` | Long-MA pivot high ≥ `0.70` |
| `--trough_level_long` | Long-MA pivot low strictly below `0.40` |
| `--trough_level_short` | Short-MA pivot low with minimum raw breadth ≤ `0.20` over up to 20 bars ending at confirmation |
| `--stop_loss_pct` | `0.08` |
| `--initial_capital` | `50000`, stored for compatibility. It does **not** cap broker order size. |
| `--slippage`, `--commission` | `0.0005`, `0.0001` sizing allowances |
| `--allow_pyramiding`, `--disable_short_ma_entry`, `--debug` | Off |
| `--testmode`, `--use_saved_data`, `--reconcile_only` | Off. `--test_date` is required for test mode. |

Trailing, volatility, weekly and partial-profit controls belong to the [backtester](../backtest/backtest_design.md). It uses different price and fill assumptions. Even with the same pivot settings, ordering of simultaneous signals, missed-day handling, input windows and costs can differ.

## Operations

The trader writes `trade/market_breadth_trade.log` with rotation at 10 MiB and five backups. Check the logs and broker after an exception or shutdown. Some trading-loop errors are logged and break the loop without a nonzero process exit. Neither a zero exit nor a signal message proves an order filled. Follow the [order-state recovery runbook](recovery_runbook.md) before retrying.

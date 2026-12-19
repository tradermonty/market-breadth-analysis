# Market Breadth Analysis Tool

[日本語版はこちら](README-ja.md)

Track the share of S&P 500 stocks above their 200-day and 50-day moving averages. Explore the published charts, run a local analysis or backtest a strategy using confirmation dates.

## Live Data (GitHub Pages)

The producer is scheduled at 23:00 UTC on weekdays. The [publication gate](docs/publication_gate.md) checks outputs before deployment. Check the CSV market date for freshness.

| Resource | URL |
|---|---|
| Dashboard | [index.html](https://tradermonty.github.io/market-breadth-analysis/) |
| Daily Report | [breadth_explained.html](https://tradermonty.github.io/market-breadth-analysis/breadth_explained.html) |
| Data CSV | [market_breadth_data.csv](https://tradermonty.github.io/market-breadth-analysis/market_breadth_data.csv) |
| Summary CSV | [market_breadth_summary.csv](https://tradermonty.github.io/market-breadth-analysis/market_breadth_summary.csv) |

GitHub [disables scheduled workflows after 60 days without repository activity](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
The daily workflow checks the default branch and pushes an empty keepalive commit only when its latest commit is at least 30 days old. Only this job has `contents: write`; it runs independently of analysis and never commits generated data. Branch rules must allow this bot push. If the workflow is already disabled, a repository administrator must enable it with `gh workflow enable daily-market-breadth.yml` and run `gh workflow run daily-market-breadth.yml --ref main` to refresh the feed.

## First run without market data

Use CPython 3.11 and uv 0.12.17. From a POSIX shell, install the core profile and run a synthetic analysis without credentials or data downloads.

```bash
git clone https://github.com/tradermonty/market-breadth-analysis.git
cd market-breadth-analysis
uv sync --locked
. .venv/bin/activate
python scripts/smoke_headless.py
python market_breadth.py --help
python backtest/backtest.py --help
python trade/run_market_breadth_trade.py --help
python trigger_market_breadth.py --help
```

The smoke test blocks network calls, builds temporary caches, checks Plotly HTML and both CSVs and removes the temporary files. Run it before installing optional profiles. The core profile supports backtests. Market breadth PNG export needs the `png` extra and compatible Chrome. See [locked environments](docs/dependencies.md) for installation, OS support and the hash-pinned pip export.

## Analysis and saved data

From the repository root, use `python market_breadth.py --include_50ma` to fetch data and populate the analysis cache. This needs a [Financial Modeling Prep](https://site.financialmodelingprep.com/developer/docs/) API key with access to the required endpoints. Set `FMP_API_KEY` in the environment or a private `.env` based on `.env.sample`. Keep credentials and data out of Git.

| Analysis option | Behavior |
|---|---|
| `--start_date`, `--end_date` | YYYY-MM-DD. Start defaults to today minus 3,650 days. End defaults to the latest observed completed NYSE session. An explicit end must have sufficient eligible data on that date. |
| `--data-arrival-grace-minutes` | 30 minutes after close before the new session is expected for freshness checks. See [date resolution](docs/market_date_resolution.md). |
| `--short_ma`, `--include_50ma` | The short EMA of breadth uses 8 bars by default (5, 8, 10 or 20). Add the optional 50-day panel and columns with the second flag. Pages uses both panels of breadth plus SPY. |
| `--min_coverage` | 0.9 by default, in (0, 1]. Check each enabled window on the required end date. |
| `--use_saved_data`, `--no_export_csv`, `--debug` | Use cached data only, skip CSV generation or enable diagnostics, respectively. |

### Caches under `data/`

- `sp500_all_stocks.csv` holds a date index and one price column per ticker. FMP symbols are preserved, including dots. Offline runs derive the universe from the header.
- `sp500_price_data.csv` holds the SPY proxy used by the analysis. Backtests may also need `{SYMBOL}_ohlc_data.csv` (open, high, low, close, adjusted_close) or `{SYMBOL}_price_data.csv` (adjusted_close). The analysis command alone does not populate every backtest input.
- The price loader prefers `adjClose`, then `adjusted_close`, then `close`. History can change on refresh. Reusing one constituent set over time introduces survivorship bias. See [CSV usage](docs/csv_usage.md) and [research provenance](docs/research_provenance.md).

For analysis and backtests, `--use_saved_data` never falls back to FMP. Missing, unreadable or insufficient required inputs fail the run. Coverage uses NYSE sessions. Missing optional warm-up history warns. A symbol-specific `{SYMBOL}_first_available.json` recorded by a prior fetch can establish a later inception. The backtest requests the constituent history starting **two years before** the requested start.

These commands require matching caches. A clean checkout can exercise the same examples via the fixtures in `tests/test_critical_e2e.py`.

```bash
python market_breadth.py --use_saved_data --start_date 2022-01-03 --end_date 2024-06-03 --include_50ma
python backtest/backtest.py --symbol SPY --use_saved_data --no_show_plot --start_date 2022-01-03 --end_date 2024-06-03
```

### Reading the output

In `reports/`, analysis writes `market_breadth.html`, optional `market_breadth.png` and `market_date_resolution.json`. CSV export writes `market_breadth_data.csv` and `market_breadth_summary.csv`, plus dated copies with `_YYYYMMDD_ma{N}` before the extension. The suffix uses the run date. Check `Date` and the summary's `Analysis Period End` for the market date.

| Data fields | Meaning |
|---|---|
| `Date`, `S&P500_Price`, `Breadth_Index_Raw` | Session, SPY proxy and fraction of eligible stocks above their 200-day simple moving average. A stock needs both a price and a full SMA window. No eligible stocks gives a missing fraction. |
| `Eligible_Count_200`, `Missing_Count_200`, `Above_Count_200`, `Coverage_200` | Eligible, ineligible, above-SMA counts and eligible / expected universe. The 50-day panel adds corresponding `_50` fields and `Breadth_50_Index_Raw`. |
| `Breadth_Index_200MA`, `Breadth_Index_{N}MA`, `Breadth_200MA_Trend`, `Bearish_Signal` | Long and short EMAs of raw breadth, long trend and pink shading when the trend is −1 and the short EMA is below the long EMA. |
| `Is_Peak`, `Is_Trough` and variants | Retrospective chart markers. Future bars may change them. Never use their pivot date as a trade date. |
| `TV_Peak_Confirmed`, `TV_Long_Trough_Confirmed`, `TV_Short_Trough_Confirmed` | True on the confirmation bar for pivots of smoothed 200-day breadth. Settings and warm-up can differ from a backtest. See [signal timing](docs/signal_timing.md). |

The summary contains `Metric,Value` pairs with dates, trading days, counts and averages. For the deployed column list, see [llms.txt](https://tradermonty.github.io/market-breadth-analysis/llms.txt).

## Backtesting and execution

Use `python backtest/backtest.py --help` for all flags. Defaults below apply to the single-symbol CLI.

| Option | Default and behavior |
|---|---|
| `--symbol`, `--start_date`, `--end_date` | SSO, ten calendar years before end, today |
| `--initial_capital`, `--slippage`, `--commission` | 50000, 0.0005 and 0.0001 per side |
| `--ma_type`, `--short_ma`, `--long_ma` | ema (sma available), 5 and 200. The short default differs from the published chart. |
| `--tv_mode`, `--pyramiding` | TV on, pyramiding off. Standard TV signals fill at the confirmation close. An existing stop can trigger on the adjusted low and gap through the stop at the open. |
| `--tv_pine_compat` | Queue signals for the next open, force TV, disable pyramiding and enhanced exits, set slippage to 0 and commission to 0.0002. Retain the chosen fixed stop. |
| `--tv_breadth_csv`, `--tv_price_csv` | For paired external inputs use date/close for breadth and date/open/high/low/close for price. The public CSV uses `Breadth_Index_Raw`. Set `--tv_breadth_scale fraction` for 0–1 or `percent` for 0–100. The `auto` default selects percent only if the first nonzero observation exceeds 1. Supply consistent price scales. The TV loader uses the exported close as adjusted close. |
| `--chart_mode` | Use with `--no-tv_mode`. Walk-forward detection can differ from retrospective markers. |
| `--enable_weekly_trailing` | Off. Preserves TV mode, requires OHLC and is incompatible with Pine compatibility. A weekly exit executes at the next open when available. |
| `--stop_loss_pct`, `--use_trailing_stop`, `--trailing_stop_pct` | Fixed 0.08 by default. Optional trailing distance 0.20. |
| `--use_volatility_stop`, `--vol_atr_period`, `--vol_atr_multiplier` | Optional TV stop. The legacy names refer to sample standard deviation of close-to-close returns over 14 bars times 2.5. No true range enters the calculation. |
| `--two_stage_exit`, `--partial_exit`, `--bullish_regime_suppression` | Optional peak profit-taking then trend break, partial signal exits and bullish peak suppression. Stops, stage two and final liquidation close the remaining position. |
| `--no_show_plot`, `--debug` | Save via Matplotlib Agg without displaying, or print diagnostics. |

With the volatility stop, the reference is the highest adjusted close (`--no-vol_trailing_mode` uses the entry basis). The stop equals reference × (1 − multiplier × return standard deviation), with the fixed percentage during warm-up. An intraday check uses data through the preceding close. See [trade comparison](docs/trade_comparison.md) for comparison rules.

The backtest writes `reports/backtest_results_{SYMBOL}.png` and, when trades complete, `reports/trade_log_{SYMBOL}_{START}_{END}.csv`. Each row represents one FIFO match. Partial exits can produce several rows per position.

- `trade_id`, `entry_date`, `entry_price`, `entry_shares`, `entry_cost`, `entry_reason`
- `exit_date`, `exit_price`, `exit_shares`, `exit_proceeds`, `exit_reason`
- `holding_days`, `pnl_dollar`, `pnl_percent`, `cumulative_pnl`

`python backtest/run_multi_etf_backtest.py` uses a fixed ETF list and saved data (2008-01-01 to 2026-02-26). Run from the project root. It writes `reports/backtest_results_summary.md` and `reports/backtest_results_summary.csv`, continues on symbol failures, exits 1 if any fail and keeps the previous summary if all fail.

### Trader

`trade/run_market_breadth_trade.py` uses the `trading` extra and Alpaca credentials. Paper is the default broker endpoint. Order sizing uses broker cash. The trader’s `--initial_capital` does not cap exposure. Live trading requires a live endpoint and explicit confirmation. `--testmode` requires `--test_date`, simulates submissions, still reads Alpaca and can write state. `--use_saved_data` only replaces FMP history in this command. It does **not** disable orders. Use a separate checkout for test state.

The trader checks its stop once in the closing window (`--closing_time_minutes`, default 20), using the current price. There is no continuous broker stop. A breadth failure disables signal trades while the stop check can still sell. After a broker failure, pause scheduling and inspect open orders and fills. Follow [broker recovery](trade/recovery_runbook.md) before using `--reconcile_only` on the same account and symbol. This command can repair local state and cancel an adopted order after a timeout. It does not submit orders.

## Feed operations

### Fetching Data / Triggering Workflow

These commands access GitHub. Automatic and forced dispatch require a repository token in `GITHUB_TOKEN` with Actions read and write permission.

```bash
# Auto mode: fetch if fresh, trigger workflow if the market dates in the CSV are stale
python trigger_market_breadth.py

# Validate both CSVs and print a preview, without dispatching
python trigger_market_breadth.py --fetch-only

# Force trigger the GitHub Actions workflow
python trigger_market_breadth.py --trigger-only

# Warn if Last-Modified is older than 6 hours (does not affect freshness or triggering)
python trigger_market_breadth.py --max-age 6
```

Freshness is decided by comparing the latest date in the CSV with the expected NYSE session, including holidays and weekends. Stale content triggers the workflow only if no run is unfinished or was created in the last 60 minutes. The command exits with code 1 when the status is `error`.

Use from Python (e.g., LLM integration):
```python
from trigger_market_breadth import fetch_market_breadth

result = fetch_market_breadth(max_age_hours=12)
if result["status"] == "fresh":
    csv_data = result["csv_text"]  # Ready to analyze
elif result["status"] == "triggered":
    print(result["message"])  # Check the workflow before fetching again
elif result["status"] == "pending":
    print(result["message"])  # Stale, but a recent or unfinished run already exists
elif result["status"] == "error":
    print(result["message"])  # Check the feed and workflow status before retrying
```

### Monitoring the Feed

The Feed Monitor workflow checks the producer workflow and the public feed every day, independently of the producer's own runs. It looks for a disabled or failing producer, stale market dates, low coverage, and invalid content or provenance. It opens one GitHub issue per incident and closes it on recovery. Locally it is read-only:

```bash
# Dry run: exit 0 healthy, 1 incident, 2 unknown
python scripts/monitor_feed.py
```

See [docs/feed_monitoring.md](docs/feed_monitoring.md) for thresholds, notification settings, running it outside GitHub, and the recovery runbook.

## Research and development

The [long-history scenarios](reports/downtrend_forecast.html) (2026-11-24) and [near-high study](reports/downtrend_forecast_high_price.html) (2026-10-02) are static snapshots. Daily publication copies them unchanged. Only a separate regeneration and commit updates them.

[Trade logging](docs/trade_logging_design.md) implements FIFO matching and CSV export. The proposed console method is unavailable. The [RSP design](docs/rsp-breadth-strategy-design.md) describes separate research. The ignored `rsp_breadth_strategy/` checkout, data and dependencies must be obtained and set up independently with its maintainer. Core installation does not reproduce its results.

To run the offline regression suite after the core smoke test, install the test profile.

```bash
uv sync --locked --extra trading --group test
SKIP_API_TESTS=true python -m pytest tests/ -q
```

See the [documentation checklist](docs/documentation_checklist.md) for CLI, schema and recovery checks. CI also checks lint, formatting, spelling, types, security, dependency locks and [critical coverage](docs/critical_validation.md).

![Historical chart example](reports/sample_output.png)

Backtests are educational simulations. Historical results do not guarantee future performance.

## License

MIT License

Copyright (c) 2024 Market Breadth Analysis Tool

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

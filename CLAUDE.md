# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Market Breadth Analysis Tool - A quantitative trading system that analyzes S&P500 market breadth to generate trading signals and backtest strategies. The system calculates what percentage of S&P500 stocks are trading above their 200-day moving average as a market health indicator.

## Core Architecture

### Data Flow
1. **Data Fetching** (`fmp_data_fetcher.py`) → Retrieves stock prices from Financial Modeling Prep API
2. **Market Breadth Calculation** (`market_breadth.py`) → Computes breadth indicators and visualizations
3. **Backtesting Engine** (`backtest/backtest.py`) → Simulates trading strategies with detailed trade logging
4. **Multi-ETF Analysis** (`backtest/run_multi_etf_backtest.py`) → Runs sequential backtests across multiple symbols

### Key Components

**FMPDataFetcher** (`fmp_data_fetcher.py`)
- Centralized API client with rate limiting (configured ceiling of 750 calls/min, subject to provider terms)
- Dynamic rate control that backs off on 429 errors
- The analysis layer caches price history and derives offline tickers from its columns
- Never call FMP API directly - always use this wrapper

**Backtest Class** (`backtest/backtest.py`)
- Supports FIFO position management for multiple entries
- Trade logging system records 15 data points per completed trade
- Uses `_process_exit_fifo()` to match exits with entries chronologically
- `save_trade_log()` exports CSV files: `reports/trade_log_{SYMBOL}_{START}_{END}.csv`
- TradingView Pine Script compatible mode (`--tv_pine_compat`) with strict parameter defaults
- Two-stage exit (`--two_stage_exit`): 50% profit-take at peak + trend-break exit for remainder
- Volatility-based stop (`--use_volatility_stop`): sample standard deviation of close-to-close returns using the legacy `--vol_atr_period` and `--vol_atr_multiplier` flags
- Bullish regime suppression (`--bullish_regime_suppression`): suppress peak exits when breadth is high

**Market Breadth Calculation** (`market_breadth.py`)
- `calculate_above_ma()` returns 1, 0 or NaN per stock. The row mean uses MA-eligible stocks only.
- `find_peaks()` marks retrospective extrema. For trade timing, see [confirmation dates](docs/signal_timing.md).
- `calculate_trend_with_hysteresis()` prevents whipsaw signals
- Background color coding: Pink = downtrend (200MA declining + short MA < long MA)

## Testing

### Run All Tests
```bash
# From the repository root, CPython 3.11 and uv 0.12.17
uv sync --locked --extra trading --group test
. .venv/bin/activate
SKIP_API_TESTS=true python -m pytest tests/ -v
```

### Run Single Test
```bash
python -m pytest tests/test_trade_logging.py::TestTradeLogging::test_06_pnl_calculation -v
```

### Test Strategy
- **MANDATORY: Use the `tdd-developer` skill (`/tdd-developer`) for all coding tasks** — new features, bug fixes, refactoring
- Follow TDD approach: write tests before implementation
- All tests must pass before committing
- Test files go in `tests/` directory
- Use descriptive test names: `test_{number}_{feature_description}`

## Common Commands

See [the bilingual contract checklist](docs/documentation_checklist.md). A clean checkout has no market data. Run `uv sync --locked` and `python scripts/smoke_headless.py` in the activated core-only environment before selecting extras. Use the [dependency guide](docs/dependencies.md) for all profiles.

### Market Breadth Analysis
```bash
# Using saved data (no API key required)
python market_breadth.py --use_saved_data

# Fetch fresh data (requires FMP_API_KEY in .env)
python market_breadth.py --start_date 2020-01-01

# Custom MA periods
python market_breadth.py --short_ma 20 --use_saved_data
```

### Data Fetch / Workflow Trigger
```bash
# Auto mode: fetch if fresh, trigger workflow if stale
python trigger_market_breadth.py

# Fetch CSV only (no trigger)
python trigger_market_breadth.py --fetch-only

# Force trigger GitHub Actions workflow
python trigger_market_breadth.py --trigger-only

# Warn if Last-Modified is older than 6 hours (freshness itself comes from CSV market dates)
python trigger_market_breadth.py --max-age 6
```

### Backtesting
```bash
# Single symbol backtest (run from project root)
python backtest/backtest.py --symbol SPY --start_date 2020-01-01 --end_date 2023-12-31 --use_saved_data

# Multi-ETF backtest (ALWAYS run from project root to save to reports/)
python backtest/run_multi_etf_backtest.py

# Debug mode with verbose output
python backtest/backtest.py --debug --symbol SSO --use_saved_data

# IMPORTANT: Always run backtest scripts from project root directory
# This ensures outputs go to reports/ not backtest/reports/
```

### Key Arguments
- `--use_saved_data`: Analysis and backtests use local files only. In the trader this replaces FMP history only. Alpaca access and submissions remain possible. See [trader modes](trade/design_market_breadth_trade.md).
- `--short_ma`: Defaults to 8 in analysis and 5 in the backtest and trader.
- `--chart_mode`: Requires `--no-tv_mode`. Weekly trailing preserves TV mode and excludes Pine compatibility.
- `--debug`: Enable verbose logging including trade pair matching details
- `--no_show_plot`: Save charts without displaying (useful for batch processing)
- `--stop_loss_pct`: Fixed stop loss percentage (default: 0.08)
- `--use_trailing_stop`: Enable trailing stop instead of fixed stop
- `--ma_type`: 'ema' or 'sma' for moving average calculation
- `--tv_mode / --no-tv_mode`: TradingView-aligned signal detection (default: on)
- `--pyramiding / --no-pyramiding`: Allow multiple entries; default off (single position, 100% equity)
- `--tv_pine_compat`: Enable Pine-compatible TV backtest mode (strict defaults)
- `--tv_breadth_csv`: Path to breadth CSV (e.g., S5TH export with date/close columns)
- `--tv_price_csv`: Path to TV-exported price CSV (date,open,high,low,close)
- `--two_stage_exit`: Enable two-stage exit (50% profit-take + trend break)
- `--use_volatility_stop`: Use a close-to-close return standard deviation stop in normal TV mode
- `--bullish_regime_suppression`: Suppress peak exits when breadth is above threshold
- `--include_50ma`: Add 50-day MA breadth panel (third panel in chart, additional columns in CSV)

## Data Management

### File Structure
```
data/
  sp500_all_stocks.csv         # Dates by ticker, used to infer the cached universe
  sp500_price_data.csv         # SPY benchmark proxy
  {SYMBOL}_ohlc_data.csv       # Symbol OHLC and adjusted close
  {SYMBOL}_price_data.csv      # Individual stock cache files

reports/
  market_breadth.html          # Interactive chart
  market_breadth.png           # Optional PNG
  market_breadth_data.csv      # Daily observations
  market_breadth_summary.csv   # Metric,Value pairs
  market_date_resolution.json  # End-date evidence
  backtest_results_{SYMBOL}.png
  trade_log_{SYMBOL}_{START}_{END}.csv  # Detailed trade logs
  backtest_results_summary.md
  backtest_results_summary.csv
```

### Data Workflow
1. **First run**: Fetches from FMP API, saves to `data/` automatically
2. **Subsequent runs**: Use `--use_saved_data` flag to skip API calls
3. **Update data**: Run without `--use_saved_data` to refresh

### CSV Cache Pattern
The system saves and loads data using these helper functions:
```python
save_stock_data(dataframe, 'filename.csv')  # Auto-saves to data/
load_stock_data('filename.csv')              # Auto-loads from data/
```

## Trade Logging System

### Implementation (Phase 1 Complete)
The backtest system now logs every trade with FIFO matching:

**Data Structures:**
- `self.trade_log[]` - Completed trades with full details
- `self.open_positions[]` - Currently open positions awaiting exit
- `self.next_trade_id` - Auto-incrementing trade counter

**Key Methods:**
- `_execute_entry()` - Adds position to `open_positions`
- `_process_exit_fifo()` - Matches exits with entries using FIFO
- `_record_completed_trade()` - Calculates P&L and logs to `trade_log`
- `save_trade_log()` - Exports CSV with 15 columns per trade

**Trade Log Columns:**
trade_id, entry_date, entry_price, entry_shares, entry_cost, entry_reason, exit_date, exit_price, exit_shares, exit_proceeds, exit_reason, holding_days, pnl_dollar, pnl_percent, cumulative_pnl

### Design Reference
See `docs/trade_logging_design.md` for the implemented contract, including
- FIFO logic for multiple entries/exits
- Partial exit handling
- Cumulative P&L calculation
- CSV inspection in Python. The proposed console method is unavailable.

## Important Patterns

### API Key Security
```python
# ALWAYS use environment variables
load_dotenv()
api_key = os.getenv('FMP_API_KEY')
github_token = os.getenv('GITHUB_TOKEN')

# NEVER hardcode keys
# NEVER commit .env files
```

### Import Market Breadth Functions
Backtest and other modules import from `market_breadth.py`:
```python
from market_breadth import (
    get_sp500_tickers_from_fmp,  # Not from Wikipedia anymore
    calculate_above_ma,
    get_multiple_stock_data,
    # ... other functions
)
```

### Charting Libraries
- **market_breadth.py**: Uses Plotly for interactive charts (browser-based, no OS-specific backend needed)
  - `plot_breadth_and_sp500_with_peaks()` returns `(figure, chart_data)`
  - Exports to HTML (interactive) and optionally PNG (requires Kaleido and Chrome)
- **backtest/backtest.py**: Uses Matplotlib for backtest charts
  - Uses `setup_matplotlib_backend()` from `backtest/visualization.py`. Headless rendering uses Agg.
  - macOS/Windows: Tries TkAgg, falls back to Agg
  - Linux: Uses Agg (non-interactive)

## Code Quality

### Pre-Commit Hooks
Pre-commit hooks enforce code quality on every commit:
```bash
# First-time setup
pip install pre-commit
pre-commit install

# Run all hooks manually
pre-commit run --all-files
```

### Linting & Formatting
```bash
ruff check .              # Lint check
ruff check --fix .        # Lint with auto-fix
ruff format .             # Format code
codespell                 # Spell check
bandit -c pyproject.toml -r . --exclude archive,venv311,tests  # Security scan
```

Configuration is centralized in `pyproject.toml`. Key settings:
- Line length: 120 (data analysis friendly)
- Quote style: single
- Japanese comments: RUF001-003 ignored

### CI Pipeline
GitHub Actions runs on PRs and pushes to `main`:
- **lint**: ruff check + format check + codespell
- **security**: bandit + pip-audit + detect-secrets
- **test**: unit tests (API-free)

## Git Workflow

### Before Committing
1. Pre-commit hooks run automatically (`pre-commit install` required once)
2. Run API-free tests with `SKIP_API_TESTS=true python -m pytest tests/ -q`
3. Ensure venv and CSV files are not staged (check .gitignore)
4. Place test files in `tests/` directory
5. Design docs go in `docs/` directory

### Commit Message Format
```
Add {feature} to {component}

- Implementation detail 1
- Implementation detail 2
- Test coverage info

🤖 Generated with [Claude Code](https://claude.com/claude-code)

Co-Authored-By: Claude <noreply@anthropic.com>
```

## Development Notes

### When Modifying Backtest Logic
1. Update `tests/test_trade_logging.py` first (TDD)
2. Ensure FIFO matching remains consistent in `_process_exit_fifo()`
3. Verify cumulative_pnl calculations after changes
4. Check that `open_positions` is properly cleared on full exits

### When Adding New Entry/Exit Signals
1. Add reason string to `_execute_entry()` or `_execute_exit()` calls
2. Entry reasons: "short_ma_bottom", "long_ma_bottom", "background_color_change"
3. Exit reasons: "peak exit", "peak exit (stage 1)", "trend break exit (stage 2)", "stop loss", "background color change"
4. These appear in trade log CSV for signal analysis

### FMP API Compliance
- Use `fmp_fetcher.get_sp500_constituents()` for ticker list (not Wikipedia)
- Historical data endpoint: `/api/v3/historical-price-full/{symbol}`
- Client ceiling of 750 calls/min, auto-throttles on 429
- `get_multiple_stock_data()` fetches prices per ticker and assembles one frame

### Matplotlib Color Coding
Pink background indicates market weakness:
```python
if long_ma_trend[i] == -1 and short_ma[i] < long_ma[i]:
    ax.axvspan(dates[i], dates[i+1], color=(1.0, 0.9, 0.96), alpha=0.3)
```

## File Organization
- Core logic: Root directory (`market_breadth.py`, `fmp_data_fetcher.py`)
- Backtesting: `backtest/` directory
- Tests: `tests/` directory
- Design docs: `docs/` directory
- Trading automation: `trade/` (separate from backtesting)
- Scripts: `scripts/` (TV-Python comparison tools)
- RSP breadth strategy: `rsp_breadth_strategy/` is an ignored external checkout. See the [separate setup notes](docs/rsp-breadth-strategy-design.md).

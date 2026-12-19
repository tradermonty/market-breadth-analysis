# Backtest System Design Document

## 1. Overview
`Backtest.run()` loads prices and breadth, aligns their dates, detects signals, simulates orders and computes performance. It never sends broker orders. Start at the repository root with the [locked CPython 3.11 environment](../docs/dependencies.md) and inspect `python backtest/backtest.py --help`. [The trader](../trade/design_market_breadth_trade.md) observes a snapshot near the close, so the intraday-low and next-open simulations below make different assumptions.

## 2. System Configuration

### 2.1 Command Line Arguments

#### Basic Parameters
- `--start_date`: Backtest start date (YYYY-MM-DD format)
  - If not specified, uses a date 10 years before the end date
  - Actual data retrieval starts 2 years before the start date (for moving average calculation)
- `--end_date`: Backtest end date (YYYY-MM-DD format)
  - If not specified, uses the current date
- `--short_ma`: Short-term moving average period (default: 5)
- `--long_ma`: Long-term moving average period (default: 200)
- `--initial_capital`: Initial investment amount (default: $50,000)
- `--slippage`: Slippage (default: 0.05%)
- `--commission`: Trading commission (default: 0.01%)
- `--use_saved_data`: Require local data and skip all FMP calls. See section 2.2 for required inputs.
- `--debug`: Enable debug mode
  - Display basic information during data retrieval (number of tickers retrieved, data period)
  - Display basic information during signal detection (bottoms, peaks, and their detection dates)
  - Display basic information during trade execution (trading price, trading volume)
- `--threshold`: Threshold for bottom detection (default: 0.5)
- `--ma_type`: Type of moving average ('ema' or 'sma', default: 'ema')
- `--symbol`: Trading target symbol (default: 'SSO')
- `--stop_loss_pct`: Stop loss percentage (default: 8%)
- `--disable_short_ma_entry`: Disable entry based on short-term moving average
- `--use_trailing_stop`: Whether to use trailing stop
- `--trailing_stop_pct`: Trailing stop percentage (default: 20%)
- `--background_exit_threshold`: Exit threshold when background color changes (default: 0.5)
- `--use_background_color_signals`: Whether to use signals based on background color changes
- `--partial_exit`: Halve eligible signal exits only (section 2.4.2)
- `--no_show_plot`: Whether not to display the plot

#### TradingView Mode Parameters
- `--tv_mode / --no-tv_mode`: TradingView-aligned signal detection using pivot-based logic (default: on)
- `--tv_pine_compat`: Enable Pine-compatible TV backtest mode with strict parameter defaults (see Section 2.1.1)
- `--tv_breadth_csv`: Path to breadth CSV (e.g., S5TH export with date/close columns)
- `--tv_price_csv`: Path to TV-exported price CSV (date, open, high, low, close)

#### Pivot Detection Parameters (TV mode)
- `--pivot_len_long`: Pivot confirmation bars for long MA (default: 20)
- `--pivot_len_short`: Pivot confirmation bars for short MA (default: 10)
- `--prom_thresh_long`: Prominence threshold for long MA pivots (default: 0.005)
- `--prom_thresh_short`: Prominence threshold for short MA pivots (default: 0.03)
- `--peak_level`: Peak exit level threshold (default: 0.70)
- `--trough_level_long`: Long MA trough entry level (default: 0.40)
- `--trough_level_short`: Short MA trough level (default: 0.20)

#### Position Management
- `--pyramiding / --no-pyramiding`: Allow multiple entries (pyramiding). Default: off (single position, see mode-specific sizing below)

#### Two-Stage Exit Parameters
- `--two_stage_exit`: Enable two-stage exit (50% profit-take at peak + trend-break exit for remainder)
- `--stage2_exit_mode`: Stage 2 exit trigger mode: `trend_break` or `ma_cross` (default: `trend_break`)

#### Volatility Stop Parameters
- `--use_volatility_stop`: Use the standard deviation of daily close-to-close percentage returns in normal TV mode.
- `--vol_atr_period`: Return window in bars (default 14).
- `--vol_atr_multiplier`: Multiplier for the standard deviation (default 2.5).
- `--vol_trailing_mode / --no-vol_trailing_mode`: Use the highest prior close while held (default) or the weighted average entry cost as reference.

#### Bullish Regime Suppression
- `--bullish_regime_suppression`: Suppress peak exits when trend, moving averages and raw breadth all meet the bullish conditions below
- `--bullish_breadth_threshold`: Breadth threshold for bullish regime (default: 0.55)

#### Chart Mode
- `--chart_mode`: Use chart-style peak/trough detection (`find_peaks` with `distance=50` for long MA, no level filters). Walk-forward: signal dates may differ from chart peak/trough positions.

#### Weekly Trailing Stop Parameters
- `--enable_weekly_trailing`: Enable weekly exits in normal TV, Chart or legacy mode. Incompatible with Pine compatibility mode.
- `--weekly_trailing_type`: Weekly trailing type: `weekly_ema` or `weekly_nweek_low` (default: `weekly_ema`)
- `--weekly_ema_period`: Weekly EMA period (default: 10)
- `--weekly_nweek_low_period`: N-week low period (default: 4)
- `--weekly_transition_weeks`: Transition weeks before weekly trailing activates (default: 3)

### 2.1.1 tv_pine_compat Mode

When `--tv_pine_compat` is enabled, `_apply_tv_pine_compat_defaults()` forcibly overrides the following parameters to match the reference Pine Script strategy:

**Auto-enabled:**
- `tv_mode=True`
- `no_pyramiding=True` (single position)

**Trading costs:**
- `slippage=0.0` (zero slippage)
- `commission=0.0002` (0.02%)

**Signal detection locked to reference Pine values:**
- `short_ma=5`, `long_ma=200`, `ma_type='ema'`
- `pivot_len_long=20`, `pivot_len_short=10`
- `prom_thresh_long=0.005`, `prom_thresh_short=0.03`
- `peak_level=0.70`, `trough_level_long=0.40`, `trough_level_short=0.20`
- `disable_short_ma_entry=False`

**Disabled features (not present in reference Pine):**
- `two_stage_exit=False`
- `use_volatility_stop=False`
- `bullish_regime_suppression=False`
- `use_trailing_stop=False`
- `use_background_color_signals=False`
- `partial_exit=False`

**Note:** `stop_loss_pct` is NOT overridden -- the caller's value is honored.

A warning is emitted if `--tv_breadth_csv` is not provided, since Pine-compatible mode is most accurate when using TradingView-exported breadth data.

### 2.1.2 Mode Exclusion Constraints

| Combination | Behavior |
|-------------|----------|
| `--enable_weekly_trailing` + `--tv_pine_compat` | **Exclusive** -- raises `ValueError` |
| `--chart_mode` + `--tv_mode` or `--tv_pine_compat` | **Exclusive** -- raises `ValueError` |
| `--enable_weekly_trailing` + `--tv_mode` | **Compatible** -- can be used together (tv_mode is not auto-disabled) |

### 2.2 Data Retrieval

- For constituent-derived breadth, request two additional years of price history. In saved-data mode `data/sp500_all_stocks.csv` supplies both the ticker list and stock prices. This holds the universe fixed over the study and can introduce survivorship bias.
- The target symbol normally uses `data/{SYMBOL}_ohlc_data.csv` in TV or weekly mode. A stock column or `data/{SYMBOL}_price_data.csv` can supply close-only input when available. Weekly trailing requires full OHLC. Missing or insufficient local inputs fail when no suitable local path remains.
- Providing both `--tv_breadth_csv` and `--tv_price_csv` bypasses constituent acquisition. Use dates in ascending order and consistent units. Use a two-column `date,close` input for breadth. The public CSV is also supported through `Breadth_Index_Raw`. Use `--tv_breadth_scale fraction` for 0–1 or `percent` for 0–100. The `auto` default selects percent if the first nonzero value exceeds 1 and fraction otherwise. It rejects later out-of-range observations. An external price CSV uses its supplied `close` as `adjusted_close`. It must already be on the intended scale.
- For vendor OHLC, the engine scales open, high and low by `adjusted_close / close`. It normalizes and intersects price and breadth dates, computes moving averages, then restricts trading to the requested dates.

### 2.3 Signal Generation

#### 2.3.1 Breadth Index Calculation

Each eligible stock contributes one if its observed close exceeds its own 200-session SMA and zero otherwise. The denominator excludes missing prices and incomplete windows. The short and long averages smooth this fraction. See [signal timing and replay](../docs/signal_timing.md). Retrospective `Is_Peak` and `Is_Trough` in the public chart CSV may move when history grows. Never use them as a signal on their marked dates.

#### 2.3.2 TV Mode Signal Detection (default: `--tv_mode` on)

Uses pivot-based detection functions (`detect_pivot_high()` / `detect_pivot_low()`) modeled after TradingView's `ta.pivothigh()` / `ta.pivotlow()`.

**Entry signals (trough detection):**
- **Long MA trough**: `detect_pivot_low(long_ma_series, pivot_len_long, prom_thresh_long)` with `value < trough_level_long`
- **Short MA trough**: `detect_pivot_low(short_ma_series, pivot_len_short, prom_thresh_short)` with the minimum **raw breadth** over up to 20 bars ending on the confirmation date ≤ `trough_level_short` (can be disabled with `--disable_short_ma_entry`)
- Confirmation date = pivot date + `pivot_len` bars (the bar where the pivot can first be observed)

**Exit signals (peak detection):**
- `detect_pivot_high(long_ma_series, pivot_len_long, prom_thresh_long, peak_level)` detects peaks where `value >= peak_level`
- Confirmation date = pivot date + `pivot_len_long` bars

**Pivot detection algorithm:**
- A bar `j` is a pivot high if `values[j] == max(values[j-pivot_len : j+pivot_len+1])`
- A bar `j` is a pivot low if `values[j] == min(values[j-pivot_len : j+pivot_len+1])`
- Prominence check: `peak_value - window_min >= prom_thresh` (high) or `window_max - trough_value >= prom_thresh` (low)

#### 2.3.3 Chart Mode Signal Detection (`--chart_mode`)

Select `--no-tv_mode --chart_mode` together. The detector runs `find_peaks` on each growing prefix with prominence 0.015 and distance 50 for the long MA, without long-MA level filters. Short troughs use the short MA below 0.4 and prominence 0.02. The first detection date can differ from the retrospective chart date.

#### 2.3.4 Legacy Mode Signal Detection (`--no-tv_mode`)

The legacy detector also runs on growing prefixes. It examines short troughs on the short MA below `--threshold` with prominence 0.02, and long troughs and peaks with prominence 0.015. For troughs, the pivot and its 20 preceding bars must have minimum raw breadth ≤ 0.3 (short) or ≤ 0.5 (long). Long peaks must be ≥ 0.5. The short and long detectors start after their respective MA periods. Each new pivot is recorded on its first detection date.

### 2.4 Trade Execution

#### 2.4.1 Entry Conditions
- When short-term moving average trough is detected (can be disabled with `--disable_short_ma_entry`)
- When long-term moving average trough is detected
- When background color changes from bearish to bullish (optional `--use_background_color_signals` in legacy or Chart mode, subject to the long-MA threshold)
- Entry reasons logged: `"short_ma_bottom"`, `"long_ma_bottom"`, `"background_color_change"`

#### 2.4.2 Exit Conditions

**Standard exit:**
- When a peak is detected (exit reason: `"peak exit"`)
- Stop loss (fixed percentage, default: 8%; exit reason: `"stop loss"`)
- Trailing stop (optional, `--use_trailing_stop`; exit reason: `"stop loss"`)
- Background color change exit in legacy or Chart mode (optional `--use_background_color_signals`, exit reason `"background color change"`)

**Partial profit/signal exits** (`--partial_exit`):
- Peak and background-color signal exits sell half the current quantity (rounded down); a one-share position closes fully.
- Fixed, trailing and volatility stops always sell the entire remaining position, even when partial exits are enabled. There is no partial-stop option.
- Period-end liquidation always closes all remaining lots at the final close (`"backtest_end"`), including costs in final cash/equity. If a weekly exit is pending on the final bar, it keeps the `"weekly trailing"` reason.
- Two-stage peak exits still sell half at stage one; stage two closes the entire remainder regardless of `--partial_exit`.
- Weekly trailing exits remain full liquidations at the next bar's open when available.
- Normal TV fixed stops after partial profit taking use the weighted cost of remaining FIFO lots.
- Pine-compatible mode disables `--partial_exit` and the two-stage/trailing/volatility extensions; its fixed stops and final liquidation remain full exits.

**Two-stage exit in normal TV mode** (`--two_stage_exit`)
1. **Stage 1**: On peak detection, sell 50% of position (exit reason: `"peak exit (stage 1)"`)
2. **Stage 2**: Hold remaining 50% until trend-break or MA-cross signal (exit reason: `"trend break exit (stage 2)"`)
   - `--stage2_exit_mode=trend_break` (default): exit when the long trend equals −1
   - `--stage2_exit_mode=ma_cross`: exit when short MA is below long MA

**Execution timing**

- Normal TV mode models signal fills at the confirmation close. Stops on positions carried into a bar use only previous information. A low earlier than a closing entry cannot trigger its stop. With adjusted low and open available, a low at or below the stop fills at the lesser of adjusted open and stop before costs. Otherwise only the close can trigger a close fill.
- Pine compatibility queues discretionary orders for the next adjusted open and skips the entry-bar stop. A queued fill requires a usable opening price. Legacy and Chart stops use closing prices, with a fixed stop based on the latest entry or a percentage trail from the high close.
- In normal TV mode a volatility stop takes precedence over a percentage trail, which takes precedence over the fixed stop. The fixed stop uses remaining weighted entry cost, including slippage and commission. The trail uses the high close known before the current bar.

**Volatility stop** (`--use_volatility_stop`)

The `vol_atr_*` names remain for compatibility. The calculation uses **sample standard deviation of simple returns**, with no true ranges or annualization. For bar `t`, use the last `vol_atr_period` adjusted close-to-close returns through `t−1`. The threshold is `reference × (1 − vol_atr_multiplier × std(returns))`. During warm-up use `reference × (1 − stop_loss_pct)`. With `--no-vol_trailing_mode`, the reference is weighted entry cost. Otherwise it is the prior high close. In both cases the distance changes as volatility changes, so the threshold may fall.

**Bullish regime suppression** (`--bullish_regime_suppression`)

Normal TV peak exits are suppressed only when the long trend equals +1, the short MA exceeds the long MA and breadth exceeds `--bullish_breadth_threshold` (default 0.55).

**Weekly trailing stop** (`--enable_weekly_trailing`):
- Aggregates daily OHLC data to weekly bars
- `weekly_ema`: exit when weekly close falls below weekly EMA(`--weekly_ema_period`, default: 10)
- `weekly_nweek_low`: exit when weekly close falls below the minimum low of up to N **prior** weeks (`--weekly_nweek_low_period`, default: 4)
- `--weekly_transition_weeks` (default: 3): number of weeks after entry before weekly trailing activates
- Requires full OHLC price data. Week boundaries use Friday-ending periods. A triggered exit takes priority at the next adjusted open. If there is no later bar, the final liquidation rule applies.

#### 2.4.3 Position Management (FIFO)

Positions are managed using a FIFO (First-In-First-Out) model:

**Data structures:**
- `open_positions[]`: Currently open positions awaiting exit
- `trade_log[]`: Completed trades with full details (15 columns)
- `next_trade_id`: Auto-incrementing trade counter

**Key methods:**
- `_execute_entry()`: Adds a new position to `open_positions`
- `_process_exit_fifo()`: Matches exits with entries chronologically (FIFO order)
- `_record_completed_trade()`: Calculates P&L and appends to `trade_log`
- `save_trade_log()`: Exports CSV to `reports/trade_log_{SYMBOL}_{START}_{END}.csv`

**Trade log columns (15):**
`trade_id`, `entry_date`, `entry_price`, `entry_shares`, `entry_cost`, `entry_reason`, `exit_date`, `exit_price`, `exit_shares`, `exit_proceeds`, `exit_reason`, `holding_days`, `pnl_dollar`, `pnl_percent`, `cumulative_pnl`

**Pyramiding** (`--pyramiding`):
- When enabled, allows multiple entries to accumulate position
- When disabled (default, `--no-pyramiding`), an open position blocks additional entries. Normal TV uses available cash for either trough, checking the short trough first. With pyramiding enabled a TV short trough uses half the remaining cash. Legacy and Chart short troughs always use half, and their long troughs use available cash.

#### 2.4.4 Trading Cost Calculation
- Slippage: 0.05% (default)
- Trading commission: 0.01% (default)

### 2.5 Performance Evaluation

#### Strategy Metrics
- Total return
- CAGR (Compound Annual Growth Rate)
- Annualized return
- Maximum drawdown
- Sharpe ratio
- Win rate
- Profit-loss ratio
- Profit factor
- Calmar ratio
- Expected value
- Average profit/loss per trade
- Pareto ratio

#### Buy & Hold Comparison Metrics
- Buy & Hold total return (`bh_total_return`)
- Buy & Hold CAGR (`bh_cagr`)
- Buy & Hold Sharpe ratio (`bh_sharpe`)
- Buy & Hold maximum drawdown (`bh_max_drawdown`)

#### Relative Performance
- Return difference (Strategy total return - Buy & Hold total return)
- CAGR difference (Strategy CAGR - Buy & Hold CAGR)

### 2.6 Report Output
- Display performance metrics
- Generate charts
  - Price chart of the trading target symbol
  - Breadth Index chart
  - Moving average lines (short-term and long-term)
  - Display of trading signals
  - Trend display using background color
- From the repository root, the chart is `reports/backtest_results_{SYMBOL}.png`. The single-symbol CLI saves the [FIFO CSV](../docs/trade_logging_design.md) only when completed trades exist. Library callers use `save_trade_log()` explicitly.

## 3. Dependencies
- `../market_breadth.py`: Provides basic functions such as data retrieval and Breadth Index calculation
- `../fmp_data_fetcher.py`: FMP (Financial Modeling Prep) API client with rate limiting
- `pandas`: Data processing
- `numpy`: Numerical computation
- `matplotlib`: Chart generation
- `scipy`: Peak detection

## 4. Multi-ETF Backtest Functionality

### 4.1 Overview
`run_multi_etf_backtest.py` iterates over a fixed symbol list and compares results. Its script entry point uses saved data for 2008-01-01 through 2026-02-26. Populate the caches first.

### 4.2 Main Features
- Sequential execution for multiple ETFs. The script exits nonzero if any symbol fails.
- Output results in both Markdown table and CSV file formats
- Error handling functionality (continues processing even if errors occur for some ETFs)
- Implementation of wait time considering API request limits

### 4.3 Output Results
Calculates and outputs the following metrics for each ETF in a comparison table:
- Total Return
- Annual Return (CAGR)
- Sharpe Ratio
- Maximum Drawdown
- Win Rate
- Profit-Loss Ratio
- Profit Factor
- Calmar Ratio
- Expected Value
- Average Profit/Loss per Trade
- Pareto Ratio

### 4.4 Target ETFs
ETFs are categorized as follows:
- US Stock Market Diversification ETFs (SPY, VOO, VTI, etc.)
- Sector ETFs (XLF, XLE, XLK, etc.)
- Leveraged Bull ETFs (SSO, TQQQ, etc.)
- Small/Mid Cap ETFs (TNA, IWR, etc.)
- Growth ETFs (SCHG, IWF, etc.)
- Factor ETFs (MTUM, etc.)
- Dividend-Focused ETFs (VYM, SCHD, etc.)

### 4.5 Output Files
- `../reports/backtest_results_summary.md`: Detailed results report in Markdown format
- `../reports/backtest_results_summary.csv`: Results data in CSV format
- `../reports/backtest_results_{SYMBOL}.png` for each successful symbol. The sample below is a tracked illustration.

![Backtest Result Sample](../reports/backtest_results_sample.png)

### 4.6 Parameters
- `etfs`: List of ETF symbols for backtesting
- `start_date`: Backtest start date (YYYY-MM-DD format)
- `end_date`: Backtest end date (YYYY-MM-DD format)
- `short_ma`: Short-term moving average period (default: 5)
- `long_ma`: Long-term moving average period (default: 200)
- `initial_capital`: Initial investment amount (default: $50,000)
- `slippage`: Slippage rate (default: 0.05%)
- `commission`: Trading commission rate (default: 0.01%)
- `use_saved_data`: Whether to use saved data (default: True)
- `debug`: Debug mode (default: False)
- `threshold`: Threshold for bottom detection (default: 0.5)
- `ma_type`: Type of moving average ('ema' or 'sma', default: 'ema')
- `stop_loss_pct`: Stop loss percentage (default: 8%)
- `no_show_plot`: Whether not to display plots (default: True)
- `tv_mode`: TradingView-aligned signal detection (default: True)
- `pivot_len_long`: Pivot confirmation bars for long MA (default: 20)
- `pivot_len_short`: Pivot confirmation bars for short MA (default: 10)
- `prom_thresh_long`: Prominence threshold for long MA pivots (default: 0.005)
- `prom_thresh_short`: Prominence threshold for short MA pivots (default: 0.03)
- `peak_level`: Peak exit level threshold (default: 0.70)
- `trough_level_long`: Long MA trough entry level (default: 0.40)
- `trough_level_short`: Short MA trough level (default: 0.20)
- `no_pyramiding`: Single position (default: True)
- `two_stage_exit`: Enable two-stage exit (default: False)
- `stage2_exit_mode`: Stage 2 exit trigger: `trend_break` or `ma_cross` (default: `trend_break`)
- `use_volatility_stop`: Use volatility-based stop instead of fixed (default: False)
- `vol_atr_period`: Volatility calculation period (default: 14)
- `vol_atr_multiplier`: Volatility stop multiplier (default: 2.5)
- `vol_trailing_mode`: Use the prior high close as volatility reference (default: True)
- `bullish_regime_suppression`: Suppress peak exits in bullish regime (default: False)
- `bullish_breadth_threshold`: Breadth threshold for bullish regime (default: 0.55)

### 4.7 ETF-specific Parameter Overrides

`run_multi_etf_backtest.py` defines `ETF_OVERRIDES` to apply per-symbol parameter adjustments for leveraged and volatile ETFs. These overrides are merged into the base parameters before each backtest run.

| ETF | `peak_level` | `prom_thresh_long` | `vol_atr_multiplier` |
|-----|-------------|--------------------|-----------------------|
| TQQQ | 0.80 | 0.01 | 3.0 |
| SOXL | 0.80 | 0.01 | 3.0 |
| QLD | 0.80 | 0.008 | (base default) |
| SPXL | 0.75 | 0.008 | (base default) |
| TNA | 0.75 | 0.008 | (base default) |

These settings raise the minimum peak level and long-pivot prominence relative to the base defaults. The multiplier affects results only when volatility stops are enabled. The overrides do not establish out-of-sample improvement.

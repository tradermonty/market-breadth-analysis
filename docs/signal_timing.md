# Signal timing and execution assumptions

## Reading the public CSV

In `market_breadth_data.csv` and its dated copy, `Date` identifies a market session. The time the CSV becomes available may be later. Use the publication time when simulating a consumer of the feed.

- **Retrospective chart annotations** include `Is_Peak`, `Is_Trough`, `Is_Trough_{n}MA_Below_04`, `Is_Peak_50` and `Is_Trough_50`. The chart search can use future bars and marks the extremum itself. Its counts and averages in `market_breadth_summary.csv` are retrospective too. Do not trade these flags on their row dates or assume a fixed shift makes them causal.
- **Confirmed pivots** use the three Boolean columns appended after all legacy and coverage columns. A true value marks the first bar on which the full pivot window is available. It conveys neither a position decision nor a fill. The SMA50 breadth series has no confirmed pivot columns.

All three use the breadth of stocks above their 200-day average. The long and short lines are the exported EMAs of that breadth. For a candidate at bar *j*, compare the center value with the extreme in the inclusive window from *j − L* through *j + L*. Ties qualify. The window range must meet the minimum below. Confirmation is on *j + L*, measured in observations.

| Column | Line and extreme | L | Minimum range | Additional condition |
| --- | --- | ---: | ---: | --- |
| `TV_Peak_Confirmed` | Long EMA high | 20 | 0.005 | Pivot value ≥ 0.70 |
| `TV_Long_Trough_Confirmed` | Long EMA low | 20 | 0.005 | Pivot value < 0.40 |
| `TV_Short_Trough_Confirmed` | Short EMA low | 10 | 0.03 | Raw breadth minimum ≤ 0.20 over the last 20 bars through confirmation |

These rules match the default TV pivot detector in `Backtest._precompute_tv_signals` on identical lines and dates. The publisher defaults to an 8-bar short EMA, while the backtest and trader default to 5. Match the smoothing, warm-up history, dates, universe and price inputs before comparing. Appending future bars to an unchanged series preserves earlier confirmations. A rolling start, revised prices or revised membership can change the input history and the results.

For external inputs, the backtest recognizes the public `Breadth_Index_Raw` column. Use `--tv_breadth_scale fraction` for this CSV and `--tv_breadth_scale percent` for 0–100 exports. The `auto` default takes its unit from the first nonzero observation through the requested end date. A value above 1 selects percent. Other values select fraction. Later out-of-range data cause an error instead of silently rescaling earlier bars. Explicit units avoid ambiguity when percentage inputs begin at or below 1.

## Order of events

| Path | Decision and execution |
| --- | --- |
| TV backtest | Check the carried position's stop, then exit signals, then entries. Ordinary signals fill at the confirmation close before modeled costs. A new close entry cannot be stopped by that day's earlier low. A same-close fill assumes the closing signal and price can be acted on together. |
| Pine compatibility | Queue discretionary orders for the next adjusted open. A filled entry skips that bar's stop check by convention. A queued entry without a next bar has no fill. A required open missing on an existing execution bar is an error. |
| Legacy and Chart | Search each data prefix and act when the extremum is detected. Stops use closing prices. |
| Optional weekly exit | A week-end decision exits at the next adjusted open in supported modes. At sample end, the backtest liquidates remaining positions at the last close, including a pending weekly exit. This boundary liquidation has no live counterpart. |
| Paper or live trader | Once inside the configured window before the exchange close, check the latest quote for a fixed stop before looking for signals. The normal loop makes one decision pass and exits. It can pick up unacted confirmations up to five calendar days old. The current bar may still change. Broker fills and partial fills determine the actual position. |

In TV mode the fixed stop uses the weighted cost of remaining lots, including entry slippage and commission. With usable adjusted OHLC, an adjusted low at or below the stop triggers an exit at the lesser of the adjusted open and the threshold, before selling costs. A close-only fallback cannot see intraday breaches. For trailing and volatility stops, use data through the **previous close** to test today's low. Today's closing high-water update only affects later stops. Volatility is the sample standard deviation of close-to-close returns despite the historical `vol_atr_*` names.

The trader checks the latest bar close against the weighted average fill price of open lots. It does not maintain a continuous broker-side stop. A stop can be missed if the price recovers before the check. Simultaneous troughs also have different priority (short first in TV, long first in the trader). Live cash availability, integer sizing, fees, latency and market data can create further differences.

## Offline comparison

Run from a checkout with test dependencies installed.

```sh
SKIP_API_TESTS=true python -m pytest -q tests/test_signal_replay.py
```

The six synthetic sessions run from May 4 through May 11, 2026. TV processes the entire sample. The trader receives each available prefix, with an injected read-only broker interface and isolated test-mode state. The daily close stands in for the quote at decision time. The test calls the actual decision and accounting methods directly, bypassing the clock, data acquisition and network.

The fixture uses $1,000, a 10% stop, zero costs, a one-bar long EMA, one bar on each side of the pivot and disabled short entries. The May 5 trough confirms May 6 and the May 8 peak confirms May 11. Each model buys 10 shares at $100 on May 6 unless the replay misses that session. The following table specifies the complete expected exits and all deviations.

| Case | May 7 open / low / close | TV sale | Trader replay sale | Interpretation |
| --- | --- | --- | --- | --- |
| Aligned | 100 / 96 / 103 | May 11, 10 at 105 | May 11, 10 at 105 | Both exit on the peak confirmation. |
| Recovery | 100 / 89 / 103 | May 7, 10 at 90 | May 11, 10 at 105 | Only the intraday stop fires. The replay holds through the recovery and exits on the peak. |
| Gap | 84 / 83 / 88 | May 7, 10 at 84 | May 7, 10 at 88 | Both stop. The open and the observed close differ. |
| Missed session | 100 / 96 / 103 | May 11, 10 at 105 | May 11, 9 at 105 | Replay buys May 7 at 103 on the May 6 signal. Only nine whole shares fit. |

Tolerance is zero for these exact synthetic values. Both ordered ledgers must match their expected count, side, quantity, signal date, execution date, reason and price. Only the aligned case permits a claim of identical fills. Any unexplained change fails even if both models change together. Passing the suite validates the specified differences on this fixture. It provides no external paper-account, live-fill or point-in-time data validation.

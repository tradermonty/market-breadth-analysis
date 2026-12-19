"""Pivot detection functions for TradingView-compatible signal detection.

Extracted from backtest.py — pure functions with no class dependency.
"""

import numpy as np


def detect_pivot_high(series, pivot_len, prom_thresh, level_thresh):
    """Detect pivot highs equivalent to TradingView ta.pivothigh(source, left, right).

    A bar j is a pivot high if it is the maximum in [j-pivot_len, j+pivot_len].
    Confirmation date = j + pivot_len (the bar where the pivot can first be observed).

    Returns list of (confirm_date, pivot_date, pivot_value).
    """
    values = series.values
    dates = series.index
    n = len(values)
    results = []

    for j in range(pivot_len, n - pivot_len):
        window = values[j - pivot_len : j + pivot_len + 1]
        if values[j] == np.max(window):
            # Prominence check: peak - window min
            prominence = values[j] - np.min(window)
            if prominence >= prom_thresh and values[j] >= level_thresh:
                confirm_idx = j + pivot_len
                results.append((dates[confirm_idx], dates[j], values[j]))

    return results


def detect_pivot_low(series, pivot_len, prom_thresh):
    """Detect pivot lows equivalent to TradingView ta.pivotlow(source, left, right).

    A bar j is a pivot low if it is the minimum in [j-pivot_len, j+pivot_len].
    Confirmation date = j + pivot_len.
    Level check is done by the caller (differs for 200-EMA vs short EMA).

    Returns list of (confirm_date, pivot_date, pivot_value).
    """
    values = series.values
    dates = series.index
    n = len(values)
    results = []

    for j in range(pivot_len, n - pivot_len):
        window = values[j - pivot_len : j + pivot_len + 1]
        if values[j] == np.min(window):
            # Prominence check: window max - trough
            prominence = np.max(window) - values[j]
            if prominence >= prom_thresh:
                confirm_idx = j + pivot_len
                results.append((dates[confirm_idx], dates[j], values[j]))

    return results


def confirmed_pivots(
    breadth,
    long_line,
    short_line,
    *,
    pivot_len_long=20,
    pivot_len_short=10,
    prom_thresh_long=0.005,
    prom_thresh_short=0.03,
    peak_level=0.70,
    trough_level_long=0.40,
    trough_level_short=0.20,
):
    """Return TV candidates keyed by first observable date, never by the earlier pivot date."""
    dates = breadth.index
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError('Confirmation dates require sorted, unique observations')
    if not (dates.equals(long_line.index) and dates.equals(short_line.index)):
        raise ValueError('Pivot lines must share the breadth index')
    if min(pivot_len_long, pivot_len_short) < 1:
        raise ValueError('Pivot lengths must be positive')

    highs = detect_pivot_high(long_line, pivot_len_long, prom_thresh_long, peak_level)
    lows = detect_pivot_low(long_line, pivot_len_long, prom_thresh_long)
    short_lows = detect_pivot_low(short_line, pivot_len_short, prom_thresh_short)
    # The short entry filter uses a trailing window ending on confirmation, not pivot.
    recent_min = breadth.rolling(20, min_periods=1).min()
    return (
        {day: (pivot, value) for day, pivot, value in highs},
        {day: (pivot, value) for day, pivot, value in lows if value < trough_level_long},
        {day: (pivot, value) for day, pivot, value in short_lows if recent_min.at[day] <= trough_level_short},
    )

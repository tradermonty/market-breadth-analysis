import argparse
import functools
import json
import math
import os
import pathlib
import re
import warnings
from dataclasses import asdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from plotly.subplots import make_subplots
from scipy.signal import find_peaks
from tqdm import tqdm

from fmp_data_fetcher import FMPDataFetcher
from market_dates import explicit_resolution, resolve_market_date

# Load environment variables
load_dotenv()

# Create necessary directories
reports_dir = pathlib.Path('reports')
reports_dir.mkdir(exist_ok=True)
data_dir = pathlib.Path('data')
data_dir.mkdir(exist_ok=True)

# Issue #7: minimum fraction of constituents that must be MA-eligible (have a computable
# moving average) at the published latest date for the breadth observation to be considered
# publication-quality. Configurable via --min_coverage.
DEFAULT_MIN_COVERAGE = 0.9


TICKER_PATTERN = re.compile(r'[A-Z0-9][A-Z0-9.\-]*')


class CoverageThresholdError(ValueError):
    """Raised when eligible coverage at the latest date is below the publication threshold."""


class OfflineCacheError(RuntimeError):
    """A --use_saved_data cache exists but cannot be used."""


class OfflineCacheMissError(OfflineCacheError):
    """A --use_saved_data cache is missing or does not cover the requested period."""


# Lazy-initialized FMP data fetcher (CR-004: avoid import-time instantiation)
_fmp_fetcher = None


def _get_fmp_fetcher():
    """Lazy-initialize the global FMP fetcher."""
    global _fmp_fetcher
    if _fmp_fetcher is None:
        _fmp_fetcher = FMPDataFetcher(api_key=os.getenv('FMP_API_KEY', 'demo'))
    return _fmp_fetcher


def _set_fmp_fetcher(fetcher):
    """Inject a custom fetcher (for testing)."""
    global _fmp_fetcher
    _fmp_fetcher = fetcher


def save_stock_data(data, filename):
    """Save stock data to CSV file"""
    print('\nSaving stock data:')
    print(f'Data type: {type(data)}')
    if isinstance(data, pd.DataFrame):
        print(f'Shape: {data.shape}')
        print(f'Sample columns: {list(data.columns[:5])}')
    elif isinstance(data, pd.Series):
        print(f'Length: {len(data)}')
        print(f'Name: {data.name}')

    if isinstance(data, pd.Series):
        # Convert Series to DataFrame with a single column
        df = pd.DataFrame(data, columns=['adjusted_close'])
        print(f'Converted to DataFrame with shape: {df.shape}')
        df.to_csv(data_dir / filename, index=True)
    else:
        # Save DataFrame as is
        data.to_csv(data_dir / filename, index=True)


def load_stock_data(filename):
    """Load stock data from CSV file"""
    try:
        print(f'\nLoading stock data from {filename}')
        data = pd.read_csv(data_dir / filename, index_col=0, parse_dates=True)
        print(f'Loaded data shape: {data.shape}')
        print(f'Sample columns: {list(data.columns[:5])}')

        # If it's a single column DataFrame, convert to Series
        if isinstance(data, pd.DataFrame) and len(data.columns) == 1:
            print('Converting single column DataFrame to Series')
            return data.iloc[:, 0]
        return data
    except FileNotFoundError:
        print(f'File not found: {filename}')
        return None


def load_offline_cache(filename, squeeze=True):
    """Read a cache for --use_saved_data; return None if it is missing or has no rows.

    Unreadable files and invalid date indexes raise ``OfflineCacheError``. With
    *squeeze*, a single-column cache is returned as a Series like ``load_stock_data``.
    """
    path = data_dir / filename
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception as e:
        raise OfflineCacheError(f'Offline mode: failed to read {path}: {e}') from e
    if data.empty:
        return None
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.hasnans:
        raise OfflineCacheError(f'Offline mode: {path} does not have a valid date index.')
    if squeeze and len(data.columns) == 1:
        return data.iloc[:, 0]
    return data


@functools.lru_cache(maxsize=1)
def _session_calendar():
    """XNYS calendar reaching further back than the library's default of about 20 years."""
    import exchange_calendars

    return exchange_calendars.get_calendar('XNYS', start='1990-01-01')


def _roll_to_session(day, direction):
    """Return *day* or the nearest session in *direction* ('next' or 'previous').

    Without a usable calendar this falls back to skipping weekends only.
    """
    day = pd.Timestamp(day).normalize()
    try:
        return pd.Timestamp(_session_calendar().date_to_session(day, direction=direction)).tz_localize(None)
    except Exception:
        step = pd.Timedelta(days=1 if direction == 'next' else -1)
        while day.weekday() >= 5:
            day += step
        return day


def drop_non_session_rows(data):
    """Return *data* without rows dated outside NYSE sessions.

    FMP occasionally returns a stray bar (e.g. Sunday 2026-12-06) for a few tickers. In a
    combined price frame that row is NaN for every other ticker, which makes them all
    MA-ineligible for a full rolling window. Without a usable calendar only weekends are dropped.
    """
    if data.empty:
        return data
    days = pd.DatetimeIndex(data.index).normalize()
    try:
        is_session = days.isin(_session_calendar().sessions)
    except Exception as e:
        warnings.warn(f'NYSE calendar unavailable ({type(e).__name__}); dropping weekend rows only.', stacklevel=2)
        is_session = days.dayofweek < 5
    return data.loc[is_session]


def _cache_range(index):
    return f'{index.min().date()} to {index.max().date()}'


def _offline_miss(label, start, end, cache_range='missing'):
    return OfflineCacheMissError(
        f'Offline mode: {label} does not cover {start} to {end} (cache: {cache_range}). '
        f'Run without --use_saved_data first to populate the cache.'
    )


def _require_offline_coverage(index, label, start, end, lookback_start=None, first_available=None):
    """Require a cache to contain every session from *start* to *end*.

    Dates are compared as market sessions because a provider can never return a
    weekend or holiday. A cache that begins after *start* is accepted only when
    *first_available* shows that no earlier data exists. Missing warm-up history
    before *start* only warns, because it cannot exist before a symbol's inception.
    """
    first_needed = _roll_to_session(start, 'next')
    last_needed = _roll_to_session(end, 'previous')
    cache_start = index.min()
    start_covered = cache_start <= first_needed or (first_available is not None and cache_start <= first_available)
    if not start_covered or index.max() < last_needed:
        raise _offline_miss(label, start, end, _cache_range(index))
    if cache_start > first_needed:
        warnings.warn(
            f'{label}: first available data is {cache_start.date()}, after the requested start {start}.', stacklevel=3
        )
    elif lookback_start is not None and cache_start > _roll_to_session(lookback_start, 'next'):
        warnings.warn(
            f'{label}: warm-up history starts {cache_start.date()}, after the desired {lookback_start}.', stacklevel=3
        )


def _first_available_path(symbol):
    return data_dir / f'{symbol}_first_available.json'


def _read_first_available(symbol):
    """Return the recorded first data date for *symbol*, or None."""
    path = _first_available_path(symbol)
    try:
        return pd.Timestamp(json.loads(path.read_text())['first_available'])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _record_first_available(symbol, requested_start, index):
    """After a fetch, record when the provider had no data as early as requested."""
    path = _first_available_path(symbol)
    if index.min() > _roll_to_session(requested_start, 'next'):
        # A fetch from a later start says nothing about an earlier recorded date.
        recorded = _read_first_available(symbol)
        if recorded is None or index.min() < recorded:
            path.write_text(json.dumps({'first_available': index.min().date().isoformat()}) + '\n')
        return
    recorded = _read_first_available(symbol)
    if recorded is not None and index.min() < recorded:
        path.unlink()


def load_breadth_series_from_csv(csv_path, value_col='close'):
    """Load a breadth time series from CSV.

    Expected schema is a date column plus one value column (typically `close` in 0-100 scale).
    If `csv_path` is relative, it is resolved under `data/`.
    """
    path = pathlib.Path(csv_path)
    if not path.is_absolute():
        # If the relative path already exists (e.g. "data/breadth.csv"), use as-is.
        # Otherwise try resolving under data_dir (e.g. "breadth.csv" → "data/breadth.csv").
        if not path.exists():
            path = data_dir / path

    if not path.exists():
        raise FileNotFoundError(f'Breadth CSV not found: {path}')

    df = pd.read_csv(path)
    if df.empty:
        return pd.Series(dtype='float64', name='breadth')

    column_lookup = {c.lower(): c for c in df.columns}

    # Parse date column (prefer explicit "date", fallback to first column).
    if 'date' in column_lookup:
        date_col = column_lookup['date']
    else:
        date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.tz_localize(None).dt.normalize()
    df = df.set_index(date_col)

    # Resolve value column with sensible fallbacks.
    value_candidates = [value_col, 'close', 'Breadth_Index_Raw', 'breadth', 'value', 's5th']
    series = None
    for candidate in value_candidates:
        resolved = column_lookup.get(candidate.lower())
        if resolved and resolved in df.columns:
            series = pd.to_numeric(df[resolved], errors='coerce')
            break

    if series is None:
        # Fallback to the first non-date column.
        if df.shape[1] == 0:
            return pd.Series(dtype='float64', name='breadth')
        series = pd.to_numeric(df.iloc[:, 0], errors='coerce')

    series = series.dropna().sort_index()
    series.name = 'breadth'
    return series


def get_sp500_tickers_from_fmp(use_saved_data=False):
    """Get S&P500 ticker list from FMP API or cached data.

    When *use_saved_data* is True the ticker universe is derived from the
    columns of the cached ``sp500_all_stocks.csv`` file.  No network call is
    made.  A missing or invalid cache raises ``OfflineCacheError``.
    """
    if use_saved_data:
        cache_path = data_dir / 'sp500_all_stocks.csv'
        if not cache_path.exists() or cache_path.stat().st_size == 0:
            raise OfflineCacheMissError(
                f'Offline mode (--use_saved_data): cached constituent file '
                f'{cache_path} not found or empty. Run without --use_saved_data first to populate the cache.'
            )
        try:
            header = pd.read_csv(cache_path, nrows=0)
        except Exception as e:
            raise OfflineCacheError(f'Offline mode: failed to read {cache_path}: {e}') from e
        # The first column is always the date index, whatever it is named.
        tickers = list(header.columns[1:])
        if not tickers:
            raise OfflineCacheError(f'Offline mode: {cache_path} contains no ticker columns.')
        invalid = [t for t in tickers if not TICKER_PATTERN.fullmatch(t)]
        if invalid:
            raise OfflineCacheError(f'Offline mode: {cache_path} has invalid ticker columns: {invalid[:5]}')
        print(f'Derived {len(tickers)} S&P500 tickers from cached data')
        return tickers

    try:
        tickers = _get_fmp_fetcher().get_sp500_constituents()
        if tickers:
            print(f'Successfully fetched {len(tickers)} S&P500 tickers from FMP')
            return tickers
        else:
            print('Error: No tickers returned from FMP API')
            return []
    except Exception as e:
        print(f'Error fetching S&P500 tickers from FMP: {e}')
        return []


def convert_ticker_symbol(ticker):
    """Return ticker symbol unchanged (no conversion needed for FMP)"""
    return ticker  # FMP uses the standard ticker format


# NEW: Helper to fetch price series from FMP and return as Series named 'adjusted_close'


def fetch_price_data_fmp(symbol: str, from_date: str, to_date: str) -> pd.Series:
    """Fetch historical price data for a symbol from FMP and return a Series.

    Parameters
    ----------
    symbol : str
        Ticker symbol (e.g. 'AAPL')
    from_date : str
        Start date (YYYY-MM-DD)
    to_date : str
        End date (YYYY-MM-DD)

    Returns
    -------
    pd.Series
        Series indexed by date containing the adjusted closing prices.
    """
    data = _get_fmp_fetcher().get_historical_price_data(symbol, from_date, to_date)
    if not data:
        return pd.Series(dtype='float64')

    df = pd.DataFrame(data)
    if df.empty or 'date' not in df.columns:
        return pd.Series(dtype='float64')

    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)

    # Prefer adjusted close, then close
    price_col = None
    for col in ['adjClose', 'adjusted_close', 'close']:
        if col in df.columns:
            price_col = col
            break
    if price_col is None:
        return pd.Series(dtype='float64')

    series = df[price_col].astype(float)
    series.name = 'adjusted_close'
    return series


def fetch_price_ohlc_fmp(symbol: str, from_date: str, to_date: str) -> pd.DataFrame:
    """Fetch OHLC price data for a symbol from FMP.

    Returns a DataFrame with columns: open, high, low, close, adjusted_close.
    """
    data = _get_fmp_fetcher().get_historical_price_data(symbol, from_date, to_date)
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    if df.empty or 'date' not in df.columns:
        return pd.DataFrame()

    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)

    # Build OHLC DataFrame from available columns
    result = pd.DataFrame(index=df.index)
    for col in ('open', 'high', 'low', 'close'):
        if col in df.columns:
            result[col] = df[col].astype(float)

    # Adjusted close (prefer adjClose, then close)
    for col in ('adjClose', 'adjusted_close', 'close'):
        if col in df.columns:
            result['adjusted_close'] = df[col].astype(float)
            break

    if result.empty or 'adjusted_close' not in result.columns:
        return pd.DataFrame()

    return result.sort_index()


def get_stock_price_ohlc(symbol, start_date, end_date, use_saved_data=False):
    """Get OHLC price data for a symbol with caching."""
    actual_start_date = (pd.to_datetime(start_date) - pd.DateOffset(years=2)).strftime('%Y-%m-%d')
    filename = f'{symbol}_ohlc_data.csv'
    file_path = data_dir / filename
    label = f'OHLC cache for {symbol}'

    if use_saved_data:
        saved = load_offline_cache(filename, squeeze=False)
        if saved is None:
            raise _offline_miss(label, start_date, end_date)
        if 'adjusted_close' not in saved.columns:
            raise OfflineCacheError(f'Offline mode: {file_path} has no adjusted_close column.')
        _require_offline_coverage(
            saved.index,
            label,
            start_date,
            end_date,
            lookback_start=actual_start_date,
            first_available=_read_first_available(symbol),
        )
        mask = (saved.index >= pd.to_datetime(actual_start_date)) & (saved.index <= pd.to_datetime(end_date))
        return saved.loc[mask]

    ohlc = fetch_price_ohlc_fmp(symbol, actual_start_date, end_date)
    if not ohlc.empty:
        ohlc.to_csv(file_path)
        print(f'Saved OHLC data to {file_path}')
        _record_first_available(symbol, actual_start_date, ohlc.index)
    return ohlc


def get_sp500_price_data(start_date, end_date, use_saved_data=False):
    """Get S&P 500 price data using FMP or saved data"""
    filename = 'sp500_price_data.csv'
    label = 'S&P500 price cache'

    # Calculate the actual start date (1 year before the specified start date)
    actual_start_date = (pd.to_datetime(start_date) - pd.DateOffset(years=1)).strftime('%Y-%m-%d')

    if use_saved_data:
        saved_data = load_offline_cache(filename)
        if saved_data is None:
            raise _offline_miss(label, start_date, end_date)
        _require_offline_coverage(saved_data.index, label, start_date, end_date, lookback_start=actual_start_date)
        return saved_data

    # Fetch fresh data from FMP
    price_series = fetch_price_data_fmp('SPY', actual_start_date, end_date)
    if not price_series.empty:
        save_stock_data(price_series, filename)
    return price_series


def get_multiple_stock_data(tickers, start_date, end_date, use_saved_data=False):
    """Get data for multiple stocks using FMP or saved data"""
    filename = 'sp500_all_stocks.csv'
    label = 'stock data cache'

    if use_saved_data:
        saved_data = load_offline_cache(filename, squeeze=False)
        if saved_data is None:
            raise _offline_miss(label, start_date, end_date)
        _require_offline_coverage(saved_data.index, label, start_date, end_date)
        return saved_data

    actual_start_date = (pd.to_datetime(start_date) - pd.DateOffset(years=1)).strftime('%Y-%m-%d')

    all_series = []
    print('Fetching stock price data from FMP ...')
    for ticker in tqdm(tickers, desc='Stock data retrieval progress'):
        try:
            series = fetch_price_data_fmp(ticker, actual_start_date, end_date)
            # Keep any non-empty history so recent IPO listings (shorter than the 200-day
            # warmup) can still contribute to the shorter 50-day breadth; ineligible cells are
            # NaN in the MA frame. Fully-empty series are dropped; fetch failures are excluded
            # from the frame and reconciled against the expected universe at coverage time
            # (issue #7) so they never shrink the denominator.
            if not series.empty:
                series.name = ticker
                all_series.append(series)
        except Exception as e:
            print(f'Error processing {ticker}: {e}')
            continue

    if all_series:
        combined_data = pd.concat(all_series, axis=1)
        combined_data = combined_data[~combined_data.index.duplicated(keep='last')].sort_index()
        save_stock_data(combined_data, filename)
        return combined_data

    return pd.DataFrame()


# Calculate whether each stock is above the specified moving average
def calculate_above_ma(stock_data, window=200):
    """Calculate whether each stock is above the specified moving average.

    Denominator policy (issue #7): only stocks that are MA-eligible on a given day are
    counted in that day's breadth. A stock is eligible when its rolling moving average is
    computable AND its price is observed; otherwise the cell is ``NaN`` so downstream
    ``mean(axis=1)`` normalizes by the eligible count instead of treating missing/ineligible
    observations as below-MA. Non-computable days (no eligible stocks) yield ``NaN`` breadth.

    Returns a float64 DataFrame where each cell is ``1.0`` (above MA), ``0.0`` (computable
    but at/below MA), or ``NaN`` (not MA-eligible). This is a deliberate change in numerical
    meaning versus the previous boolean frame, which counted missing observations as below-MA.
    """
    print('\nCalculating moving averages:')
    print(f'Input data shape: {stock_data.shape}')
    print(f'Sample column names: {list(stock_data.columns[:5])}')
    print(f'Date range: {stock_data.index.min()} to {stock_data.index.max()}')

    # A newest-first cache would otherwise use future observations for earlier rows.
    if not stock_data.index.is_unique:
        raise ValueError('Expected one stock price row per session')
    stock_data = stock_data.sort_index()
    ma_data = stock_data.rolling(window=window).mean()

    # A stock is eligible when its price and rolling MA are both observed.
    eligible = ma_data.notna() & stock_data.notna()

    # Check if price is above moving average; mark ineligible cells as NaN so the mean()
    # denominator is the eligible count. Cast to float before masking to avoid object dtype.
    above_ma = (stock_data > ma_data).astype(float).where(eligible)

    # Calculate and print statistics
    daily_percentages = above_ma.mean(axis=1)
    print('\nBreadth Index Statistics:')
    print(f'Mean: {daily_percentages.mean():.3f}')
    print(f'Max: {daily_percentages.max():.3f}')
    print(f'Min: {daily_percentages.min():.3f}')
    print(f'Average MA-eligible stocks above MA per day: {above_ma.fillna(0).gt(0).sum(axis=1).mean():.1f}')

    return above_ma


def compute_breadth_coverage(above_ma, constituent_count=None):
    """Compute per-day coverage metrics from an MA-eligible ``above_ma`` frame.

    Distinguishes the constituent count, the number of MA-eligible stocks, and the number
    of missing/ineligible observations. ``above_ma`` is the float frame returned by
    ``calculate_above_ma`` (1.0 above, 0.0 computable-below, NaN ineligible).

    ``constituent_count`` is the expected total number of constituents for the index being
    measured (e.g. the S&P 500 ticker list). When omitted it falls back to the number of
    columns present in ``above_ma``, but callers that measure coverage against a known
    constituent list MUST pass it; otherwise a constituent that failed to fetch or has too
    little history is dropped from ``above_ma`` entirely and would be invisible to the
    denominator, letting coverage be inflated toward 100%.

    Returns a DataFrame indexed like ``above_ma`` with columns:
    ``constituent_count``, ``eligible_count``, ``missing_count``, ``above_count``, ``coverage``
    (coverage = eligible_count / constituent_count; missing = constituent_count - eligible_count,
    so both fetch-failures and warmup/IPO/ineligible stocks count against the gate).
    200-day and 50-day breadth call this independently, so their eligibility is recorded separately.
    """
    eligible = above_ma.notna()
    eligible_count = eligible.sum(axis=1)
    if constituent_count is None:
        constituent_count = above_ma.shape[1]
    if constituent_count > 0:
        missing_count = constituent_count - eligible_count
        coverage = eligible_count / constituent_count
    else:
        missing_count = pd.Series(0, index=above_ma.index)
        coverage = pd.Series(0.0, index=above_ma.index)
    above_count = above_ma.gt(0).sum(axis=1)
    return pd.DataFrame(
        {
            'constituent_count': constituent_count,
            'eligible_count': eligible_count,
            'missing_count': missing_count,
            'above_count': above_count,
            'coverage': coverage,
        }
    )


def enforce_coverage_threshold(coverage, min_coverage, label, market_date):
    """Raise if the coverage at ``market_date`` is below ``min_coverage``.

    Returns ``None`` when the latest-date coverage meets the threshold. On failure, raises a
    ``CoverageThresholdError`` (a ``ValueError`` subclass) with a machine-readable, redacted
    message exposing the eligible and missing counts, the coverage, and the market date, so
    publication-quality analysis is not silently advanced on below-threshold data (issue #7).
    """
    if market_date not in coverage.index:
        raise CoverageThresholdError(f'{label} coverage not computable for market date {market_date}')
    eligible_count = int(coverage.loc[market_date, 'eligible_count'])
    missing_count = int(coverage.loc[market_date, 'missing_count'])
    cov = float(coverage.loc[market_date, 'coverage'])
    if cov < min_coverage:
        raise CoverageThresholdError(
            f'{label} coverage below threshold: {cov:.3f} < {min_coverage:.3f} on '
            f'{market_date} (eligible={eligible_count}, missing={missing_count})'
        )


# Calculate trend with hysteresis for slope
def calculate_trend_with_hysteresis(ma_series, threshold=0.001):
    trend = [0] * len(ma_series)  # List to store trends (1: uptrend, -1: downtrend, 0: flat)
    current_trend = 0  # Current trend (initial is flat)

    for i in range(1, len(ma_series)):
        diff = ma_series.iloc[i] - ma_series.iloc[i - 1]  # Calculate slope of moving average

        if current_trend <= 0 and diff > threshold:  # Start uptrend (previous trend was down or flat)
            current_trend = 1
        elif current_trend >= 0 and diff < -threshold:  # Start downtrend (previous trend was up or flat)
            current_trend = -1

        trend[i] = current_trend  # Record current trend

    return trend


def get_last_trading_day(date):
    """Return the previous trading day for the given date."""

    # Start from the previous day
    last_day = date - timedelta(days=1)

    # Move back to the most recent weekday
    while last_day.weekday() >= 5:  # 5 is Saturday, 6 is Sunday
        last_day -= timedelta(days=1)

    return last_day.strftime('%Y-%m-%d')


def resolve_market_end_date(use_saved_data=False, now=None, grace_minutes=30):
    """Resolve an observed date with structured confidence, using FMP or the SPY cache."""

    def observations(start, end):
        if not use_saved_data:
            return _get_fmp_fetcher().get_historical_price_data('SPY', start, end)
        saved = load_stock_data('sp500_price_data.csv')
        if isinstance(saved, pd.Series):
            saved = saved.to_frame()
        if saved is None or saved.empty or saved.shape[1] != 1:
            raise ValueError('SPY date cache missing or invalid')
        if not isinstance(saved.index, pd.DatetimeIndex) or saved.index.tz is not None or saved.index.hasnans:
            raise ValueError('SPY date cache requires valid timezone-naive dates')
        if saved.index.has_duplicates or not saved.index.equals(saved.index.normalize()):
            raise ValueError('SPY date cache requires unique daily dates')
        return [{'date': day.date().isoformat(), 'close': value} for day, value in saved.iloc[:, 0].items()]

    return resolve_market_date(
        observations,
        now=now,
        source='saved_spy_daily' if use_saved_data else 'fmp_spy_daily',
        grace_minutes=grace_minutes,
    )


def resolve_default_end_date(use_saved_data=False, now=None):
    """String compatibility helper; use resolve_market_end_date for confidence metadata."""
    return resolve_market_end_date(use_saved_data, now=now).selected_date


def get_latest_market_date(now=None):
    """Return an available date or unverified estimate; structured callers must inspect confidence."""
    return resolve_default_end_date(False, now=now)


def _extract_chart_data_generic(
    above_ma, sp500_data, short_ma_period, start_date, end_date, ma_span, peak_distance, peak_prominence, threshold
):
    """Generic breadth chart data extraction for any MA period (MJ-009: DRY refactor)."""
    common_dates = above_ma.index.intersection(sp500_data.index).sort_values()
    if len(common_dates) == 0:
        raise ValueError('No common dates found between breadth data and S&P500 data')

    above_ma = above_ma.loc[common_dates]
    sp500_data = sp500_data.loc[common_dates]

    if start_date and end_date:
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        mask = (above_ma.index >= start_date) & (above_ma.index <= end_date)
        above_ma = above_ma.loc[mask]
        sp500_data = sp500_data.loc[mask]

    breadth_index = above_ma.mean(axis=1)
    breadth_ma_long = breadth_index.ewm(span=ma_span, adjust=False).mean()
    breadth_ma_short = breadth_index.ewm(span=short_ma_period, adjust=False).mean()

    breadth_ma_trend = calculate_trend_with_hysteresis(breadth_ma_long, threshold=0.001)
    breadth_ma_trend = pd.Series(breadth_ma_trend, index=breadth_ma_long.index)

    peaks, _ = find_peaks(breadth_ma_long, distance=peak_distance, prominence=peak_prominence)
    troughs, _ = find_peaks(-breadth_ma_long, distance=peak_distance, prominence=peak_prominence)

    below_threshold = breadth_ma_short[breadth_ma_short < threshold]
    if len(below_threshold) >= 2:
        troughs_below, _ = find_peaks(-below_threshold, prominence=0.02)
    else:
        troughs_below = np.array([], dtype=int)

    peaks_avg = breadth_ma_long.iloc[peaks].mean() if len(peaks) > 0 else 0.0
    troughs_avg = below_threshold.iloc[troughs_below].mean() if len(troughs_below) > 0 else 0.0

    return {
        'breadth_index': breadth_index,
        'breadth_ma_long': breadth_ma_long,
        'breadth_ma_short': breadth_ma_short,
        'breadth_ma_trend': breadth_ma_trend,
        'sp500_data': sp500_data,
        'peaks': peaks,
        'troughs': troughs,
        'troughs_below': troughs_below,
        'below_threshold': below_threshold,
        'peaks_avg': peaks_avg,
        'troughs_avg': troughs_avg,
    }


def extract_chart_data(above_ma_200, sp500_data, short_ma_period=10, start_date=None, end_date=None):
    """Extract chart data for 200-day MA breadth analysis."""
    g = _extract_chart_data_generic(
        above_ma_200,
        sp500_data,
        short_ma_period,
        start_date,
        end_date,
        ma_span=200,
        peak_distance=50,
        peak_prominence=0.015,
        threshold=0.4,
    )
    return {
        'breadth_index_200': g['breadth_index'],
        'breadth_ma_200': g['breadth_ma_long'],
        'breadth_ma_short': g['breadth_ma_short'],
        'breadth_ma_200_trend': g['breadth_ma_trend'],
        'sp500_data': g['sp500_data'],
        'peaks': g['peaks'],
        'troughs': g['troughs'],
        'troughs_below_04': g['troughs_below'],
        'below_04': g['below_threshold'],
        'peaks_avg': g['peaks_avg'],
        'troughs_avg_below_04': g['troughs_avg'],
    }


def extract_chart_data_50(above_ma_50, sp500_data, short_ma_period=10, start_date=None, end_date=None):
    """Extract chart data for 50-day MA breadth analysis."""
    g = _extract_chart_data_generic(
        above_ma_50,
        sp500_data,
        short_ma_period,
        start_date,
        end_date,
        ma_span=50,
        peak_distance=30,
        peak_prominence=0.02,
        threshold=0.3,
    )
    return {
        'breadth_index_50': g['breadth_index'],
        'breadth_ma_50_long': g['breadth_ma_long'],
        'breadth_ma_50_short': g['breadth_ma_short'],
        'breadth_ma_50_trend': g['breadth_ma_trend'],
        'sp500_data': g['sp500_data'],
        'peaks_50': g['peaks'],
        'troughs_50': g['troughs'],
        'troughs_below_03_50': g['troughs_below'],
        'below_03_50': g['below_threshold'],
        'peaks_avg_50': g['peaks_avg'],
        'troughs_avg_50': g['troughs_avg'],
    }


# Phone layout script embedded into market_breadth.html (see web/market_breadth_mobile.js).
MOBILE_CHART_SCRIPT = pathlib.Path(__file__).resolve().parent / 'web' / 'market_breadth_mobile.js'
# Viewport tag plus zero body margin so the chart is edge to edge (it sits inside an iframe on the index page).
VIEWPORT_META = '<meta name="viewport" content="width=device-width, initial-scale=1">\n<style>body{margin:0}</style>'


def _add_viewport_meta(html_file):
    """Plotly's full-page HTML has no viewport tag, so phones render it at desktop width and shrink it."""
    html = html_file.read_text(encoding='utf-8')
    if 'name="viewport"' in html:
        return
    if '<head>' not in html:
        raise ValueError(f'No <head> in {html_file}; cannot add viewport meta')
    html_file.write_text(html.replace('<head>', '<head>\n' + VIEWPORT_META, 1), encoding='utf-8')


def detect_bearish_regions(breadth_ma_200_trend, breadth_ma_short, breadth_ma_200):
    """Convert day-level bearish mask into a list of (start, end) continuous intervals.

    A day is bearish when breadth_ma_200_trend == -1 AND breadth_ma_short < breadth_ma_200.

    Returns
    -------
    list[tuple[Timestamp, Timestamp]]
        Each tuple is (start_date, end_date) of a contiguous bearish region.
    """
    bearish_mask = (breadth_ma_200_trend == -1) & (breadth_ma_short < breadth_ma_200)

    regions = []
    in_bearish = False
    start = None

    for i in range(len(bearish_mask)):
        if bearish_mask.iloc[i] and not in_bearish:
            start = breadth_ma_short.index[i]
            in_bearish = True
        elif not bearish_mask.iloc[i] and in_bearish:
            regions.append((start, breadth_ma_short.index[i - 1]))
            in_bearish = False

    if in_bearish:
        regions.append((start, breadth_ma_short.index[-1]))

    return regions


def plot_breadth_and_sp500_with_peaks(
    above_ma_200,
    sp500_data,
    short_ma_period=10,
    start_date=None,
    end_date=None,
    output_dir='reports',
    tv_peak_signals=None,
    tv_trough_signals=None,
    above_ma_50=None,
):
    """Visualize Breadth Index and S&P 500 price using Plotly.

    When above_ma_50 is provided, a third panel for 50-day MA breadth is added
    between the S&P 500 price panel and the 200-day breadth panel.

    Returns (fig, chart_data) where chart_data includes 'chart_data_50' when applicable.
    """
    # Extract chart data
    chart_data = extract_chart_data(above_ma_200, sp500_data, short_ma_period, start_date, end_date)

    breadth_ma_200 = chart_data['breadth_ma_200']
    breadth_ma_short = chart_data['breadth_ma_short']
    breadth_ma_200_trend = chart_data['breadth_ma_200_trend']
    sp500_data = chart_data['sp500_data']
    peaks = chart_data['peaks']
    troughs = chart_data['troughs']
    troughs_below_04 = chart_data['troughs_below_04']
    below_04 = chart_data['below_04']
    peaks_avg = chart_data['peaks_avg']
    troughs_avg_below_04 = chart_data['troughs_avg_below_04']

    # Extract 50-day chart data if provided
    has_50 = above_ma_50 is not None
    chart_data_50 = None
    if has_50:
        chart_data_50 = extract_chart_data_50(above_ma_50, sp500_data, short_ma_period, start_date, end_date)
        chart_data['chart_data_50'] = chart_data_50

    # Dynamic row assignment
    breadth_200_row = 3 if has_50 else 2
    n_rows = 3 if has_50 else 2
    chart_height = 1200 if has_50 else 900

    # Create subplots
    if has_50:
        subplot_titles = [
            'S&P 500 Price',
            f'S&P 500 Breadth Index with 50-Day MA and {short_ma_period}-Day MA',
            f'S&P 500 Breadth Index with 200-Day MA and {short_ma_period}-Day MA',
        ]
        row_heights = [0.33, 0.33, 0.34]
    else:
        subplot_titles = [
            'S&P 500 Price',
            f'S&P 500 Breadth Index with 200-Day MA and {short_ma_period}-Day MA',
        ]
        row_heights = [0.5, 0.5]

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    # --- Panel 1: S&P 500 Price ---
    fig.add_trace(
        go.Scatter(
            x=sp500_data.index,
            y=sp500_data.values,
            name='S&P 500 Price',
            line=dict(color='#00FFFF', width=2),
            hovertemplate='%{x|%Y-%m-%d}<br>Price: $%{y:.2f}<extra></extra>',
        ),
        row=1,
        col=1,
    )

    # Trough markers on S&P 500 (panel 1)
    if len(troughs_below_04) > 0:
        s_and_p_troughs = sp500_data.loc[below_04.index[troughs_below_04]]
        fig.add_trace(
            go.Scatter(
                x=s_and_p_troughs.index,
                y=s_and_p_troughs.values,
                name=f'Troughs ({short_ma_period}MA < 0.4) on S&P 500',
                mode='markers',
                marker=dict(color='#800080', size=12, symbol='triangle-down'),
            ),
            row=1,
            col=1,
        )

    # Y axis: log scale
    fig.update_yaxes(type='log', row=1, col=1, title_text='Price')

    # --- Panel 2 (50-day) or skip if not has_50 ---
    if has_50:
        cd50 = chart_data_50
        fig.add_trace(
            go.Scatter(
                x=cd50['breadth_ma_50_long'].index,
                y=cd50['breadth_ma_50_long'].values,
                name='Breadth Index (50-Day MA)',
                line=dict(color='#1E90FF', width=2),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=cd50['breadth_ma_50_short'].index,
                y=cd50['breadth_ma_50_short'].values,
                name=f'Breadth 50-Day ({short_ma_period}-Day MA)',
                line=dict(color='#FFA500', width=2),
            ),
            row=2,
            col=1,
        )
        if len(cd50['peaks_50']) > 0:
            fig.add_trace(
                go.Scatter(
                    x=cd50['breadth_ma_50_long'].index[cd50['peaks_50']],
                    y=cd50['breadth_ma_50_long'].iloc[cd50['peaks_50']].values,
                    name='Peaks 50 (Tops)',
                    mode='markers',
                    marker=dict(color='#FF0000', size=10, symbol='triangle-up'),
                ),
                row=2,
                col=1,
            )
        if len(cd50['troughs_50']) > 0:
            fig.add_trace(
                go.Scatter(
                    x=cd50['breadth_ma_50_long'].index[cd50['troughs_50']],
                    y=cd50['breadth_ma_50_long'].iloc[cd50['troughs_50']].values,
                    name='Troughs 50 (Bottoms)',
                    mode='markers',
                    marker=dict(color='#0000FF', size=10, symbol='triangle-down'),
                ),
                row=2,
                col=1,
            )
        if len(cd50['troughs_below_03_50']) > 0:
            fig.add_trace(
                go.Scatter(
                    x=cd50['below_03_50'].index[cd50['troughs_below_03_50']],
                    y=cd50['below_03_50'].iloc[cd50['troughs_below_03_50']].values,
                    name=f'Troughs 50 ({short_ma_period}MA < 0.3)',
                    mode='markers',
                    marker=dict(color='#800080', size=12, symbol='triangle-down'),
                ),
                row=2,
                col=1,
            )
        if cd50['peaks_avg_50'] > 0:
            fig.add_hline(
                y=cd50['peaks_avg_50'],
                row=2,
                col=1,
                line=dict(color='#FF0000', dash='dash', width=2),
                annotation_text=f'Avg Peaks 50 = {cd50["peaks_avg_50"]:.2f}',
                annotation_position='bottom right',
            )
        if cd50['troughs_avg_50'] > 0:
            fig.add_hline(
                y=cd50['troughs_avg_50'],
                row=2,
                col=1,
                line=dict(color='#0000FF', dash='dash', width=2),
                annotation_text=f'Avg Troughs 50 = {cd50["troughs_avg_50"]:.2f}',
                annotation_position='top right',
            )
        fig.update_yaxes(range=[0, 1], row=2, col=1, title_text='Breadth Index Percentage')

    # --- 200-day Breadth Panel (row=breadth_200_row) ---
    fig.add_trace(
        go.Scatter(
            x=breadth_ma_200.index,
            y=breadth_ma_200.values,
            name='Breadth Index (200-Day MA)',
            line=dict(color='#008000', width=2),
        ),
        row=breadth_200_row,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=breadth_ma_short.index,
            y=breadth_ma_short.values,
            name=f'Breadth Index ({short_ma_period}-Day MA)',
            line=dict(color='#FFA500', width=2),
        ),
        row=breadth_200_row,
        col=1,
    )

    # Peak markers
    if len(peaks) > 0:
        fig.add_trace(
            go.Scatter(
                x=breadth_ma_200.index[peaks],
                y=breadth_ma_200.iloc[peaks].values,
                name='Peaks (Tops)',
                mode='markers',
                marker=dict(color='#FF0000', size=10, symbol='triangle-up'),
            ),
            row=breadth_200_row,
            col=1,
        )

    # Trough markers
    if len(troughs) > 0:
        fig.add_trace(
            go.Scatter(
                x=breadth_ma_200.index[troughs],
                y=breadth_ma_200.iloc[troughs].values,
                name='Troughs (Bottoms)',
                mode='markers',
                marker=dict(color='#0000FF', size=10, symbol='triangle-down'),
            ),
            row=breadth_200_row,
            col=1,
        )

    # Troughs below 0.4 on breadth panel
    if len(troughs_below_04) > 0:
        fig.add_trace(
            go.Scatter(
                x=below_04.index[troughs_below_04],
                y=below_04.iloc[troughs_below_04].values,
                name=f'Troughs ({short_ma_period}MA < 0.4)',
                mode='markers',
                marker=dict(color='#800080', size=12, symbol='triangle-down'),
            ),
            row=breadth_200_row,
            col=1,
        )

    # --- TV mode signal markers ---
    if tv_peak_signals:
        pivot_dates = [pv[0] for pv in tv_peak_signals.values()]
        confirm_dates = list(tv_peak_signals.keys())
        # Filter to dates within the chart range
        valid_pivot = [d for d in pivot_dates if d in breadth_ma_200.index]
        valid_confirm = [d for d in confirm_dates if d in breadth_ma_200.index]

        if valid_pivot:
            fig.add_trace(
                go.Scatter(
                    x=valid_pivot,
                    y=breadth_ma_200.loc[valid_pivot].values,
                    name='TV Peak (pivot)',
                    mode='markers',
                    marker=dict(color='#FF0000', size=14, symbol='diamond'),
                ),
                row=breadth_200_row,
                col=1,
            )
            sp_valid = [d for d in valid_pivot if d in sp500_data.index]
            if sp_valid:
                fig.add_trace(
                    go.Scatter(
                        x=sp_valid,
                        y=sp500_data.loc[sp_valid].values,
                        name='TV Peak (pivot) on S&P',
                        mode='markers',
                        marker=dict(color='#FF0000', size=10, symbol='diamond'),
                    ),
                    row=1,
                    col=1,
                )
        if valid_confirm:
            fig.add_trace(
                go.Scatter(
                    x=valid_confirm,
                    y=breadth_ma_200.loc[valid_confirm].values,
                    name='TV Peak (confirm)',
                    mode='markers+text',
                    marker=dict(color='#FF0000', size=12, symbol='x'),
                    text=['\u2192 confirm'] * len(valid_confirm),
                    textposition='top right',
                    textfont=dict(size=9, color='#FF0000'),
                ),
                row=breadth_200_row,
                col=1,
            )
            sp_confirm = [d for d in valid_confirm if d in sp500_data.index]
            if sp_confirm:
                fig.add_trace(
                    go.Scatter(
                        x=sp_confirm,
                        y=sp500_data.loc[sp_confirm].values,
                        name='TV Peak (confirm) on S&P',
                        mode='markers',
                        marker=dict(color='#FF0000', size=10, symbol='x'),
                    ),
                    row=1,
                    col=1,
                )

    if tv_trough_signals:
        pivot_dates = [pv[0] for pv in tv_trough_signals.values()]
        confirm_dates = list(tv_trough_signals.keys())
        valid_pivot = [d for d in pivot_dates if d in breadth_ma_200.index]
        valid_confirm = [d for d in confirm_dates if d in breadth_ma_200.index]

        if valid_pivot:
            fig.add_trace(
                go.Scatter(
                    x=valid_pivot,
                    y=breadth_ma_200.loc[valid_pivot].values,
                    name='TV Trough (pivot)',
                    mode='markers',
                    marker=dict(color='#00CC00', size=14, symbol='diamond'),
                ),
                row=breadth_200_row,
                col=1,
            )
            sp_valid = [d for d in valid_pivot if d in sp500_data.index]
            if sp_valid:
                fig.add_trace(
                    go.Scatter(
                        x=sp_valid,
                        y=sp500_data.loc[sp_valid].values,
                        name='TV Trough (pivot) on S&P',
                        mode='markers',
                        marker=dict(color='#00CC00', size=10, symbol='diamond'),
                    ),
                    row=1,
                    col=1,
                )
        if valid_confirm:
            fig.add_trace(
                go.Scatter(
                    x=valid_confirm,
                    y=breadth_ma_200.loc[valid_confirm].values,
                    name='TV Trough (confirm)',
                    mode='markers+text',
                    marker=dict(color='#00CC00', size=12, symbol='x'),
                    text=['\u2192 confirm'] * len(valid_confirm),
                    textposition='top right',
                    textfont=dict(size=9, color='#00CC00'),
                ),
                row=breadth_200_row,
                col=1,
            )
            sp_confirm = [d for d in valid_confirm if d in sp500_data.index]
            if sp_confirm:
                fig.add_trace(
                    go.Scatter(
                        x=sp_confirm,
                        y=sp500_data.loc[sp_confirm].values,
                        name='TV Trough (confirm) on S&P',
                        mode='markers',
                        marker=dict(color='#00CC00', size=10, symbol='x'),
                    ),
                    row=1,
                    col=1,
                )

    # Average Peaks horizontal line
    fig.add_hline(
        y=peaks_avg,
        row=breadth_200_row,
        col=1,
        line=dict(color='#FF0000', dash='dash', width=2),
        annotation_text=f'Avg Peaks = {peaks_avg:.2f}',
        annotation_position='bottom right',
    )

    # Average Troughs horizontal line
    fig.add_hline(
        y=troughs_avg_below_04,
        row=breadth_200_row,
        col=1,
        line=dict(color='#0000FF', dash='dash', width=2),
        annotation_text=f'Avg Troughs = {troughs_avg_below_04:.2f}',
        annotation_position='top right',
    )

    # Y axis range for 200-day breadth panel
    fig.update_yaxes(range=[0, 1], row=breadth_200_row, col=1, title_text='Breadth Index Percentage')

    # --- Bearish backgrounds ---
    bearish_regions_200 = detect_bearish_regions(breadth_ma_200_trend, breadth_ma_short, breadth_ma_200)

    if has_50:
        # 3-panel mode: apply 200-day bearish to panel 1 and panel 3 individually
        for region_start, region_end in bearish_regions_200:
            fig.add_vrect(
                x0=region_start,
                x1=region_end,
                fillcolor='rgba(255, 210, 240, 0.35)',
                line_width=0,
                row=1,
                col=1,
            )
            fig.add_vrect(
                x0=region_start,
                x1=region_end,
                fillcolor='rgba(255, 210, 240, 0.35)',
                line_width=0,
                row=breadth_200_row,
                col=1,
            )

        # 50-day bearish background on panel 2 only
        bearish_regions_50 = detect_bearish_regions(
            chart_data_50['breadth_ma_50_trend'],
            chart_data_50['breadth_ma_50_short'],
            chart_data_50['breadth_ma_50_long'],
        )
        for region_start, region_end in bearish_regions_50:
            fig.add_vrect(
                x0=region_start,
                x1=region_end,
                fillcolor='rgba(255, 210, 240, 0.35)',
                line_width=0,
                row=2,
                col=1,
            )
    else:
        # 2-panel mode: apply to all panels as before
        for region_start, region_end in bearish_regions_200:
            fig.add_vrect(
                x0=region_start,
                x1=region_end,
                fillcolor='rgba(255, 210, 240, 0.35)',
                line_width=0,
                row='all',
                col=1,
            )

    # --- Layout ---
    # No fixed width: the chart fills its container so it fits phones (PNG export sets its own width).
    fig.update_layout(
        height=chart_height,
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='x unified',
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=-0.15,
            xanchor='center',
            x=0.5,
            font=dict(size=11),
        ),
        margin=dict(l=60, r=20, t=60, b=80),
    )

    # Grid lines
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='#E0E0E0')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='#E0E0E0')

    # Range selector on panel 1
    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=1, label='1Y', step='year', stepmode='backward'),
                dict(count=2, label='2Y', step='year', stepmode='backward'),
                dict(count=3, label='3Y', step='year', stepmode='backward'),
                dict(count=5, label='5Y', step='year', stepmode='backward'),
                dict(step='all', label='ALL'),
            ],
            bgcolor='#f0f0f0',
            activecolor='#d0d0d0',
        ),
        row=1,
        col=1,
    )

    # --- Output ---
    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    html_file = output_path / 'market_breadth.html'
    fig.write_html(
        str(html_file),
        include_plotlyjs=True,
        full_html=True,
        default_width='100%',
        post_script=MOBILE_CHART_SCRIPT.read_text(encoding='utf-8'),
        config={
            'displayModeBar': True,
            'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
            'displaylogo': False,
            'responsive': True,
        },
    )
    _add_viewport_meta(html_file)
    print(f'Interactive chart saved to {html_file}')

    # PNG output (backward compatibility)
    png_file = output_path / 'market_breadth.png'
    try:
        fig.write_image(str(png_file), width=1200, height=chart_height, scale=2)
        print(f'PNG chart saved to {png_file}')
    except Exception as e:
        print(f'PNG export skipped (kaleido not installed): {e}')

    return fig, chart_data


def get_stock_price_data(symbol, start_date, end_date, use_saved_data=False):
    """
    Get stock price data for a given symbol using FMP
    """
    # Actual start date (get data from 2 years before the specified start date)
    actual_start_date = (pd.to_datetime(start_date) - pd.DateOffset(years=2)).strftime('%Y-%m-%d')
    filename = f'{symbol}_price_data.csv'
    label = f'price cache for {symbol}'

    if use_saved_data:
        saved_data = load_offline_cache(filename)
        if saved_data is None:
            raise _offline_miss(label, start_date, end_date)
        _require_offline_coverage(
            saved_data.index,
            label,
            start_date,
            end_date,
            lookback_start=actual_start_date,
            first_available=_read_first_available(symbol),
        )
        mask = (saved_data.index >= pd.to_datetime(actual_start_date)) & (saved_data.index <= pd.to_datetime(end_date))
        return saved_data.loc[mask]

    # Fetch data from FMP
    series = fetch_price_data_fmp(symbol, actual_start_date, end_date)
    if not series.empty:
        save_stock_data(series, filename)
        _record_first_available(symbol, actual_start_date, series.index)
    return series


def export_chart_data_to_csv(chart_data, short_ma_period, filename=None):
    """Export chart data to CSV file.

    Adds backward-compatible coverage columns (``Eligible_Count_200``, ``Missing_Count_200``,
    ``Above_Count_200``, ``Coverage_200``; plus ``*_50`` equivalents when 50-day data is present)
    when ``chart_data`` carries a ``coverage_200`` / ``coverage_50`` frame. New columns are
    appended after the existing ones, so consumers reading by name are unaffected. Migrating
    note: ``Breadth_Index_Raw`` now normalizes by MA-eligible stocks (see ``calculate_above_ma``),
    so non-computable days report NaN instead of a spurious 0.
    """
    if filename is None:
        current_date = datetime.now().strftime('%Y%m%d')
        filename = f'market_breadth_data_{current_date}_ma{short_ma_period}.csv'

    csv_path = reports_dir / filename

    # Create main DataFrame with time series data
    df = pd.DataFrame(index=chart_data['breadth_index_200'].index)
    df['Date'] = df.index
    df['S&P500_Price'] = chart_data['sp500_data']
    df['Breadth_Index_Raw'] = chart_data['breadth_index_200']
    df['Breadth_Index_200MA'] = chart_data['breadth_ma_200']
    df[f'Breadth_Index_{short_ma_period}MA'] = chart_data['breadth_ma_short']
    df['Breadth_200MA_Trend'] = chart_data['breadth_ma_200_trend']

    # Add peak and trough markers
    df['Is_Peak'] = False
    df['Is_Trough'] = False
    df[f'Is_Trough_{short_ma_period}MA_Below_04'] = False

    if len(chart_data['peaks']) > 0:
        df.iloc[chart_data['peaks'], df.columns.get_loc('Is_Peak')] = True

    if len(chart_data['troughs']) > 0:
        df.iloc[chart_data['troughs'], df.columns.get_loc('Is_Trough')] = True

    if len(chart_data['troughs_below_04']) > 0:
        below_04_indices = chart_data['below_04'].index
        for trough_idx in chart_data['troughs_below_04']:
            trough_date = below_04_indices[trough_idx]
            if trough_date in df.index:
                df.loc[trough_date, f'Is_Trough_{short_ma_period}MA_Below_04'] = True

    # Add bearish signal indicator
    df['Bearish_Signal'] = (chart_data['breadth_ma_200_trend'] == -1) & (
        chart_data['breadth_ma_short'] < chart_data['breadth_ma_200']
    )

    # Reorder columns
    column_order = [
        'Date',
        'S&P500_Price',
        'Breadth_Index_Raw',
        'Breadth_Index_200MA',
        f'Breadth_Index_{short_ma_period}MA',
        'Breadth_200MA_Trend',
        'Bearish_Signal',
        'Is_Peak',
        'Is_Trough',
        f'Is_Trough_{short_ma_period}MA_Below_04',
    ]

    # Add 50-day columns if chart_data_50 is present
    chart_data_50 = chart_data.get('chart_data_50')
    if chart_data_50 is not None:
        df['Breadth_50_Index_Raw'] = chart_data_50['breadth_index_50']
        df['Breadth_50_Index_50MA'] = chart_data_50['breadth_ma_50_long']
        df[f'Breadth_50_Index_{short_ma_period}MA'] = chart_data_50['breadth_ma_50_short']
        df['Breadth_50_MA_Trend'] = chart_data_50['breadth_ma_50_trend']
        df['Bearish_Signal_50'] = (chart_data_50['breadth_ma_50_trend'] == -1) & (
            chart_data_50['breadth_ma_50_short'] < chart_data_50['breadth_ma_50_long']
        )
        df['Is_Peak_50'] = False
        df['Is_Trough_50'] = False
        if len(chart_data_50['peaks_50']) > 0:
            df.iloc[chart_data_50['peaks_50'], df.columns.get_loc('Is_Peak_50')] = True
        if len(chart_data_50['troughs_50']) > 0:
            df.iloc[chart_data_50['troughs_50'], df.columns.get_loc('Is_Trough_50')] = True

        column_order += [
            'Breadth_50_Index_Raw',
            'Breadth_50_Index_50MA',
            f'Breadth_50_Index_{short_ma_period}MA',
            'Breadth_50_MA_Trend',
            'Bearish_Signal_50',
            'Is_Peak_50',
            'Is_Trough_50',
        ]

    # Keep the coverage columns after the original series and markers (including any
    # 50-day columns), so the pre-existing column order and position are preserved and the
    # new columns are purely additive (backward compatibility).
    coverage_200 = chart_data.get('coverage_200')
    if coverage_200 is not None:
        df['Eligible_Count_200'] = coverage_200['eligible_count']
        df['Missing_Count_200'] = coverage_200['missing_count']
        df['Above_Count_200'] = coverage_200['above_count']
        df['Coverage_200'] = coverage_200['coverage']
        column_order += [
            'Eligible_Count_200',
            'Missing_Count_200',
            'Above_Count_200',
            'Coverage_200',
        ]

    coverage_50 = chart_data.get('coverage_50')
    if coverage_50 is not None:
        df['Eligible_Count_50'] = coverage_50['eligible_count']
        df['Missing_Count_50'] = coverage_50['missing_count']
        df['Above_Count_50'] = coverage_50['above_count']
        df['Coverage_50'] = coverage_50['coverage']
        column_order += [
            'Eligible_Count_50',
            'Missing_Count_50',
            'Above_Count_50',
            'Coverage_50',
        ]

    # Import here because backtest.__init__ also imports the market data functions.
    from backtest.pivot_detection import confirmed_pivots

    # Append after coverage so every previously published field keeps its position.
    # The older Is_* markers remain retrospective. A confirmation is not a fill.
    peaks, long_lows, short_lows = confirmed_pivots(
        chart_data['breadth_index_200'], chart_data['breadth_ma_200'], chart_data['breadth_ma_short']
    )
    df = df[column_order]
    df['TV_Peak_Confirmed'] = df.index.isin(list(peaks))
    df['TV_Long_Trough_Confirmed'] = df.index.isin(list(long_lows))
    df['TV_Short_Trough_Confirmed'] = df.index.isin(list(short_lows))

    # Save to CSV (date-stamped)
    df.to_csv(csv_path, index=False)
    print(f'Chart data exported to {csv_path}')

    # Save stable-name CSV for programmatic access (e.g., LLM consumption)
    stable_csv_path = reports_dir / 'market_breadth_data.csv'
    df.to_csv(stable_csv_path, index=False)
    print(f'Stable CSV exported to {stable_csv_path}')

    # Create summary data
    summary_metrics = [
        'Average Peaks (200MA)',
        f'Average Troughs ({short_ma_period}MA < 0.4)',
        'Total Peaks Count',
        'Total Troughs Count',
        f'Total Troughs ({short_ma_period}MA < 0.4) Count',
        'Analysis Period Start',
        'Analysis Period End',
        'Total Trading Days',
    ]
    summary_values = [
        f'{chart_data["peaks_avg"]:.3f}',
        f'{chart_data["troughs_avg_below_04"]:.3f}',
        len(chart_data['peaks']),
        len(chart_data['troughs']),
        len(chart_data['troughs_below_04']),
        chart_data['breadth_index_200'].index.min().strftime('%Y-%m-%d'),
        chart_data['breadth_index_200'].index.max().strftime('%Y-%m-%d'),
        len(chart_data['breadth_index_200']),
    ]

    if chart_data_50 is not None:
        peaks_avg_50_val = f'{chart_data_50["peaks_avg_50"]:.3f}' if chart_data_50['peaks_avg_50'] > 0 else 'N/A'
        troughs_avg_50_val = f'{chart_data_50["troughs_avg_50"]:.3f}' if chart_data_50['troughs_avg_50'] > 0 else 'N/A'
        summary_metrics += [
            'Average Peaks (50MA)',
            'Average Troughs 50 (< 0.3)',
            'Total Peaks 50 Count',
            'Total Troughs 50 Count',
        ]
        summary_values += [
            peaks_avg_50_val,
            troughs_avg_50_val,
            len(chart_data_50['peaks_50']),
            len(chart_data_50['troughs_50']),
        ]

    summary_data = {'Metric': summary_metrics, 'Value': summary_values}
    summary_df = pd.DataFrame(summary_data)
    summary_filename = f'market_breadth_summary_{datetime.now().strftime("%Y%m%d")}_ma{short_ma_period}.csv'
    summary_path = reports_dir / summary_filename
    summary_df.to_csv(summary_path, index=False)
    print(f'Summary data exported to {summary_path}')

    # Save stable-name summary CSV
    stable_summary_path = reports_dir / 'market_breadth_summary.csv'
    summary_df.to_csv(stable_summary_path, index=False)
    print(f'Stable summary exported to {stable_summary_path}')

    return csv_path, summary_path


def main():
    parser = argparse.ArgumentParser(description='Market Breadth Analysis')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--start_date', type=str, help='Start date (YYYY-MM-DD format)')
    parser.add_argument(
        '--end_date',
        type=str,
        help='Authoritative end date (YYYY-MM-DD); default: latest observed completed XNYS session',
    )
    parser.add_argument(
        '--short_ma',
        type=int,
        default=8,
        choices=[5, 8, 10, 20],
        help='Short-term moving average period (5, 8, 10, or 20)',
    )
    parser.add_argument(
        '--use_saved_data',
        action='store_true',
        help='Strict offline mode: use only cached CSV data, never call FMP API. '
        'Fails with a clear error if cache is missing or insufficient.',
    )
    parser.add_argument('--no_export_csv', action='store_true', help='Skip CSV data export')
    parser.add_argument(
        '--data-arrival-grace-minutes',
        type=float,
        default=30,
        help='Delivery grace after session close for expected freshness (default: 30 minutes)',
    )
    parser.add_argument(
        '--include_50ma',
        action='store_true',
        help='Include 50-day MA breadth analysis (adds a third panel)',
    )
    parser.add_argument(
        '--min_coverage',
        type=float,
        default=DEFAULT_MIN_COVERAGE,
        help='Minimum fraction of constituents that must be MA-eligible at the latest date '
        'to publish the breadth observation (default: 0.9)',
    )

    # Set up command line arguments
    args = parser.parse_args()

    if not 0 < args.min_coverage <= 1:
        raise ValueError(f'--min_coverage must be in (0, 1], got {args.min_coverage}')

    if args.debug:
        print('Debug mode enabled')
        print(f'Current working directory: {os.getcwd()}')
        print('Environment variables:')
        print(f'FMP_API_KEY set: {"FMP_API_KEY" in os.environ}')
        print('Available directories:')
        print(f'reports/ exists: {os.path.exists("reports")}')
        print(f'data/ exists: {os.path.exists("data")}')

    # Validate grace even with an explicit end date, without provider/cache lookups.
    if not math.isfinite(args.data_arrival_grace_minutes) or args.data_arrival_grace_minutes < 0:
        parser.error('--data-arrival-grace-minutes must be finite and nonnegative')

    # Set start date
    if args.start_date:
        start_date = args.start_date
    else:
        # Default is 10 years ago from today
        start_date = (datetime.today() - timedelta(days=3650)).strftime('%Y-%m-%d')

    # Set end date
    if args.end_date:
        resolution = explicit_resolution(args.end_date)
    else:
        resolution = resolve_market_end_date(args.use_saved_data, grace_minutes=args.data_arrival_grace_minutes)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / 'market_date_resolution.json').write_text(json.dumps(asdict(resolution), indent=2) + '\n')
    if not args.end_date and resolution.confidence != 'observed':
        raise ValueError(f'Unverified default market date: {resolution.reason}; see market_date_resolution.json')
    end_date = resolution.selected_date

    print(f'\nInitial start date: {start_date}')
    print(f'Initial end date: {end_date}')

    # Convert dates to datetime for comparison
    start_date_dt = pd.to_datetime(start_date)
    end_date_dt = pd.to_datetime(end_date)

    # Ensure end_date is not before start_date
    if end_date_dt < start_date_dt:
        raise ValueError(f'End date {end_date} is before start date {start_date}')

    print(f'Final analysis period: {start_date} to {end_date}')
    print(f'Short-term moving average period: {args.short_ma} days')

    try:
        # Get S&P500 list from FMP API
        ticker_list = get_sp500_tickers_from_fmp(use_saved_data=args.use_saved_data)

        if ticker_list:
            # Get S&P 500 price data
            sp500_data = get_sp500_price_data(start_date, end_date, args.use_saved_data)

            if sp500_data.empty:
                raise ValueError('Failed to retrieve S&P500 price data')

            # Get and process data
            stock_data = get_multiple_stock_data(ticker_list, start_date, end_date, args.use_saved_data)

            if stock_data.empty:
                raise ValueError('Failed to retrieve stock data')

            # Reconcile the returned/cached frame against the expected ticker identities before
            # calculating either MA, so a missing current constituent becomes an all-NaN column
            # (counted against coverage) and any obsolete cached column not in the current ticker
            # list is excluded from both the breadth calculation and the coverage denominator.
            # This keeps the breadth universe, the coverage universe, and len(ticker_universe)
            # consistent even when the cache lags the latest S&P 500 constituent list.
            ticker_universe = list(dict.fromkeys(ticker_list))
            stock_data = stock_data.reindex(columns=ticker_universe)
            if stock_data.empty:
                raise ValueError('Failed to retrieve stock data')

            # Drop rows that are not index sessions BEFORE the rolling MAs. FMP occasionally returns
            # a stray non-session bar (e.g. Sunday 2026-12-06) for a few tickers; the resulting
            # mostly-NaN row would make every other ticker MA-ineligible for a full window.
            is_session = stock_data.index.isin(sp500_data.index)
            if not is_session.any():
                raise ValueError('No common dates found between breadth data and S&P500 data')
            if not is_session.all():
                dropped = [day.date().isoformat() for day in stock_data.index[~is_session]]
                print(f'Warning: dropped {len(dropped)} stock row(s) absent from the index sessions: {dropped[-10:]}')
                stock_data = stock_data.loc[is_session]

            # Calculate 200-day moving average
            above_ma_200 = calculate_above_ma(stock_data, window=200)

            if above_ma_200.empty:
                raise ValueError('Failed to calculate moving averages')

            # Ensure both datasets have the same date range
            common_dates = above_ma_200.index.intersection(sp500_data.index)
            if len(common_dates) == 0:
                raise ValueError('No common dates found between breadth data and S&P500 data')

            # Align both datasets to common dates
            above_ma_200 = above_ma_200.loc[common_dates]
            sp500_data = sp500_data.loc[common_dates]

            # Print data shapes for debugging
            print('\nData shapes after alignment:')
            print(f'above_ma_200 shape: {above_ma_200.shape}')
            print(f'sp500_data shape: {sp500_data.shape}')
            print(f'Number of common dates: {len(common_dates)}')

            # Calculate 50-day MA breadth if requested
            above_ma_50 = None
            if args.include_50ma:
                above_ma_50 = calculate_above_ma(stock_data, window=50)
                above_ma_50 = above_ma_50.loc[common_dates]

            # Issue #7: enforce publication-quality coverage thresholds BEFORE plotting so a
            # below-threshold run produces no chart/CSV artifacts (nothing gets published).
            # The required market date is derived from the resolved end_date (the latest
            # completed index session), NOT from the stock/index date intersection. If every
            # constituent misses that session, the intersection excludes it, but the coverage
            # gate must still test it — otherwise a below-threshold run silently falls back to
            # the previous session and publishes stale data.
            market_date = end_date_dt
            # Ensure the coverage frame includes the required market date even when no
            # constituent has data for it (all-NaN row → 0% coverage → gate blocks).
            required_index = above_ma_200.index.union(pd.DatetimeIndex([market_date]))
            coverage_frame_200 = above_ma_200.reindex(required_index)
            coverage_200 = compute_breadth_coverage(coverage_frame_200, constituent_count=len(ticker_universe))
            enforce_coverage_threshold(coverage_200, args.min_coverage, '200-day breadth', market_date)
            if above_ma_50 is not None:
                coverage_frame_50 = above_ma_50.reindex(required_index)
                coverage_50 = compute_breadth_coverage(coverage_frame_50, constituent_count=len(ticker_universe))
                enforce_coverage_threshold(coverage_50, args.min_coverage, '50-day breadth', market_date)

            # Visualize Breadth Index and S&P 500 price with specified date range
            _fig, chart_data = plot_breadth_and_sp500_with_peaks(
                above_ma_200,
                sp500_data,
                args.short_ma,
                start_date,
                end_date,
                above_ma_50=above_ma_50,
            )

            # Attach coverage to chart_data AFTER the plot call so the key-set contract of
            # extract_chart_data* stays intact, aligned to the published index.
            plotted_index = chart_data['breadth_index_200'].index
            chart_data['coverage_200'] = coverage_200.reindex(plotted_index)
            if above_ma_50 is not None:
                chart_data['coverage_50'] = coverage_50.reindex(plotted_index)

            # Export CSV data for LLM/programmatic consumption (default: enabled)
            if not args.no_export_csv:
                export_chart_data_to_csv(chart_data, args.short_ma)
        else:
            print('Error: Ticker list could not be retrieved.')
    except CoverageThresholdError:
        # Issue #7: below-threshold coverage must fail publication with a non-zero exit code,
        # NOT be swallowed as a generic data-fetch error (which returns exit 0).
        raise
    except ValueError as e:
        # A failed --use_saved_data run must not look successful (issue #14).
        if args.use_saved_data:
            raise
        print(f'Error: {e}')
        print('Use --use_saved_data option to use previously saved data.')


if __name__ == '__main__':
    main()

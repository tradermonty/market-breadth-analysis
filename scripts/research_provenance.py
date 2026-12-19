"""Run a deterministic, offline SPY breadth sensitivity study on a single long-history snapshot."""

import argparse
import hashlib
import io
import json
import platform
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from market_breadth import DEFAULT_MIN_COVERAGE, calculate_above_ma
from scripts.prepare_long_history import reconstruct_membership

THRESHOLDS = (0.4, 0.5, 0.6)
ROOT = Path(__file__).resolve().parents[1]


def _date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError('expected YYYY-MM-DD')
    return value


def _adjusted(frame):
    prices = frame['adjClose'].astype(float)
    prices.index = pd.to_datetime(frame['date'], format='%Y-%m-%d')
    if prices.empty or prices.index.has_duplicates or prices.index.hasnans:
        raise ValueError('missing or duplicate dates')
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError('expected finite positive adjClose')
    return prices.sort_index()


def _membership(read, args, calendar):
    snapshot = json.loads(read('current_constituents.json'))
    current = {row['symbol'] for row in snapshot}
    if not current or len(current) != len(snapshot) or any(not s or s != s.strip() for s in current):
        raise ValueError('empty or ambiguous current membership')
    changes = []
    symbols = set(current)
    if args.mode == 'historical_reconstructed':
        for row in json.loads(read('historical_constituents.json')):
            day = _date(row['date'])
            if day <= str(calendar[0].date()) or day > args.as_of:
                continue
            added = (row.get('symbol') or '').strip()
            removed = (row.get('removedTicker') or '').strip()
            if not (added or removed):
                raise ValueError('membership event has no symbols')
            symbols.update(s for s in (added, removed) if s)
            changes.append({'date': day, 'symbol': added, 'removedTicker': removed})
        if not changes:
            raise ValueError('no historical membership events in snapshot')
    active = reconstruct_membership(current, changes, args.as_of, calendar, sorted(symbols), strict=True)
    return sorted(current), changes, active


def _period(spy, signal, cost_bps):
    """Positions at each close earn the following interval. Both portfolios start and finish flat."""
    if len(spy) < 2:
        raise ValueError('each period needs at least two sessions')
    growth = spy.to_numpy()[1:] / spy.to_numpy()[:-1]
    fee = 1 - cost_bps / 10000
    returns = {'SPY': float(spy.iloc[-1] / spy.iloc[0] * fee**2 - 1)}
    for threshold in THRESHOLDS:
        held = signal.loc[spy.index[:-1]].to_numpy() >= threshold
        trades = int(np.count_nonzero(np.diff(held, prepend=False, append=False)))
        returns[str(threshold)] = float(growth[held].prod() * fee**trades - 1)
    return {'start': str(spy.index[0].date()), 'end': str(spy.index[-1].date()), 'returns': returns}


def study(args):
    if not re.fullmatch('[0-9a-f]{40}', args.revision):
        raise ValueError('provide the full source revision')
    if not 0 < args.min_coverage <= 1 or not 0 <= args.cost_bps < 10000 or args.window < 2:
        raise ValueError('invalid coverage, cost or window')
    if not '1990-01-01' <= args.start < args.oos_start < args.as_of:
        raise ValueError('invalid study dates')
    hashes = {}

    def read(name):
        data = (args.directory / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data

    if (args.directory / 'metadata_manifest.json').exists():
        if json.loads(read('metadata_manifest.json'))['end'] != args.as_of:
            raise ValueError('metadata cutoff differs from as-of date')
    spy = _adjusted(pd.DataFrame(json.loads(read('spy_legacy.json'))['historical']))
    if str(spy.index[-1].date()) != args.as_of or args.start not in spy.index or args.oos_start not in spy.index:
        raise ValueError('require SPY at all boundaries and a snapshot ending on the as-of date')
    first = spy.index.get_loc(pd.Timestamp(args.start))
    if first < args.window:
        raise ValueError('insufficient sessions before start for MA and signal lag')
    calendar = spy.index[first - args.window :]
    current, changes, active = _membership(read, args, calendar)

    frames = {}
    availability = {}
    for row in json.loads(read('acquisition_manifest.json')):
        symbol = row['symbol']
        if symbol not in active.columns:
            continue
        if symbol in availability:
            raise ValueError('duplicate acquisition entry')
        availability[symbol] = None
        if row.get('usable') is not True:
            continue
        name = 'prices/' + quote(symbol, safe='') + '.csv.gz'
        data = read(name)
        if 'cache_sha256' in row and row['cache_sha256'] != hashes[name]:
            raise ValueError(f'cache hash mismatch for {symbol}')
        prices = _adjusted(pd.read_csv(io.BytesIO(data), compression='gzip'))
        if prices.index[-1] > spy.index[-1]:
            raise ValueError('price beyond as-of date')
        frames[symbol] = prices
        availability[symbol] = {'first': str(prices.index[0].date()), 'last': str(prices.index[-1].date())}

    # Keep even members missing from the acquisition manifest in the coverage denominator.
    prices = pd.DataFrame(frames, index=calendar).reindex(columns=active.columns)
    above = calculate_above_ma(prices, window=args.window).where(active).iloc[args.window - 1 :]
    members = active.sum(axis=1).loc[above.index]
    eligible = above.count(axis=1)
    coverage = eligible / members
    if (members == 0).any() or (coverage < args.min_coverage).any():
        raise ValueError('membership or MA coverage below threshold')
    breadth = above.mean(axis=1)
    observations = {
        str(day.date()): {
            'members': int(members.at[day]),
            'eligible': int(eligible.at[day]),
            'coverage': float(coverage.at[day]),
            'breadth': float(breadth.at[day]),
        }
        for day in above.index
    }
    source_files = ('scripts/research_provenance.py', 'scripts/prepare_long_history.py', 'market_breadth.py', 'uv.lock')
    limits = [
        'SPY sessions supplied by the snapshot. Vendor revisions and completeness are unverified.',
        'No external historical membership or delisting validation.',
    ]
    if args.mode == 'current_eligible':
        limits.append('Current cohort reused historically: survivorship bias.')
    else:
        limits.append('Reverse reconstruction from effective dates. Original announcement vintages are unavailable.')
    signal = breadth.shift(1)
    sample = spy.loc[args.start :]
    split = sample.index.get_loc(pd.Timestamp(args.oos_start))
    return {
        'schema': 1,
        'mode': args.mode,
        'as_of': args.as_of,
        'source': {
            'revision': args.revision,
            'sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files},
            'python': platform.python_version(),
            'pandas': pd.__version__,
            'numpy': np.__version__,
        },
        'price_policy': 'adjClose only, no raw close fallback or imputation',
        'current_members': current,
        'changes': changes,
        'prices': {symbol: availability.get(symbol) for symbol in active.columns},
        'input_sha256': hashes,
        'parameters': {
            'window': args.window,
            'min_coverage': args.min_coverage,
            'one_way_cost_bps': args.cost_bps,
            'benchmark': 'SPY buy and hold',
            'execution': 'breadth >= threshold at close, trade next close, zero cash yield, liquidate at period end',
            'baseline': 0.5,
            'thresholds': THRESHOLDS,
        },
        'periods': {
            'IS': _period(sample.iloc[:split], signal, args.cost_bps),
            'OOS': _period(sample.iloc[split:], signal, args.cost_bps),
        },
        'observations': observations,
        'point_in_time_validated': False,
        'limitations': limits,
        'adoption': 'research_only',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--mode', choices=['current_eligible', 'historical_reconstructed'], required=True)
    parser.add_argument('--revision', required=True, help='Full commit SHA of this checkout')
    parser.add_argument('--as-of', required=True, type=_date, help='Membership snapshot and last SPY session')
    parser.add_argument('--start', required=True, type=_date, help='First IS session')
    parser.add_argument('--oos-start', required=True, type=_date, help='First OOS session')
    parser.add_argument('--window', type=int, default=200)
    parser.add_argument('--cost-bps', type=float, default=5.0)
    parser.add_argument('--min-coverage', type=float, default=DEFAULT_MIN_COVERAGE)
    parser.add_argument('--output', type=Path, required=True, help='New JSON report path')
    args = parser.parse_args(argv)
    result = study(args)
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')


if __name__ == '__main__':
    main()

"""Exercise the public CLI help and keep the two quick starts aligned."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [ROOT / name for name in ('README.md', 'README-ja.md')]


@pytest.mark.parametrize(
    ('script', 'expected'),
    [
        ('market_breadth.py', ['--include_50ma', '--min_coverage', '--short_ma']),
        ('backtest/backtest.py', ['--no-tv_mode', '--enable_weekly_trailing', '--vol_atr_period']),
        ('trade/run_market_breadth_trade.py', ['--testmode', '--reconcile_only', '0.05%', '0.01%', '8%']),
        ('trigger_market_breadth.py', ['--fetch-only', '--trigger-only', '--max-age']),
    ],
)
def test_readme_help_commands(tmp_path, script, expected):
    # No order handling, workflow dispatch, cache access or live data required.
    result = subprocess.run(
        [sys.executable, str(ROOT / script), '--help'],
        cwd=tmp_path,
        env=dict(os.environ, PYTHON_DOTENV_DISABLED='1', MPLBACKEND='Agg'),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    for item in expected:
        assert item in result.stdout
    assert 'auto-disables tv_mode' not in ' '.join(result.stdout.split())
    for guide in GUIDES:
        assert f'python {script} --help' in guide.read_text(encoding='utf-8')


def test_bilingual_cli_examples_and_fields():
    en, ja = (path.read_text(encoding='utf-8') for path in GUIDES)
    for pattern in (r'^python .*$', r'--[a-z][a-z_\-0-9]*'):
        assert sorted(re.findall(pattern, en, re.MULTILINE)) == sorted(re.findall(pattern, ja, re.MULTILINE))
    for guide in (en, ja):
        for key in (
            'sp500_all_stocks.csv',
            'sp500_price_data.csv',
            '{SYMBOL}_ohlc_data.csv',
            'market_breadth_data.csv',
            'market_breadth_summary.csv',
            'Metric,Value',
            'Breadth_Index_Raw',
            'Coverage_200',
            'Is_Peak',
            'Is_Trough',
            'TV_Peak_Confirmed',
            'TV_Long_Trough_Confirmed',
            'TV_Short_Trough_Confirmed',
            'pnl_dollar',
            'trade/recovery_runbook.md',
        ):
            assert key in guide

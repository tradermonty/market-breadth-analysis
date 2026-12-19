"""Small offline snapshot with a delisting, a replacement and a re-entry."""

import hashlib
import json

import pandas as pd
import pytest

from scripts.research_provenance import main


@pytest.fixture
def snapshot(tmp_path):
    dates = pd.bdate_range('2024-01-02', '2024-01-11').strftime('%Y-%m-%d').tolist()
    spy = [{'date': day, 'adjClose': 100 + i} for i, day in enumerate(dates)]
    changes = [
        {'date': '2024-01-05', 'symbol': 'NEW', 'removedTicker': 'OLD', 'reason': 'delisted'},
        {'date': '2024-01-09', 'removedTicker': 'A'},
        {'date': '2024-01-10', 'symbol': 'A'},
    ]
    manifest = []
    (tmp_path / 'prices').mkdir()
    for symbol in ['A', 'NEW', 'OLD']:
        history = dates[:3] if symbol == 'OLD' else dates
        slope = -1 if symbol == 'OLD' else 1
        values = [100 + slope * i for i in range(len(history))]
        path = tmp_path / 'prices' / f'{symbol}.csv.gz'
        pd.DataFrame({'date': history, 'adjClose': values, 'close': 100}).to_csv(path, index=False)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.append({'symbol': symbol, 'usable': True, 'cache_sha256': checksum})
    for name, data in {
        'acquisition_manifest': manifest,
        'current_constituents': [{'symbol': 'A'}, {'symbol': 'NEW'}],
        'historical_constituents': changes,
        'spy_legacy': {'historical': spy},
    }.items():
        (tmp_path / f'{name}.json').write_text(json.dumps(data))
    return [
        '--directory',
        str(tmp_path),
        '--revision',
        'a' * 40,
        '--as-of',
        dates[-1],
        '--start',
        dates[2],
        '--oos-start',
        dates[5],
        '--window',
        '2',
        '--mode',
        'historical_reconstructed',
    ]


def test_effective_membership_and_reproducible_report(snapshot, tmp_path):
    first = tmp_path / 'first.json'
    second = tmp_path / 'second.json'
    main([*snapshot, '--output', str(first)])
    main([*snapshot, '--output', str(second)])
    assert first.read_bytes() == second.read_bytes()
    result = json.loads(first.read_text())
    assert result['point_in_time_validated'] is False
    assert result['mode'] == 'historical_reconstructed'
    assert result['source']['revision'] == 'a' * 40
    assert result['current_members'] == ['A', 'NEW']
    assert result['input_sha256']['prices/OLD.csv.gz']
    assert result['prices']['OLD']['last'] == '2024-01-04'
    days = result['observations']
    assert days['2024-01-04']['breadth'] == 0.5
    assert days['2024-01-05']['breadth'] == 1.0
    assert days['2024-01-09']['members'] == 1
    assert days['2024-01-10']['members'] == 2
    assert result['adoption'] == 'research_only'
    ins = result['periods']['IS']
    assert ins['end'] == '2024-01-08'
    assert result['periods']['OOS']['start'] == '2024-01-09'
    # Signal at the Jan 5 close cannot capture the move to Jan 8.
    assert ins['returns']['0.6'] == 0
    expected = 104 / 102 * (1 - 0.0005) ** 2 - 1
    assert ins['returns']['0.5'] == pytest.approx(expected)
    assert ins['returns']['SPY'] == pytest.approx(expected)


def test_no_silent_fallback_or_pit_claim(snapshot, tmp_path):
    (tmp_path / 'historical_constituents.json').unlink()
    output = tmp_path / 'out.json'
    with pytest.raises(FileNotFoundError):
        main([*snapshot, '--output', str(output)])
    snapshot[-1] = 'current_eligible'
    main([*snapshot, '--output', str(output)])
    result = json.loads(output.read_text())
    assert result['mode'] == 'current_eligible'
    assert result['point_in_time_validated'] is False
    assert 'survivorship' in str(result['limitations'])
    assert result['observations']['2024-01-04']['breadth'] == 1.0


def test_missing_delisted_member_stays_in_coverage(snapshot, tmp_path):
    path = tmp_path / 'acquisition_manifest.json'
    manifest = json.loads(path.read_text())
    manifest[-1]['usable'] = False
    path.write_text(json.dumps(manifest))
    output = tmp_path / 'study.json'
    with pytest.raises(ValueError, match='coverage'):
        main([*snapshot, '--output', str(output)])
    assert not output.exists()
    main([*snapshot, '--min-coverage', '0.5', '--output', str(output)])
    result = json.loads(output.read_text())
    assert result['observations']['2024-01-04']['coverage'] == 0.5
    assert result['observations']['2024-01-05']['coverage'] == 1.0


def test_changed_cache_hash_rejected(snapshot, tmp_path):
    path = tmp_path / 'prices' / 'NEW.csv.gz'
    path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='hash'):
        main([*snapshot, '--output', str(tmp_path / 'out.json')])


def test_contradictory_membership_rejected(snapshot, tmp_path):
    path = tmp_path / 'historical_constituents.json'
    path.write_text(json.dumps([{'date': '2024-01-05', 'symbol': 'ABSENT'}]))
    with pytest.raises(ValueError, match='inconsistent'):
        main([*snapshot, '--output', str(tmp_path / 'out.json')])

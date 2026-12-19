# Reproducible membership research

The daily producer applies a current-constituent list to historical prices. It
has survivorship bias. Changing the list or revising historical prices can
change prior observations. This offline experiment uses the same per-stock
SMA and eligible-stock denominator. It leaves the producer, published feed,
dated episode studies and trader unchanged.

## Evidence and data availability

The repository includes synthetic tests. It does not include a licensed,
complete point-in-time index history or verified delisted-stock prices.
The [long-history study](downtrend-forecast-methodology.md) documents 988
usable histories among 1,259 candidates and 43 reverse-history inconsistencies
in the November 24, 2026 snapshot. Raw caches are private. Even a successful
reconstruction has unknown announcement vintages and can contain vendor
revisions. Every result sets `point_in_time_validated` to false and records
`research_only` as the adoption decision.

Run the API-free fixture from the repository root using the
[locked test environment](dependencies.md).

```bash
python -m pytest -q tests/test_research_provenance.py tests/test_long_history_preparation.py
```

The fixture uses a two-session SMA to make the dates easy to audit. OLD is
below its SMA and NEW is above. Only OLD belongs on January 4. The January 5
replacement after delisting changes breadth from 0.5 to 1.0. The January 9
removal and January 10 re-entry of A change the membership count from two to
one and back. The tests also compare two reports byte-for-byte, exercise the
fee and lag model, and reject stale cache hashes and inconsistent events.

## Snapshot contract

Use one immutable directory for one as-of session. Keep inputs and resulting
reports private. These files follow the long-history cache format.

| File | Required contents |
| --- | --- |
| `current_constituents.json` | Unique objects with `symbol`, the complete closing membership on the as-of date. |
| `historical_constituents.json` | Required in `historical_reconstructed`. Each object has an effective `date` (YYYY-MM-DD), an incoming `symbol`, an outgoing `removedTicker`, or both. |
| `spy_legacy.json` | `historical` array of `date` and `adjClose` rows through the as-of session. SPY supplies the calendar. Verify its completeness separately. |
| `acquisition_manifest.json` | Array of per-symbol `symbol`, boolean `usable` and optional `cache_sha256`. Missing or unusable members still count against coverage. |
| `prices/{symbol}.csv.gz` | URL-escaped symbol. One `date,adjClose` row per available session for each usable name. Absent sessions remain missing. Stock and SPY prices must be finite, positive adjusted closes. |
| `metadata_manifest.json` | If present, its `end` must match the as-of date. |

Use consistent identifiers across all files and resolve ticker reuse upstream.
In `current_eligible` mode, the snapshot applies to every session. In
`historical_reconstructed` mode, reverse changes strictly after each session,
starting from the current set. A replacement effective on day D includes the
incoming stock on D and excludes the outgoing stock on D. Represent a delisting
as removal on the first session out of the index. Never invent a delisting
price or infer a removal from missing data. The study trades only SPY.
An empty in-range history or a transition inconsistent with the reverse state
stops the reconstruction. Do not substitute current members for missing history.

Price history before admission can warm the SMA. Only active members with a
complete trailing window contribute to breadth, including stocks at or below
the SMA in its denominator. Coverage is eligible divided by all active members.
The default 90% minimum applies to every measured date and the prior signal
session. The strict reconstruction can reject incomplete legacy snapshots.

## Protocol and artifacts

Freeze the split, modes and costs before inspecting OOS results. Example for a
compatible private cache ending November 24, 2026, with at least 200 SPY
sessions before the IS start and a clean checkout of the studied revision.

```bash
for mode in current_eligible historical_reconstructed; do
  python -m scripts.research_provenance \
    --directory data/long_history_20261124 --mode "$mode" \
    --revision "$(git rev-parse HEAD)" --as-of 2026-11-24 \
    --start 2015-01-02 --oos-start 2021-01-04 \
    --window 200 --min-coverage 0.90 --cost-bps 5 \
    --output "data/study-$mode.json"
done
```

IS runs through the last SPY date before the OOS start. OOS runs through the
as-of close. Both segments start in cash and liquidate at the final close.
There is no position across the boundary. Prior data warm the indicators.
A breadth fraction of at least 0.50 at close triggers full SPY exposure at
the next close. Lower readings trigger cash at the next close. The first
return earned is the interval after execution. Cash yields zero. Each change
of exposure multiplies capital by 1 minus the one-way cost fraction, including
entry and liquidation. The buy-and-hold SPY benchmark pays both costs. The
0.40 and 0.60 thresholds are sensitivity checks with identical assumptions.
Reported returns are cumulative fractions. This baseline does not simulate
the main backtest's pivot strategy, taxes, intraday stops or broker fills.

The JSON report is also the manifest. Preserve its exact input bytes, the
specified checkout and the locked environment. It records the operator-supplied
revision, actual code and lock hashes, runtime versions, input hashes, dates,
current set, effective changes, price availability, methodology, daily
observations and IS/OOS results. Re-run with a fresh output path and compare
with `cmp`. Re-fetching prices may change the input hashes. Neither the
repository nor this experiment certifies figures from old design documents.
Independently managed RSP and SCHD/SCHG projects own their own code, data,
costs, validation and adoption decisions.

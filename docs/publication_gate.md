# Validated daily publication (Issue #9)

`python scripts/publish_market_breadth.py --output-dir /absolute/new/run-directory`
creates a fresh artifact directory, runs the analysis in a captured subprocess, and exits
zero only after validating fresh chart HTML, both stable CSVs and market-date provenance.
PNG is optional. Existing output directories are refused without modification.
`validation.json` records PASS/FAIL, redacted diagnostics, generation/run timestamps,
Git source revision, market dates and SHA-256 hashes of required validated files.

The scheduled workflow uses a directory unique to the run ID and attempt under
`RUNNER_TEMP`. Only successful generation/validation reaches the Pages artifact upload.
An always-uploaded diagnostic contains only `validation.json`; a failed build cannot
start the dependent deploy job, so the previous public site remains in place.
The legacy research CLI is unchanged; use the publication runner for Pages.

## Prerequisites and schedule

The weekday schedule is 23:00 UTC. A manual dispatch can also start the workflow.
The command uses the [locked core profile](dependencies.md), Git, a configured
`FMP_API_KEY` and provider access. The producer checks for coverage calculation
and [market date resolution](market_date_resolution.md) before acquisition.
A local invocation builds the site files only. Pages deployment is a separate
workflow job.

## Checks and settings

Both 200-day and 50-day coverage must meet `--min-coverage` (default 0.9).
`--short-ma` defaults to 8; `--data-arrival-grace-minutes` defaults to 30.
The producer's existing coverage floor also applies. Analysis always uses observed
provider dates and includes 50-day data. The offline XNYS resolver recomputes the
expected session at validation time, including runs crossing the delivery-grace boundary.
Explicit/research dates, calendar-only estimates, unavailable calendars, an older
intersection of price and breadth dates, malformed CSVs and inconsistent summary
counts prevent publication. Schema validation does not independently audit the
underlying constituent universe or prove live data quality beyond these contracts.

Only the checked-out index and two allowlisted historical forecast pages are copied
as static site assets. Their historical content is not treated as current analysis.
The chart and CSV files must be generated within the new run directory. The runner also writes and hashes `llms.txt`. The workflow can carry forward or separately refresh the optional explainer after validation. Secret values
registered by the shared redactor and URL/header credentials are sanitized across
captured stdout/stderr (including swallowed errors), timeout output and diagnostics.
Raw provider logs are not stored in the report. Git hashes identify the checkout;
they are not external authenticity attestations.

## Local verification

From the repository root in a [test environment](dependencies.md), run
`SKIP_API_TESTS=true python -m pytest -q tests/test_publication_gate.py tests/test_llms_txt.py`.
The integration test `test_real_producer_contract_and_restored_paths` exercises
the calculation, CSV export, Plotly HTML generation and schema documentation
using synthetic inputs, fixed dates and a stubbed optional PNG renderer.
It does not contact the provider or deploy a site.

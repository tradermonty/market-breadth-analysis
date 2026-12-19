# Private use of the daily breadth CSV

## Can I fetch it once a day for a private ChatGPT project and keep the observations?

This repository cannot confirm permission for that combination of automated access, third-party processing and long-term retention. The [MIT license](../LICENSE) covers the software and its documentation. It does not grant rights to third-party market data. Public availability, low request frequency, aggregation and attribution alone do not establish those rights.

Check the applicable agreement and [FMP's terms](https://site.financialmodelingprep.com/terms-of-service), especially Parts B–D (reviewed 2026-12-18). The individual-plan AI policy conditionally allows personal analysis of data obtained under the user's subscription. It restricts model training, use of tools that may train on inputs or outputs unless that use is disabled, and building a standalone archive of covered data. A separate written agreement may govern specific uses. The policy alone does not establish that a downstream reader of this GitHub Pages feed has the same rights.

Before automating or retaining a history, ask [FMP](mailto:info@financialmodelingprep.com) for written guidance. Include the [feed URL](https://tradermonty.github.io/market-breadth-analysis/market_breadth_data.csv), frequency, source of access, AI provider and settings, and whether any information is shared. Ask separately about retaining daily SMA50/SMA200 aggregates and keeping narrative reports, including after a subscription ends. Specify the proposed duration and ask which provider notices apply. Do not send API keys.

Preserve existing provider notices. For provenance, a suggested credit is “Market Breadth Analysis by tradermonty, based on Financial Modeling Prep data” with the URL, retrieval time and last market date. Confirm any additional required wording with FMP. Copies or substantial portions of the software must retain the MIT copyright and permission notice.

## Are all closes split- and dividend-adjusted?

There is no such guarantee. [The fetcher in market_breadth.py](../market_breadth.py) selects the first **column present** in each symbol's response, in this order:

1. `adjClose`
2. `adjusted_close`
3. `close` (adjustment status unverified)

The same selection applies to SPY and individual stocks. A missing cell in the selected column stays missing. There is no per-row substitution. The internal series name `adjusted_close` is used even for the fallback. Neither the cache label nor the aggregate CSV proves which field was available for each symbol on an earlier run. A corporate action can change the comparison with a 50- or 200-session moving average and therefore affect the published fraction.

## Can a previously published date change?

Yes. The daily job recomputes a rolling window using the current constituent list across history. Additions and removals, corrected prices, coverage changes and a different EMA starting point can change earlier rows. Full-history peak and trough markers can also change when later observations arrive. An old row in today's CSV does not establish what a reader saw that day. Where permitted, record the retrieval time, latest session, build revision and file hash from `validation.json` with results.

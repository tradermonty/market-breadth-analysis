# Order-state recovery

Use this procedure after an ambiguous submission, timeout, unexpected position, corrupt file or interrupted run. See [trader modes](design_market_breadth_trade.md) for the account and timing rules. **Pause the scheduler and check the broker first.** The trader has no continuous stop monitor.

## 1. Preserve evidence and check the account

1. Confirm the exact endpoint, account, symbol and original working directory. Paper, live and `--testmode` share filenames. Keep them isolated.
2. Check for a running trader before touching any files. Preserve a private copy of all state files and logs together. Record the broker's open orders, recent terminal orders, fills and current position for the symbol. Match each order by `client_order_id`, side and quantity.
3. If an active order exists, evaluate its status at the broker before using the reconciliation command. A missing response does not establish that the order failed. Do not resubmit it manually to retry a timeout.

| Repository-relative path | Evidence |
|---|---|
| `trade/order_state_{SYMBOL}.json` | Intents written before submission, client IDs, status, retry count and fill watermark |
| `trade/entry_prices_{SYMBOL}.json` | FIFO `lots` and cumulative `applied_credit` keyed by client ID |
| `trade/acted_signals_{SYMBOL}.json` | List of processed signal type/date pairs for the duplicate-signal guard |
| `trade/.lock_{SYMBOL}` | Process ID and lock acquisition time |
| `trade/market_breadth_trade.log` | Rotating execution log |

## 2. Reconcile after restoring connectivity and trustworthy state

Use the [trading environment](../docs/dependencies.md) from the original repository root with the correct account credentials. Substitute the actual symbol. This is an **online, state-changing** command. It never submits a new order, but it can attempt to **cancel** an adopted order after the default 60-second fill wait. For read-only inspection use the broker dashboard.

```sh
python trade/run_market_breadth_trade.py --symbol SSO --reconcile_only
```

- `--reconcile-only` is an alias. Do not use `--testmode` for recovery. That mode skips real pending records.
- Startup and reconciliation-only runs sweep `intent`, `submitted-unknown` and `accepted`. They do not scan the entire broker history or replay resolved records. A missing order-state file is treated as empty.
- A matching duplicate rejection can cause the original order to be adopted. A broker lookup indicating no such order resolves the record as `resolved-no-order`. Verify this result against the correct account. Connectivity or authentication errors require investigation.
- Only `filled`, `canceled`, `expired` and `rejected` are final for reconciliation. If a nonfinal order (including `pending_cancel`, `suspended` or an unknown status) cannot be resolved, keep the scheduler paused. Inspect it again at the broker and reconcile once the outcome is definitive.
- A positive fill, even on cancellation or expiry, is credited as `resolved-filled`. Only the increase over `applied_credit` is applied to lots. Sells reduce the oldest lots first. A zero-fill terminal outcome is recorded as `resolved-canceled`. Remaining shares after a partial sell still carry risk.

The command prints JSON with `symbol`, `pid`, `blocked` and `records`. A handled block includes `reason` and exits 1. A lock or startup failure may produce only stderr. Exit 0 with `blocked: false` means the sweep finished. It does **not** certify agreement with the broker. Inspect every outcome and follow step 4.

## 3. Resolve specific faults before resuming

| Symptom | Recovery |
|---|---|
| Timeout or lost submit response | Retain the pending record, inspect the matching client ID, restore connectivity and reconcile. Include fills during any cancellation. |
| Disk full or permissions error | Restore write access. Failure to persist an initial intent aborts that submission. A later write failure may occur **after** submission or a fill. Check the broker and reconcile before another run. |
| Corrupt or missing order state after prior trading | Keep evidence in place until a verified restore is available. Recover a consistent backup and account for every later intent and fill from broker history. Deleting the file loses the reconciliation queue. |
| Corrupt entry ledger or a sell larger than local lots | A detected corrupt current-format ledger blocks execution and triggers a quarantine-copy attempt (`*.corrupt-<epoch>`). Restore matching lots, fill credits and order records. Compare each `fill_watermark` with broker fills. A broker average price alone cannot reconstruct FIFO lots or credits. |
| Corrupt or missing acted signals | Recover the signal list from a consistent backup and subsequent non-stop fills. Reconciliation alone cannot rebuild it from previously resolved orders. Confirm the five-calendar-day lookback cannot replay an acted signal. |
| Execution lock | The code retries a lock with a verifiably dead PID. A live, recycled, inaccessible or unknown PID warrants manual inspection. An empty lock may still be in the process of creation. Remove a stale lock only after confirming no worker is using this state. |
| Missing quote or analysis failure | Check the position directly. A data failure can disable signals, and a failed price or position lookup can also prevent the local stop check. Verify the data source and coverage before restarting. |

If the state cannot be reconstructed with confidence, leave automated submissions disabled. Do not start a new ledger merely to clear a block.

## 4. Verify before restoring the schedule

- Compare broker quantity with the sum of remaining lot shares and review cost basis. A mismatch may only produce a warning.
- Ensure no unexplained open order, missed fill, duplicated credit or pending client ID remains. Verify the local records belong to this account and exclude simulated activity.
- Repeat reconciliation after any repair, recheck the broker and retain the outcome. A second pass should leave already credited fills unchanged. Resume normal execution only after all differences have been explained.

For API-free regression coverage run `SKIP_API_TESTS=true python -m pytest -q tests/test_order_reconciliation.py tests/test_market_breadth_trader.py` in a clean test checkout. These fixtures exercise simulated responses. Live broker behavior requires separate verification.

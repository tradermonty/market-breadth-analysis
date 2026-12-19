# バックテストのトレードログ

[Backtest](../backtest/backtest.py) の `trades` は個別の売買履歴、`open_positions` は未決済の建玉、`trade_log` は決済した数量に対応する損益記録。Alpaca の注文・約定照合には別の[運用台帳](../trade/recovery_runbook.md)を使う。

## 当初計画と実装範囲

- 第 1 段階の FIFO 記録と CSV 出力は実装済み。
- 第 2 段階の自動保存は CLI 側で実装済み。専用のコンソール表示メソッドは未実装。
- 第 3 段階の勝敗別の詳細分析は提案段階。既存の `calculate_performance()` は戦略全体と買い持ちの指標を出力する。

## 保存のタイミング

- 単一銘柄 CLI とマルチ ETF 実行スクリプトは、`run()` の後に完了した取引があれば `save_trade_log()` を呼ぶ。
- Python から `run()` だけを呼んでもトレードログ CSV は保存されない。`save_trade_log()` を明示的に呼ぶ。既定の出力先は `reports/trade_log_{symbol}_{start_date}_{end_date}.csv`。取引がなければ新しい CSV は作成されない。同じ期間の以前のファイルと混同しないこと。
- 以下は実行済みの `Backtest` インスタンスを `bt` として受け取る例。

```python
import pandas as pd


def inspect_trades(bt):
    frame = pd.DataFrame(bt.trade_log)
    if not frame.empty:
        print(frame.tail(10).to_string(index=False))
        bt.save_trade_log()
    return frame
```

## CSV 仕様

[CSV 出力処理](../backtest/visualization.py) は UTF-8、カンマ区切り、ヘッダーあり、行インデックスなしで次の 15 列を書き出す。日付は `YYYY-MM-DD` 形式。

| 列（出力順） | 内容 |
|---|---|
| `trade_id` | 決済記録ごとの連番 |
| `entry_date`, `entry_price`, `entry_shares`, `entry_cost`, `entry_reason` | エントリー日、価格、今回決済した分の数量とコスト、理由 |
| `exit_date`, `exit_price`, `exit_shares`, `exit_proceeds`, `exit_reason` | 決済日、価格、数量、手取り額、理由 |
| `holding_days` | 決済日とエントリー日の差（暦日） |
| `pnl_dollar`, `pnl_percent`, `cumulative_pnl` | 手取り額から取得コストを引いた損益、取得コストに対する損益率（%）、累積損益 |

## 数量とコストの照合

`_process_exit_fifo()` が古い建玉から順に対応付け、`_record_completed_trade()` が対応した数量ごとに 1 行を記録する。複数の建玉をまとめて売ると 1 件の売却から複数行ができる。例えば 10 株を 4 株と 6 株に分けて売却したときは、両行の `entry_shares` はそれぞれ 4 と 6 になる。価格にはスリッページを反映し、取得コストと手取り額には手数料も反映する。

`--partial_exit` はピークや背景色による対象シグナルの売却数量に適用する。損切り、週足トレーリング、第 2 段階の決済、期間末の清算は残数をすべて売却する。各モードの違いは[バックテスト仕様](../backtest/backtest_design.md)を参照。

## 回帰テスト

[テスト用環境](dependencies.md)でリポジトリのルートから実行する。

```sh
SKIP_API_TESTS=true python -m pytest -q tests/test_trade_logging.py tests/test_full_liquidation.py
```

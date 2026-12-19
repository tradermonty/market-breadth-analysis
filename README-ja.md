# マーケットブレッド分析ツール

[English version is here](README.md)

S&P 500 のうち200日・50日移動平均を上回る銘柄の割合を追跡します。公開チャートの閲覧、ローカル分析、シグナル確定日に基づくバックテストができます。

## ライブデータ（GitHub Pages）

平日 23:00 UTC に生成処理を予定しています。[公開前の検証](docs/publication_gate.md)を通過したデータを公開します。鮮度は CSV の市場日付で確認してください。

| リソース | URL |
|---|---|
| ダッシュボード | [index.html](https://tradermonty.github.io/market-breadth-analysis/) |
| デイリーレポート | [breadth_explained.html](https://tradermonty.github.io/market-breadth-analysis/breadth_explained.html) |
| データCSV | [market_breadth_data.csv](https://tradermonty.github.io/market-breadth-analysis/market_breadth_data.csv) |
| サマリーCSV | [market_breadth_summary.csv](https://tradermonty.github.io/market-breadth-analysis/market_breadth_summary.csv) |

GitHub は[リポジトリに60日間活動がないと定期ワークフローを無効化します](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)。
日次ワークフローはデフォルトブランチを確認し、最後のコミットから30日以上経過した場合だけ空の keepalive コミットを push します。この専用ジョブだけに `contents: write` を付与し、分析処理の成否に関係なく実行します。生成データはコミットしません。ブランチルールで bot の push を許可する必要があります。すでに無効化されている場合は、リポジトリ管理者が `gh workflow enable daily-market-breadth.yml` で再有効化し、`gh workflow run daily-market-breadth.yml --ref main` でデータを更新してください。

## 市場データがない状態での初回実行

CPython 3.11 と uv 0.12.17 を使います。次の手順では POSIX シェルで標準環境を構築し、認証情報や市場データの取得が不要な合成データの分析を実行します。

```bash
git clone https://github.com/tradermonty/market-breadth-analysis.git
cd market-breadth-analysis
uv sync --locked
. .venv/bin/activate
python scripts/smoke_headless.py
python market_breadth.py --help
python backtest/backtest.py --help
python trade/run_market_breadth_trade.py --help
python trigger_market_breadth.py --help
```

スモークテストでは通信を遮断し、一時キャッシュを作成して Plotly の HTML と2種類の CSV を確認後、一時ファイルを削除します。追加プロファイルの導入前に実行してください。標準環境はバックテストにも対応します。ブレッドの PNG 出力には `png` オプションと対応する Chrome が必要です。OS ごとの手順やハッシュ付き pip 互換ファイルは[依存関係ガイド](docs/dependencies.md)を参照してください。

## 分析と保存データ

リポジトリのルートで `python market_breadth.py --include_50ma` を実行すると、分析用データを取得してキャッシュします。必要なエンドポイントを利用できる [Financial Modeling Prep](https://site.financialmodelingprep.com/developer/docs/) の API キーが必要です。`FMP_API_KEY` は環境変数または `.env.sample` を参考にした非公開の `.env` に設定します。認証情報とデータを Git に登録しないでください。

| 分析オプション | 動作 |
|---|---|
| `--start_date`, `--end_date` | YYYY-MM-DD 形式。既定の開始日は実行日の3,650日前、終了日は観測済みの直近の NYSE 取引終了日。終了日を指定する場合はその日に十分なデータが必要です。 |
| `--data-arrival-grace-minutes` | 鮮度判定で当日分の到着を待つ猶予は引け後30分。[日付判定](docs/market_date_resolution.md)を参照してください。 |
| `--short_ma`, `--include_50ma` | ブレッドの短期 EMA は既定で8本（5、8、10、20から選択）。後者で50日指標のパネルと列を追加。公開版は両方のブレッドと SPY を表示します。 |
| `--min_coverage` | 0超1以下。既定値は0.9。対象の終了日に、有効な期間ごとに確認します。 |
| `--use_saved_data`, `--no_export_csv`, `--debug` | 順に、キャッシュ限定、CSV 出力の省略、診断情報の表示です。 |

### `data/` 配下のキャッシュ

- `sp500_all_stocks.csv` は日付をインデックス、各銘柄の価格を列とします。FMP のティッカーはドットも含めそのまま扱います。保存データ実行ではヘッダーから銘柄集合を取得します。
- `sp500_price_data.csv` は分析に使う S&P 500 の代理指標である SPY の価格です。バックテストでは `{SYMBOL}_ohlc_data.csv`（open, high, low, close, adjusted_close）または `{SYMBOL}_price_data.csv`（adjusted_close）も必要な場合があります。分析コマンド単独ではバックテスト用データがすべて揃いません。
- 株価列の優先順は `adjClose`、`adjusted_close`、`close` です。更新時に過去の値も変わり得ます。同一の構成銘柄を全期間に使うと生存者バイアスが生じます。[CSV の利用](docs/csv_usage.md)と[研究データの来歴](docs/research_provenance.md)を参照してください。

分析とバックテストでは、`--use_saved_data` 指定時に FMP API を呼びません。必須データが欠ける、読めない、必要な期間を満たさない場合は失敗します。期間は NYSE 取引日で判定し、任意のウォームアップ期間の不足は警告します。取得時の `{SYMBOL}_first_available.json` に初回データ日が記録されていれば上場前の期間を考慮できます。バックテストでは**指定開始日の2年前から**の構成銘柄の履歴を要求します。

以下は対応するキャッシュがある場合の実行例です。クローン直後は `tests/test_critical_e2e.py` で同じ例を合成データで検証できます。

```bash
python market_breadth.py --use_saved_data --start_date 2022-01-03 --end_date 2024-06-03 --include_50ma
python backtest/backtest.py --symbol SPY --use_saved_data --no_show_plot --start_date 2022-01-03 --end_date 2024-06-03
```

### 出力の読み方

分析結果は `reports/` に `market_breadth.html`、任意の `market_breadth.png`、`market_date_resolution.json` として出力します。CSV は `market_breadth_data.csv` と `market_breadth_summary.csv` に加え、拡張子の前に `_YYYYMMDD_ma{N}` を付けたファイルも生成します。ファイル名の日付は実行日です。市場日付は `Date` とサマリーの `Analysis Period End` で確認してください。

| データ列 | 意味 |
|---|---|
| `Date`, `S&P500_Price`, `Breadth_Index_Raw` | 取引日、S&P 500 の代理指標である SPY の価格、計算可能銘柄のうち200日単純移動平均を上回る割合。価格と SMA 全期間のデータが必要です。計算可能銘柄がゼロなら欠損値になります。 |
| `Eligible_Count_200`, `Missing_Count_200`, `Above_Count_200`, `Coverage_200` | 計算可能数、計算不能数、SMA 超の銘柄数、計算可能数を想定銘柄数で割った比率。50日版では対応する `_50` 列と `Breadth_50_Index_Raw` を追加します。 |
| `Breadth_Index_200MA`, `Breadth_Index_{N}MA`, `Breadth_200MA_Trend`, `Bearish_Signal` | ブレッドの長短 EMA、長期トレンド、その値が −1 かつ短期 EMA が長期 EMA を下回ったときのピンク背景です。 |
| `Is_Peak`, `Is_Trough` とその派生列 | 将来のデータで変わり得る事後判定のマーカーです。転換日を当時の売買可能日として扱わないでください。 |
| `TV_Peak_Confirmed`, `TV_Long_Trough_Confirmed`, `TV_Short_Trough_Confirmed` | 平滑化した200日ブレッドの転換が確定した日に真となります。設定やウォームアップがバックテストと異なる場合があります。[シグナルの確定時点](docs/signal_timing.md)を参照してください。 |

サマリーは日付、取引日数、件数、平均値を `Metric,Value` 形式で記録します。公開中の列一覧は [llms.txt](https://tradermonty.github.io/market-breadth-analysis/llms.txt) にあります。

## バックテストと執行条件

全オプションは `python backtest/backtest.py --help` で確認できます。以下は単一銘柄 CLI の既定値です。

| オプション | 既定値と動作 |
|---|---|
| `--symbol`, `--start_date`, `--end_date` | SSO、終了日の10年前、実行日 |
| `--initial_capital`, `--slippage`, `--commission` | 50000、片道0.0005、片道0.0001 |
| `--ma_type`, `--short_ma`, `--long_ma` | ema（sma も可）、5、200。短期の既定値は公開チャートと異なります。 |
| `--tv_mode`, `--pyramiding` | TV は有効、買い増しは無効。標準 TV のシグナルは確定日の終値で約定します。既存のストップは調整後安値で判定し、寄り付きがストップを下回れば寄り値を使います。 |
| `--tv_pine_compat` | シグナルは翌営業日の寄り付きで執行。TV を有効にし、買い増しと拡張決済を無効化。スリッページ0、手数料0.0002、固定ストップ率は指定値を維持します。 |
| `--tv_breadth_csv`, `--tv_price_csv` | 外部データを組み合わせる場合、ブレッドは date/close、価格は date/open/high/low/close で指定します。公開 CSV は `Breadth_Index_Raw` を読みます。0〜1 なら `--tv_breadth_scale fraction`、0〜100 なら `percent` を指定します。既定の `auto` は最初のゼロ以外の値が 1 を超えた場合に限り百分率として扱います。TV の終値を調整後終値として扱うため、価格の基準を揃えてください。 |
| `--chart_mode` | `--no-tv_mode` と併用。逐次検出の結果は事後マーカーと異なる場合があります。 |
| `--enable_weekly_trailing` | 既定は無効。TV 設定を維持し、OHLC が必須。Pine 互換モードと併用できません。翌営業日があれば、週次決済はその寄り付きで執行します。 |
| `--stop_loss_pct`, `--use_trailing_stop`, `--trailing_stop_pct` | 既定は固定0.08。トレーリングを選択すると既定の幅は0.20です。 |
| `--use_volatility_stop`, `--vol_atr_period`, `--vol_atr_multiplier` | TV の追加機能です。従来の引数名を維持し、終値間リターン14本の標本標準偏差に2.5を乗じます。真の値幅は計算に使いません。 |
| `--two_stage_exit`, `--partial_exit`, `--bullish_regime_suppression` | ピークで一部利確後にトレンド転換で残りを決済、シグナルによる部分決済、強気時のピーク売り抑制を選択できます。ストップ、第2段階、最終清算では残りを全決済します。 |
| `--no_show_plot`, `--debug` | Matplotlib Agg で画面表示せずに保存、または診断情報を表示します。 |

ボラティリティストップの基準価格は調整後終値の最高値で、`--no-vol_trailing_mode` では取得単価です。ストップは基準価格 ×（1 − 倍率 × リターンの標準偏差）で計算し、履歴が足りない間は固定率を使います。日中の判定には前日終値までの情報を使います。照合方法は[取引比較ガイド](docs/trade_comparison.md)を参照してください。

バックテストは `reports/backtest_results_{SYMBOL}.png` と、決済がある場合に `reports/trade_log_{SYMBOL}_{START}_{END}.csv` を出力します。1行は先入先出（FIFO）の照合1件です。部分決済により1ポジションが複数行に分かれる場合があります。

- `trade_id`, `entry_date`, `entry_price`, `entry_shares`, `entry_cost`, `entry_reason`
- `exit_date`, `exit_price`, `exit_shares`, `exit_proceeds`, `exit_reason`
- `holding_days`, `pnl_dollar`, `pnl_percent`, `cumulative_pnl`

`python backtest/run_multi_etf_backtest.py` は固定の ETF 一覧と保存データを使用します（2008-01-01 〜 2026-02-26）。リポジトリのルートから実行すると `reports/backtest_results_summary.md` と `reports/backtest_results_summary.csv` を出力します。失敗した銘柄を飛ばして続行し、1件でも失敗すると終了コード1を返します。全銘柄失敗の場合は以前のサマリーを残します。

### 自動取引

`trade/run_market_breadth_trade.py` には `trading` オプションと Alpaca の認証情報が必要です。既定はペーパー取引です。数量計算には口座の現金を使います。自動取引の `--initial_capital` は発注上限になりません。実取引には本番接続先と明示的な確認が必要です。`--testmode` は `--test_date` が必須で、発注を模擬しますが、Alpaca の参照とローカル状態の更新は行い得ます。自動取引の `--use_saved_data` は FMP の履歴取得だけを置き換え、**発注は無効になりません**。テスト用に作業ディレクトリを分けてください。

引け前の時間帯（`--closing_time_minutes`、既定20分）に現在値で1回ストップを判定します。常時有効なブローカーの逆指値はありません。ブレッド分析が失敗するとシグナル取引は無効になりますが、ストップによる売却はあり得ます。ブローカー障害時は定期実行を停止し、未決注文と約定状況を確認します。[復旧手順](trade/recovery_runbook.md)に沿って同じ口座・銘柄で `--reconcile_only` を使用します。新規発注は行いませんが、ローカル状態の修復や、照合した注文のタイムアウト後の取消が起こり得ます。

## フィードの運用

### データ取得 / ワークフロートリガー

以下のコマンドは GitHub にアクセスします。自動起動と強制起動には、対象リポジトリの Actions 読み書き権限を持つトークンを `GITHUB_TOKEN` に設定します。

```bash
# 自動モード: CSV 内の市場日付が新しければフェッチ、古ければワークフロー起動
python trigger_market_breadth.py

# 両方の CSV を検証し、プレビューを表示（ワークフロー起動なし）
python trigger_market_breadth.py --fetch-only

# GitHub Actions ワークフローを強制トリガー
python trigger_market_breadth.py --trigger-only

# Last-Modified が6時間より古ければ警告（鮮度判定とトリガーには影響しません）
python trigger_market_breadth.py --max-age 6
```

鮮度は、CSV の最新日付と、休場日や週末を考慮した NYSE の想定セッションを比較して判定します。データが古い場合でも、未完了の実行があるときや、60分以内に作成された実行があるときはワークフローを起動しません。status が `error` のとき、コマンドは終了コード 1 で終了します。

Python から利用（LLM連携など）:
```python
from trigger_market_breadth import fetch_market_breadth

result = fetch_market_breadth(max_age_hours=12)
if result["status"] == "fresh":
    csv_data = result["csv_text"]  # そのまま分析に使用
elif result["status"] == "triggered":
    print(result["message"])  # 再取得前にワークフローの状態を確認
elif result["status"] == "pending":
    print(result["message"])  # データは古いが、最近の実行または未完了の実行がある
elif result["status"] == "error":
    print(result["message"])  # 再試行前にフィードとワークフローの状態を確認
```

### フィードの監視

Feed Monitor ワークフローは、生成側ワークフローの実行とは別に、生成側ワークフローと公開フィードを毎日確認します。生成側の停止や連続失敗、市場日付の遅れ、カバレッジ不足、内容や出所情報の不正を検出します。インシデントごとに GitHub の Issue を1件作り、復旧するとクローズします。ローカルでは読み取り専用で動きます。

```bash
# 確認のみ: 終了コード 0 は正常、1 はインシデント、2 は判定不能
python scripts/monitor_feed.py
```

しきい値、通知の設定、GitHub 以外での実行、復旧手順は [docs/feed_monitoring.md](docs/feed_monitoring.md) を参照してください。

## 研究と開発

[長期シナリオ](reports/downtrend_forecast.html)（2026-11-24）と[高値圏の研究](reports/downtrend_forecast_high_price.html)（2026-10-02）は静的なスナップショットです。日次公開ではそのままコピーします。更新には別途再生成してコミットする必要があります。

[取引ログ](docs/trade_logging_design.md)の FIFO による記録と CSV 出力は実装済みで、提案されたコンソール表示専用メソッドは未実装です。[RSP 設計書](docs/rsp-breadth-strategy-design.md)は独立した研究です。Git 管理対象外の `rsp_breadth_strategy/` のコード、データ、依存関係は管理者から別途入手してセットアップしてください。本体だけの導入では研究結果を再現できません。

標準環境でのスモークテスト後に、テスト用プロファイルを導入してオフライン回帰試験を実行できます。

```bash
uv sync --locked --extra trading --group test
SKIP_API_TESTS=true python -m pytest tests/ -q
```

CLI、スキーマ、復旧の確認項目は[ドキュメント照合表](docs/documentation_checklist.md)にあります。CI では lint、書式、スペル、型、セキュリティ、依存関係の固定と[重要経路のカバレッジ](docs/critical_validation.md)も確認します。

![過去のチャート例](reports/sample_output.png)

バックテストは学習用のシミュレーションです。過去の実績は将来の成績を保証しません。

## ライセンス

MITライセンス

Copyright (c) 2024 Market Breadth Analysis Tool

このソフトウェアと関連する文書ファイル（以下「ソフトウェア」）の複製を取得したすべての人に対し、ソフトウェアを制限なく扱うことを無償で許可します。これには、ソフトウェアの使用、複製、変更、結合、掲載、頒布、サブライセンス、および/または販売の権利、およびソフトウェアを提供された人にこれを行うことを許可する権利を含みます。

上記の著作権表示と本許諾表示を、ソフトウェアのすべての複製または重要な部分に記載するものとします。

ソフトウェアは「現状のまま」で、明示であるか暗黙であるかを問わず、何らの保証もなく提供されます。ここでいう保証とは、商品性、特定の目的への適合性、および権利非侵害についての保証も含みますが、それに限定されるものではありません。作者または著作権者は、契約行為、不法行為、またはそれ以外であろうと、ソフトウェアに起因または関連し、あるいはソフトウェアの使用またはその他の扱いによって生じる一切の請求、損害、その他の義務について何らの責任も負わないものとします。

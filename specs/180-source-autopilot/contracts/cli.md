# Contract: CLI と設定

## 新規: `python -m horseracing_ops.autopilot`

wrapper は `scripts/autopilot.sh`。`DATABASE_URL` と ops の venv を設定して呼ぶ。

| サブコマンド | 動作 | 外部要求 | DB 書込み |
|---|---|---|---|
| `tick` | 1 回判断して実行し、記録して終わる。<br>• `tick.lock` が取れなければ、何もせず 0 で終わる。<br>• 全体の予算は 9 分。各コマンドの上限は「残りの予算 − 30 秒」(research D11)。 | live モードのみ | live モードのみ(既存 CLI と `enqueue_race` 経由) |
| `tick --record` | 設定に関わらず、記録だけのモードで 1 回判断する | 0 | 0 |
| `status [--date D] [--json]` | 日付×段の判定表を出す(DB から計算し直す)。`state.json` の通知・試行・停止の記録も出す | 0 | 0 |
| `render-plist --out PATH` | launchd の plist を書き出すだけ。読み込みはしない | 0 | 0 |
| `tick --now ISO --database-url URL` | 試験専用。時刻を固定して回す。`--database-url` が本番と同じなら拒否する | 試験用 fixture のみ | 試験用 DB のみ |

終了コード:
- 0: 判断を終えた(段が止まっていても 0)
- 2: 設定が読めない・DB に接続できない

## 既存 CLI の変更

### (1) JRDB の版の排他と終了コード 3(research D9)

対象は次のコマンド。

- `jrdb-fetch`: 日次と `--archive`
- JRDB の writer: `jrdb-entries` / `jrdb-prerace` / `jrdb-results` / `jrdb-payouts`
- `apply-held`(`jrdb_ops.sh apply-held … --yes`)

動き:

- 起動直後に、専用の接続で `pg_try_advisory_lock(0x180A, <yyyymmdd>)` を取る。日次は data_date、年度パックは `<yyyy>0000`。
- 取れなければ、要求も書込みもせず `{"exit_code": 3, "error": "busy: jrdb <date>"}` を出して 3 で終わる。
- `finally` で `pg_advisory_unlock` し、接続を閉じる。
- `jrdb-fetch` に複数の日付が関わる場合は、日付の昇順に取る(年度パック 1 本は 1 キー)。
- 既存の終了コード 0/1/2 の意味は変えない。
- JRA 公式の CLI と ops worker には鍵を足さない。同じレースへの書込みは `lock_race` で直列になる(research F15)。

### (2) ファイルごとの `reason_code`(research D11)

`jrdb-fetch` の JSON の `jobs[]`(取得の対象 1 件=1 job)に `reason_code` を足す。(実装 2026-11-16: 取得の対象ごとの記録は `jobs[]` なので、そちらに置いた。`files[]` は版ごとの展開結果で、対象の結果ではない。)

| 値 | 意味 |
|---|---|
| `not_published` | 404 |
| `fetched` | 新しい版を取り込んだ |
| `unchanged` | 同じ sha で、何もしなかった |
| `held` | 異内容で `held` になった |
| `refused_auth` | 401/403 |
| `refused_rate` | 429/503 |
| `error` | それ以外の失敗 |

- 終了コードの意味は変えない。404 は終了 0、401/403 は終了 1 のまま。判断層は `reason_code` で区別する。

### (3) `jrdb-results` の公式の成績の待ち(既定で有効・research D5)

- **処理の対象**: 正式版の各レースのうち、現行の行の `race_status` が applied でないレースだけを処理する(`unapplied_races`)。
- **待ち**: 対象のうち、着順のある全馬に `corner_orders` が無いレースは書かない。
  - `race_status` を `{"status": "pending", "reason": "awaiting_official_results"}` にする。
  - applied のレースを pending で上書きしない。
- **SRB**: 同じ配信の SRB には、SED と同じレース別の状態を写す(既存の伝播を pending に広げる)。
- **ファイル全体の状態**: `file_status` は、pending が 1 件でもあれば `partially_applied`、全レース applied で `applied`。
- **summary**: `awaiting_official_results: <件数>` を出す。
- **待ちを外す**: `--allow-before-official-results` で外せる。summary に `official_wait_overridden: true` と対象のレース数を残す。
- `jrdb_canonical`(別 DB・通過順を自分で書く)では待ちを行わない。

### (4) `jrdb_ops.sh audit D --file-races KIND`(読み取り専用・新規)

- D の KIND について、`fetched` / `held` / 現行の各行が載せる race_id の集合を JSON で出す。
- 配信ファイルを読む(要求 0)。会員 URL は出さない。

### (5) 新規: `jra_ops.sh calendar D`(`jra-calendar`)

- 公式の**出馬表の索引**から開催日の一覧(`day_links`)を読む。D が載っていれば、場ごとの開催日ページからレース番号の集合を読む。
  - 場ごとのページのパーサは新しく書く(今の `race_links` はオッズ専用・research F11)。
- 出力:

  ```json
  {"listed": true, "covered_from": "…", "covered_to": "…", "venues": {"05": [1,…,12]}}
  ```

  `covered_from` / `covered_to` は、索引が載せる最初の日と最後の日(research D3 の `closed` の判定に使う)。
- DB に書かない。job 行も作らない。共有リミッタと間隔は既存の JRA 経路と同じ。
- D が索引に無ければ `{"listed": false, "covered_from": …, "covered_to": …}` を返して終了 0。取得に失敗した時は終了 1 と `error`。

## 設定: `config/source-operations.json` に足す鍵

| 鍵 | 型 | 既定 | 意味 |
|---|---|---|---|
| `autopilot_enabled` | bool | false | 全体の停止スイッチ |
| `autopilot_mode` | `"record"` / `"live"` | `"record"` | 記録だけのモード / 実行 |
| `autopilot_stages` | object(7 つの段名 → bool) | 全段 false | 段ごとのスイッチ。知らない段名・足りない段名は検証で落ちる |

- `scripts/source_operations_172.py` の許可リストと型検査に足す。許可リストのマージが先で、鍵を書くのは後。
- 既存の `collection_paused: true` は、全体停止として尊重する。
- live への切替と段の追加は、`autopilot_enabled: false` の状態で mode と段を 1 回の編集で書き、その後で enabled を true にする(research D12)。

## launchd: `ops/launchd/jp.horseracing.source-autopilot.plist.template`

| 項目 | 値 |
|---|---|
| `Label` | `jp.horseracing.source-autopilot` |
| `ProgramArguments` | `<repo>/scripts/autopilot.sh tick` |
| `StartInterval` | 600 |
| `RunAtLoad` | true |
| `AbandonProcessGroup` | false(tick が子を回収できない時は、launchd がプロセスグループごと片付ける) |
| `WorkingDirectory` | `<repo>` |
| `StandardOutPath` / `StandardErrorPath` | `<repo>/artifacts/autopilot/launchd.{out,err}.log` |
| `EnvironmentVariables` | `PATH`(docker・uv が見える値)。認証情報は入れない。wrapper が `config/.env.jrdb` を読む |

- `<repo>` は絶対パスにする。
- 置き場所は `~/Library/LaunchAgents/`。読み込みは利用者の承認の後に行う。

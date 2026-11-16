# Quickstart: 180 自動取得の検証と導入

実装・検証・導入は、すべて非開催日(開催カレンダーで判断)に行う。本番 DB を使うのは §4 以降で、記録だけのモードから始める。

## 1. テスト

```bash
cd ops && uv run pytest -q tests/unit/test_autopilot_stages.py tests/unit/test_autopilot_notify.py tests/unit/test_autopilot_redaction.py
```

```bash
cd ops && uv run pytest -q -m integration tests/integration/test_autopilot_evidence.py tests/integration/test_autopilot_record_mode.py
```

```bash
cd scrape && uv run pytest -q tests/unit/test_cli_lock.py tests/unit/test_jra_calendar.py tests/integration/test_jrdb_results_wait_official.py
```

期待する結果:
- 判定表([contracts/stages.md](contracts/stages.md))の全行が通る。
- 記録だけのモードで、外部要求 0 件・DB 書込み 0 件。
- 待ちのあるレースは `pending` で残り、証跡が入った後の再実行で書かれる。

## 2. 模擬試験(SC-009・複製 DB と保存済み入力)

1. 複製 DB を作る。`createdb horseracing_autopilot_sim` に、本番のダンプを restore する。
2. 保存済みの配信ファイル(`artifacts/jrdb/<KIND>/<YYYYMMDD>/`)と、公式の開催情報の fixture を使う。時刻を固定して(`--now`)tick を繰り返す。`--now` は試験専用の引数で、live では使えない。
3. 次の場面を 1 つずつ通し、`status --json` の判定と DB の結果を確かめる。

| 場面 | 期待する結果 |
|---|---|
| 全レースの成績が揃う前 | HJC を取らない(`awaiting_all_results`) |
| 成績が揃った後に部分版の HJC → 完全版 | 部分版を適用して `blocked(partial_version)`・通知 → 完全版は `held` → `apply-held <新版> --replaces <部分版>` で承認できる |
| 正式版の分類 | 木曜 16:00 より前には取らない(16:00 以降の取得が `formal` に分類される) |
| netkeiba 先着で通過順が欠けたレース(R9 前) | D+1 09:00 以降に `corner_backfill` を投入、揃えば `applied` |
| 同一ファイルの再投入 | 書込み 0 件 |
| `held` の兄弟あり | `blocked(held_present)`・通知 1 回 |
| 公式の成績が一部レースだけのまま木曜が来る | 正式版は揃ったレースだけ書かれ、残りは `pending` |
| 手動実行と同時 | 片方が終了コード 3 |
| 前夜 → 翌朝、木曜越え、複数開催日越えの復帰 | 最初の tick で持ち越した段に着手する |
| DB 停止・認証切れ(401) | `source_down`・`blocked(config_refused)`(終了 1 でも `reason_code` で判別) |
| tick の予算切れ | 子のプロセスグループを回収してから `tick.lock` を外す。次の tick で未適用のレースから再開 |
| 承認後の再開 | 次の tick で `waiting` → 実行 |

## 3. 記録だけのモードで手動の tick

```bash
scripts/autopilot.sh tick --record
```

```bash
scripts/autopilot.sh status --date 2026-11-21
```

- `artifacts/autopilot/ticks-YYYYMM.jsonl` の最後の行を読み、各段の「やるはずだったこと」が [contracts/stages.md](contracts/stages.md) どおりかを確かめる。
- 出力に会員 URL・認証情報が無いことを確かめる。

## 4. 設定の鍵を足す(許可リストのマージ後)

`config/source-operations.json` に次の鍵を書く。全体はまだ停止のままにする。

```json
"autopilot_enabled": false,
"autopilot_mode": "record",
"autopilot_stages": {"entries": false, "race_refresh": false, "official_results": false, "payouts": false, "sokuho": false, "formal": false, "masters": false}
```

記録だけのモードでも、`false` の段は判定しない。観察したい段だけ `true` にする。記録だけのモードでは実行しないので安全。

既存の wrapper が起動時の検証で落ちないことを確かめる(`scripts/jrdb_ops.sh audit <日付>`)。

## 5. launchd に置く(利用者の承認後)

```bash
scripts/autopilot.sh render-plist --out ~/Library/LaunchAgents/jp.horseracing.source-autopilot.plist
```

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/jp.horseracing.source-autopilot.plist
```

`autopilot_enabled: true` / `autopilot_mode: "record"` にして、10 分後に `ticks` が 1 行増えたことを確かめる。

外す時:

```bash
launchctl bootout gui/$(id -u)/jp.horseracing.source-autopilot
```

## 6. 開催情報の実測(11/20 金・利用者の承認後)と R8 の週末(11/21〜23)

- 11/20 の 15:00・18:00・21:00 に、手で実行する。公式の出馬表の索引に翌日が載る時刻と、`covered_from`/`covered_to` を記録する(research D3 の未確定)。R8 の試験が始まる前に済ませる。

  ```bash
  scripts/jra_ops.sh calendar 2026-11-21
  ```

- R8 の週末は記録だけのモードのまま観察する。試験用の複製 DB・出力先・リミッタには触れない(外部要求 0)。

## 7. R9 の後に段ごとに実行へ

- 手順(research D12): `autopilot_enabled: false` にする → `autopilot_mode: "live"` と有効にする段を 1 回の編集で書く → `autopilot_enabled: true`。段を足す時も同じ手順にする。
- 順は次のとおり。各段の最初の開催日は、夜に `status` で結果を確かめる。
  1. `payouts`・`sokuho`・`official_results`
  2. `entries`
  3. `formal`・`masters`
  4. `race_refresh`
- 止める時は `autopilot_enabled: false`。実行中の取得は完了まで走り、次の tick から何もしない。

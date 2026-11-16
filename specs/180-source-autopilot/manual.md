# 180 自動取得の運用手順(runbook)

自動取得は launchd が 10 分ごとに `scripts/autopilot.sh tick` を 1 回起動する仕組みです。判断の表は [contracts/stages.md](contracts/stages.md)、設定と CLI は [contracts/cli.md](contracts/cli.md) にあります。

## 1. 状態を見る

```bash
scripts/autopilot.sh status
```

```bash
scripts/autopilot.sh status --date 2026-11-22 --json
```

- 日付ごとに 1 行目で開催の判定(`open` / `closed` / `unknown`)と、期待するレース数・その根拠(`calendar` / `kyi_fallback`)を出します。続く行が段ごとの判定です。
- `status` は DB を読むだけで、書込みも外部への要求もしません。判断の結果は、手動でコマンドを打った後の状態も含めて DB から計算し直されます。
- 起動ごとの記録は `artifacts/autopilot/ticks-YYYYMM.jsonl`、通知・試行・停止の記録は `artifacts/autopilot/state.json` にあります。

## 2. 通知が来たら(理由コード → やること)

| 理由コード | 段 | やること |
|---|---|---|
| `persons_unreviewed` | 前日の出馬表 | 新顔の騎手・調教師をレビューする(`jrdb_ops.sh persons …`。178 manual「人物ゲート」)。済めば次の起動で出走表を書く |
| `held_present` | 出馬表・払戻・正式版 | `jrdb_ops.sh show-held <日付>` で差分を読み、`jrdb_ops.sh apply-held <新版> --profile current --yes --replaces <現行>` |
| `partial_version` | 払戻 | 部分版の払戻を適用済み。完全版が来ると `held` になるので、`apply-held <新版> --replaces <部分版>` で承認する |
| `awaiting_all_results`(遅延) | 払戻 | 最終発走から 3 時間たっても成績が揃わない。公式の成績ページと `jra_results` job を確かめる |
| `awaiting_official_results` | 正式版 | 通過順が揃わないまま 24 時間。公式の成績を確かめ、だめなら `jrdb_ops.sh results <日付> --profile current --allow-before-official-results` を判断する(通過順は空のまま確定する) |
| `results_without_corners_jrdb` / `_netkeiba` / `_official` | 公式の成績 | 通過順が欠けたまま成績が確定している。178 段 3a の修復を判断する |
| `predict_not_enqueued` | 当日の更新 | オッズは取れたのに予測が作られていない。ops の `predict_on_refresh` を確かめる |
| `config_refused` | 全段 | 認証(`config/.env.jrdb`)か policy の拒否。直すとファイルの更新時刻が変わり、次の起動で再試行する |
| `run_failing` | 全段 | 同じ段が 3 回続けて失敗。`ticks` の `actions` で終了コードを見る |
| `kyi_never_arrived` | 前日の出馬表 | 開催日になっても KYI が来ない。178 manual「JRDB の当日ファイルが来ないとき」(緊急モード) |
| `calendar_unconfirmed` | 出馬表・払戻 | 公式の開催情報と DB のレースが一致しない、または取れない。`jra_ops.sh calendar <日付>` を手で見る |
| 停止していた時間帯 | — | Mac が止まっていた間に、更新できなかったレースがある。発走前の予測は取り戻せない |

同じ理由の通知は、状態が変わるまで繰り返しません。12 時間たっても解消しなければ、督促を 1 回だけ出します。

## 3. 止める・切り替える

| 操作 | 設定 | 再起動 |
|---|---|---|
| 全体を止める | `config/source-operations.json` の `autopilot_enabled: false` | 不要(次の起動から何もしない。実行中の取得は完了まで走る) |
| 1 段だけ止める | `autopilot_stages.<段>: false` | 不要 |
| 記録だけにする | `autopilot_mode: "record"` | 不要 |
| 取得全体を止める | `collection_paused: true`(既存のスイッチ・自動取得も止まる) | 不要 |

**live への切替と段の追加**(research D12)は、次の順にします。全段が true の例を写して一斉に動かさないためです。

1. `autopilot_enabled: false` にする。
2. `autopilot_mode: "live"` と、有効にする段を 1 回の編集で書く。
3. `autopilot_enabled: true` にする。

開催日に変えてよいのは、上の表の切替だけです。自動取得の本体・判断の閾値を変えるのは、非開催日に限ります。

## 4. launchd

登録(利用者の承認後):

```bash
scripts/autopilot.sh render-plist --out ~/Library/LaunchAgents/jp.horseracing.source-autopilot.plist
```

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/jp.horseracing.source-autopilot.plist
```

解除:

```bash
launchctl bootout gui/$(id -u)/jp.horseracing.source-autopilot
```

`artifacts/autopilot/launchd.err.log` に Python の例外が出ていないかを見ます。

## 5. 自動取得がしないこと

- `held` の承認、人物写像の書込み、年度パック・旧年の取得、修復(178 段 3a/3b)。
- 過去の開催日の出走表の再実行(前日の出馬表の段は、今日以降の開催日だけ)。
- 騎手・調教師マスタの照合(`persons --dry-run`)。取得まではするが、照合は対象のプロフィールとコードを人が選ぶため手で行う。出走表の前の人物ゲートは、前日の出馬表の段が読む。
- 平日の未登録日のポーリング。土日と、公式の索引に載った日だけを開催候補にする(月曜祝日は索引に載ってから)。

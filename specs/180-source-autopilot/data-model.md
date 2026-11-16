# Data Model: 180 自動取得

DB に新しい表は作らない(research D2)。ここに書くのは、自動取得がメモリ上と `artifacts/autopilot/` に持つ形と、DB から読む証跡の対応。

## 開催日 (RaceDay)

| 属性 | 意味 |
|---|---|
| `date` | JST の日付 |
| `kind` | `open`(開催)/ `closed`(非開催)/ `unknown`(不明)|
| `expected_races` | 期待するレース集合。`kind=open` の時だけ確定 |
| `calendar_source` | 公式の開催情報を取った時刻と、取れたかどうか(`state.json` のキャッシュ) |

- `open`: 出馬表の索引に D がある日。または `races` に D の行がある日。
- 期待するレース集合が確定するのは、`races` の D のレース(開催中止・不成立を除く)と、場ごとの開催日ページのレース番号が一致した時だけ。
- `closed`: 取得に成功した出馬表の索引が D を含む期間(`covered_from`〜`covered_to`)を覆っていて、D が載っておらず、`races` にも D が無い日。
- `unknown`: それ以外。索引がまだ D を覆っていない・取得の失敗・食い違いなど。`unknown` は `closed` と同じに扱わない(FR-023)。

対象とする日:
- 今日から過去 14 日のうち、`open` か `unknown` の日
- 翌日・翌々日

## 段 (Stage)

7 つ: `entries` / `race_refresh` / `official_results` / `payouts` / `sokuho` / `formal` / `masters`。各段の着手条件・証跡・呼ぶもの・止まる条件は [contracts/stages.md](contracts/stages.md)。

## 段の判定 (StageVerdict)

1 回の tick で、(開催日, 段) ごとに 1 つ作る。`race_refresh` と `official_results` はレースごとにも作る。

| 属性 | 値 |
|---|---|
| `state` | `applied`(適用済み)/ `waiting`(待ち)/ `blocked`(止まっている)/ `unknown`(不明)/ `disabled`(段のスイッチが切れている) |
| `reason` | 理由コード(contracts/stages.md の語彙。例 `not_published` `persons_unreviewed` `held_present` `awaiting_all_results` `jrdb_first_no_corners` `config_refused` `source_down` `predict_on_refresh_off`) |
| `action` | `none` / `run`(呼ぶコマンドと引数)/ `enqueue`(race_id)/ `recheck`(適用後の確認の fetch) |
| `races_done` / `races_expected` | 証跡のあるレース数 / 期待するレース数 |
| `last_success_at` | 証跡の中で最も新しい時刻 |
| `operator_todo` | 利用者がやること(`blocked` の時だけ。例「`jrdb_ops.sh persons` でレビュー」) |

### 状態遷移

```
            着手条件を満たさない / 未公開 / busy
 waiting ◀─────────────────────────────────┐
   │ 着手条件を満たす → action=run          │
   ▼                                        │
 (実行) ──終了 0──▶ 次の tick で証跡を確かめる ──全レース揃う──▶ applied
   │                                                              │
   ├─終了 2 / 通過順の欠落(源が jrdb・R9 後の netkeiba) / held / 人物待ち──▶ blocked        │ 確認期限まで fetch(recheck)
   │                                   │                          ▼
   │              人が解消(設定変更・承認・レビュー)──▶ waiting   新版 → fetch → (自動 or held)
   └─終了 1 が 3 回 ──▶ waiting(通知つき)
```

- `blocked` を解く条件は、理由ごとに決まっている(contracts/stages.md)。自動取得は理由が消えたかを毎回の tick で DB から確かめ、消えていれば `waiting` に戻す(FR-014)。
- 開催日が `unknown` の間、その日の段は `applied` にならない(FR-003a)。

## 起動の記録 (TickRecord) — `artifacts/autopilot/ticks.jsonl`

1 tick につき 1 行。形と、出してはいけない値は [contracts/state-files.md](contracts/state-files.md)。

## 通知の記録 (NotificationLedger) — `state.json` の `notified`

キーは (開催日, 段, 理由)。値は次の 4 つ。

| 値 | 意味 |
|---|---|
| `first_at` | 初回の停止通知を送った時刻 |
| `reminded_at` | 督促を送った時刻 |
| `cleared_at` | 理由が消えた時刻 |
| `kind` | `stop` / `reminder` / `resume` |

送るのは次の 3 つの時だけ。
- 状態が変わった時(キーが新しくできた時)
- 督促の時刻(初回 + 12 時間)が来た時
- 復帰の時

## 停止の記録 (OutageWindow) — `state.json` の `outages`

| 値 | 意味 |
|---|---|
| `from` / `to` | 前回の tick から今回の tick までのうち、25 分を超える間隔 |
| `race_day` | 対象の開催日 |
| `races_missed` | その区間に発走 60 分前〜発走が重なったレースのうち、更新の証跡が無いもの |

記録した後、復帰後の通知を 1 回送る(FR-024)。

## DB から読む証跡(読み取りだけ)

| 証跡 | 表 | 使う段 |
|---|---|---|
| ファイルの版と状態、レース単位の適用 | `jrdb_files`(kind, data_date, variant, status, race_status, published_at, fetched_at) | entries・payouts・sokuho・formal・masters |
| 通過順の充足 | `race_results`(finish_order・corner_orders) | official_results・formal の待ち(D4a) |
| 成績の源 | `race_field_provenance`(field_group=`results`, source) | official_results の止まる理由の判別 |
| 出馬表の静的項目 | `race_field_provenance`(field_group=`race_static`, source) | entries(BAC は `race_status` を持たない) |
| 成績の行 | `race_results` | payouts の着手条件 |
| 払戻の行 | `official_win_payouts` | payouts の確認 |
| 更新 job | `ingestion_jobs`(job_type=`refresh_race`, scope_value, status, started_at, completed_at, summary の odds・`predict_job_id`) | race_refresh |
| 公式の成績 job | `ingestion_jobs`(job_type=`jra_results`, status) | official_results の実行中の待ち |
| レースの集合・発走時刻・中止 | `races`(race_date, post_time, race_status) | 期待するレース集合・着手条件 |
| 人物ゲート | `jrdb_ops.sh audit` の JSON(`stage.persons.ready` / `unreviewed`) | entries |
| 版が載せるレース | `jrdb_ops.sh audit D --file-races HJC`(配信ファイルを読む・要求 0) | payouts |

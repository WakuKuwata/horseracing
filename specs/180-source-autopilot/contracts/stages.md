# Contract: 段の判定表

`stages.py` の純関数は、この表をそのまま実装する。各段の表は**上から評価し、最初に当てはまった行で決める**(先勝ち)。

- 時刻はすべて JST。D は開催日。「現行の版」は、その (kind, D, variant) の `applied` / `partially_applied` の行(INV-F1 で高々 1 つ)。
- unit テストは各行を 1 ケース以上にする。重なる条件の組み合わせ(例: 旧版 applied と新版 held)は、先勝ちの順で期待する行を明記したケースにする。
- 理由コードは `state(reason)` の形で書く。

## 共通(各段の表より先に評価)

| # | 条件 | 判定 |
|---|---|---|
| C1 | DB に接続できない | tick 全体を `source_down` で終える(通知は 3 回連続で) |
| C2 | `autopilot_enabled=false` または `collection_paused=true` | 全段 `disabled` |
| C3 | `autopilot_stages[段]=false` | その段 `disabled` |
| C4 | 開催日 D の `kind=closed` | その日の段は評価しない |
| C5 | 段の試行記録が `blocked(config_refused)` で、設定の指紋が変わっていない | `blocked(config_refused)` |
| C6 | 段の最小試行間隔が経っていない(waiting/failed の後)。または同じ段・同じコマンドを最小試行間隔内に実行済み(結果を問わない・実装レビュー #9) | `waiting(throttled)` |
| C7 | `autopilot_mode="record"` | 各段の表で判定する。action は実行せず「やるはずだったこと」を記録する。外部を見る行(未公開かどうか)は `unknown(record_mode)` |

C4 は、D3 の `closed` を確かめた日だけ。`unknown` の日は評価する。

(実装 2026-11-16)評価する段は日によって次のとおり。
- `unknown`(合図の無い開催候補日): 今日以降の entries だけ。
- 今日以降の `open` の日: entries。今日なら race_refresh も。
- 今日以前の `open` の日: official_results・payouts・sokuho・formal。過去の日の entries は自動で再実行しない。
- masters: 今週と先週の木曜。

## entries — 前日の出馬表(最小試行間隔 20 分)

| # | 条件 | 判定 | action |
|---|---|---|---|
| E1 | 今 < D−1 15:00 | `waiting(not_yet)` | none |
| E2 | KYI か BAC か UKC の行に `held` がある | `blocked(held_present)` | none。todo: `show-held D` → `apply-held` |
| E3 | KYI の現行の版の `race_status` が `races` の D の全レースで applied で、race_static の provenance が `jrdb`。期待するレース集合が確定済み | `applied` | none |
| E4 | E3 と同じだが、期待するレース集合が `unknown` | `unknown(calendar_unconfirmed)` | none(D−1 20:00 を過ぎたら通知) |
| E5 | KYI の行が無い | — | `fetch D --kinds BAC KYI UKC`。結果が `not_published` なら `waiting(not_published)` |
| E6 | `audit D` の `persons.ready=false` | `blocked(persons_unreviewed)` | none。todo: `persons` でレビュー |
| E7 | それ以外(取得済み・未適用のレースあり) | — | `entries D --profile current` |

## race_refresh — 当日の更新(レースごと)

| # | 条件 | 判定 | action |
|---|---|---|---|
| R1 | 今 < 発走 − 60 分 | `waiting(not_yet)` | none |
| R2 | 発走 − 60 分以降に開始した `refresh_race` が SUCCEEDED で、オッズ段の成功と `predict_job_id` がある | `applied` | none |
| R3 | 同じレースの `refresh_race` が QUEUED/RUNNING | `waiting(in_flight)` | none |
| R4 | 発走 − 60 分以降に開始した SUCCEEDED の job が 2 件あり、どちらもオッズは成功で `predict_job_id` が無い | `blocked(predict_not_enqueued)` | none。todo: ops の `predict_on_refresh` を確認 |
| R5 | 今 > 発走 − 5 分 | `blocked(missed_window)` | none。停止の記録に載せる |
| R6 | 自動取得の投入が、このレースでまだ無い | — | `enqueue_race(rid, origin="daily_bulk", force=True, trace_id="autopilot:<tick>")` |
| R7 | 投入が 1 回だけで、30 分経っても R2 に達していない | — | もう 1 回だけ同じ投入 |
| R8 | それ以外(投入 2 回・未達) | `waiting(retry_exhausted)` | none |

## official_results — 公式の成績(レースごとに判定し、action は日単位)

| # | 条件 | 判定 | action |
|---|---|---|---|
| O1 | 今 < 発走 + 10 分 | `waiting(not_yet)` | none |
| O2 | 着順のある全馬に `corner_orders` がある(D4a) | `applied` | none |
| O3 | 成績の行があり、通過順が欠けていて、`results` の provenance が `jrdb` | `blocked(results_without_corners_jrdb)` | none。todo: 178 段 3a の判断 |
| O4 | 成績の行があり、通過順が欠けていて、provenance が `netkeiba`。policy の `netkeiba_enabled=true`(R9 前)で、後埋めをまだ投入していないか、投入から 6 時間たっていない | `waiting(netkeiba_corner_backfill)` | D+1 09:00 以降に、このレースの後埋めがまだ投入されていなければ `enqueue_race(rid, origin="corner_backfill", trace_id=…)`(持ち越した日も 1 回だけ)。netkeiba の通過順は翌日公開なので、日単位の更新が子として投入するのと同じもの |
| O5 | O4 の条件で、`netkeiba_enabled=false`(R9 後)か、後埋めの投入から 6 時間たった | `blocked(results_without_corners_netkeiba)` | none。todo: 178 段 3a の判断 |
| O6 | 成績の行が無い | — | 日単位でまとめる: `jra_ops.sh results D`(実行中の `jra_results` job があれば待つ) |

- O6 の action は、同じ D の O6 のレースが 1 つ以上あれば 1 回だけ実行する。日単位の最小試行間隔は 20 分。
- 最終発走 + 3 時間を過ぎても O6 のレースが残れば、通知する。
- 成績の行があり provenance が無いレースは、O3〜O5 に当てはまらない。その場合は `blocked(results_no_provenance)` として通知する(既存データの異常)。

## payouts — 払戻(最小試行間隔 20 分・適用後の確認は 3 時間ごと)

| # | 条件 | 判定 | action |
|---|---|---|---|
| P1 | 期待するレース集合が `unknown` | `unknown(calendar_unconfirmed)` | none |
| P2 | 期待する全レースに成績の行が無い | `waiting(awaiting_all_results)`。最終発走 + 3 時間を過ぎたら通知 | none(HJC を取らない) |
| P3 | HJC の行に `held` がある | `blocked(held_present)` | none。todo: `show-held D` → `apply-held <新版> --replaces <現行>` |
| P4 | 現行の版の `race_status` が期待する全レースで applied | `applied` | D+1 12:00 までは 3 時間ごとに `fetch D --kinds HJC`(確認) |
| P5 | 現行の版が載せるレース集合 ⊉ 期待するレース集合(部分版を適用済み) | `blocked(partial_version)` | 3 時間ごとに `fetch`(完全版が来れば P3 になる) |
| P6 | HJC の行が無い | — | `fetch D --kinds HJC`。`not_published` なら `waiting(not_published)` |
| P7 | `fetched` の行があり、`audit D --file-races HJC` の集合 ⊉ 期待するレース集合 | — | `payouts D --profile current`(部分版を適用する。D7)→ 次の tick で P5 |
| P8 | それ以外(`fetched`・集合が揃っている) | — | `payouts D --profile current` |

## sokuho — 速報版(最小試行間隔 20 分)

| # | 条件 | 判定 | action |
|---|---|---|---|
| S1 | 正式版の行がある | `applied` | none |
| S1' | 正式版の取得時刻(D の次の木曜 16:00)を過ぎ、速報版も無い | `disabled(formal_window)`(実装レビュー #11: applied とは表示しない) | none |
| S2 | SED 速報の行がある(`fetched` 以上) | `applied` | none |
| S3 | 期待する全レースに成績の行が無い | `waiting(awaiting_all_results)` | none |
| S4 | それ以外 | — | `fetch D --kinds SED`。`not_published` なら `waiting(not_published)` |

## formal — 正式版(最小試行間隔 30 分・適用後の確認は 3 時間ごと)

| # | 条件 | 判定 | action |
|---|---|---|---|
| F1 | 今 < D の次の木曜 16:00(`files.sed_edition` と同じ計算) | `waiting(not_yet)` | none |
| F2 | SED か SRB の行に `held` がある | `blocked(held_present)` | none |
| F3 | SED 正式の現行の版の `race_status` が期待する全レースで applied | `applied` | 公開から 7 日までは 3 時間ごとに `fetch`(確認) |
| F4 | SED 正式の行が無い | — | `fetch D --kinds SED SRB`。`not_published` なら `waiting(not_published)` |
| F5 | `pending(awaiting_official_results)` のレースがあり、正式版の取得から 24 時間を超えた | `blocked(awaiting_official_results)` | none。todo: 公式の成績を確かめるか、`--allow-before-official-results` を判断 |
| F6 | それ以外(未適用・pending のレースあり) | — | `results D --profile current`(CLI が D5 の待ちを行う) |

## masters — 騎手・調教師マスタ(最小試行間隔 30 分)

ファイル日付 FD = 配信日(木)+ 2 日。

| # | 条件 | 判定 | action |
|---|---|---|---|
| M1 | 今 < 配信日 16:30 | `waiting(not_yet)` | none |
| M2 | FD の KZA・CZA の行があり、`state.json` に照合の実行記録がある | `applied` | none(レビュー待ちがあれば、照合の時に通知済み) |
| M3 | FD の KZA か CZA の行が無い | — | `fetch FD --kinds KZA CZA`。`not_published` が FD 12:00 まで続いたら通知 |

(実装 2026-11-16)M2 は「KZA・CZA の行がある」だけで適用済みにし、M4(照合の dry-run)は行わない。`persons` の照合には、人が選ぶ入力(プロフィールの収集結果・対象コード)が要るため。出走表の前の人物ゲート(`unreviewed`)は entries の E6 が読み、そこで止めて通知する。

## 既存 CLI の結果を判定に戻す

判断層は、JSON のファイルごとの `reason_code`(contracts/cli.md)と終了コードを読む。

| 結果 | 扱い |
|---|---|
| `reason_code=not_published` | `waiting(not_published)`。失敗に数えない |
| `fetched` / `unchanged` / 終了 0 | 次の tick で証跡を確かめる |
| `held` | 次の tick の E2 / P3 / F2 で `blocked(held_present)` |
| `refused_auth` / `refused_rate` | `blocked(config_refused)`。すぐ通知し、設定の指紋を記録 |
| 終了 2 | `blocked(config_refused)`。すぐ通知 |
| 終了 3(busy) | `waiting(busy)`。失敗に数えない |
| `error` / 終了 1(上のどれでもない) / 時間切れ | 失敗。段ごとの連続失敗が 3 回で通知(続く間は毎回同じ通知キー=重複しない) |

(実装レビュー 2026-11-16)適用後の確認(recheck)の取得も、拒否されたら設定の指紋が変わるまで取り直さず、通知する。DB に 3 回続けて接続できなければ、1 回だけ通知する。

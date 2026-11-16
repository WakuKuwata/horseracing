# Research: 180 自動取得

2026-11-16(非開催日)に、コードと本番 DB(読み取りのみ)で事実を確かめた。

- spec の「既存手順に求める条件」5 件には、D5〜D9 で個別に答える。
- 同日の codex plan レビュー(16 件)で事実の誤りが見つかった。F3・F4・F11・F13 を訂正し、D3〜D11 を作り直した。採否は plan.md「plan レビュー」。

## 実測した事実

| # | 事実 | 確かめた場所 |
|---|---|---|
| F1 | 定期実行は 1 本も無い。cron は空。launchd は研究用の `jp.horseracing.forecast-adoption-20261107` だけ(15 分ごと・朝のバケットで day refresh) | `crontab -l`・`~/Library/LaunchAgents` |
| F2 | ops worker は「Operator-initiated only — NO scheduler/cron」 | `ops/…/worker.py` 冒頭 |
| F3 | **(訂正)** `jrdb-fetch` は毎回 `GET` する。fetcher は既知の版を渡されれば `HEAD` で比較できるが、CLI は渡していない。<br>• 404 は `not_published` を数えて**終了 0**。<br>• 401/403 は `FetchRefused` が `_run_job` に捕まり**終了 1**。<br>• `jrdb_files.size_bytes` は展開後の大きさで、配信 zip の Content-Length ではない。 | `jrdb/cli.py` 395〜440 行・`jrdb/fetch.py` |
| F4 | **(訂正)** レース単位の `race_status` を付けて、未適用レースだけ処理するのは `jrdb-entries` の KYI だけ(`unapplied_races` → `only_races`)。<br>• BAC・UKC は `race_status` が埋まらない。<br>• `jrdb-results` / `jrdb-payouts` は毎回、全レースを処理し直す(冪等な書込みなので値は変わらない)。<br>• `skipped` も再処理の対象になる。 | `jrdb/cli_write.py` 265〜340 行・`upsert_jrdb.unapplied_races` |
| F5 | `held` の承認は、未適用(`fetched`)の兄弟がいると `pending_version` で拒否される。例外は「未適用の速報 → 正式の承認」。異内容の新版は、速報→正式と日次→バックナンバー以外はすべて `held` になる。 | `jrdb/held.py` |
| F6 | 公式の成績の**成績行**は race-atomic の先着挿入。挿入した時だけ `race_field_provenance(field_group='results', source='jra_official')` を書く。既に成績があるレースでは成績行を書かない。体重・ラップ・払戻は別の処理で書く。 | `jra/upsert_jra.py` → `upsert._insert_results` |
| F7 | JRDB の SED(profile current)も race-atomic の先着挿入で、通過順を書かない。先に入ると provenance は `jrdb` になり、後から来る公式の成績は挿入されない。つまり通過順が空のまま残る。 | `jrdb/upsert_jrdb.py` 880〜930 行 |
| F8 | 本番の 11/07〜15 の `results` provenance は netkeiba 144 レースだけ。公式の `jra_results` job は date scope で 1 件 skipped(netkeiba が先着)。 | 本番 DB |
| F8b | **(追加)** netkeiba の成績は、通過順の公開を待たずに先着挿入する(通過順は翌日公開。memory「通過順は翌日公開」)。通過順は netkeiba の後埋め(`complete-corners`)で入る。したがって `results` の provenance が netkeiba でも、通過順が揃った証跡にはならない。R9 で netkeiba を止めると、この後埋めも止まる。 | `upsert.py` 1064 行付近・178 manual §3 |
| F9 | ops のレース単位の投入 `enqueue_race(session, race_id, origin, force, trace_id)` の動き:<br>• `manual_ui` 以外の origin は、待機中・実行中の job を**必ず再利用**する。<br>• `force=False` なら、鮮度窓(`CONFIG.fresh_seconds`)内の成功も再利用する。<br>• 再利用した job には新しい trace_id が付かない。<br>• origin は `manual_ui` / `daily_bulk` / `corner_backfill` だけ。<br>• HTTP の race refresh は `manual_ui` 固定。 | `ops/…/enqueue.py` 53〜125 行 |
| F10 | 予測の投入は発走済みのレースを `race_started` で拒む。公式経路は実行時に `results_due`(発走 + 10 分)を判定し直し、過ぎていれば成績の段に切り替える。`daily_bulk` の更新は、条件付きで日単位の期待回収率の再計算も投入する。 | `forecast_refresh.py`・`official_refresh.py`・`runner.py` 498 行付近 |
| F11 | **(訂正)** 公式サイトの索引は開催日ごとに(場・回・日次・日付)を返す(`navigate.day_links`)。`race_links` は単複オッズのページ専用で、場ごとのレース番号を一般に取る関数はまだ無い。 | `jra/navigate.py` |
| F12 | policy の鍵は `scripts/source_operations_172.py` の許可リストで検証され、wrapper の起動時に知らない鍵があると落ちる。全体停止の鍵 `collection_paused` が既にある。 | 同ファイル・`config/source-operations.json` |
| F13 | **(訂正)** JRDB の公開時刻(2026-11 の `jrdb_files.published_at`):<br>• BAC/KYI/UKC: 前日 15:32〜15:40<br>• HJC・SED/SRB 速報: 当日 16:44〜16:56(HJC は開催日の途中に部分版が出る。11/15 は 10:23 に 4 レース分)<br>• SED/SRB 正式: 木曜 11:30<br>• KZA/CZA: 木曜 16:41〜17:02<br>**ただし、正式版として分類されるのは、開催日の次の木曜 16:00 以降に取得したものだけ**(`files.sed_edition`)。11:30〜16:00 に取ると、中身が正式でも速報と分類される。同じ sha を取り直しても取得時刻は更新されない。 | 本番 DB・`jrdb/files.py` 93 行 |
| F14 | 他セッションの未コミット変更で、ops `config.py` の `predict_on_refresh` 既定が False になっている(main の共有 checkout)。これが入ると、更新後の予測の自動投入が止まる。tick のプロセスと常駐 worker で CONFIG が一致する保証も無い。 | 2026-11-15 の確認 |
| F15 | **(追加)** すべての writer は、書く前に `lock_race`(`races` 行の `FOR UPDATE`)を取り、取った後で状態を読み直してから書く。対象は JRDB・公式・netkeiba・ops worker の公式経路。同じレースへの書込みは、入口を問わずこの行ロックで直列になる。 | `upsert.lock_race` の docstring |

## 決定

### D1 起動: launchd のユーザーエージェント 1 本 + 判断層(ops パッケージ内)

- **起動のしかた**:
  - `~/Library/LaunchAgents/jp.horseracing.source-autopilot.plist` を置く。`StartInterval` 600 秒、`RunAtLoad`。
  - `scripts/autopilot.sh tick` を起動し、ops の venv で `python -m horseracing_ops.autopilot tick` を 1 回実行して終わる(常駐しない)。
  - スリープ中は起動されない。取りこぼしは、復帰後の起動で状態から拾い直す。
- **採らなかった案**: worker 内のスケジューラ、独立サービス、段ごとに別の launchd(codex 事前レビューのとおり)。
- **役割の分け方**: 判断層は ops パッケージに置く。DB の読み取りと `enqueue_race` を使うため。JRDB と JRA 公式の取得・書込みは、既存 wrapper(`scripts/jrdb_ops.sh` / `scripts/jra_ops.sh`)を subprocess で呼ぶ。wrapper の検査(policy・間隔・共有リミッタ・認証)を通すため。
- **導入の承認**: launchd の plist を置いて読み込むのは、持続する設定の追加にあたる。利用者の承認を取ってから行う。

### D2 状態: DB から毎回導き、DB には書かない

- 段の状態(適用済み/待ち/止まっている/不明)は、毎回の tick で DB の証跡から計算し直す。自動取得の表は作らない(migration なし)。
- DB の外に持つのは、DB から導けないものだけ。置き場所は `artifacts/autopilot/`(gitignore)。
  - `state.json` に置くもの:
    - 通知の送信記録
    - 最後の tick の時刻
    - 公式の開催情報のキャッシュ
    - 段ごとの試行記録: 最後の試行時刻・終了コード・理由コード・連続失敗数・拒否された時の設定の指紋
    - `masters` の照合の実行記録
  - `ticks.jsonl`: tick ごとの判断(FR-018)。
- 手動実行で済んだ段も、DB の証跡でそのまま「適用済み」に見える。

### D3 開催日の判定と、期待するレース集合(FR-003a・FR-023)

- **開催日の判定(`kind`)**: 公式の**出馬表の索引**(`day_links`)を正とする。

  | 判定 | 条件 |
  |---|---|
  | `open` | 索引に D がある |
  | `closed` | 取得に成功した索引が D を含む期間(索引に載る最初の日〜最後の日)を覆っていて、D が無い |
  | `unknown` | それ以外(索引が D の期間をまだ覆っていない・取得に失敗した) |

  - 「索引に載っていない」だけでは非開催にしない(codex plan 指摘 9)。
  - `races` に D の行がある日は、索引が取れなくても `open` とする。ただし期待するレース集合は確定しない。
- **期待するレース集合**: 次の A と B が一致した時だけ確定する。食い違えば `unknown`。
  - A: `races` の D のレース。開催中止・競走不成立は `race_status` で除く。
  - B: 公式の場ごとの開催日ページから読むレース番号の集合。**そのためのパーサを新しく書く**(`jra/calendar.py`)。今の `race_links` はオッズ専用で使えない(F11)。
- **取得の頻度**: 索引と場ごとのページは、D ごとに前日 12:00 以降に 1 回取り、`state.json` にキャッシュする。キャッシュの有効期限は次のとおり。
  - `open` が確定した後: その D については取り直さない。
  - `unknown` の間: 2 時間ごとに取り直す。
- **前日の夕方に索引が翌日を載せているか**は未確定。記録だけのモードでは外部を見ないので確かめられない(codex plan 指摘 16)。11/20(金)の夕方〜夜に、利用者の承認を得て `jra_ops.sh calendar 2026-11-21` を手で数回実行し、載る時刻を記録する。R8 の試験が始まる前なので、試験とは重ならない。
  - 載っていなければ、出馬表の取得・書込み(entries)は開催情報を待たずに進め、適用済みの判定だけ待つ。
- **開催日のコード変更禁止との関係**: 自動取得の判定は使わない。`unknown` の日も含め、利用者の判断のまま(D16)。
- **(実装 2026-11-16)開催候補日**: 上の厳密な `closed` の規則(索引が覆う期間で判定)では、索引が今の開催週しか覆わないため、毎週の月曜が `unknown` になる。そこで候補日を次に限る。
  - 候補にする日: 土日、公式の索引に載った日(月曜祝日は前日までに載る)、DB にレースか JRDB のファイルがある日。
  - 候補でない平日: `closed` として扱い、ポーリングも通知もしない。
  - 候補日で合図が無い日: `unknown` のまま。`closed` とは扱わない。
  - 月曜祝日が前日 15:00 までに索引へ載らなければ、出馬表の取得は載った後に始まる。11/20 の実測で確かめる。

### D4 段の一覧と、適用済みの証跡

判定は [contracts/stages.md](contracts/stages.md) の判定表を上から評価し、最初に当てはまった行で決める。

| 段 | 着手条件 | 適用済みの証跡(期待する全レースについて) | 呼ぶもの |
|---|---|---|---|
| `entries` 前日の出馬表 | D−1 の 15:00 以降 | KYI の現行の版の `race_status` が applied、かつ `race_field_provenance(race_static)` が `jrdb`。BAC は `race_status` を持たないので、race_static の provenance で代える(codex plan 指摘 3) | `jrdb_ops.sh fetch D --kinds BAC KYI UKC` → `audit D` → `entries D --profile current` |
| `race_refresh` 当日の更新 | 各レースの発走 60 分前〜発走 5 分前 | そのレースに次の 3 つを満たす `refresh_race` job がある(D8)<br>• **発走 60 分前以降に開始**した<br>• SUCCEEDED<br>• summary に単複オッズの採用と `predict_job_id` がある | `enqueue_race(rid, origin="daily_bulk", force=True, trace_id=…)` |
| `official_results` 公式の成績 | そのレースの発走 + 10 分以降 | 成績の行があり、かつ**着順のある全馬に通過順がある**(D4a) | `jra_ops.sh results D` |
| `payouts` 払戻 | 期待する全レースに成績の行がある(D7) | HJC の現行の版の `race_status` が期待する全レースで applied | `jrdb_ops.sh fetch D --kinds HJC` → (D7 の検査)→ `payouts D --profile current` |
| `sokuho` 速報版 | `payouts` と同じ | SED の速報版の行がある(`fetched` 以上)。または正式版がある | `jrdb_ops.sh fetch D --kinds SED` |
| `formal` 正式版 | **D の次の木曜 16:00 以降**(`files.sed_edition` と同じ計算・F13) | SED 正式の現行の版の `race_status` が期待する全レースで applied | `jrdb_ops.sh fetch D --kinds SED SRB` → `results D --profile current`(D5) |
| `masters` 騎手・調教師マスタ | 配信日(木)16:30 以降 | ファイル日付(D5b)の KZA/CZA の行がある(実装 2026-11-16: 照合の dry-run は行わない。contracts/stages.md の M 行の注) | `jrdb_ops.sh fetch <ファイル日付> --kinds KZA CZA` |

#### D4a 公式の成績の証跡は「通過順が揃ったこと」で見る

`results` の provenance は使わない。netkeiba は通過順を待たずに先着するため、provenance だけでは足りない(F8b・codex plan 指摘 2)。

- **適用済みの判定**: そのレースの `race_results` で、`finish_order` を持つ(着順のある)全馬の `corner_orders` が空でないこと。
- **対象外の馬**: 競走中止・取消・除外の馬は `finish_order` を持たないので、判定の対象外になる。これで正当な欠測による永久保留を避ける。
- **止まっている扱い**: 成績の行があって通過順が欠けているレースのうち、成績の源(provenance)が `jrdb` か `netkeiba` で、公式の成績では挿入できないものは `blocked` にする。
  - 理由コードは源が `jrdb` なら `results_without_corners_jrdb`、`netkeiba` なら `results_without_corners_netkeiba`。
  - netkeiba の場合は、R9 前なら後埋め(`corner_backfill`)を D+1 09:00 以降に投入して待つ(D+1 18:00 まで `waiting`)。R9 後は止まる。
  - 修復は 178 段 3a の判断で、範囲外。通知して人に回す。

#### D5b 騎手・調教師マスタの配信日とファイル日付

- **ファイル日付**: KZA/CZA のファイル名と `jrdb_files.data_date` は配信日(木)の翌々日(土)の日付(178 manual)。`fetch` と DB の照合はファイル日付を使う。
- **配信日(木)**: 着手時刻の計算にだけ使う。
- 祝日を含む週で木曜以外に配信された場合は、`not_published` が続く。土曜の 12:00 まで続いたら通知する。

### D5 正式版はレースを選んで書く(既存手順に求める条件 3)

`jrdb-results` は今、全レースを書き直す(F4)。そのため「待ち」は、状態の定義と一緒に足す(codex plan 指摘 1)。

- **対象の選び方**: 正式版の各レースのうち、`race_status` が applied でないものだけを処理する。entries と同じく `unapplied_races` を使う。applied のレースは書き直さない。
- **待ち**: 対象のレースのうち、D4a の証跡(着順のある全馬に通過順)が無いものは書かない。`race_status` には `pending`(reason `awaiting_official_results`)を付ける。
  - `pending` は `applied` ではないので、次の実行で再び対象になる。
  - 既に applied のレースを `pending` で上書きしない。`merge_race_status` は applied を残す。
- **SRB への伝播**: 同じ配信の SRB の `race_status` には、SED と同じレース別の状態(applied / pending)を写す(既存の伝播処理を pending に広げる)。
- **ファイル全体の状態**: `file_status` の集約に `pending` を足す。
  - pending が 1 件でもあれば `partially_applied` とする。全レースが applied になれば `applied`。
  - 既存の集約規則(applied / partially_applied / failed)は変えない。
- **既定で有効**: 手動の実行も同じ順序を守る。緊急時は `--allow-before-official-results` で外し、summary に記録する。
- R9 前は、netkeiba の後埋めで木曜には通過順が揃っているので、待ちは事実上何も止めない。

### D6 人物ゲート

- `entries` の前に `jrdb_ops.sh audit D` の `stage.persons.ready` を読む。false なら書かず、`unreviewed` の件数を通知する。
- 人がレビューを済ませると ready が true になり、次の tick で書く(FR-014)。

### D7 払戻: 全レースの成績を確かめてから取り、部分版は「適用してから人が新版を承認」で回す

- **取る条件**: HJC の取得は、期待する全レースに成績の行がある時だけ。経過時間は通知の基準(最終発走 + 3 時間)にだけ使う。
- **版の中身の検査**: 取得後、writer の前に次の 2 つを比べる。足りなければ部分版とする。
  - 版が載せる race_id の集合。`jrdb_ops.sh audit D --file-races HJC` で出す(新規・読み取り専用・件数ではなく race_id の集合)。
  - 期待するレース集合。
- **部分版の扱い**(codex plan 指摘 8): 部分版を `fetched` のまま残すと、後から来る完全版の承認が `pending_version` で拒否される(F5)。
  1. 自動取得は部分版を**そのまま適用する**(`payouts D`)。載っているレースの値は正しく、11/15 の手動解消と同じ手順になる。
  2. そのうえで `blocked(partial_version)` として通知する。
  3. 完全版が出たら `held` になる。人が `apply-held <新版> --replaces <部分版>` で承認する。
- **部分版を取らないことが一次の防御**、取ってしまった時の回収が二次の防御。spec の条件 4(部分版の後でも完全版を妨げない)は、既存の `held` 契約を変えずに、この手順で満たす。
- **採らなかった案**(別 feature 候補): 上位集合の新版を自動で入れ替える規則。178 の INV-F2 を変えるため。

### D8 当日の更新(既存手順に求める条件 1)

- **投入**: ops の `enqueue_race` を直接呼ぶ。指定は次のとおり。
  - `origin="daily_bulk"`
  - `force=True`: 鮮度窓で、発走 60 分前より前の成功を再利用させない(codex plan 指摘 10)。
  - `trace_id="autopilot:<tick_id>"`
- **戻り値の記録**: 戻り値の `(job, reused)` を `state.json` に記録する。
  - 待機中・実行中の job が再利用された場合は、その job を待つ。trace_id が付かなくてもよい。
- **適用済みの証跡**: そのレースの `refresh_race` job で、次の 3 つを満たすもの。
  - 開始が発走 60 分前以降
  - SUCCEEDED
  - summary に次の 2 つがある
    - 単複オッズの採用: `odds_written_by` などのオッズ段の成功
    - `predict_job_id`
  - PARTIAL(オッズ失敗)は適用済みにしない。
- **予測の設定の確認**: 予測が作られたかは、tick の CONFIG ではなく、job の summary の `predict_job_id` で見る(worker 側の実効設定・F14)。オッズは成功したのに `predict_job_id` が無い job が 2 回続いたら、`blocked(predict_not_enqueued)` として通知する。
- **投入の時刻**: 各レースで、発走 60 分前以降の最初の tick で 1 回。その投入が 30 分以内に適用済みにならなければ、もう 1 回だけ。発走 5 分前を過ぎたら投入しない。
- **副作用**: `daily_bulk` の更新は、条件付きで日単位の期待回収率の再計算も投入する(F10)。これは日単位の一括更新と同じ既存の動きで、許容する。日単位の更新が行う通過順の後埋めは、レース単位の投入では走らない。通過順は D4a で見る。
- **待機中に発走を過ぎた場合**: F10 により予測は作られない(失効は新しく作らない)。
- **スリープ復帰**: 発走 5 分前を過ぎたレースは飛ばし、停止の記録に載せる(FR-024)。

### D9 入口をまたぐ排他(既存手順に求める条件 5)

codex plan 指摘 6・7 を受けて、CLI ごとの細かい鍵はやめ、2 層にした。

- **データ層(既存)**: 同じレースへの書込みは、入口を問わず `lock_race`(行の `FOR UPDATE`)で直列になる。対象は JRDB・公式・netkeiba・worker の公式経路(F15)。
  - 成績は race-atomic の先着挿入なので、二重には挿入されない。
  - 払戻・オッズ・体重は、行ロックの後で状態を読み直してから書く。
  - これで FR-005a の「二重に書かない」は、新しい鍵なしで成り立つ。
- **版の層(新規)**: JRDB のファイルの版の状態遷移を、data_date 単位の 1 つの advisory lock で覆う。状態遷移は fetch による `fetched`/`held`、writer による `applied`、`apply-held` による `superseded` の 3 つ。BAC/UKC の承認が KYI を、SRB の承認が SED を開き直すことがある。そのため kind 単位ではなく日付単位にする。
  - **鍵**: 2 つの int を取る形の `pg_try_advisory_lock(<namespace>, <yyyymmdd>)`。namespace は既存の鍵と重ならない定数 `0x180A`。既存の `enqueue` / worker の鍵は 1 つの bigint の形で、別の空間になる。
  - **接続**: 専用の接続(プールに戻さない)で取る。`finally` で `pg_advisory_unlock` し、接続を閉じる。
  - **取れない時**: 取得も書込みもせず、終了コード 3(busy)で終わる。
  - **対象のコマンド**: `jrdb-fetch`(日次)・JRDB の 4 つの writer・`apply-held`。年度パックは年単位の別キー `<namespace>, <yyyy0000>`。
  - **親子の取り合いを避ける**: 自動取得の判断層は、この鍵を自分では取らない。子の CLI が取る。
- **JRA 公式の CLI**: 新しい鍵を足さない。
  - 書込みはデータ層で守られる。
  - 同時に 2 つ走った時の重複要求は、共有リミッタが間隔を保つので、礼儀上の害は「同じページを 2 回」にとどまる。
  - 自動取得は、実行中の `jra_results` job があれば待つ。
- **起動全体**: `artifacts/autopilot/tick.lock` を fcntl でロックし、自動取得どうしの多重起動を防ぐ(FR-005)。子プロセスをすべて回収してから外す(D11)。

### D10 適用後の確認(FR-003b)

- `HEAD` での比較は既存の CLI に無い(F3)。そのため、確認は `fetch` の再実行で行う。
  - 同じ sha なら、ingest は何もしない。
  - 違えば既存の規則どおり、速報→正式は自動、それ以外は `held` になって通知する。
- **間隔と期限**: 要求の数を抑えるため、確認の間隔は 3 時間にする。期限は次のとおり。
  - HJC: D+1 の 12:00
  - SED 正式: 公開から 7 日
  - HJC は 1 開催日あたり最大 5 回程度の GET になる。
- 公式の成績と出馬表は確認しない。出馬表の変更は、当日の変更情報で反映される。

### D11 既存 CLI の結果の読み方と、時間の上限

- **終了コードだけでは足りない**(F3・codex plan 指摘 13)。404 は終了 0、認証拒否は終了 1 になるため。
- **理由コードを足す**: 既存 CLI の JSON に、ファイルごとの `reason_code` を足す。
  - 語彙: `not_published` / `fetched` / `unchanged` / `held` / `refused_auth` / `refused_rate` / `busy` / `error`
  - 判断層はこの理由コードで判定する。
  - `refused_auth` / `refused_rate` は、すぐ `blocked(config_refused)` として通知する。この時、設定の指紋(`config/.env.jrdb` と policy の mtime)を記録する。指紋が変わるまで再試行しない。
- **連続失敗**: 段ごとの連続失敗数(`error` と終了 1)を `state.json` に持つ。3 回で通知する。
- **時間の上限**(codex plan 指摘 15):
  - tick 全体の予算は 9 分。
  - 各コマンドの上限は「残りの予算 − 30 秒」。
  - 上限に来たら、子のプロセスグループ全体に SIGTERM を送り、10 秒後に SIGKILL する。全員を回収してから `tick.lock` を外す。
  - 打ち切ったコマンドは失敗として数える。続きは次の tick で、未適用のレースから再開する(F4・D5)。
  - 1 回の tick で実行するコマンドは、優先度の高い順に予算の範囲まで。優先度は `payouts` > `official_results` > `entries` > `formal` > `sokuho` > `masters`。`race_refresh` はキューに積むだけで、時間を使わない。

### D12 設定(停止スイッチ・記録だけのモード)

`config/source-operations.json` に次の鍵を足す。`scripts/source_operations_172.py` の許可リストにも足す。

```json
"autopilot_enabled": false,
"autopilot_mode": "record",
"autopilot_stages": {"entries": false, "race_refresh": false, "official_results": false, "payouts": false, "sokuho": false, "formal": false, "masters": false}
```

- 鍵は tick ごとに読む。既存の `collection_paused: true` も全体停止として尊重する。
- **導入順**: 許可リストを先にマージし、その後で鍵を書く。逆にすると、既存の wrapper が知らない鍵で落ちる(F12)。
- **live への切替**(codex plan 指摘 16):
  1. `autopilot_enabled: false` のまま、`autopilot_mode: "live"` と有効にする段を 1 回の編集で書く。
  2. その後で `autopilot_enabled: true` にする。
  3. 段の追加も同じ手順にする。全段が true の例は文書に置かない。

### D13 通知と状態の表示

- **通知**: `osascript` によるデスクトップ通知。本文は段・日付・理由コード・利用者がやること。会員 URL・配信物・認証情報は入れない。
- **重複の抑止**: (段, 日付, 理由) ごとに初回の時刻を持ち、督促は初回 + 12 時間に 1 回。
- **状態の表示**: `status [--date D] [--json]` が、日付×段の表を DB から計算し直して出す。admin 画面への表示は範囲外。

### D14 停止の検知(FR-024)

- tick の開始時に、前回の tick からの間隔を見る。25 分を超え、その間に開催日の「最初のレースの発走 60 分前〜最終レースの発走」が重なっていれば、その区間を停止の記録に残す。
- 区間に更新の窓があったのに証跡の無いレースを数え、復帰後の通知を 1 回出す。

### D15 記録だけのモード(FR-022)

- 外部への要求は 0 件にする。wrapper の起動・開催情報の取得もしない。
- DB への書込みも 0 件にする。`enqueue_race` も呼ばない。
- DB の読み取りはする。外部を見ないと分からない条件(公開済みか・開催情報)は `unknown(record_mode)` と記録する。開催情報は、キャッシュがあれば使う。
- R8 の週末(11/21〜23)はこのモードで動かす。前日の索引に載る時刻の実測は、D3 のとおり 11/20 に手で行う。

### D16 開催日のコード変更

- 自動取得は main の作業ツリーから import する(launchd は live checkout を指す)。そのため既存の「開催日にコードを変えない」規則が、自動取得にもそのまま効く。
- 開催日かどうかは、これまでどおり利用者が判断する。自動取得の `kind` は、コード変更の可否には使わない。

## spec から外れた点

- spec の「既存手順に求める条件」は、次の 2 点を変えた。
  - 条件 3「正式版をレースを選んで書く」は、writer 側の待ちとして入れる(D5)。
  - 条件 4「部分版の後でも完全版を妨げない」は、既存の `held` 契約を変えず、部分版の適用 → 人の承認の手順で満たす(D7)。
- spec の Assumptions の公開時刻「正式版は木曜 11:30」は公開時刻としては正しい。ただし取得は 16:00 以降にする(F13)。

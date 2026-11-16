# Tasks: JRA 公式・JRDB の取得を常時自動で回す(180)

**Input**: `specs/180-source-autopilot/` の spec.md・plan.md・research.md(F1〜F15・D1〜D16)・data-model.md・contracts/(stages.md・cli.md・state-files.md)・quickstart.md

**Tests**: 必須。constitution の品質ゲートと spec SC-009 のため。各 story でテストを先に書き、落ちることを確かめてから実装する。

**作業場所**: worktree `.claude/worktrees/180-source-autopilot` の中だけで作業する。共有 checkout(`/Users/kuwatawaku/workspace/horseracing`)には触らない。

**印**:
- **🔒**: 利用者の承認が要る。対象は本番の設定の書換え・launchd への登録・公式サイトへの手動の要求・本番 DB への接続を伴う live 実行。
- **🏇**: 開催日に行わない(開催カレンダーで判断)。

**守ること(全タスク共通)**:
- `git add -A` は使わない。コミットは利用者が求めた時だけ。
- 会員 URL・認証情報・配信ファイルの中身を、repo・テスト fixture・ログ・記録に置かない。テストは公開サンプルと合成データだけで書く。
- `scrape/src/horseracing_scrape/jrdb/fetch.py` と `scrape/tests/unit/test_jrdb_fetch.py` は、他セッション(179)が main で未コミットの変更を持っている。本 feature では**編集しない**。`reason_code` は `jrdb/cli.py` の側で付ける。
- `ops/src/horseracing_ops/config.py` は、他セッションが main で `predict_on_refresh` を変えている。本 feature では**編集しない**(読むだけ)。
- 各 Phase の終わりに、そのパッケージで `uv run pytest -q <新規テスト>` と `uv run ruff check` を回す。緑になったタスクだけ `- [x]` にする。

## Path Conventions

| 内容 | 場所 |
|---|---|
| ops の判断層 | `ops/src/horseracing_ops/autopilot/` |
| ops のテスト | `ops/tests/unit/`・`ops/tests/integration/`(`pytestmark = pytest.mark.integration`・testcontainers) |
| scrape の変更 | `scrape/src/horseracing_scrape/jrdb/`・`scrape/src/horseracing_scrape/jra/` |
| scrape のテスト | `scrape/tests/unit/`・`scrape/tests/integration/` |
| policy の許可リスト | `scripts/source_operations_172.py`(テストは `scripts/tests/`) |

---

## Phase 1: Setup

- [x] T001 `ops/src/horseracing_ops/autopilot/` に空のモジュールを作る: `__init__.py`・`__main__.py`(argparse の骨組みで `tick` / `status` / `render-plist` を受け、未実装なら終了 2)。あわせて `ops/tests/unit/autopilot_fixtures.py` に、時刻(JST)と開催日を作る小さな helper を置く。
- [x] T002 [P] `.gitignore` に `artifacts/autopilot/` が含まれることを確かめる(`artifacts/` の既存の行で覆われていれば変更しない)。結果は tasks.md の本行に追記する。
  - 結果: `.gitignore` の `artifacts/` と `/artifacts` で覆われている。変更なし。
- [x] T003 [P] `scripts/autopilot.sh` を作る。`scripts/jrdb_ops.sh` と同型で、次を行う。
  - `ROOT` を絶対パスで解決する。
  - `DATABASE_URL` の既定は `jrdb_ops.sh` と同じ値。
  - `exec "$ROOT/ops/.venv/bin/python" -m horseracing_ops.autopilot "$@"`
  - 先頭のコメントに、サブコマンドの一覧を contracts/cli.md の順で書く。

---

## Phase 2: Foundational(すべての story の前提)

**目的**: 7 つのうち複数の段が使う部品と、既存手順の側の変更。

### scrape の変更(自動取得が無くても手動運用を安全にする・単独でマージできる)

- [x] T004 [P] テストを先に書く: `scrape/tests/unit/test_jrdb_version_lock.py`。確かめることは次の 5 つ。testcontainers の DB を使うので、`integration` 印を付けて `scrape/tests/integration/` に置いてもよい。
  - 同じ data_date で 2 つ目の取得が失敗する(終了コード 3・要求 0・書込み 0)。
  - 違う日付は取れる。
  - 年度パックは `<yyyy>0000` のキーになる。
  - `finally` で unlock し、接続を閉じる。プールに戻らない。
  - 鍵は 2 int の形 `(0x180A, yyyymmdd)` で、既存の 1 bigint の鍵と衝突しない。
  - lock の専用接続は、writer が実際に使う session の bind(engine の URL)から作る。`args.database_url=None` で試験 DB の `session_factory` を渡した場合も、同じ DB を lock する。
- [x] T005 `scrape/src/horseracing_scrape/jrdb/version_lock.py` を実装する(research D9・contracts/cli.md (1))。
  - `with jrdb_version_lock(engine_or_url, dates) as ok:` の形にする。引数は session_factory の bind から渡す(T004 の最後の項目)。
  - 取得済みの範囲を表す `held_dates` を持ち、内側の呼出しが同じ日付を再び取ろうとした時は取り直さずに通す(再入可能)。
  - 専用の `psycopg` 接続を使う。
  - 日付は昇順で取る。1 つでも取れなければ、取れた分を外して `ok=False`。
- [x] T006 `jrdb-fetch`(日次・`--archive`)・`jrdb-apply-held` を lock で包む: `scrape/src/horseracing_scrape/jrdb/cli.py`。
  - 取れない時は `{"exit_code": 3, "error": "busy: jrdb <date>"}` を出して 3 で終わる。
  - `--show-held`(読み取り)は包まない。
  - `run_apply_held` は承認の後に `run_write` を呼ぶ。外側の `apply-held` が lock を取り、内側の writer は取得済みの範囲で走る(T005 の再入)。統合テスト `scrape/tests/integration/test_jrdb_apply_held_lock.py` で、apply-held → 内部 writer が終了 3 にならないこと、別プロセスの fetch は終了 3 になることを確かめる。
- [x] T007 4 つの JRDB writer(`jrdb-entries` / `jrdb-prerace` / `jrdb-results` / `jrdb-payouts`)を lock で包む: `scrape/src/horseracing_scrape/jrdb/cli_write.py` の `run_write`。
  - `jrdb-audit` は読み取りなので包まない。
  - 既存のテスト(`scrape/tests/integration/test_jrdb_*`)が緑のままであることを確かめる。
- [x] T008 [P] テストを先に書く: `scrape/tests/unit/test_jrdb_fetch_reason_code.py`。fetcher を差し替え、各結果について `files[].reason_code` が期待どおりで、終了コードが既存どおり(404 → 0、401 → 1)であることを確かめる。
  - 404 → `not_published`
  - 401/403 → `refused_auth`
  - 429/503 → `refused_rate`
  - 同 sha → `unchanged`
  - 新しい版 → `fetched`
  - 異内容 → `held`
  - その他の例外 → `error`
  - 実装: DB を使うため `scrape/tests/integration/test_jrdb_fetch_reason_code.py` に置いた(unit ではない)。`reason_code` は `jobs[]` の各要素に付く(1 取得対象=1 job・contracts/cli.md (2) に注記)。
- [x] T009 `reason_code` を実装する: `scrape/src/horseracing_scrape/jrdb/cli.py` の `work` と結果の JSON の組み立て(contracts/cli.md (2))。**`jrdb/fetch.py` は編集しない**。`FetchRefused` の status は `cli.py` の側で読み分ける。
- [x] T010 [P] テストを先に書く: `scrape/tests/integration/test_jrdb_results_wait_official.py`。確かめることは次の 7 つ。
  - (a) 通過順の揃っていないレースは書かれず、`race_status` が `pending/awaiting_official_results` になる。
  - (b) 既に applied のレースは、2 回目の実行で書き直されず、pending で上書きされない。
  - (c) 通過順が入った後の再実行で、pending のレースが書かれ applied になる。
  - (d) 同じ配信の SRB に、SED と同じレース別の状態が写る。
  - (e) `file_status` は pending があれば `partially_applied`、全レース applied で `applied`。
  - (f) `--allow-before-official-results` で待ちが外れ、summary に `official_wait_overridden` が残る。
  - (g) profile `jrdb_canonical` では待たない。
  - (h) applied と pending が混在するケースで、summary の `awaiting_official_results` の件数と、override した時の対象レース数を確かめる。
- [x] T010a 既存テストの前提を更新する: `scrape/tests/integration/test_jrdb_held_apply.py`(357 行付近)など、公式の成績なしで正式 SED/SRB が applied になることを期待するテスト。テストの目的を保つよう、事前に通過順つきの成績を投入する。待ちの検証は T010 で行う。更新したファイルを本行に列挙する。
  - 更新: `scrape/tests/integration/test_jrdb_held_apply.py::test_results_read_the_srb_of_the_same_archive_and_mark_it_applied` に `allow_before_official_results=True` を付けた(SRB の対の検査が目的のため)。ほかに live の `source_trial.ingest_step` も同じ指定にした(試験は JRDB の日次ファイルだけを成績源として再生するため・コードに理由を注記)。
- [x] T011 `jrdb-results` の待ちを実装する(research D5・contracts/cli.md (3))。触るのは次の 2 ファイル。
  - `scrape/src/horseracing_scrape/jrdb/cli_write.py`
    - results の分岐でも `unapplied_races` を使い、対象を未適用のレースに絞る。
    - 判定「着順のある全馬に `corner_orders`」を 1 か所の関数にまとめる。ops の T017 と同じ定義にする。
    - `--allow-before-official-results` の引数を足す。
    - SRB への伝播を pending に広げる。
  - `scrape/src/horseracing_scrape/jrdb/upsert_jrdb.py`
    - `upsert_jrdb_results` に `only_races` と `wait_for_corners` を足す。
    - `RaceStatus.file_status` と `merge_race_status` で pending を扱う(applied を上書きしない)。
- [x] T012 [P] テストを先に書く: `scrape/tests/integration/test_jrdb_audit_file_races.py`。`audit D --file-races HJC` が、`fetched` / `held` / 現行の各行について race_id の集合を返すこと(要求 0・会員 URL を含まない)を確かめる。
- [x] T013 `audit --file-races KIND` を実装する: `scrape/src/horseracing_scrape/jrdb/cli_write.py` の `run_audit` と引数の定義、`scripts/jrdb_ops.sh` の usage(contracts/cli.md (4))。
- [x] T014 [P] テストを先に書く: `scrape/tests/unit/test_jra_calendar.py`。既存の fixture を使う。
  - fixture: `scrape/tests/fixtures/jra/index_d_20261101.sjis.html`・`daylist_d_tokyo_20261101.sjis.html`・`entries_tokyo_20261101.sjis.html`
  - 次の 3 つを確かめる。
    - 索引から `covered_from` / `covered_to` と開催日の一覧を読む。
    - 載っている日について、場ごとのページからレース番号の集合を読む。
    - 載っていない日は `listed: false` になる。
  - レース番号の集合は、既存の出馬表のパーサ(`jra/parse/entries`)の結果から作ってよい。新しいパーサを書く場合は、その旨を本行に追記する。
  - 実装: 場ごとのレース番号は既存の `parse_entries_day` から作った(新しいパーサは書いていない)。要求数は 1 + 2×場数(索引・開催日一覧・全レース)。
- [x] T015 `jra_calendar(fetcher, date)` を実装する: `scrape/src/horseracing_scrape/jra/calendar.py`。CLI は `jra-calendar` として `scrape/src/horseracing_scrape/jra/cli.py` に置き、`scripts/jra_ops.sh` の `case` と usage に `calendar` を足す。
  - DB に書かない。job 行も作らない。
  - 共有リミッタを通す。
  - 要求数を JSON の `requests_sent` に出す。
- [x] T016 [P] policy の鍵 `autopilot_enabled` / `autopilot_mode` / `autopilot_stages` を、許可リストと型検査に足す: `scripts/source_operations_172.py`。テストは `scripts/tests/test_source_operations_180_keys.py`(新規)。
  - 7 つの段名がちょうど揃っていない時と、型が違う時は落ちる。
  - 鍵が無い時は既定(停止)になる。
  - **本番の `config/source-operations.json` はまだ書かない**(T060 🔒)。

### ops の判断層の土台

- [x] T017 [P] テストを先に書く: `ops/tests/unit/test_autopilot_policy.py`(設定の読み取り)と `ops/tests/unit/test_autopilot_state.py`(状態ファイル)。
  - 設定の読み取り:
    - 鍵が無ければ停止として読む。
    - `collection_paused=true` は全体停止になる。
    - 設定の指紋が mtime の組だけで、中身を含まない。
  - 状態ファイル:
    - 書き込みが原子的(一時ファイル → rename)。
    - 壊れた・無い `state.json` は空として読む。
    - 30 日より古い項目を捨てる。
    - `ticks-YYYYMM.jsonl` に追記する。
- [x] T018 `ops/src/horseracing_ops/autopilot/policy.py` を実装する。読むものは次の 3 つ。
  - `config/source-operations.json` の autopilot の鍵と `collection_paused`
  - `netkeiba_enabled`
  - 設定の指紋
- [x] T019 `ops/src/horseracing_ops/autopilot/state.py` を実装する(contracts/state-files.md)。
  - `tick.lock` は `fcntl.flock` の非ブロッキング。
  - `StateFile.load/save`
  - `TickLog.append`
- [x] T020 [P] テストを先に書く: `ops/tests/integration/test_autopilot_evidence.py`。合成した races・race_horses・race_results・race_field_provenance・jrdb_files・ingestion_jobs から、data-model.md「DB から読む証跡」の各項目を正しく読めることを確かめる。
  - KYI の race_status
  - race_static の provenance
  - 着順のある全馬の通過順(競走中止の馬は対象外)
  - results の provenance
  - HJC の現行の版
  - `refresh_race` の開始時刻・summary
  - 実行中の `jra_results`
  - 期待するレース集合の不一致
- [x] T021 `ops/src/horseracing_ops/autopilot/evidence.py` を実装する。
  - 読み取り専用の SELECT だけを使う。テストでは、証跡の読み取りを `SET TRANSACTION READ ONLY` のトランザクションで行い、書込みがあれば DB がエラーにすることで確かめる。
  - 通過順の判定は T011 と同じ定義にする。scrape 側の関数を import してよい。
- [x] T022 [P] テストを先に書く: `ops/tests/unit/test_autopilot_calendar.py`。research D3 の判定を確かめる。
  - 索引に D がある → `open`
  - 索引の期間が D を覆い、D が無く、`races` にも無い → `closed`
  - 期間が覆っていない・取得の失敗 → `unknown`
  - `races` があれば索引が無くても `open`。ただし集合は未確定。
  - 集合の一致 / 不一致
  - キャッシュの有効期限(`open` は取り直さない・`unknown` は 2 時間)
  - 記録だけのモードはキャッシュだけを使う。
- [x] T023 `ops/src/horseracing_ops/autopilot/calendar.py` を実装する。
  - 開催情報の取得は `scripts/jra_ops.sh calendar D` の subprocess で行う。actions の実行器(T025)を使うので、**T024 → T025 → T023 の順**に行う。
  - 結果を `state.json` の `calendar` にキャッシュする。
- [x] T024 [P] テストを先に書く: `ops/tests/unit/test_autopilot_actions.py`。確かめることは次の 5 つ。
  - 子のプロセスグループが残り予算で打ち切られ、SIGTERM → 10 秒 → SIGKILL で全員回収される。
  - JSON から許可リストの鍵だけを写す。実際の wrapper と同じ出力(stdout に `HH:MM:SS …` のログ行が先にあり、最後に JSON)を偽コマンドで再現し、解析と秘匿化を確かめる。
  - `reason_code` と終了コードが contracts/stages.md「既存 CLI の結果を判定に戻す」どおりに分類される。
  - 記録だけのモードでは subprocess も `enqueue_race` も呼ばれない。
  - 予算内で、優先度順(payouts > official_results > entries > formal > sokuho > masters)に実行される。
- [x] T025 `ops/src/horseracing_ops/autopilot/actions.py` を実装する(research D11)。
  - `run_wrapper(cmd, args, budget) -> ActionResult`: `start_new_session=True` で起動し、プロセスグループを kill する。
  - `enqueue_refresh(...)`
  - 実行の順序を決めるスケジューラ
- [x] T026 [P] テストを先に書く: `ops/tests/unit/test_autopilot_redaction.py`。`ticks.jsonl`・`state.json`・通知の本文・`status` の出力に、次のどれも含まれないことを確かめる。
  - `jrdb.com/member`・`http`
  - env の `JRDB_MEMBER_*` の値(テストでは偽の値を入れる)
  - 配信ファイルの行の断片
- [x] T027 `ops/src/horseracing_ops/autopilot/stages.py` の骨組みを作る。
  - `Verdict` の型(state / reason / action / races_done / races_expected / last_success_at / operator_todo)
  - 共通の判定 C1〜C7(contracts/stages.md)
  - 段の関数を登録する表
  - 段の中身は各 story で足す。共通判定の unit テストは `ops/tests/unit/test_autopilot_stages_common.py`。

**Checkpoint**: scrape の変更が単独で緑になり、既存の JRDB・JRA のテストも緑のまま。ops の土台(policy・state・evidence・calendar・actions・共通判定)が緑。

---

## Phase 3: User Story 5 — 状態が一目で分かり、いつでも止められる(P1)🎯 MVP の一部

**Goal**: 停止スイッチ・記録だけのモード・状態の表示・通知の重複抑止・停止の検知。

**Independent Test**: 記録だけのモードで 1 開催日の合成データを回す。外部への要求も DB への書込みも 0 件で、段ごとの「やるはずだったこと」が記録されることを確かめる。停止スイッチを切った直後の tick で投入が 0 件になることも確かめる。

- [x] T028 [P] [US5] テストを先に書く: `ops/tests/unit/test_autopilot_notify.py`。
  - 初回の停止通知・督促(初回 + 12 時間に 1 回)・復帰後の通知の 3 種類
  - 送信回数を固定して確かめる。同じ (日付, 段, 理由) について次の 4 つ。
    - 初回: 1 通
    - 12 時間未満の tick: 0 通
    - 12 時間に達した tick: 督促 1 通(以後は送らない)
    - 理由が消えた後に再発: 新しい初回として 1 通
  - 理由が消えたら `cleared_at` を付ける。
  - `osascript` の呼び出しは差し替えて確かめる。
- [x] T029 [US5] `ops/src/horseracing_ops/autopilot/notify.py` を実装する(research D13)。
  - 本文は段・日付・理由コード・やること。
  - `osascript` に渡す文字列はエスケープする。
- [x] T030 [P] [US5] テストを先に書く: `ops/tests/unit/test_autopilot_outage.py`。
  - 前回の tick から 25 分を超え、開催日の更新の窓に重なる区間を記録する。
  - その区間に窓のあったレースのうち、証跡の無いものを数える。
  - 復帰後の通知を 1 回だけ出す(research D14)。
- [x] T031 [US5] 停止の検知を `ops/src/horseracing_ops/autopilot/tick.py`(新規)の tick 開始処理に実装する。
- [x] T032 [US5] `tick` を実装する: `ops/src/horseracing_ops/autopilot/tick.py` と `__main__.py`。順序は次のとおり。
  1. `tick.lock` を取る(取れなければ 0 で終わる)。
  2. 設定を読む。
  3. 対象の開催日を決める(過去 14 日の `open`/`unknown` と翌日・翌々日)。
  4. カレンダーを確かめる。
  5. 段を判定する。
  6. 予算の範囲で実行する。
  7. 通知を出す。
  8. `ticks.jsonl` に書く。
  9. lock を外す。

  `--record` と `--now` / `--database-url` も実装する。試験専用で、次の 3 つを守る。
  - `--database-url` が本番の URL と同じなら終了 2。
  - `--now` を付けた実行では、actions の実行器を「試験用の実行器」に差し替える。試験用の実行器は、実 wrapper(`scripts/jrdb_ops.sh` / `scripts/jra_ops.sh`)の起動を拒否し、試験用の偽コマンドだけを起動する。
  - 子には `DATABASE_URL=<--database-url>` を必ず渡す。

  unit テスト `ops/tests/unit/test_autopilot_test_mode.py` で、実 wrapper の起動拒否と、子への DB 指定を確かめる。
- [x] T033 [P] [US5] テストを先に書く: `ops/tests/integration/test_autopilot_record_mode.py`。
  - 記録だけのモードで tick を回し、次の 3 つを確かめる。
    - 外部要求 0: subprocess の起動 0、DB 以外への接続 0(`socket.create_connection` を DB のホスト・ポート以外で失敗させる)。
    - DB の書込み 0: 記録だけのモードの DB 接続を `default_transaction_read_only=on` にする。あわせて、`enqueue_race`・actions の実行器・HTTP クライアントの呼出しを監視し、どれも 0 回であることを確かめる。DB との通信はソケットの監視の対象から外す。
    - 各段の判定が `ticks.jsonl` にある。
  - `autopilot_enabled=false` と `collection_paused=true` で全段が `disabled` になることも確かめる。
- [x] T034 [US5] `status [--date D] [--json]` を実装する: `ops/src/horseracing_ops/autopilot/__main__.py`。
  - 日付×段の表(状態・理由・最後の成功・やること)と、`state.json` の通知・試行・停止の記録を出す。
  - DB は読み取りだけ。
- [x] T035 [US5] `render-plist --out PATH` を実装する。
  - テンプレートは `ops/launchd/jp.horseracing.source-autopilot.plist.template`(新規・contracts/cli.md の表どおり)。
  - `<repo>` は絶対パスに置き換える。
  - unit テスト `ops/tests/unit/test_autopilot_plist.py` で次を確かめる。
    - 相対パスが残らない。
    - `AbandonProcessGroup=false`。
    - 認証情報の鍵が入らない。

**Checkpoint**: 記録だけのモードで tick と status が動き、外部要求と DB 書込みがどちらも 0。

---

## Phase 4: User Story 2 — 開催日の夜に成績・払戻が揃う(P1)🎯 MVP の一部

**Goal**: `official_results` / `payouts` / `sokuho` の 3 段。

**Independent Test**: 過去の開催日を対象に、成績・払戻が未投入の合成 DB で tick を繰り返す。成績 → 払戻の順に揃うこと、全レースの成績が揃う前に HJC を取らないこと、部分版を適用して通知することを確かめる。

- [x] T036 [P] [US2] テストを先に書く: `ops/tests/unit/test_autopilot_stage_official_results.py`。
  - O1〜O6 の各行
  - 「成績あり・provenance 無し」→ `blocked(results_no_provenance)`
  - O6 の action が日単位で 1 回にまとまる。
  - 実行中の `jra_results` があれば待つ。
  - 最終発走 + 3 時間で通知
  - O4 の `corner_backfill` の投入は D+1 09:00 以降に 1 回だけ。
  - `netkeiba_enabled=false` で O5 になる。
- [x] T037 [US2] `official_results` 段を実装する: `ops/src/horseracing_ops/autopilot/stages.py` と `actions.py`。
  - `jra_ops.sh results D`
  - `enqueue_race(origin="corner_backfill")`
- [x] T038 [P] [US2] テストを先に書く: `ops/tests/unit/test_autopilot_stage_payouts.py`。
  - P1〜P8 の各行
  - 先勝ちの組み合わせ: 旧版 applied + 新版 held → P3、部分版適用済み + 新版未取得 → P5
  - 適用後の確認が 3 時間ごとで D+1 12:00 まで
  - 経過時間では HJC を取らない。
- [x] T039 [US2] `payouts` 段を実装する。
  - `fetch --kinds HJC`
  - `audit --file-races HJC` による集合の比較
  - `payouts D`
  - 部分版を適用 → `blocked(partial_version)`
- [x] T040 [P] [US2] テストを先に書く: `ops/tests/unit/test_autopilot_stage_sokuho.py`。S1〜S4 の各行を確かめる。
- [x] T041 [US2] `sokuho` 段を実装する。
- [x] T042 [US2] 統合テスト `ops/tests/integration/test_autopilot_us2_night.py`。合成 DB と、wrapper の代わりの偽コマンドを使い、時刻を進めながら tick を回す。順序は次のとおり。
  1. 成績が一部だけ → HJC を取らない。
  2. 全レースの成績 → HJC を取得 → 適用
  3. 部分版の場面 → `blocked(partial_version)`・通知 1 回 → 偽の完全版が `held` → `blocked(held_present)`

**Checkpoint**: US2 の 3 段が判定表どおりに動き、部分版で `held` 連鎖を起こさない(自動取得が先に部分版を取らない)。

---

## Phase 5: User Story 1 — 前日の出馬表が人の操作なしで揃う(P1)🎯 MVP の一部

**Goal**: `entries` 段(人物ゲート・期待するレース集合)。

**Independent Test**: 翌日を開催日とした合成 DB と偽の wrapper で tick を回す。次の 4 つを確かめる。
- 1 回目で出走表が書かれ、2 回目以降は何も書かない。
- 人物ゲートが閉じていれば書かずに通知し、ゲートが開いた後の tick で書く。
- スリープを模した長い間隔の後でも書く。
- 開催情報と食い違えば `unknown(calendar_unconfirmed)` になる。

- [x] T043 [P] [US1] テストを先に書く: `ops/tests/unit/test_autopilot_stage_entries.py`。
  - E1〜E7 の各行
  - 先勝ち: held があれば E2 が優先
  - D−1 20:00 の「不明」の通知
  - spec US1 の受入 1〜5 を 1 ケースずつ
- [x] T044 [US1] `entries` 段を実装する。
  - `fetch --kinds BAC KYI UKC`
  - `audit D` で `persons.ready` を読む。
  - `entries D --profile current`
  - 証跡は KYI の race_status と race_static の provenance で見る。
- [x] T045 [US1] 統合テスト `ops/tests/integration/test_autopilot_us1_entries.py`。次の流れを確かめる。
  1. 前日 15:00 前は待ち。
  2. 未公開は待ち。
  3. 公開 → 書込み。
  4. 人物待ち → 通知 → レビュー済みにした後の tick で書込み。

**Checkpoint**: US5 + US2 + US1 で MVP。R9 後の最初の有効化(payouts・sokuho・official_results → entries)の対象がそろう。

---

## Phase 6: User Story 3 — 木曜の正式版が正しい順序で入る(P2)

**Goal**: `formal` / `masters` 段。

**Independent Test**: 公式の成績が一部レースだけの合成 DB で回す。正式版が通過順の揃ったレースだけに書かれ、残りは `pending` のまま、揃った後の tick で書かれることを確かめる。

- [x] T046 [P] [US3] テストを先に書く: `ops/tests/unit/test_autopilot_stage_formal.py`。
  - F1〜F6 の各行
  - 「D の次の木曜 16:00」が、土曜・日曜・月曜祝日の開催で正しく計算される。`files.sed_edition` と同じ値になることを、その関数との比較で確かめる。
  - pending が 24 時間を超えたら `blocked(awaiting_official_results)`
  - 適用後の確認が 3 時間ごとで 7 日まで
- [x] T047 [US3] `formal` 段を実装する。
  - `fetch --kinds SED SRB`
  - `results D --profile current`(待ちは CLI 側・T011)
- [x] T048 [P] [US3] テストを先に書く: `ops/tests/unit/test_autopilot_stage_masters.py`。
  - M1〜M4 の各行
  - ファイル日付 = 配信日 + 2 日
  - `not_published` が FD 12:00 まで続いたら通知
  - `unreviewed>0` で通知
- [x] T049 [US3] `masters` 段を実装する。
  - `fetch FD --kinds KZA CZA`
  - `persons --files-dir <abs> --codes-from <abs>`(dry-run・`--write` を付けない)
  - 実行記録を `state.json` の `stage_runs` に残す。
  - 実装の差異: 照合の dry-run(`persons`)は行わず、KZA/CZA の取得だけにした。`persons` には人が選ぶ入力(プロフィールの収集結果・対象コード)が要るため。人物ゲート自体は entries の E6 が読む(contracts/stages.md M 行の注)。
- [x] T050 [US3] 統合テスト `ops/tests/integration/test_autopilot_us3_formal.py`。T010 の scrape 統合と組み合わせ、次の流れを確かめる。
  1. 木曜 16:00 前は取らない。
  2. 一部レースだけ書かれる。
  3. 通過順が入った後の tick で残りが書かれる。

**Checkpoint**: 公式の成績より先に正式版が書かれるレースが 0(SC-005)。

---

## Phase 7: User Story 4 — 開催日に各レースが発走前に更新される(P2)

**Goal**: `race_refresh` 段。

**Independent Test**: 開催日を模した時刻で tick を回し、次の 3 つを確かめる。
- 各レースで発走 60 分前〜発走 5 分前に投入される。
- 再利用・実行中・2 回目の投入が判定表どおりになる。
- 発走 5 分前を過ぎたレースは投入されない。

- [x] T051 [P] [US4] テストを先に書く: `ops/tests/unit/test_autopilot_stage_race_refresh.py`。
  - R1〜R8 の各行
  - `force=True` と `trace_id` の付与
  - 再利用された job を `enqueued` に記録し、その job を待つ。
  - オッズ成功・`predict_job_id` 無しが 2 件で `blocked(predict_not_enqueued)`
  - PARTIAL は適用済みにしない。
  - スリープ復帰で `missed_window` と停止の記録
- [x] T052 [US4] `race_refresh` 段を実装する。
  - `enqueue_race(session, rid, origin="daily_bulk", force=True, trace_id=f"autopilot:{tick_id}")` を呼んで commit する。
  - 戻り値の `(job, reused)` を記録する。
  - **`ops/src/horseracing_ops/config.py` と `enqueue.py` は変更しない**。
- [x] T053 [US4] 統合テスト `ops/tests/integration/test_autopilot_us4_refresh.py`。実 DB の `enqueue_race` を使い、次の 3 つを確かめる。
  - 同じレースへの研究用スケジューラ相当の投入(`daily_bulk`)が待機中なら、再利用されて新しい job が増えない。
  - 発走 60 分前より前の成功は、`force=True` により再利用されない。
  - 2 回目の投入は 1 度だけ。

**Checkpoint**: 7 段すべてが判定表どおり。

---

## Phase 8: Polish・模擬試験・文書

- [x] T054 [P] 判定表の先勝ちの組み合わせを横断するテスト `ops/tests/unit/test_autopilot_stages_matrix.py`。contracts/stages.md の各段で、2 つ以上の行に当てはまる状態を作り、上の行が選ばれることを確かめる。
- [x] T055 模擬試験(SC-009・quickstart §2)を `ops/tests/integration/test_autopilot_simulation.py` として自動化する。場面は次のとおり。
  - 部分版 → 完全版 → 訂正版
  - 同一ファイルの再投入
  - `held` の兄弟
  - 木曜越え
  - 手動実行との競合(終了コード 3)
  - 前夜 → 翌朝・複数開催日越えの復帰
  - DB 停止
  - 認証切れ(`refused_auth`)
  - 承認後の再開
  - 予算切れの回収

  合成 DB と偽の wrapper を使う(本番 DB・会員サイトに出ない)。
- [x] T056 [P] 運用手順を書く: `specs/180-source-autopilot/manual.md`(新規)。
  - 状態の見方(`status`)
  - 通知ごとにやること(理由コード → 手順。例 `partial_version` → `apply-held <新版> --replaces <部分版>`)
  - 停止のしかた
  - live への切替手順(research D12)
  - launchd の登録と解除
- [x] T057 [P] `specs/178-jrdb-primary-source/manual.md` §3「netkeiba を止める」に追記する。R9 の前に、最後の開催日の netkeiba の通過順の後埋め(`corner_backfill`)が済んでいることを確かめる(research F8b・D4a)。**main 側の 178 manual は共有 checkout にあるので、本 worktree の写しだけを直し、マージ時に反映する。**
  - 反映: 本 worktree の `specs/178-jrdb-primary-source/manual.md` §3 に追記した(11/14 の 36 レース・11/08 の 4 レースが通過順なしで残っていることを 2026-11-16 の記録だけの判定で確認)。
- [x] T058 ops・scrape・scripts の全テストと ruff を回す。
  - `cd ops && uv run pytest -q && uv run ruff check`
  - `cd scrape && uv run pytest -q && uv run ruff check`
  - `cd scripts && uv run pytest -q tests/test_source_operations_180_keys.py tests/test_source_operations_178_keys.py`

  件数を本行に記録する。
  - 結果(2026-11-16): ops 421 passed(`test_predict_capture_cooldown.py` の 2 件を除外=main の 005d22f8 でも同じく失敗する既存の不具合)・scrape 1081 passed / 2 skipped・live 220 passed(2 回目。1 回目は `test_chaos_politeness` の時間計測が 0.994 秒で 1 件落ちたが、再実行で緑=時間依存の揺れ)・scripts の policy 4 ファイル 122 passed・ruff 緑(ops/scrape/live)。live の実行には gitignore の `artifacts/chaos_bands`(3 ファイル)を本 worktree にコピーした(symlink は使っていない)。
- [x] T059 codex に実装のレビューを 1 回取る(`codex exec --sandbox read-only`・実装は不要・レビューだけ)。観点は次の 4 つ。採否は plan.md 末尾に「実装レビュー」として足す。
  - 判定表との一致
  - 排他と予算切れ
  - 会員情報の漏れ
  - 既存の CLI の契約(終了コード 0/1/2 の意味が変わっていない)

---
  - 結果: 12 件の指摘を全件修正(plan.md「実装レビュー」)。

## Rollout(実装の後・印に従う)

- [ ] T060 🔒🏇 main へのマージ(利用者の指示の後)。順序は次のとおり。
  1. 許可リスト(T016)を含むコードをマージする。
  2. 本番の `config/source-operations.json` に鍵を書く(全段 false・`autopilot_enabled: false`・`record`)。
  3. `scripts/jrdb_ops.sh audit <直近の開催日>` と `scripts/jra_ops.sh` が起動時の検証で落ちないことを確かめる。

  ops worker の再起動は不要(判断層は worker の外。scrape の CLI は job ごとに live checkout を import する)。ただし、常駐の ops-api / worker が新しい scrape の lock を import するのは次の job からになる。
  - 進捗(2026-11-16): 本体・scrape の変更・文書は main にマージした。許可リスト(`scripts/source_operations_172.py`・`scripts/tests/test_source_operations_180_keys.py`)はブランチ `180-source-autopilot` の別コミットに残した。共有 checkout で別セッション(`specs/180-jrdb-jra-exclusive`)が同じファイルの同じ行(`OPTIONAL_KEYS`)を未コミットで変えているため。そのコミットの後にマージし、衝突を手で解く。それまでは本番の設定に `autopilot_*` を書かない(書くと wrapper が起動時の検証で落ちる)。
- [ ] T061 🔒 11/20(金)15:00・18:00・21:00 に `scripts/jra_ops.sh calendar 2026-11-21` を手で実行する。公式の出馬表の索引に翌日が載る時刻と `covered_from` / `covered_to` を `specs/180-source-autopilot/result-review.md`(新規)に記録する(research D3 の未確定)。
- [ ] T062 🔒 launchd に登録する(quickstart §5)。手順は次のとおり。
  1. `render-plist` で書き出す。
  2. `launchctl bootstrap gui/$(id -u) …` で読み込む。
  3. `record` のまま、観察する段を `autopilot_stages` で true にする(全段 false のままだと C3 で `disabled` しか記録されない)。その後で `autopilot_enabled: true` にする。
  4. 10 分後に `ticks` が増え、`disabled` 以外の判定(`waiting` / `unknown(record_mode)` など)が記録されていることを確かめる。

  R8 の週末(11/21〜23)は記録だけのモードで観察し、`status` の判定を夜に見て `result-review.md` に残す。
- [ ] T063 🔒 R9 の後、段ごとに live にする(research D12 の手順)。
  1. `payouts`・`sokuho`・`official_results`(最初の開催日の夜に `status` と DB を確かめる)
  2. `entries`
  3. `formal`・`masters`(最初の木曜)
  4. `race_refresh`

  各段の最初の結果を `result-review.md` に記録する。
- [ ] T064 🔒 2 開催週の結果で SC-001〜SC-008 を集計し、`result-review.md` に記録する。固定時刻の達成率と、条件が揃ってからの処理時間を併記し、Mac 停止による未達は別に集計する。

---

## Dependencies & Execution Order

- **Phase 1** → **Phase 2**: scrape の T004〜T016 と、ops の土台 T017〜T027。scrape と ops は並行できる。ただし次の 3 つの順序を守る。
  - T021 の通過順の定義は T011 の後。
  - T023 は T025 の後。
  - T007 は T010a と一緒に行う。既存の writer テストが待ちで落ちるため。
- **Phase 2 → US5(Phase 3)**: tick の骨格(T032)が、すべての段の統合テストの前提。
- **US2・US1・US3・US4**: Phase 3 の後は、互いに独立に進められる。ただし `stages.py` と `actions.py` は同じファイルなので、段の実装(T037/T039/T041/T044/T047/T049/T052)は順に行う。テストの作成([P])は並行できる。
- **Phase 8** は全 story の後。**Rollout** は Phase 8 の後で、T060 → T061 → T062 → (R9)→ T063 → T064。

### Story の依存

| Story | 依存 |
|---|---|
| US5 | Phase 2 だけ |
| US2 | US5(tick)・T009(reason_code)・T013(file-races) |
| US1 | US5・T009・T015(calendar) |
| US3 | US5・T011(results の待ち) |
| US4 | US5 だけ(scrape の変更に依存しない) |

## Parallel Examples

- Phase 2: T004・T008・T010・T012・T014・T016(scrape のテスト)と、T017・T020・T022・T024・T026(ops のテスト)は、すべて別ファイルで並行できる。
- US2: T036・T038・T040(テスト)は並行できる。実装の T037 → T039 → T041 は `stages.py` を共有するので順に行う。
- US3: T046・T048 は並行できる。

## Implementation Strategy

- **MVP** = Phase 1 + Phase 2 + US5 + US2 + US1。R9 の直後に有効化する最初の段(払戻・速報・成績 → 出馬表)がこれで揃う。
- 次に US3(木曜)、最後に US4(当日の更新)。US4 を最後にするのは、当日の更新は既存の更新ボタンと研究用スケジューラでも代替でき、`predict_on_refresh` の他セッションの変更の帰結も待つため。
- scrape の変更(T004〜T016)は、自動取得の前に単独でマージしてもよい。手動運用で、正式版の順序・版の排他・`reason_code` が効く。

## tasks レビュー(codex・2026-11-16)

指摘 10 件をすべて採用した。T011 → T021 の依存と、T060 の許可リスト → 鍵の順序は「適切」との確認を得た。`reason_code` は `FetchRefused.status_code` を `_run_job` の前に cli.py 側で保持すれば、`fetch.py` を編集せずに実装できる、との確認も得た。

| # | 指摘 | 反映 |
|---|---|---|
| 1 | `apply-held` が内部の writer と同じ lock で衝突する | T005 に再入、T006 に統合テスト |
| 2 | 試験モードが子 wrapper の本番 DB・実サイトを防げない | T032 に試験用の実行器・子への DB 指定・`test_autopilot_test_mode.py` |
| 3 | lock の接続先と writer の接続先がずれ得る | T004・T005(session の bind から作る) |
| 4 | 既存の results テストが新しい待ちと衝突 | T010a(新規) |
| 5 | R8 の観察が全段 disabled になる | T062 の手順 3・4 |
| 6 | 読み取り専用の証明が弱い | T021(READ ONLY トランザクション)・T033(read_only 接続と呼出しの監視) |
| 7 | 通知の期待結果が矛盾 | T028 に送信回数を固定 |
| 8 | 実 wrapper の「ログ + JSON」出力を検証していない | T024 |
| 9 | T023 が T025 に依存 | T023 と依存欄 |
| 10 | summary の件数の検証が抜け | T010 (h) |

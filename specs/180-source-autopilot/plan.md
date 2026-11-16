# Implementation Plan: JRA 公式・JRDB の取得を常時自動で回す

**Branch**: `180-source-autopilot`(worktree `.claude/worktrees/180-source-autopilot`) | **Date**: 2026-11-16 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/180-source-autopilot/spec.md`

## Summary

launchd のユーザーエージェントが 10 分ごとに `python -m horseracing_ops.autopilot tick` を 1 回起動する。tick は 1 回判断して終わる。判断は次の順で行う。

1. 停止スイッチと記録だけのモードを読む。
2. 対象の開催日(直近 14 日と翌日・翌々日)ごとに、期待するレース集合を確定する(DB の `races` と公式の開催情報を突き合わせ)。
3. 7 つの段のそれぞれについて、DB の証跡から「適用済み/待ち/止まっている/不明」を計算する。
4. 着手できて未適用の段だけ、既存の wrapper(`jrdb_ops.sh` / `jra_ops.sh`)を subprocess で呼ぶ。当日の更新は ops の `enqueue_race` で投入する。
5. 判断を `ticks.jsonl` に書き、状態が変わった時と督促の時刻にだけデスクトップ通知を出す。

既存手順の側は 5 点を最小限直す。

- **正式版の待ち**: 未適用のレースだけを処理し、通過順が揃っていないレースは `pending` に残す(既定で有効)。
- **JRDB の版の排他**: data_date 単位の advisory lock を入れ、取れなければ終了コード 3 で終わる。
- **`reason_code`**: fetch の JSON にファイルごとの理由コードを足す。
- **`audit --file-races`**: 版が載せる race_id の集合を出す。
- **`jra-calendar`**: 出馬表の索引と、場ごとの開催日ページのパーサを足す。

DB の migration はない。設計の決定は [research.md](research.md) D1〜D16 にある(codex plan レビューで F3・F4・F11・F13 を訂正済み)。

## Technical Context

**Language/Version**: Python 3.12(既存 ops / scrape と同じ uv 環境)。wrapper は bash。

**Primary Dependencies**: 既存の `horseracing_ops`・`horseracing_scrape`・`horseracing_db`(SQLAlchemy 2・psycopg)。新しい外部依存はない。通知は macOS 標準の `osascript`、起動は launchd。

**Storage**: PostgreSQL(本番)は読み取りだけ使う。例外は `enqueue_race` による既存のキュー行と、既存 CLI の書込み。自動取得の状態は `artifacts/autopilot/state.json` と `ticks.jsonl` に置く(gitignore)。migration はない。

**Testing**: pytest。判断(純関数)は unit で、時刻・DB の状態・終了コードを入力に、段の判定と呼ぶコマンドを出力として検証する。DB 証跡の読み取り・CLI の advisory lock・正式版の待ちは testcontainers の integration で検証する。SC-009 の模擬試験は integration と、quickstart の手順(複製 DB と保存済み入力)で行う。

**Target Platform**: この Mac 1 台(macOS・launchd のユーザーエージェント・Docker の Postgres)。

**Project Type**: 既存 monorepo の ops パッケージに CLI モジュールを足す。scrape の CLI 層を小さく直す。

**Performance Goals**: 1 回の tick の判断は 10 秒以内(DB の読み取りだけ)。取得を伴う tick は、既存手順の所要時間に従う。全体を 9 分のタイムアウトで打ち切り、次の起動と重ならないようにする。

**Constraints**:
- JRDB 5 秒・JRA 公式 10 秒の取得間隔と共有リミッタは既存 wrapper が守る。
- 開催日 08:00〜19:00 の年度パック禁止は既存 CLI が守る。自動取得はそもそも年度パックを呼ばない。
- 会員 URL・認証情報・配信物の中身は記録に出さない。
- 開催日にコードを変えない。

**Scale/Scope**:
- 1 開催日あたり 24〜36 レース、7 段。
- JRDB への要求は 1 開催週あたり概ね 60〜120 件。内訳は未公開の間の GET(404)と、各ファイルの取得・適用後の確認の GET。
- 公式サイトへの要求は、開催日あたり 開催情報 4 件 + 成績の索引 + 当日の更新(1 レース 2 件)。

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

Constitution **v1.1.0**(本 feature で改訂済み: 技術・スコープ制約に「データ取込と発走前の再計算に限る自動運用」の例外を足した=FR-019)に基づくゲート:

- [x] **技術・スコープ制約(自動運用)**: PASS。v1.1.0 の例外 (a)(b) の範囲に収まり、例外の条件 4 つを満たす。
  - 既存の入口だけを使う(D1・D8)。
  - 人の承認を自動化しない(D6・D7)。
  - 既定は停止(D12)。
  - 判断を記録する(D13)。

  特徴量の再生成・学習・モデル更新・修復は呼ばない。
- [x] **I. データ契約**: N/A(ID・スキーマを変えない)。期待するレース集合は 12 桁の `race_id` で比べる。
- [x] **II. リーク防止**: N/A(特徴量・学習に触れない)。当日の更新は既存の予測経路で、as-of の扱いは変わらない。発走済みのレースに予測を作らない(F10)。
- [x] **III. 評価先行**: N/A(model・feature の変更なし)。
- [x] **IV. 確率整合性**: N/A。
- [x] **V. 再現性・監査**: PASS。
  - 自動取得が投入する job は `trace_id=autopilot:<tick_id>` を持ち、既存の `ingestion_jobs` に監査行が残る。
  - 判断は `ticks.jsonl` に残る。
  - オッズの上書き方針は変わらない。
- [x] **VI. feature 分割規律**: PASS。UI を持たない(状態は CLI で見る)。予測・推奨系テーブルに触れない。
- [x] **品質ゲート(codex)**: spec の前と spec に 2 回(spec.md「レビュー」)、plan に 1 回レビュー済み。採否は本書末尾「plan レビュー」。

## Project Structure

### Documentation (this feature)

```text
specs/180-source-autopilot/
├── spec.md
├── plan.md              # 本書
├── research.md          # 事実 F1〜F14・決定 D1〜D16
├── data-model.md        # 段・日の状態・期待するレース集合・起動の記録・state.json
├── quickstart.md        # 検証と導入の手順
├── contracts/
│   ├── stages.md        # 段ごとの着手条件・証跡・呼ぶもの・止まる条件(判定表)
│   ├── cli.md           # autopilot の CLI・既存 CLI の変更(終了コード 3・待ち)・policy の鍵
│   └── state-files.md   # state.json / ticks.jsonl の形と、出してはいけない値
└── checklists/requirements.md
```

### Source Code (repository root)

```text
ops/src/horseracing_ops/autopilot/
├── __init__.py
├── __main__.py          # tick / status / install-plist(書き出しだけ)
├── policy.py            # source-operations.json の autopilot_* と collection_paused を読む
├── calendar.py          # 期待するレース集合(DB の races × 公式の開催情報キャッシュ)
├── evidence.py          # 段ごとの証跡を DB から読む(読み取り専用の SELECT)
├── stages.py            # 純関数: (時刻, 証跡, 前回の試行) → 判定(do / wait / blocked / unknown + 理由)
├── actions.py           # 判定 → wrapper の subprocess / enqueue_race(記録だけのモードでは呼ばない)
├── state.py             # state.json / ticks.jsonl(原子的な書き換え・tick.lock)
└── notify.py            # 通知の重複抑止と osascript

ops/tests/unit/test_autopilot_stages.py       # 判定表の全行・先勝ちの組み合わせ・時刻境界・スリープ復帰・reason_code
ops/tests/unit/test_autopilot_notify.py       # 初回・督促・復帰後の 3 種類と重複抑止
ops/tests/unit/test_autopilot_redaction.py    # 記録・通知に URL・認証情報が出ない
ops/tests/integration/test_autopilot_evidence.py  # 実 DB の証跡読み取り・期待するレース集合の不一致
ops/tests/integration/test_autopilot_record_mode.py  # 記録だけのモードで外部要求 0・DB 書込み 0

scrape/src/horseracing_scrape/
├── jrdb/version_lock.py # 新規: data_date 単位の advisory lock(namespace 0x180A・専用接続・終了コード 3)
├── jrdb/cli.py          # fetch / apply-held に lock、files[] に reason_code
├── jrdb/cli_write.py    # writer に lock。jrdb-results を未適用レースだけにし、通過順の待ち(pending)。audit --file-races
├── jrdb/upsert_jrdb.py  # RaceStatus に pending、file_status の集約、SRB への伝播
├── jra/calendar.py      # 新規: 出馬表の索引 + 場ごとの開催日ページ → {venue: [race_no]}・covered_from/to(読み取り専用)
└── jra/cli.py           # jra-calendar

scrape/tests/unit/test_jrdb_version_lock.py           # 鍵の取り合い・unlock・接続を閉じる・終了コード 3
scrape/tests/unit/test_jra_calendar.py                # 公開済みの索引・開催日ページの fixture で場とレース番号を読む
scrape/tests/unit/test_jrdb_fetch_reason_code.py      # 404 / 401 / 429 / 同 sha / 異内容 → reason_code
scrape/tests/integration/test_jrdb_results_wait_official.py  # pending・applied を上書きしない・SRB 伝播・再実行で書かれる

scripts/source_operations_172.py   # 許可リストに autopilot_* を足す
scripts/autopilot.sh               # 手動での tick / status(wrapper)
ops/launchd/jp.horseracing.source-autopilot.plist.template
```

**Structure Decision**: 判断層を ops パッケージに置く。理由は 2 つ。DB の読み取りと `enqueue_race` が ops にあること。worker を変えずに同じ venv で動かせること。取得は wrapper の subprocess に任せ、scrape の内部 API は直接呼ばない。これで policy・間隔・認証の検査を一か所に保てる。例外は `jra_calendar` で、開催情報の取得は既存の wrapper に無いため、`jra_ops.sh calendar` を足してそれを呼ぶ。

## 実装の段取り(tasks の前提)

1. **scrape の変更**: 非開催日に行う。単独でマージでき、自動取得が無くても手動運用を安全にする。
   - 正式版の待ち
   - 版の排他
   - `reason_code`
   - `audit --file-races`
   - `jra-calendar`
   - 許可リスト
2. **autopilot の判断層**: stages の純関数とテストを先に書く(contracts/stages.md の全行と、先勝ちの組み合わせ)。
3. **証跡・カレンダー・状態・通知・時間の上限・記録だけのモード**。
4. **導入**:
   - 記録だけのモードで、手動の tick を回す。
   - launchd の plist を置くのは利用者の承認後。
   - 11/20(金)の夕方に、`jra-calendar` を手で実行して実測する(承認後)。
5. **R8 の週末(11/21〜23)**: 記録だけのモードで観察する。
6. **R9 後**: 段ごとに live にする(research D12 の手順)。順は次のとおり。
   1. `payouts`・`sokuho`・`official_results`
   2. `entries`
   3. `formal`・`masters`
   4. `race_refresh`

## リスク

| リスク | 影響 | 対策 |
|---|---|---|
| 前日の夕方に公式の索引が翌日を載せない | 期待するレース集合が前日に確定せず、entries が「不明」のまま | 書込みは開催情報を待たずに進め、適用済みの判定だけ待つ(D3)。11/20 に実測 |
| R9 で netkeiba の通過順の後埋めが止まる | netkeiba が先着したレースは公式の成績で通過順を埋められない(race-atomic) | `blocked(results_without_corners_netkeiba)` で通知(D4a)。修復は 178 段 3a の判断。R9 は開催の翌々日以降、後埋めが済んでから切り替える(178 側へ申し送り) |
| `predict_on_refresh` が他セッションの変更で False になる(F14) | 当日の更新で予測が作られない | job の summary で検知し、`blocked(predict_not_enqueued)` で通知(D8) |
| 部分版 HJC の後の完全版が `held` | 人の承認が要る | 部分版を適用してから通知。手順は `apply-held --replaces`(D7) |
| 正式版の待ちが長く続く(公式ページが壊れたレース) | 正式版の一部が入らない | 24 時間で通知。`--allow-before-official-results` の判断は人 |
| launchd が live checkout を import する | 開催日の main 変更がそのまま効く | 既存の規則(開催日にコードを変えない)。導入・更新は非開催日 |
| Mac のスリープ | 当日の更新を取りこぼす | 検知して通知(D14)。スリープ防止は利用者のシステム設定 |
| tick の予算切れで子プロセスが残る | 次の tick と重なる | プロセスグループの回収後に lock を外す。launchd の `AbandonProcessGroup=false`(D11) |

## Complexity Tracking

違反なし(constitution v1.1.0 の例外の範囲内)。

## plan レビュー(codex・2026-11-16)

コードを読み取り専用で照合させた。指摘 16 件は、15 件をそのまま採用し、1 件(#6)は形を変えて採用した。事実の誤り 4 件(F3・F4・F11・F13)を research.md で訂正した。

| # | 指摘 | 採否 | 反映 |
|---|---|---|---|
| 1 | results は未適用だけでなく全レースを再処理する。待ちだけ足すと applied を pending で上書きし得る | 採用 | F4 訂正・D5(未適用だけ処理・pending の集約・SRB 伝播)・cli.md (3) |
| 2 | netkeiba の provenance は通過順の証跡にならない(翌日の後埋め)。R9 で後埋めが止まる | 採用 | F8b・D4a(通過順の充足で判定)・O4 で後埋めを投入・リスク表 |
| 3 | entries の BAC は race_status を持たない | 採用 | D4 entries の証跡を KYI + race_static provenance に |
| 4 | D+4 は曜日で変わる。正式版の分類は次の木曜 16:00 以降の取得 | 採用 | F13 訂正・D4 formal・F1 行 |
| 5 | マスタの配信日とファイル日付の混同 | 採用 | D5b・M 行 |
| 6 | fetch・writer・apply-held が別鍵では版の遷移が競合。worker は CLI の鍵を通らない | 採用(形を変えた): 版の遷移は data_date 単位の 1 鍵、データは既存の `lock_race`(F15)で守る。JRA と worker には鍵を足さない | D9・cli.md (1) |
| 7 | 鍵の整数化・namespace・接続の寿命・親子の取り合い | 採用 | D9(2 int 形式・0x180A・専用接続・明示 unlock・判断層は取らない) |
| 8 | 部分版を fetched のまま残すと完全版の承認が拒否される。件数でなく race_id 集合 | 採用 | D7(部分版を適用してから通知)・audit --file-races・P5/P7 |
| 9 | 未掲載を非開催と判定できない。`race_links` はオッズ専用 | 採用 | D3(索引の覆う期間で closed)・F11 訂正・calendar のパーサ新規 |
| 10 | daily_bulk は実行中・鮮度窓の成功を再利用する。PARTIAL はオッズ失敗でも成立 | 採用 | D8(force=True・開始時刻・SUCCEEDED とオッズと predict_job_id)・R 行 |
| 11 | 期待回収率の派生 job・通過順の後埋め・worker 側の実効設定 | 採用 | D8(副作用を許容と明記・後埋めは D4a/O4・予測は summary で検知) |
| 12 | CLI は HEAD を使わない。size_bytes は展開後 | 採用 | F3 訂正・D10(fetch の再実行で確認・3 時間ごと) |
| 13 | 404 は終了 0、401/403 は終了 1 | 採用 | F3・D11(`reason_code` を足す・設定の指紋・連続失敗数) |
| 14 | 判定表が排他的でない・抜け・「日に 1 回」と「20 分」の矛盾 | 採用 | stages.md を先勝ちにし、行を追加(provenance 無し・旧版 applied + 新版 held 等) |
| 15 | 9 分と 30 分の timeout の矛盾・子プロセスが残る | 採用 | D11(残り予算・プロセスグループの回収・優先度) |
| 16 | 記録だけのモードでは掲載時刻を実測できない。全段 true の例は一斉稼働の危険 | 採用 | D3・D15(11/20 に手で実測)・D12(切替の手順)・quickstart の例を全段 false に |

追加したテスト(tasks で作る):
- `test_jrdb_version_lock.py`
- `test_jrdb_fetch_reason_code.py`
- `test_jrdb_results_wait_official.py`(applied を上書きしない・SRB 伝播)
- `test_jra_calendar.py`
- 判定表の先勝ちの組み合わせ

追加しないもの: 上位集合の新版の自動入れ替え(178 の `held` 契約を変えるため、別 feature の候補)。

残るリスク:
- 公式の索引が前日に翌日を載せるか(11/20 に実測)
- R9 の切替時期と通過順の後埋めの関係(178 側の判断)

## 実装レビュー(codex・2026-11-16・T059)

実装をコードで照合させた。指摘 12 件は、11 件をそのまま採用し、#6 は形を変えて採用した。すべて修正し、テストを足した。採用した修正の多くは実際に起きる欠陥で、うち 2 件(#1・#10)は codex が実プロセスで再現した。

| # | 指摘 | 反映 |
|---|---|---|
| 1 | 子を別セッションで起動するため、tick が SIGTERM で終わると子が残り、次の tick と重なる | `actions.kill_current()` と tick の SIGTERM/SIGINT ハンドラ(`__main__._install_signal_handlers`)。test: `test_a_terminated_tick_takes_its_child_with_it` |
| 2 | `enqueue_race` の advisory lock 待ちに期限が無い | 投入のセッションに `lock_timeout 10s`・`statement_timeout 30s`。失敗は記録して次の tick に回す |
| 3 | 再確認の取得が拒否記録を見ない | `_recheck_due` が拒否(設定の指紋が同じ)を尊重。`failing_verdicts` が通知 |
| 4 | 全レースが pending だと版が `fetched` のまま残り、新版の承認が拒否される | `_apply_status` が pending を `partially_applied` に集約。test: `test_all_pending_is_partially_applied` |
| 5 | SED の適用後に SRB だけ取り直すと、ラップが入らない | 処理対象 = SED の未適用 ∪ 対の SRB の未適用。test: `test_srb_recovered_after_its_sed_was_applied_still_lands` |
| 6 | 平日の祝日開催を見逃す(索引のキャッシュが無いと候補にならない) | 採用(形を変えた): 索引を 12 時間ごとに取り直し(翌日を対象に 1 回)、候補日を更新する。test: `test_weekday_holiday_becomes_a_candidate_through_the_index` |
| 7 | 中止のレースも段が走査する | 公式の開催情報で中止と出たレースを、証跡から外す。test: `test_cancelled_race_is_not_walked` |
| 8 | DB 停止の連続回数・通知が無い | `state.json` の `db_failures`。3 回目に 1 回だけ通知し、成功で 0 に戻す |
| 9 | 正式版の pending は終了 0 なので、10 分ごとに writer を再実行する | 同じ段・同じコマンドは、結果に関わらず最小試行間隔を守る(`repeated_too_soon`) |
| 10 | 再試行する tick で `run_failing` が消え、通知が 20 分ごとに再発する | 連続失敗が続く間は、毎回の tick で `failing_verdicts` が同じ通知キーを出し続ける |
| 11 | 木曜 16 時を過ぎただけで速報版の段を `applied` と表示する | 正式版がある時だけ applied。それ以外は `disabled(formal_window)` |
| 12 | tick の実行中に `status` が落ちる | `status`(`write_state=False`)はロックを取らずに読む |

追加しなかったもの: なし。

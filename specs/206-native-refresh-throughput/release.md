# Phase 0 の適用手順

標準は非開催日に入れる。`release.py` の `check` / `apply` / `rollback` は開催日(`official_calendar.venues_by_day` に載る日、または `capture_only_dates` の日)を拒否する。`--allow-meeting-day` を付けると開催日でも実行し、当日の `scheduler-state.json` の `settings_sha` を新しい設定へ付け替える(rollback では戻す)。

`apply` は、スケジューラのロックと出走表登録のロックを持ったまま、次を 1 回で行う。

1. 対象 18 ファイルが `phase0.base-sha256.txt` と一致することを確かめる(v2。新規 2 ファイルは after の一覧だけに載る)。
2. `phase0.patch` を当て、結果が `phase0.after-sha256.txt` と一致することを確かめる。
3. 範囲外の固定ファイルが変わっていないことを確かめる。
4. ポリシー・モデル有効化設定・スケジューラ設定の 3 ファイルをバイト単位で退避する。
5. ポリシーを 1 行(10→5)書き換え、2 つの設定の固定 sha を張り替えて再封印する。
6. 新しいサブプロセス(`release verify`)で、ポリシー(eval と serving の両方の判定)・有効化設定・本番のモデル読み込み(`load_native_production`、学習登録の検証を含む)・`load_settings` を検証する。自プロセスはパッチ前の検証コードを読み込み済みのため、自プロセスでは検証しない(1 回目の適用はこれで失敗し、全部元に戻った)。
7. 開催日なら、当日 state の `settings_sha` を付け替える(旧 sha の一致を確認してから)。

途中で失敗した場合は、ロックを放す前に 3 ファイルを元のバイトへ戻し、パッチも取り消す。

## 手順

1. 事前確認
   - 実行中・待機中の ops ジョブがないこと。
   - `live/.venv/bin/python -m scripts.native_refresh206.release check` が `"tree": "base"`、`"stale_pins": []`、`"policy_interval": 10` を返すこと。base と一致しない場合は、誰かが対象ファイルを変えているので、パッチを切り直す。
2. 適用: `live/.venv/bin/python -m scripts.native_refresh206.release apply --out artifacts/native-refresh206/<YYYYMMDD>`
3. テスト
   - scripts(live venv): `test_jrdb_morning184_scheduler.py`・`test_source_operations_176_jra.py`・`test_source_exclusive180_manual.py`
   - scrape: `tests/unit/test_jra_politeness.py`・`test_jra_policy_startup.py`
   - ops: `tests/unit/test_source_exclusive180.py`
   - training: `tests/unit/test_source_exclusive180_contract.py`
   - eval: `tests/unit/test_source_exclusive180.py`
4. 常駐プロセスの再起動(ops-api・worker・api)
   - 再起動を実行するシェルに `HORSERACING_JRA_MIN_INTERVAL_S` が残っていないこと(`env | grep JRA_MIN`)。残っていると、172 wrapper は `would_shorten_existing_interval` で起動を拒否する。JRA クライアントは継承した長い値(10 秒)を優先するので、そのまま 10 秒で動き続けることにもなる。
   - 現在と同じ 172 wrapper の経路で再起動する。
   - 再起動後、`ps eww <pid> | tr ' ' '\n' | grep JRA_MIN` で 5 が渡っていることを確かめる。
   - launchd のスケジューラは、次の tick で新しい設定を読む。
5. 確認
   - `release ... check` が `"tree": "patched"`、`"stale_pins": []` を返すこと。
   - スケジューラの `latest.json` が `WAITING_NEXT_MEETING` であること(エラーでないこと)。
   - 次の開催日の朝、最初のスロットで 8 リクエストの取得が約 40 秒で終わること。

## 巻き戻し

`live/.venv/bin/python -m scripts.native_refresh206.release rollback --out artifacts/native-refresh206/<YYYYMMDD>`

- 3 ファイルが `apply` の書いたバイトのままの場合に限って実行される。適用後に出走表の登録などで設定が変わっていれば、上書きせずに拒否する。そのときは、変わった分を手で反映してから巻き戻す。
- パッチの取り消しも、同じロックの下で行う。
- 実行後、常駐プロセスを再起動する。

## 2026-12-05 時点の確認範囲

- 作業用コピー(本番チェックアウトの外)に対して、変更したテストはすべて通った。新しいテストのうち T-90 の 2 件は、元のコードでは落ちる。
- scrape(jra・politeness)と ops unit の一式も、作業用コピーで回帰なし。ops で 1 件だけ落ちたテンプレートの欠落は、コピー側の都合であり、間隔とは無関係。
- `phase0.patch` を base のファイルに当てた結果が、17 ファイルとも `phase0.after-sha256.txt` と一致した。
- `release.py` の確認は 2 段階で行った。
  - 一時 git リポジトリのテスト 6 件(`scripts/tests/test_native_refresh206_release.py`): 正常適用、開催日の拒否、途中失敗での完全復元、範囲外の変更の拒否、後からの登録がある場合の rollback 拒否、rollback のバイト一致。
  - 旧版スクリプトで、本番の設定 3 ファイルのコピーを使った書き換え部分の通し確認(`validate_activation`・`load_settings` を本物で通過)。
  - 本番の設定とパッチを組み合わせた通し確認はしていない(本番チェックアウトに触れるため)。手順 1 の `check` と手順 5 で確かめる。

## 2026-12-05 の適用記録(開催日の途中)

- 10:42 1 回目の apply は失敗し、全部元に戻った。原因は、パッチ前の eval モジュールを読み込み済みの自プロセスで新しいポリシー(5 秒)を検証したこと。`release verify` をサブプロセスで実行するように直した。
- 同じ時間帯に、別のセッションが安定予測の固定ファイルを追加するためにスケジューラ設定を張り替えていた(`stable_goal_annual_*_activate.py`)。同じ `scheduler.lock` を待つので、処理は直列になる。apply は張り替え後の設定に対して行った。
- 10:54:36 2 回目の apply が成功した(`artifacts/native-refresh206/20261205b/`)。結果は `tree: patched`・`stale_pins: []`・ポリシー 5 秒・設定と当日 state の `settings_sha` が一致。
- スケジューラの tick がほぼ連続でロックを持つため、ロックの取得を 2 秒間隔で約 10 分待った。
- 10:55:14 ops-api と worker を再起動した。ジョブ 0 件を停止の前後で確認し、記録した環境から `HORSERACING_JRA_MIN_INTERVAL_S` だけを除いた(`artifacts/native-refresh206/20261205-svc/`)。172 wrapper がポリシーから 5 を設定する。api は、別のセッションが 10:54:26 に再起動していたので触っていない。api は JRA 公式サイトを取得しない。
- launchd のスケジューラは環境変数を持たないので、ポリシーの 5 秒がそのまま効く。
- 10:55:31 適用後の最初のイベントが `TRAINING_REGISTRATION_NOT_VALID` で拒否された。学習登録が `training/.../contract.py` の sha を固定しており、`check` も `verify` もこれを見ていなかった。
- 10:59:21 `rollback --allow-meeting-day` で元に戻した(`tree: base`・ポリシー 10 秒・学習登録は valid・当日 state と設定の sha は一致)。10:59:32 に ops-api と worker を、元の環境(JRA=10)で再起動した(`20261205-svc/run-rollback/`)。
- `verify` に `runner.validate_registration` を追加した。テストは 10 件。
- 別件(Phase 0 とは無関係): 09:45 以降、自動スロットの予測はすべて `NATIVE_LIVE_QUOTE_EXPIRED`(オッズ観測から予測まで 30 秒以内の契約)で拒否されていた。オッズ観測から終了までは 17 秒から 44〜90 秒に、開始からオッズ取得までは 104 秒から 150〜300 秒に延びた。ロードアベレージは 15 コアで 16。主因は別プロジェクト(chinchiro)の headless godot 2 本(各 約 400%)と、並行する学習ジョブだった。間隔を 5 秒にしても、この失敗は直らない(30 秒の窓は、オッズ取得後の CPU 処理の時間で決まる)。

### v2 の適用(11:18:56)
- 方式: training の `contract.py` には触れず、serving 側の `serving_policy.py` で JRA の下限 5 秒を判定する(spec の Phase 0 を参照)。
- 事前のテスト: 本番チェックアウトとは別の完全なコピー 2 つで、関連テストをパッチなし/ありの両方で回した。scripts 418 → 438(新規 20)、scrape 26、eval 4 → 6、training 3、ops 67 → 70。失敗は 0 件。release のテストは 11 件。
- 11:18:56 apply が成功した(`artifacts/native-refresh206/20261205c/`)。ロックの取得までに 180 回待った。
- 直前の 11:18:50 に、別のセッションが api を再起動していた。11:18:56 には worker も外部からの SIGTERM で止まっていた(私の操作ではない)。そこで、api(古いコードのまま起動していたもの)・ops-api・worker の 3 つを、11:19:41 に JRA の継承値を除いた環境で起動し直した(`artifacts/native-refresh206/20261205c-svc/run/`)。
- 確認: `check` は patched・stale_pins [] ・ポリシー 5 秒。設定と当日 state の sha は一致。`verify` は 4 秒で VERIFIED。api の `/api/v1/market-ev/day` と `/api/v1/races/{id}/market-ev` は 200(`source.status: exclusive`)。
- 11:19:53 開始の最初のイベントは `SOURCE_POLICY_NOT_EXCLUSIVE` で拒否された。`live/src/horseracing_live/source_exclusive180.py` も training の `validate_policy` を直接呼んでいた。事前の洗い出しで `live/` と `db/` を検索範囲から漏らしていた。
- rollback は `RELEASE206_CHANGED_SINCE_APPLY` で拒否された。適用後に、別のセッションがスケジューラ設定を張り替えていたため(設計どおり、相手の変更を上書きしない)。そこで前に進めて直した。
- 追補 1(`phase0-amend1.patch`): `live` の projection を `validate_serving_policy` に替え、`db/src/horseracing_db/source_guard180.py`(CLI の入口のゲート)の JRA の下限を 5 にした。リポジトリ全体を検索して、training の `validate_policy` の直接呼び出しと 10 秒の下限は、これ以外に残っていないことを確認した。
- 確認: 追補後のコピーで、db 45・live 51・scripts 471 件がすべて通った。release のテストは 13 件。
- 11:32:41 `release amend` で適用した(`artifacts/native-refresh206/20261205d-amend1/`)。`check` は patched・stale_pins [] 、`verify` は VERIFIED。2 ファイルとも毎回新しいプロセスで読まれるので、常駐プロセスの再起動は不要。
- 追補には rollback がない。戻す場合は、`git apply -R phase0-amend1.patch` のあと、固定を手で張り替える。

# Phase 1 の適用手順(非開催日)

`phase1` は Phase 0 が入った木にだけ当たる。開催日は拒否する(`--allow-meeting-day` で上書きできる。ただし、tick の合間に入れる `launchd` の切替も含めて、非開催日を標準とする)。

1. 事前確認: `check` が `"tree": "patched"`・`"stale_pins": []`・`"policy_interval": 5` を返すこと。さらに `git apply --check specs/206-native-refresh-throughput/phase1.patch` が通ること。`service.py` が base と違う場合は、パッチを切り直す。
2. パッチ: `live/.venv/bin/python -m scripts.native_refresh206.release phase1 --out artifacts/native-refresh206/<YYYYMMDD>-phase1`
   - `service.py` を差し替え、有効化設定と、スケジューラ設定の固定 sha を張り替える。スケジューラ設定には `resident.py` の固定も足す。そのうえで新しいサブプロセスで検証する。失敗したら全部戻す。
   - この時点では、毎分の launchd ジョブは従来どおり動く(記憶は無効のまま)。
3. 切替: `live/.venv/bin/python -m scripts.native_refresh206.release launchd --mode resident --out artifacts/native-refresh206/<YYYYMMDD>-launchd`
   - scheduler.lock の空きを最大 15 分待つ。plist から `StartInterval` を外し、`KeepAlive`・`ThrottleInterval 30` を足して、実行するモジュールを `scripts.native_refresh206.resident` に替える。そのうえで bootout/bootstrap する。
4. 確認(3 つとも満たすこと)
   - `launchctl print gui/$(id -u)/jp.horseracing.jrdb-morning184` で、実行中のプロセスがあり、引数が `scripts.native_refresh206.resident` であること。
   - `artifacts/jrdb-morning184/latest.json` の `observed_at` が毎分更新され、status が `WAITING_NEXT_MEETING`(非開催日)であること。`NOT_READY` が続く場合は戻す。KeepAlive は exit 2 でも起動し直すので、ログの行が出ているだけでは稼働の証拠にならない。
   - `artifacts/jrdb-morning184/launchd/stdout.log` に `"resident206":"STARTED"` と、毎分の `"resident206":"TICK"` があること。次の開催日には、`history_proofs` の `memo` が増えていること。
5. 戻す(この順序。逆順の `rollback` は `RELEASE206_RESIDENT_STILL_INSTALLED` で拒否される)
   1. `release launchd --mode interval --source artifacts/native-refresh206/<YYYYMMDD>-launchd --out …-launchd-back`
   2. `release rollback --out artifacts/native-refresh206/<YYYYMMDD>-phase1`

**注意**
- `resident.py` はスケジューラ設定に固定されている。編集すると `AUTOMATION_SOURCE_CHANGED` で全 tick が止まる。編集した場合は張り替えが要る(ほかの固定ファイルと同じ)。
- 別セッションの張り替え(stable forecast)は既存の固定に追記する方式なので、`resident.py` の固定は消えない。
- 常駐プロセスは、読み込んだソースが変わると tick の境界で終了し、launchd が起動し直す。起動し直した直後の最初の予測だけは、完全な検証(約 35 秒)になる。
- venv の依存(pandas・lightgbm など)を更新したら、`launchctl kickstart -k gui/$(id -u)/jp.horseracing.jrdb-morning184` で起動し直す。監視しているのはリポジトリ内の `.py` だけ。
- 常駐プロセスは毎回ソースからコンパイルする(古い `.pyc` を避けるため)。`artifacts/native-refresh206/no-pyc` は作らないこと。

# Phase 1b の適用手順(非開催日・Phase 1 の後)

前提: Phase 1 は、Phase 1b と同じ版の `scripts/native_refresh206/resident.py` で当てる。Phase 1 から Phase 1b までの間に `resident.py` を変えると、設定の固定が古くなり `check` で止まる(Codex 8 回目)。

1. サーバーを入れる: `live/.venv/bin/python -m scripts.native_refresh206.release server --mode install --worker-pid <ops worker の pid> --out artifacts/native-refresh206/<YYYYMMDD>-server`
   - worker の環境(起動時の環境+`apply_policy`)を写した plist で起動する。この時点の worker は旧コードのままなので、サーバーには依頼しない。
   - `artifacts/native-refresh206/spool/server.json` の state が `idle`(予熱に約 35 秒)になることを確認する。
2. worker を差し替える: `release phase1b --out artifacts/native-refresh206/<YYYYMMDD>-phase1b`
   - `worker.py` のパッチと、server・resident・ops client の固定を有効化設定に足す。全か無か。
3. ops worker を再起動して、新しい `worker.py` を読ませる(Phase 0 の手順 4 と同じ。シェルに `HORSERACING_JRA_MIN_INTERVAL_S` を残さないこと)。
   - worker の pid が変わっても環境が同じなら、サーバーはそのまま使える。環境を変えて起動し直した場合は、手順 1 をやり直す(`server --mode remove` の後に install)。
4. 確認: 手動の「データ更新」を 1 回押し、`artifacts/native-refresh206/spool/client.log` の最後の行が `"decision": "resident"` であること。`subprocess` の場合は `reason` で原因が分かる(例: `environment_differs:<キー名>`)。サーバー側では `artifacts/native-refresh206/server/stdout.log` に `"server206":"DONE"` が出る。
5. 戻す
   1. `release rollback --out artifacts/native-refresh206/<YYYYMMDD>-phase1b`
   2. worker を再起動する。
   3. `release server --mode remove --out …-server-remove`
   - サーバーを止めるだけなら、手順 3 だけで済む。止まった時点で、心拍が古くなった client は subprocess に戻る。


## 適用記録(2026-12-05 夜・開催日の全レース終了後)

翌日(12/06)に間に合わせるため、非開催日を待たずに `--allow-meeting-day` で当てた。17:01 の時点で、当日の 36 レースはすべて結果あり(最終の発走は 16:20)。
- 事前確認: `check` は patched・stale_pins [] ・ポリシー 5 秒。`phase1.patch` と `phase1b.patch` は `git apply --check` を通過。
- 17:01:53 `phase1`(`artifacts/native-refresh206/20261205e-phase1/`)。直後の毎分 tick(17:03:01)は `MEETING_AUTOMATION_ACTIVE`。
- 17:03:23 `launchd --mode resident`(`…/20261205e-launchd/`)。17:03:31 に `resident206 STARTED`、その後は毎分の TICK が 0.2〜0.7 秒で出ている(当日の予測は残っていないため)。
- 17:04:48 `server --mode install --worker-pid 64650`(`…/20261205e-server/`)。環境は 8 キー。17:05 台に idle になった(予熱は約 1 分)。
- 17:06:45 `phase1b`(`…/20261205e-phase1b/`)。ジョブ 0 件を確かめてから当てた。17:06:46 に worker を、同じ argv・同じ起動時環境で起動し直した(新しい pid 63737、`…/20261205e-svc/`)。`worker_environment(63737)` の結果とサーバーの心拍の環境は一致した。
- phase1b の後の tick(17:08:31)も `MEETING_AUTOMATION_ACTIVE`。`check` は patched・stale_pins [] 。
- 残っている確認
  - 実クリックで `client.log` に `resident` が出ること。
  - 12/06 の最初の予測スロットで、`history_proofs` の `memo` が増え、`NOT_READY` が出ないこと。

## 追補 2(2026-12-05 18:30・前日予測の出馬表一覧の探索)

- 症状: 12/06 の前日予測が `HISTORY_SELECTED_ENTRY_RAW_MISSING` で止まった。12/05 の成績を過去データに足す処理が、出馬表の元ファイル一覧を見つけられなかった。
- 原因: `scripts/jrdb_morning184/history.py` の `_entry` は、一覧を呼び出し側のフォルダ(前日予測は `artifacts/source-exclusive180/eve`)を起点に探していた。朝の自動取得で入った日の一覧は `runs/<日>/morning/collector/` にあるので、朝のスケジューラからしか見つからない。
- 修正(`amend2.patch`): 登録済みの出馬表の記録(`…/morning/entries/attempt-NNNN/entry-receipt.json`)から `…/morning/collector/entry-manifest.json` をたどる候補を足した。一覧の中身の検査(契約・日付・種別・sha・置き場所)は変えていない。先に見つかった候補が優先される点も同じ。
- 18:30:27 `release amend2 --allow-meeting-day`(`artifacts/native-refresh206/20261205f-amend2/`)。`history.py` はスケジューラ設定に固定されているので、固定を張り替えた。`check` は patched・stale_pins [] 、`verify` は VERIFIED、18:32 の tick は `MEETING_AUTOMATION_ACTIVE`。常駐の 2 プロセスは `history.py` を読み込んでいないので、起動し直していない。
- クリック前の読み取り確認: 本番のコードで、前日予測と同じ設定から 12/05 の出馬表(469 頭)を取り出せた。12/05 の成績ページは 3 場ともそろっている。
- 戻し方: 前日予測を一度でも実行すると、12/05 の過去データが有効化設定に登録される。そのため `rollback` は `RELEASE206_CHANGED_SINCE_APPLY` で拒否される(Codex 9 回目 P1)。修正は候補を足すだけなので、戻す必要が出た場合は `git apply -R amend2.patch` の後に固定を手で張り替える。
- Codex 9 回目
  - P1: クリック後は自動の戻しが拒否される → 適用直後(クリックの前)に check・verify・tick・読み取り確認を済ませた。
  - P2: 前夜に登録すると、翌朝の過去データ更新は `UNCHANGED` になり、夜間に公式の成績が訂正されても拾わない → 残るリスクとして受け入れる(11/28 の前日予測と同じ扱い)。
  - P2: tick との重なり → 適用後に正常な tick を確認した。
  - P3: 今夜だけなら `eve_service.py` 側で `runs` を渡す案もある → 不採用。呼び出し側によらず登録済みの記録から探す、という利用者の方針に合わせた。`collector-resume-*` など別の配置にも対応するなら、登録時に一覧のパスと sha を記録へ結び付けるのが確実(今後の課題)。
  - テスト: 実配置の再現・後ろの候補でも中身を検査すること・一覧が無ければ従来どおり MISSING、を追加した(`test_jrdb_morning184_history_entry.py`、修正前は 2 件失敗)。release のテストが本物の LaunchAgents を読んでいた隔離漏れも直した。

# Phase 2 の適用手順(非開催日・12/07 の予定)

オッズを出馬表の日別一覧の直リンクで取る(spec の Phase 2)。`phase2.patch` は `scrape/src/horseracing_scrape/jra/navigate.py` と `scripts/source_exclusive180/official.py` を変える。前者はスケジューラ設定、後者はモデル有効化設定で固定されているので、開催日には当てない。

1. 事前確認
   - `check` が patched・stale_pins [] であること。
   - `git apply --check specs/206-native-refresh-throughput/phase2.patch` が通ること(base の sha 一覧と一致していること)。
   - 実行中・待機中のジョブが 0 件であること。
2. `live/.venv/bin/python -m scripts.native_refresh206.release phase2 --out artifacts/native-refresh206/<日付>-phase2`
   - パッチ・両設定の固定の張り替え・新しいプロセスでの `verify` を、ロック下でまとめて行う。途中で失敗したら全部元に戻る。
3. 常駐の 2 プロセス(スケジューラとサーバー)は、読み込んだソースが変わったことを検知して自分で終了し、launchd が起動し直す。起動し直したことを、スケジューラの `resident206 STARTED` とサーバーの心拍が `idle` に戻ることで確かめる。ops worker は `official.py` を自分では読み込まない(サーバーか subprocess が読む)ので、起動し直さなくてよい。
4. 適用後の確認(次の開催日)
   - `artifacts/native-refresh206/odds-route.log` に 1 レース 1 行が出る。`route` は `direct` が大半で、`requests` は 6(robots.txt の再取得があれば 7)。
   - `fallback` の割合と理由、`link_age_seconds`(日別一覧の取得から単複の POST までの秒数)を見る。
   - 自動予測の `NATIVE_LIVE_QUOTE_EXPIRED` が増えていないこと。

## 巻き戻し

`release rollback --out <phase2 の out>`。適用後に別の変更で固定が張り替わっていると `RELEASE206_CHANGED_SINCE_APPLY` で拒否される。その場合は `git apply -R phase2.patch` の後に固定を手で張り替える(追補 2 と同じ)。

## 確認範囲(2026-12-05 夜・実装時)

- 本番のファイルは触らず、作業用コピーに当てたものを pytest のプラグインで差し込んで検証した。
- 新規テスト 26 件(`scripts/tests/test_native_refresh206_phase2_odds.py`): 実 `JraFetcher`・実 `Walker`・保存済みの JRA ページ。直行 6 件・候補なし/曖昧 8 件・直行失敗後 9 件・再巡回なし・同じ cname を再送しない・O 側の複数一致は送らずに停止・拒否と予期しない redirect とパース失敗は即停止・T−3 hold の待機と中止・前回の呼び出しのリンクを使わない・ログに cname が出ない(失敗時も 1 行)・リンクの完全一致、そして直行と従来の巡回で receipt・sha・単複 snapshot が一致すること。パッチ前のツリーではモジュールごと skip。
- パッチ済みでの実行: `PYTHONPATH=.:specs/206-native-refresh-throughput live/.venv/bin/python -m pytest -p phase2_pytest_plugin scripts/tests/test_native_refresh206_phase2_odds.py`
- 既存の関連テスト(scripts の source_exclusive180・jrdb_morning184・native_refresh206・10 時購入など 558 件、scrape の JRA 158 件、live の source_probe 14 件)は、パッチ前後とも全件成功(パッチ後の scripts は新規込みで 584 件)。
- release の `phase2` の適用・固定の張り替え・巻き戻しのテストを追加した。

# 10 時ジョブの固定の張り替え(非開催日・12/07 に Phase 2 の後)

## 経緯(2026-12-06)

- 10 時の購入判断ジョブ(launchd `jp.horseracing.jrdb-10am-purchase`、毎日 09:57 起動)は、封印付きの `artifacts/sk-10am-purchase-live/release.json` に取得設定 `config/source-operations.json` の sha を固定している。一致しないと `TEN_AM_SOURCE_POLICY_CHANGED` で止まる。
- 12/05 11:18 の Phase 0 v2(`20261205c`)でこの設定の `jra_official_interval_seconds` を 10→5 にしたが、10 時の release は張り替えていなかった。12/05 の 10 時ジョブは書き換え前(10:08)に済んでいたので成功し、12/06 09:57 のジョブは全レース分が失敗した(`automatic1000` が作られない)。
- 影響: 12/06 は 10 時の判断が全レースで無い。詳細画面は自動予測の記録だけを見ていたので、データ更新しても「未計算」のままに見えた(画面は 12/06 に直した。spec の「12/06 の不具合」を参照)。朝 8 時のオッズ取得と、発走前の各時点の予測は正常だった。

## 手順

1. 事前確認: `release check` の `ten_am_policy_pin` が `stale` であること。09:40〜10:45 の外であること(10 時ジョブの起動時刻を避ける。範囲内なら `RELEASE206_TEN_AM_JOB_WINDOW` で拒否される)。
2. `live/.venv/bin/python -m scripts.native_refresh206.release tenam --mode install --out artifacts/native-refresh206/<日付>-tenam`
   - 次の条件をすべて満たすときだけ張り替える。
     - 固定されている sha が、封印済みの Phase 0 の記録(`NATIVE_REFRESH206_RELEASE_V1`)の `policy.before.json` と一致する。
     - その記録の適用後の設定 sha が、今の設定と一致する。
     - 差が取得間隔(10→5)の 1 か所だけである。
     - スケジューラ設定の `policy_file_sha`・`policy_path` が、今の設定と一致する。
     - 10 時ジョブの実装ファイルの sha が、記録どおりである。
   - 古い release を `revisions/<release_sha>/` に保存し(release 本体と実装のコピー)、`source_policy`・`previous_release`・`previous_implementation` だけを差し替えて封印し直す。winner 更新と同じ `winner-release.lock` の下で行う。
   - 切り替える前に、旧と新のバイト列と計画(`plan.json`)を out に保存する。途中で止まったら、同じ `--out` で実行し直せば完了する。
   - `--allow-meeting-day` は受け付けない。
3. 確認
   - `release check` の `ten_am_policy_pin` が `current` になる。
   - `live/.venv/bin/python -m scripts.jrdb_10am_purchase_live`(`--send` なし)が `TEN_AM_SOURCE_POLICY_CHANGED` を出さずに計画だけを返す。
   - 次の開催日(12/12)の 10 時に、`artifacts/source-exclusive180/service/<日付>/automatic1000/status.json` が作られる。

## 巻き戻し

- `release tenam --mode remove --out <上の out>` で戻す。
- 設定が 5 秒のままだと、古い固定に戻した時点で同じ失敗が起きる。そのため、設定が古い固定の sha に戻っているとき(Phase 0 を巻き戻した後)だけ戻す。それ以外は `RELEASE206_TEN_AM_POLICY_NOT_RESTORED` で拒否する。
- バックアップの sha・封印・release_sha は、書き込む前に照合する。
- Phase 2 だけを巻き戻すときは、10 時の固定は張り替えたままでよい(設定は 5 秒のまま)。

## 残る点

- 共有の設定を書き換える処理と、その設定を固定しているすべての利用者の張り替えは、1 つの手順にはまとまっていない。いま設定を書き換えるのは Phase 0 の apply・rollback だけで、どちらも適用済みか予定がない。`check` が `ten_am_policy_pin` を表示するだけで、成功の条件には入れていない。
- 年次準備の `serving-draft.json` は 10 時 release のファイル sha を `active_2026_reference` に保存している。年次準備で今の参照として使うときは作り直す。

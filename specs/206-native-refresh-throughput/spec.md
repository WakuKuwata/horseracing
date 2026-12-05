# 発走前の更新と予測を速くする

**Date** 2026-12-05

## 背景(実測)

レース詳細の「データ更新」(ops → `scripts.source_exclusive180.service` の subprocess)と、launchd `jp.horseracing.jrdb-morning184` の発走前スロット予測(90/60/30/15/5 分前)は、同じ `RuntimeBackend.refresh` を 1 レースずつ新しく実行する。

- 2026-11-29 の 121 件の中央値は 124 秒。内訳は次のとおり。
  - 準備 34 秒。cProfile では 84% が 95.8 万行の履歴に対する `native_frame_sha` だった。ファイル sha と fast seal は別に照合済み。
  - 公式サイトの取得 71 秒。8 リクエスト × 10 秒の共有リミッタで、内訳は出馬表 3・変更 1・馬場 1・オッズ 3。
  - 予測 16 秒。
- スケジューラは 1 tick あたり最大 2 件を直列に処理する。そのためスロットの開始遅れは中央値約 3 分、最大 14 分だった。5 分前の判定が締切(発走 45 秒前)を過ぎて拒否された例もある。手動更新も同じ共有リミッタを取り合い、2〜3.5 分かかる。
- 律速は CPU ではなく「リクエスト数 × 間隔」である。
- 実バグが 1 件ある。`due_events` の key が `post.isoformat()` の digest で作られる。BAC 由来の発走時刻は JST、DB(JRA 由来)の発走時刻は UTC なので、同じ時刻でも key が変わる。このため 90 分前の取得が同じレースで 2 回走る(12/05 は 8 レース中 7 レース)。

## 利用者の決定(2026-12-05)

- バグ修正と本 spec を両方進める。
- JRA 公式サイトの 1 リクエストあたりの間隔を 10 秒から 5 秒に下げてよい。176 の下限 10 秒は、この決定で上書きする。netkeiba の下限 10 秒は変えない。

## Phase 0(2026-12-05 に開催日の途中で適用済み・v2 11:18:56+追補 1 11:32:41)

**効果の実測(11:33 以降)**: 公式サイトへのリクエストは、ちょうど 5 秒間隔で出ている(`artifacts/jra_archive` の時刻)。共有リミッタを複数の利用者(スロット予測・T−3 の判断記録・他のジョブ)が使うので、1 件の 8 リクエストはその列に混ざり、取得は 44〜186 秒になる。単独なら 44 秒。

**残る失敗**: 開催中の鮮度切れ(`NATIVE_LIVE_QUOTE_EXPIRED`)。オッズ観測から予測完了まで 30 秒以内という契約に対し、CPU が混むと 46〜51 秒になる。主な負荷は別プロジェクトの godot と、並行する学習ジョブ。これは Phase 1(常駐化)でも直接は消えない。オッズ取得後の処理(projection と予測)を軽くするか、開催中に重いジョブを並走させない運用が要る。

**v2 で適用(11:18:56)**: training の `contract.py` は変えない。serving の 4 か所(`official` / `manual` / `entries` / `settlement`)は、新しい `scripts/source_exclusive180/serving_policy.py` の `validate_serving_policy` で JRA の下限 5 秒を自分で判定し、残りの項目は training の `validate_policy` に、JRA の値だけ `max(x, 10)` にして渡す(型・有限・5 以上は先に判定する)。`serving_policy.py` はモデル有効化設定の `code_hashes` に追加して固定した。学習登録の固定 21 ファイルとパッチの重なりは 0 件(機械的に確認)。`release verify` は本番と同じ `load_native_production` を新しいプロセスで通す。

**v1 を巻き戻した理由**: `training/.../source_exclusive180/contract.py` は、学習登録(`artifacts/source-exclusive180/registration.json` の `code_hashes`)でも固定されていた。適用後の最初のイベントは `TRAINING_REGISTRATION_NOT_VALID` で拒否された。serving はこのファイルの `validate_policy` で JRA の下限を判定するので、このファイルだけを元に戻すことはできない。5 秒化には、学習登録の固定 sha の張り替え(`registration_file_sha` / `registration_sha` → 有効化設定 → スケジューラ設定の連鎖)が必要になる。さらに、完了済みの学習ジョブ記録(年×seed の数十件)が `registration_sha` を固定しているので、張り替えは数十ファイルに波及する。このため v2 では training 側を触らない方式に切り替えた。`release verify` は学習登録の検証も行うように直した(同じ失敗は自動で元に戻る)。

T-90 の二重実行の修正と、JRA の間隔 5 秒化。

- 差分は `phase0.patch`(17 ファイル)。切り出し元のファイルの sha は `phase0.base-sha256.txt` に記録した。
  - 修正: `due_events` で `post = post.astimezone(JST)` に正規化する。同じ時刻は 1 つの key になり、実際の発走時刻の変更は従来どおり別の key になる。
  - 旧 key との互換: 同じ時刻を UTC で綴った旧 stamp の key が当日 state にあれば、そのイベントは済んだものとして扱う(開催日の途中で入れても、同じスロットを再実行しない)。当日の実 state で、新旧の `due_events` の計画が 4 時間先まで一致することを確認した。
  - 下限 10→5 の変更箇所: `scrape/.../politeness.py`、`scripts/source_exclusive180/manual.py`、`ops/.../source_exclusive180.py`、`scripts/source_operations_172.py`(JRA 専用の `MIN_JRA_INTERVAL_S` を新設)、`training/.../source_exclusive180/contract.py`、`eval/.../source_exclusive180.py`、`scripts/jrdb_ops.sh`、`scripts/jra_ops.sh`。
- 適用スクリプト: `scripts/native_refresh206/release.py`(`check` / `apply` / `rollback`)。`stable_draw_idm_deploy.py::repin` の型に従う。パッチの適用・照合(base/after の sha 一覧)と設定の張り替えを、スケジューラと出走表登録のロックの下で 1 回で行う。途中で失敗したら、すべて元に戻す。
  - 変更済みの固定ファイルがパッチの範囲外にあれば止まる。
  - ポリシーは 1 行だけ書き換える。
  - モデル有効化設定は、出走表登録と同じロックの下で再封印する。
  - スケジューラ設定の `code_hashes` / `inference_code_hashes` / `policy_file_sha` を張り替えて再封印する。
  - 3 ファイルはバイト単位で退避し、`rollback` でそのバイトを書き戻す。
- 9 ファイルのうち 6 ファイルは、スケジューラ設定またはモデル有効化設定の `code_hashes` で固定されている(scheduler.py・contract.py はスケジューラ設定、manual.py・ops の source_exclusive180.py・source_operations_172.py・eval の source_exclusive180.py・contract.py はモデル有効化設定)。手で編集すると自動取得が全部止まる(fail-closed)ので、必ず `release.py` で入れる。
- 当初は非開催日に入れる予定だった。利用者の「今困っているので今すぐ適用したい」(2026-12-05)を受けて、`--allow-meeting-day` を足した。この経路では、当日の `scheduler-state.json` の `settings_sha` も同じロックの下で付け替える(イベントは保持する)。新しいファイルの検証は、パッチ前のコードを読み込み済みの自プロセスではなく、新しいサブプロセス(`release verify`)で行う。手順と経過は `release.md`。

**効果の見込み**(実測は `release.md` の適用記録): 取得 71 秒 → 約 36 秒、1 件 124 秒 → 約 89 秒。T-90 の重複が消えて、各レースで 1 件分の枠が空く。

## Phase 1: 常駐のスケジューラ(2026-12-05 実装・未適用。切替は非開催日 12/07 の予定)

**方針(Codex 5 回目の助言を採用)**: runtime 全体は保持しない。保持するのは、履歴が固定の `raw_rows_sha` に一致するという検証の成功だけで、これをプロセス内で記憶する。読み込んだデータを呼び出しの間で共有しないので、in-place 変更による汚染や時刻依存の検証の飛ばしが起きない。

- **`service.py`(パッチ `phase1.patch`)**
  - `enable_history_proof_memo()` を呼んだプロセスでだけ、`native_frame_sha`(24 秒)の成功をキーごとに記憶する。既定は無効で、従来と同じく毎回完全に検証する。
  - キーは、パス・file sha・`raw_rows_sha`(有効化設定と manifest の 2 つ)・**その回に読んだ frame の `fast_frame_sha`**・codec・seal runtime。
  - 毎回、parquet を読み直し、file sha・fast seal・entry・モデル・朝の追加入力をすべて従来どおり検証する。追加入力の検証はそれぞれの回の `clock` で行う。
  - 失敗は記憶しない。記憶は最大 4 件。fast sha をキーに含めるので、file sha の照合から読み込みまでの間に差し替えがあっても、記憶には当たらない。
- **`scripts/native_refresh206/resident.py`(新規・スケジューラ設定に固定)**
  - 変更していない `scheduler.tick` を、メインスレッドから 60 秒ごとに呼ぶ(`runtime_deadline` の SIGALRM が使えるのはメインスレッドだけ)。
  - 長い tick の後はすぐ次を実行する。溜まった分を後から取り戻すことはしない。
  - tick の境界で exit 0 し、launchd KeepAlive が新しいコードで起動し直す。条件は次のどれか。
    - 読み込んだリポジトリ内のソースのどれかがディスク上で変わった。tick 中のピン照合はディスクを読むので、メモリ上の古いコードを見逃してしまうため。tick 中に初めて import され、その間に更新されたファイルも「変更」として扱う。
    - JST の日付が変わった。
    - 6 時間たった。
    - RSS のピークが 6GB を超えた。
  - tick ごとに、リポジトリ内モジュールの `functools` キャッシュを消す。`jrdb.vocab` は翻訳表をキーなしで保持しているため、旧プロセスと同じ状態にそろえる。
  - backend と DB セッションは、従来どおり呼び出しごとに作って破棄する(`bound_session` が engine を dispose する)。
- **切替(`release.py phase1` → `launchd --mode resident`)**
  - `phase1` は、パッチ・有効化設定とスケジューラ設定の張り替え・新しいサブプロセスでの検証を、全か無かで行う(Phase 0 と同じ規律)。
  - `launchd` は、scheduler.lock が空く(tick と tick の間)のを待ってから plist を書き換え、bootout/bootstrap する。実行中の tick は殺さない。
  - 戻すときは `launchd --mode interval --source <切替時の out>`、次に `rollback --out <phase1 の out>`。
- **手動の「データ更新」は Phase 1b(下記)**。

**実測(2026-12-05・実データ)**
- `load_runtime` は、初回 34.9 秒、2 回目以降 13.0〜16.8 秒。
- 4 レースの受領予測(`p_raw`・`p_top3_raw`・`odds`)を bit 単位で再現した。履歴・entry・追加入力は使用前後で変わっていない。
- RSS のピークは 1.85GB で頭打ち。import は 1 秒。
- 残りの 13 秒は相対指数・過去走・モデル読み込み・朝入力。いずれも時刻に依存する検証を含むので、記憶の対象外のまま残す。
- `load_runtime` はオッズ観測より前に終わる。このため、鮮度契約(観測から予測完了まで 30 秒)には直接は効かない。効くのは、スロットの開始遅れと CPU の占有時間。

## Phase 1b: 手動の「データ更新」を常駐サーバーで処理する(2026-12-05 実装・未適用)

**方針**: ops の検証経路は変えない。`dispatch_claimed` が service を起動する `launch`(従来は `subprocess.run`)だけを差し替える。差し替え後も、ops が `result.json` と receipt を自分で検証することは同じ。常駐スケジューラ(Phase 1)とは別のプロセスにする。tick のロックと手動処理を互いに待たせず、スロットを遅らせないため(Codex 7 回目も別常駐を推奨)。RAM は約 2GB 増える。

- **ops 側** `ops/src/horseracing_ops/native_spool206.py`(stdlib のみ・ML を import しない)と、`phase1b.patch`(`worker.py` が `launch=launcher_for(job)` を渡す)。
  - 対象は `refresh_race` で `refresh_origin == "manual_ui"` のジョブだけ。一括更新・補完・`refresh_day`・`expected_return` は従来の subprocess のまま。
  - サーバーに依頼する条件
    - 受付枠(`slot.lock` の非ブロッキング flock)が取れること。並列のクリックは subprocess で並走させる(従来どおり)。
    - 心拍が 5 秒以内・`idle` であること。
    - argv が race refresh であること。
    - 子プロセスに渡す `HORSERACING_*` と、プロキシ・TLS 証明書の変数(`HTTPS_PROXY`・`SSL_CERT_FILE` など 12 個)が、サーバーの環境と完全に一致すること。
    - 条件を満たさないときは subprocess。理由は `client.log` に残す(環境の差はキー名だけで、値は残さない)。
  - 受け渡しは、spool の中で原子的な rename によって行う。
    - 5 秒以内に受理されなければ requests→withdrawn に rename する。この rename が成功したときだけ subprocess を実行する(最大 1 回の実行)。
    - サーバーが実行前に拒否した場合(`executed: false`)も subprocess に戻す。
    - 受理された後はフォールバックしない。結果の id や out が依頼と違う場合・応答がない場合は失敗(従来の timeout と同じく `NATIVE_SERVICE_TIMEOUT` / `NATIVE_DISPATCH_FAILED`)。
- **サーバー** `scripts/native_refresh206/server.py`(live venv・launchd `jp.horseracing.native-refresh206-server`・KeepAlive)
  - メインスレッドで 1 件ずつ、従来の子プロセスと同じ `service.main(argv)` を呼ぶ。
  - argv は厳格に照合する。race refresh の形だけを受け付け、policy・モデル・profile は自分の起動引数と一致すること。out は `ops/<UUID>/<hex32>` の空ディレクトリであること。依頼から 15 秒以内であること。
  - 依頼ごとに、環境(JRA の起動時検査が `os.environ` に書く間隔を含む)と `functools` キャッシュを起動時の状態に戻す。
  - 起動時に当日の `load_runtime` で予熱する。
  - 610 秒を超えた依頼は watchdog がプロセスごと終了させる。従来の `subprocess.run` の timeout が子を殺していたのと同じ意味で、ops は pid に signal を送らない。watchdog は `faulthandler.dump_traceback_later(exit=True)`。C のスレッドで動き GIL を要らないので、GIL を握ったままの C 呼び出しで止まっても終了できる(Python のスレッドや SIGALRM では終了できない)。
  - SIGTERM は、受理から done を書き終えるまで待つ。受理した依頼に答えないまま止まることも、実行し終えた依頼の done を書かずに止まることもない。
  - 受理した直後にソースの変化をもう一度確かめる。変わっていれば実行せずに拒否し(ops は subprocess で新しいコードを実行する)、その後で終了する。
  - ソース・日付・寿命・RSS の変化で、依頼の境界で終了する(Phase 1 と同じ)。
- **環境の一致**: サーバーの環境は、ops worker の起動時の環境(`ps eww`)に、172 wrapper の `apply_policy` を再生したもの。wrapper が自プロセス内で書く値は `ps` に出ないため、こうしている。2026-12-05 に実際の worker で確認した結果は 8 キー(JRA 5・netkeiba 10・active・shared limiter 1 など)。
- **実測**
  - 実サーバーの起動: 予熱 34.7 秒で idle になる。SIGTERM で停止する。
  - 実データで予測を再現できることは Phase 1 で確認済み(履歴の検証の記憶・4 レースで bit 一致)。
  - 実クリックでの E2E は、次の開催日に `client.log` の `resident` で確認する。
- **見込み**: 手動クリック 1 件の load が 35 秒→13〜17 秒(サーバーが idle のとき)。

## Phase 2: 公式サイトへのリクエストを減らす(2026-12-05 実装・未適用。適用は非開催日)

### 現状(1 レース 8 リクエスト)

`OfficialCollector.collect_live`(`scripts/source_exclusive180/official.py`)は 1 回の実行で 1 レースを扱う。

| 順 | 内容 | 件数 |
|---|---|---|
| 1〜3 | 出馬表: D 索引(pw01dli)→ D 日別一覧(pw01drl)→ 全レース出馬表(pw01des) | 3 |
| 4 | 変更情報(accessI・固定 cname) | 1 |
| 5 | 馬場・天候(accessJ・固定 cname) | 1 |
| 6〜8 | オッズ: O 索引(pw15oli)→ O 日別ページ → レース別単複(pw151ou) | 3 |

### 分かったこと

- 2 件目の **D 日別一覧に、その場の全レースの単複ページ(`accessO.html`・`pw151ou…`)への直リンクがある**(fixture `scrape/tests/fixtures/jra/daylist_d_tokyo_20261101.sjis.html`・12 件)。O 巡回で得るリンクと URL もチェック値も一致した(Codex 確認)。
- 全レース出馬表(pw01des)にも D 索引にも、単レースの出馬表へ近道するリンクはない。出馬表は 3 件のまま。
- 変更情報は取消・除外・発走変更・騎手変更の判定に、馬場は現行の馬場・天候 receipt に要る。省略も統合もできない。順序も変えない(projection は列ごとに新しい `observed_at` を採るため、順序を変えると採用値が変わりうる)。

### 採用する変更(A): オッズを D 日別一覧の直リンクで取る

- 同じ実行で取得した D 日別一覧から、対象レースの単複リンクを選んで直接 POST する。O 索引と O 日別ページの 2 件を省き、**通常 8 → 6 件**(5 秒間隔で約 10 秒短縮)。
- リンクの照合(POST 前): `accessO.html` かつ `pw151ou` の完全な形式で、cname の開催日・年・場・回・日次・R がすべて対象レースに一致し、かつ一意のもの。ラベル文字列は信じない。同じ照合を従来の O 巡回にも適用する(今は R しか見ていない)。
- 応答の照合(POST 後): 既存の検査をすべて残す(`quote.race_id == rid`・`current`・`official_at <= fetched_at`・全頭の正規 ID・出走状態の一致)。
- 取り直しの上限:
  - 候補なし・曖昧 → 送らずに従来の O 巡回へ。計 8 件。
  - 直行 POST がパラメータ不良・別レース・最終オッズ → O 巡回を 1 回だけ。計 9 件が上限。新しい `Walker` の内部再巡回は使わない(使うと 12 件まで増える)。パラメータ不良を起こした cname が O 巡回で再び出たら打ち切る。
  - robots・レート制限・ポリシー拒否・予期しない redirect・全頭不整合は即停止(取り直さない)。
- cname は 1 回の実行のメモリ内だけで使う(176 FR-001 の読み替えはしない)。receipt・ログ・常駐プロセスのキャッシュ・archive には残さない。
- オッズは従来どおり最後に取る。30 秒契約の起点は実取得時刻のまま。
- 変わらないもの: receipt の内容と sha(cname は入らない・`source_url` は同じ `accessO.html`)・単複 snapshot・予測値。
- 変わるもの: `artifacts/jra_archive` に O 索引と O 日別ページの採取が残らなくなる(D 側の raw は残る。単複 HTML はもともと非保存)。
- 計測(結果ファイルの集計に足す。receipt には足さない): 経路(direct / fallback の理由)、D 日別一覧の取得から単複 POST までの秒数、`official_at` の経過秒数。

### 見送り

- B(スロットの 2 レースで出馬表・変更・馬場を共有して 12 → 7〜10 件): 保留。2 件目の変更・馬場が CPU・ロック・T−3 待ちで古くなり、「同じ入力なら同じ予測」の要件を緩める判断を伴う。スケジューラのイベント単位の backend 構成(shadow・floor・payout・5 分前)も大きく変える。A 適用後に、スロットの p95 と締切超過を見て判断する。
- tick 内で D 索引だけ共有(12 → 11 件): 効果が小さいので B と一緒に判断する。
- 間隔を 5 秒未満にする: 主情報源を失う危険に見合わない(利用者決定)。
- 出馬表・変更・馬場を実行をまたいでキャッシュする: 発走時刻以外の項目が古くなる・FR-001。
- 出馬表を単複ページや D 日別一覧で代替する: header receipt の情報源が変わる。

### 見込み

| | 現在 | A 適用後 |
|---|---|---|
| 手動 1 レース | 8 件 約 40 秒 | 6 件 約 30 秒 |
| スロット 2 レース | 16 件 約 80 秒 | 12 件 約 60 秒 |

### 必要なテスト

- 実 `Walker`+偽 HTTP+固定時計で: 正常 6 件、候補なし 8 件、直行失敗後 9 件が上限。別日・別場・別開催・別 R・別券種・重複候補、同じ cname の再出現、最終オッズ、全頭不一致、拒否時の追加送信ゼロ(既存の collector テストは `FakeWalker` なので、この経路は新規に書く)。
- 同じ応答バイト・同じ時計で新旧を比べ、receipt と sha・単複 snapshot・予測値・DB 採用値が一致すること。30 秒境界、発走境界、T−3 hold、別 refresh へ cname が持ち越されないこと。

### 適用

- `official.py` はモデル有効化設定で、`navigate.py` はスケジューラ設定で固定されている。開催日には入れない。非開催日に `release.py`(phase2)でパッチを当てて両方の設定を張り替え、常駐プロセスはソース変更で起動し直す。
- 学習の `contract.py` と学習登録には触れない(どちらもこの 2 ファイルを固定していない)。

## Phase 3: 手動と自動の優先度(設計待ち)

- 手動クリックと自動スロットを、期限付きの 1 本のキューで扱う。
- 実行中の取得はそのまま続け、次の空き枠では手動を優先する。ただし締切が近いスロットは締切を優先する。

## 守る制約

fail-closed、receipt の sha 封印、当日取得の要件、予測値の一致(同じ入力なら同じ予測)、イベントの冪等性、共有リミッタ、T−3 判断記録(capture window)との共存、netkeiba の下限。

## Success Criteria

- Phase 0: 適用後の最初の開催日に、どのレースでも 90 分前のイベントが 1 回だけ実行される。公式取得の中央値が 45 秒以下になる。
- Phase 1〜3: 手動の「データ更新」から予測の反映までが中央値 60 秒以下になる。スロットの開始遅れが中央値 60 秒以下、締切超過 0 件になる。予測値は従来経路と一致する。

## 未決事項

- `JraPageRef` の「run」を、常駐プロセスの寿命(当日内)と解釈してよいか → 読み替えない(Phase 2 は 1 回の実行の中だけで使う)。
- レース別オッズページの cname が日中に変わるか(未確認。日単位の索引ページは 1 時間変わらないことを確認済み)。
- 出馬表ページにオッズへのリンクがあるか → D 日別一覧にある(Phase 2 で使う)。全レース出馬表にはない。

## Codex レビューの扱い(2026-12-05・2 回)

- **採用**
  - T-90 の key 修正を先に入れる。
  - 常駐化を、検証キャッシュのファイル化より優先する。
  - 出馬表のリンクからオッズへ行き、同じ時刻帯のレースをまとめて N+2 リクエストにする。
  - release の全か無か(途中失敗で完全に戻す)。
  - rollback は apply が書いたバイトのときだけ実行する。
  - after-sha によるパッチの同一性の照合。
  - パッチの適用と取り消しをロック内で行う。
  - rollback の開催日ガード。
  - 再起動元の環境に残る 10 秒の確認。
  - Phase 1 の再照合キーに全入力ファイルの sha を含める。
- **不採用**
  - オッズの ref をファイルに保存するキャッシュ: 176 FR-001 に反する。
  - 出馬表の終日キャッシュ: 発走時刻以外の項目が古いまま残る。
- **採用(3 回目・開催日の途中で入れる計画)**
  - 互換はパッチに含める(後付けすると after-sha から外れて rollback が拒否される)。
  - 当日 state は、旧 settings_sha の一致を確かめてから付け替え、rollback で戻す。
  - 停止中は手動更新が止まり、スロットを 1 つ取り逃す可能性がある。停止を短くし、api は触らない。
- **不採用**
  - 「旧 key の存在を完了扱いにしない」: 現行の `due_events` も key の存在だけで判定している。互換はその判定を UTC の綴りに広げるだけなので、意味は変わらない。

## Codex レビュー(4 回目・v2)
- **採用**
  - `serving_policy.py` をモデル有効化設定に明示的に固定する。
  - 本番のモデル読み込み(`load_native_production`)まで検証する。
  - `release.json` の書き込みも自動復元の範囲に入れる。
  - api・ops-api・worker の 3 つを適用直後に再起動する。
  - 適用前に実行中のジョブが 0 件であることを確かめる。
- **不採用**
  - eval の `source_only_mode` を共用する案: serving の 4 か所の判定の意味が変わる範囲が広い。`max(x, 10)` の前に型・有限・下限を判定すれば、現行の契約で抜け道はない(Codex も同意見)。
  - 将来、training の契約に JRA の間隔と他の項目を突き合わせる規則が入った場合は、この方式を見直す(残リスクとして記録)。

## Codex レビュー(5 回目・Phase 1 設計)
- **採用**
  - 最初の一手は、`native_frame_sha` の検証成功だけを記憶する(runtime 全体をキャッシュしない)。
  - 照合と読み込みは同じバイト列に対して行う(fast sha をキーに含めて担保する)。
  - 時刻に依存する追加入力の検証は、毎回その回の `clock` で行う。
  - メインスレッドで直列に実行する。
  - 遅れた tick を積み増さない。
  - backend と DB セッションは呼び出しごとに作る。
  - コードが変わったら処理の境界で再起動する。
  - 切替時に旧定期起動を止める。
  - 手動(C)は後段に回す。
- **不採用**
  - 外部監視による停止の検知: launchd KeepAlive と `runtime_deadline`(590 秒・3590 秒)で足りる。
- **保留**
  - 検証成功をファイルに保存して、subprocess 経路(手動更新)でも省く案。信頼の起点が「毎プロセスでの再検証」から「封印済みの記録」に変わるため、別途判断する。


## Codex レビュー(6 回目・Phase 1 実装)
- **採用(修正済み)**
  - launchd の切替: ロックを取った後に、前提を全部照合し直す(phase 1 の after・`resident.py` の固定・plist の `--settings` が対象設定であること)。
  - launchd の切替: `bootout` の後に `print` で停止を確認する。
  - launchd の切替: 復旧時の `bootstrap` の失敗は `RELEASE206_LAUNCHD_RECOVERY_FAILED` として区別する。
  - launchd の切替: `launchd.json` は復旧の範囲内で書く。
  - phase 1 の `rollback`: 常駐ジョブが入ったままのときは拒否する(KeepAlive が起動失敗を繰り返すのを防ぐ)。
  - 古い `.pyc`(同じ秒・同じサイズの更新)を避けるため、常駐プロセスは毎回ソースからコンパイルする。`main` で pycache を空のディレクトリに向け、plist にも `PYTHONDONTWRITEBYTECODE` と `PYTHONPYCACHEPREFIX` を足した。起動は 2 秒遅くなる。
  - 起動時に監視対象が読めなければ、tick の前に終了する。
  - SIGTERM: tick と tick の間なら即座に終了する。tick 中なら終えてから終了する(plist の `ExitTimeOut` は 660 秒)。
  - 稼働確認は、ログの行だけでなく `latest.json` の更新と status で行う(手順に追記)。
  - venv の依存を更新したら、ジョブを再起動する(手順に追記)。
- **不採用**
  - 「file sha の照合と parquet の読み込みが別々の open になっている穴」: 既存経路にもある穴だが、記憶に当たるのは fast frame sha が完全検証済みの frame と一致する場合だけ。その場合 frame の内容は同一なので、予測は変わらない。記憶によって悪化はしない。
  - 遅延 import 後に mtime を保ったまま置き換える件: 意図的な改ざんの想定であり、範囲外。
- **残リスク(記録)**
  - 開催日の途中で張り替えるとき、tick が設定を読んでからロックを取るまでの間に release が終わると、当日の state が旧 sha で作られうる。非開催日には state が作られないので起きない。開催日の途中で張り替えるのは例外運用に限る。

## Codex レビュー(7 回目・Phase 1b 設計)
- **採用**
  - 保存した pid への SIGKILL をやめ、サーバー内の watchdog にする(別の依頼や再利用された pid を殺さないため)。
  - 原子的な受付枠(flock)を設ける。
  - out の形を `ops/<UUID>/<hex32>` に直す(実際のジョブ ID は UUID)。
  - 対象を `manual_ui` に限る。
  - done を id と out に結び付ける。
  - 環境は毎回戻す(JRA の間隔が `os.environ` に残る件。Phase 1 の `resident.py` にも反映)。
  - Phase 1 のパッチを前提条件にする(サーバーは無ければ起動を拒否する)。
- **不採用(既存と同じ)**
  - worker の再起動でコミット済みの処理が再キューされうる件: subprocess の子も worker の停止後に生き残るので、既存の経路にも同じ穴がある。
  - 同一レースの手動と自動の並走: 従来も並走している。共通のレースロックは Phase 3 で扱う。

## Codex レビュー(8 回目・Phase 1b 実装)
- **採用(全 8 件)**
  - 二重実行: 依頼の公開(link)の後で一時ファイルの削除が失敗すると、OSError で subprocess に戻っていた。削除の失敗は無視し、公開に失敗した場合も依頼のファイルが残っていればフォールバックしない。
  - SIGTERM: 受理の直後や、`main` の後で done を書く前に止まると、依頼を失っていた。`in_request` を受理から done の書き込みまでに広げた。
  - watchdog: Python のスレッドは GIL を握った C 呼び出しの間は動けない。`faulthandler` の C スレッドに替えた(テストでは正規表現の爆発的なバックトラックで確認した)。
  - 固定の順序: `resident.py` は Phase 1 の実装の後で変えた。本番には Phase 1 はまだ当てていない(設定の `code_hashes` に resident は無い)ので、Phase 1 を今の `resident.py` で当て、Phase 1b までの間に `resident.py` を変えないことを手順書に書いた。`_repin` は固定済みのファイルをすべて今のディスクから取り直すので、Phase 1b も同じ版で固定する。
  - ソース変化の競合: ループの検査から受理までの間にコードが変わる場合がある。受理の直後に `SourceWatch.changed()` を確かめ、変わっていれば拒否して終了する。
  - ネットワークの環境変数: プロキシ・TLS 証明書の変数も一致の条件に入れた(ops 側とサーバー側に同じ 12 キーの一覧を置く)。
  - 待ち時間には monotonic 時計を使う。壁時計が飛んでも、サーバーが実行中の依頼を ops が打ち切らない。
  - 取り下げの `try` を `os.rename` だけにした。subprocess 自身の FileNotFoundError を「受理された」と取り違えないため。
- **追加したテスト**: 公開後の削除失敗・壁時計の飛び・フォールバックの FileNotFoundError・ネットワーク変数・受理後のソース変化・受理から done までの SIGTERM 待ち・GIL を握った C 呼び出しでの watchdog。
- **残るリスク**
  - watchdog は `_exit` で終わるので、実行中の DB トランザクションはサーバーの終了で切れる。従来の子プロセスに timeout で SIGKILL を送っていたのと同じ扱い。
  - 実クリックの E2E は未確認(本番のデータ更新を伴うので、切替後の開催日に `client.log` で確かめる)。

## Codex レビュー(10 回目・Phase 2 設計・2026-12-05)

結論は「A を先に採用、B は保留」。Claude の暫定案と同じ方向。

- 採用: リンク照合を開催日・年・場・回・日次・R の完全一致にする(従来の O 巡回にも適用)/取り直しの上限 9 件と内部再巡回の禁止/同じ cname の再出現で打ち切り/即停止する失敗の列挙/D 取得から POST までの秒数と fallback 率の計測(約 15 秒は上限にできない。リミッタ待ちと T−3 hold があるため)/`official_at` の経過秒数の観測/archive から O の 2 採取分が減ることの明記/実 Walker のテストと新旧比較テスト/I・J の順序を変えない。
- 採用(B の保留理由として): 2 件目の変更・馬場が古くなり、値が古いまま provenance 時刻だけ新しく残りうる。
- 保留: tick 内の D 索引共有(12 → 11)。B と同時に判断する。
- 採用しない指摘: なし。
- 追加で必要と判断したもの: 計測値は receipt に入れない(入れると receipt の sha が変わり、パリティが崩れる)。

## Codex レビュー(11 回目・Phase 2 実装・2026-12-05)

P0・P1 はなし。
- 採用(P2): 適用後に `release check` が `RELEASE206_PATCHED_FILES_UNEXPECTED` で止まる(`official.py` は Phase 0 の after 一覧にある)→ `check` は、after 一覧が全部一致している後続リリース(phase2)の sha を優先して照合する(`SUPERSEDING_KINDS`)。release のテストで、適用後と巻き戻し後の `check` を確かめる。
- 採用(P2): O 日別ページに完全一致のリンクが複数あると、取り直しで両方送って 9 件を超える → `match` を渡した巡回は、一致が 2 件以上ならレースの POST 前に `ParseError` で止まる(再巡回でも同じ)。
- 採用(P2): パッチ前のツリーで新規テストが失敗する → パッチ前はモジュールごと skip。パッチ済みで検証する手段として `phase2_pytest_plugin.py`(一時フォルダでパッチを当てて差し込む)をリポジトリに置いた。
- 採用(P3): 取り直しが失敗したときに経路ログが残らない → `route: failed` と固定コード(他の例外はクラス名だけ)を書く。
- 採用(P3): 完全一致の正規表現が末尾の改行を許す → `fullmatch` にした。
- 採用(P3、記述のみ): `link_age_seconds` は日別一覧の受信から単複の受信までで、送信時点の上限値である(応答の遅れを含む)。`service.py` は `odds_routes` を結果に載せない。計測の経路はログに限る(固定ファイルの変更を増やさない)。
- 採用しない(P3): 候補なしのときの通常の O 巡回が、予期しない redirect でも再巡回する → 今日の動作そのもの。変えると従来経路との一致が崩れるので Phase 2 では触らない。
- 追加したテスト: O 側の複数一致・末尾改行・直行 200 のパース失敗で追加送信ゼロ・日別一覧の後に T−3 hold が始まる場合の待機と中止・失敗時のログ。
- 追加しないテスト: 予測値と DB 採用値の比較 → projection の入力は receipt と単複 snapshot で、両経路でバイト一致を確認済み。receipt から projection までは既存のテスト(`test_collected_real_parser_receipts_feed_native_projection_without_db`)が見ている。

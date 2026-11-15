# R9 の前に直すもの(2026-11-15・利用者決定「その順で直すのを進めて」)

netkeiba を止めても公式(JRA)と JRDB だけで回るようにするための修正 4 件。11/15 の追いつきで見つかった欠陥と、
`netkeiba_enabled: false` で ops の更新が丸ごと止まる問題を扱う。実装は worktree で行い、開催終了後に反映する
(ops の subprocess は稼働 checkout を毎ジョブ import するため)。

## 1. 更新ジョブ(ops `refresh_race` / `refresh_day`)を netkeiba 無しで回す

**今**: `run_one` / `run_day` は最初に `make_fetcher()`(netkeiba)を作り、`NetkeibaDisabled` なら即 SKIPPED。
公式オッズの取得も、その後の予測(`enqueue_forecast_refresh`)と期待回収率(`_maybe_enqueue_expected_return`)の
投入も一緒に止まる。画面の更新ボタン・日次一括・予測の先回りがすべて止まる。

**直し**: netkeiba が無効のとき「公式経路」で同じ仕事をする(netkeiba が有効なら今のまま=バイト不変)。

`run_one`(1 レース・origin manual_ui / daily_bulk):
1. 出走行が DB に無い → FAILED `reason=no_entries`(行は JRDB の前日取込みか公式の緊急モードが作る。ここでは作らない)。
2. 変更情報(`CHANGES_URL` 1 ページ・その日の全レース分)→ `apply_jra_changes(race_ids=[race_id])`
   = 発走時刻・取消/除外・騎手変更。これが今の netkeiba entries の役(土台の sub-step)。失敗 → FAILED。
3. 結果未確定なら単複オッズ `refresh_race_win_odds`(既存・馬体重も書く)。netkeiba への fallback はしない。
4. 発走時刻 + 10 分を過ぎていて結果がまだ無いとき、公式の成績ページ(その場の 1 ページ)→ `upsert_jra_results` +
   `upsert_jra_payouts`(race_ids=[race_id])。成績は公式が先着になる(通過順もここで入る)。
5. 組合せのオッズ表(exotic quotes)と馬プロフィール補完は行わない(summary に `skipped: netkeiba_disabled`)。
6. 予測・期待回収率の投入条件は今と同じ(2 が FAILED でない / 3 が書いた)。
7. summary に `route: "official"`、各 sub-step の job を `calls` に。

`run_day`(日次一括):
- レース一覧は netkeiba の listing の代わりに **DB の races(その日)**。0 件なら SKIPPED `reason=no_races_in_db`
  (JRDB の entries を先に流す)。
- 通過順の patch-up(`corner_backfill`)は netkeiba 専用なので投入しない。

要求数の目安: 1 レース = 変更情報 1 + オッズ(索引 2〜3 + 1)+ 終了後の成績(索引 2 + 1)≈ 5〜8 件(10 秒間隔で 1 分前後)。
日次一括 36 レースは変更情報を毎回取り直すので ≈ 200 件(約 35 分)。変更情報の結果をジョブ間で使い回すのは
キャッシュになるので v1 ではしない(FR-001 の「cname を貯めない」と同じ)。

## 2. 発走時刻の優先規則

**今**: `post_time` は静的項目(`_STATIC_GROUPS`)で「JRDB は netkeiba を上書き・netkeiba は JRDB を上書きしない・公式は両方を上書き」。
JRDB の前日ファイル(BAC)は 1 分ずらす前の時刻(11/14 は 4 レース・11/15 は 3 レースで 13:00 vs 公式 13:01)なので、
前日の古い値が当日の値を上書きし、その後の netkeiba の訂正も入らない。

**直し**: `post_time` を静的項目から外し、専用の規則にする:
- 公式(変更情報・出馬表)は常に書く(今と同じ)。
- netkeiba は公式の値には書かない(今と同じ)。JRDB の値には書く(当日の値なので)。
- JRDB は **空欄のときだけ** 書く(新しいレース行を作るとき)。既に値があれば `keep` + 差を `post_time_mismatch` で数える。
- 他の静的項目(距離・クラス等)の規則は変えない。

11/14 の 4 レース(202603030307 / 202603030312 / 202608050301 / 202608050309)は今も JRDB の値(1 分早い)。
過去のレースなので 1 回限りの修復で公式の値に戻す(利用者の承認が要る)。

## 3. SRB(成績レースデータ)の速報→正式

**今**: 版の新旧判定(`files.classify_version`)は SED/SEC だけに 速報→正式 の自動規則がある。SRB は SED の zip に
同梱され同じ日程で配信されるのに規則が無く、正式版が `held` になる。しかも成績の取込みは `usable` の SRB
(=速報版・status `fetched`)を読んでラップを書くのに、SRB の行にはレース単位の状態を付けないので `applied` にならない。
承認(`apply-held`)は「承認済みで未適用の版がある」として拒否される(行き止まり)。

**直し**:
- `build_meta` の版(edition)を SRB にも付ける(SED と同じ `sed_edition`)。`classify_version` の 速報→正式 を SRB にも。
- 成績の取込みは **適用する SED と同じ版の SRB だけ** を読む(速報の SED は入力にしない規則を SRB にも)。
- SRB の行にも SED と同じレース単位の状態を付け、`applied` にする。
- 既にある `held` の正式版 SRB(11/07・08)は、承認時に「未適用の版が速報版なら pending とみなさず `superseded` にする」で通す。

## 4. 組合せのオッズ表(exotic quotes)

netkeiba にしか無い。公式サイトの組合せオッズのページは 176 で作っていない。v1 は **取らない**(1 の 5)。
作るかどうかは別に判断する(使い道は 080 の測定用の記録で、表示と買い目は使っていない)。

## 検証

- 1: netkeiba 無効の policy で `run_one` / `run_day` の公式経路の単体テスト(fake fetcher)・有効時は今の経路のまま
  (既存テスト不変)。予測・期待回収率の投入条件。
- 2: 遷移表のテスト(JRDB→空欄は書く・JRDB→既存は keep・netkeiba→JRDB 値は書く・公式→何でも書く)。11/15 の 3 レースを
  再現する結合テスト。
- 3: 速報/正式の SRB の版判定、SED と同じ版だけ読む、applied になる、held の承認が通る。
- 反映は開催終了後。R8(11/21〜23)の隔離試験で 1〜3 を通しで確かめる。

## Codex の確認(2026-11-15・gpt-6-astra・read-only)と採否

| 指摘 | 採否 | 対応 |
|---|---|---|
| 変更情報の成功＝予測可能ではない。予測の投入条件をジョブの終了状態と分ける | 採用 | 投入条件 = 出走行あり(STARTED ≥1)∧ 変更情報をその日の頁として読めた(`changes_page_ok`)∧ 結果未確定。ジョブの状態とは別に判定 |
| 終わったレースにオッズ・予測を先に走らせない。成績を先に | 採用 | 発走 + 10 分を過ぎたら成績だけ(オッズ・予測なし) |
| 結果があっても払戻が欠けると永久に残る | 一部採用 | 結果ありでも公式単勝払戻が無ければ成績ページを取る。通過順の欠けは公式の成績が先着でない限り埋まらない(既知・result-review) |
| 既にキューにある通過順の後埋め(corner_backfill)の扱い | 採用 | netkeiba 無効では SKIPPED のまま |
| 期待回収率は単勝オッズを書いたときだけ(馬体重だけの更新と区別) | 採用 | `odds_written_races > 0` のときだけ投入 |
| 日次一括は DB の races だけでは全レースの保証にならない | 保留 | v1 は DB の races。不足は R8 の隔離試験で見る(JRDB の前日取込みの確認は手順書) |
| 「netkeiba 有効時バイト不変」と §2 は両立しない | 採用(例外として明記) | §2 は netkeiba 有効時にも効く挙動変更(JRDB の時刻を netkeiba が直せる)。欠陥の修正なので例外とする |
| post_time の mismatch が計上されない | 採用 | `post_time_mismatch` を upsert で数える |
| post_time の全書込み経路 | 採用 | 出馬表(netkeiba/JRDB/公式)・変更情報・修復 CLI が同じ `field_transition` を通る。修復 CLI も JRDB は空欄だけ埋めるに変わった(テスト更新) |
| 公式同士・netkeiba 同士の古い観測の逆転 | 保留 | 既存の挙動(静的項目は観測時刻を見ない)。今回の範囲外 |
| JRDB の訂正版でも既存の時刻は直らない | 採用(制限として明記) | 意図した制限。直すのは公式・netkeiba |
| SRB の版を取得時刻で決めるのは弱い。同じ配布物で対にする | 採用 | 成績の取込みは同じ zip(同じ取得時刻・なければ Last-Modified)の SRB だけを読む。版の自動規則は SED と同じ(SED にも同じ弱さがあり既存の D9a を踏襲) |
| SRB の状態を SED のコピーにするのは不十分 | 一部採用 | ラップは同じレースのトランザクション内で書くので、SED のそのレースの結果を SRB の同じレースに付ける。SRB 固有の失敗はレースごと失敗になる |
| 既存 held の救済は対象を絞る | 採用 | 「承認しようとする版が正式で、未適用の兄弟が速報版」のときだけ速報版を superseded にする(SED/SEC/SRB・日次のみ) |
| 反映はジョブを止めてから main を切り替える | 採用 | 下の「反映手順」 |

## 反映手順(開催終了後)

1. 公式・netkeiba・JRDB の取得プロセスと ops worker を止め、実行中ジョブが無いことを確かめる(`GET /ops/v1/jobs`)。
2. このブランチを main にマージし、ops-api と worker を再起動する(policy は `netkeiba_enabled: true` のまま=更新は今の経路)。
3. 11/07・08 の SRB 正式版を承認する: `jrdb_ops.sh apply-held <id> --profile current --yes --replaces none`
   → `jrdb_ops.sh results <日> --profile current`。
4. 11/14 の 4 レースの発走時刻は利用者の承認を得て公式の値に戻す(修復は旧値を条件にした更新)。
5. 公式経路は R8(11/21〜23)の隔離試験の複製 DB で `netkeiba_enabled: false` にして確かめる。本番の切替は R9。

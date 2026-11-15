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

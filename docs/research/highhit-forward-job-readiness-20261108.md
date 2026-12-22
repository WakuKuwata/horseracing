# 前向き結果データの準備状況

**目標は未達。追加の精度・回収率改善はこの調査では測定していない。** 前goal turnは第三DB会計・未完了producerの部分診断まで進んだprogress。今回は、待つべき処理が確認できるか、既存の保存資料から固定15レースの結果を補えるかを調べた。

14:34:37 JST、固定36 race scopeと2026-11-08のday/date scopeのingestion_jobsから最新200件を取得した。該当総数872でoverflow。返却分はsucceeded177/partial23、expected_return57/jra_odds56/refresh_race48/recommend19/predict19/refresh_day1。返却分のactiveが0でも、未返却672件にactiveがないとは言わない。

この不足を解消する別観測として、14:39:07 JSTに同じscopeへqueued/running条件をCOUNT/ORDER/LIMITより前に加えたところ、0返却/該当総数0・overflowなしだった。したがって当該DB scopeでactive rowは確認できなかった。全システムのworker不在や実プロセス停止は証明していない。実プロセスのlive handleを得ていないため、verified waitではない。2観測は別時刻で、件数や処理を合算して同時状態にしない。

最初の返却200件には8Rのrefresh_raceが各2件あった。最も新しく作られたjobの完了は福島13:19:59（登録post13:40）、東京13:30:36（13:50）、京都13:42:50（14:01）。各2件の完了は全て登録3postより前で、発走後の結果取得を行った証拠にはならない。これは返却済みsubsetだけの診断であり、全872件や他scopeのpostrace作業が存在しなかったとは言わない。job成功やprocessed_rowsの大きさを全頭結果・払戻完備の認証に使わない。

2観測とも初回成功。計6SELECT/SET2、READ ONLY/REPEATABLE READ、接続5秒・statement5000ms、時計・scope・200行上限・rollback/close成功を確認。結果COUNTを含め、結果・払戻・オッズ・ラベル・特徴・モデルのqueryは0。job起動・再起動・DBwrite・native・fit・HTTP・失敗scoreの追加実行も0。接続値は既存memory-only providerだけで扱い、argv/files/log/例外文に出していない。

独立file-only監査は初回17,522検査。全SQL/params/返却列/active述語位置/caps/時計/cleanup/statusと件数・8R診断が一致し、job時刻異常・負の数値countは0。41入力とcurrent runtime7163ファイル/Python originを前後確認。producer側native-image確認記録はあるが、この独立metadata監査でnative-imageを別検査したとは主張しない。モデル数学テストやnative予測の反復は0。

既存default archiveもmetadataだけを確認した。artifacts/scrape_archiveの8547 url.txtから、登録15レースのnetkeiba結果URL15、保存payload名116件を特定した。登録各3postより後のfilename clockを持つ候補は0。別担当がmarker SHA・URL対応・116の名前/サイズ/clockを再計算して一致した。gz/html内容はopen/decodeしていない。filename clockはsource認証ではなく、custom保存先や実serviceの環境設定は未確認である。

JRA側の7 markerはaccessOとcname hashで、markerだけから日付/レース対応を確立できない。今日の公式結果全体がないという結論にはしない。既知の公式app結果URLのweb navigationも今回1回はtool上inaccessibleだったが、全公式sourceの利用不能は断定しない。raw_data内の当日を含むファイル名は見つからず、既知のJRA-VAN保存先には2026ファイルがなく、2025ファイルの更新は4月だった。これも既知の保存先だけのmetadata確認である。

固定15/211と元の93選択・閾値を維持。最新の結果状態は14:06保存snapshotで全15pendingだったという範囲を超えて更新せず、今回metadataから現在の全頭結果を推測しない。型往復で止まったproducerは未完了のまま、追加再試行なし。別の保存先があれば教えてほしい旨を質問し、返事がないことをデータ不在の証明にはしない。

次の必要証拠は、固定対象について発走後に取得された結果資料、または既存更新の新しい完了証拠である。未取得結果を外れ/払戻0にせず、同じ過去の閾値調整を増やして成功例を作らない。歴史検証の独立完了9方式・144件の条件評価（共通対照の反復を含む）・採用可能0、単日/新armの正式採用・正式判定・目標達成falseを維持する。本番/DBを変更せず、結果データが実際に確保できた範囲から固定条件で次の比較へ進む。

[初回job観測](../../artifacts/highhit-forward-job-readiness-20261108/run-first/observation.json)・[active補足](../../artifacts/highhit-forward-job-readiness-20261108/run-active-first/observation.json)・[独立監査](../../artifacts/highhit-forward-job-readiness-20261108/independent-audit-first.json)・[archive独立確認](../../artifacts/highhit-forward-job-readiness-20261108/archive-metadata-independent-review-first.json)。

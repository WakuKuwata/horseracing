# 保存済み全頭照合の独立再計算

回収率・高い的中頻度・購入機会の同時条件を確認する研究のデータ資格工程。主joinの成功だけで教師を公開せず、別実装で全840パネルの来歴と全頭対応を確認する。学習・価格列・ROI・正式な0/1教師生成・本番/DB変更は対象外。

## 独立性と順序

calibration担当のsource-only意見を採用する。主joinをimportまたは呼び出さず、辞書・集合・整数処理による別実装でentryをgroupingする。primary ledger・その採否・理由・一致件数は期待値を作る材料にせず、独立factsを全件保存した後の機械比較でのみ読む。主処理の件数へ合わせる条件調整をしない。

保存済みrawの13列とレース属性4列、原PDFから作った監査済みpanel/adapter/text streamを使用する。既存の独立payout/bridge監査のSHA付き来歴を継承し、同じ抽出結果同士の一致を原本保証と混同しない。PDF native再描画やOCRは追加しない。rawの生成は全entryを基礎にresultをLEFT JOINした保存物で、PK・件数・statusのsource-only証拠を拘束する。新たなDB照会はしない。

各文書12物理パネル、全70文書・840枠、printed identity、stream全行/byte/SHA・ファイル集合を照合する。既定の同着・全体中止も全体被覆台帳へ残し、通常の不的中へ変換しない。

通常候補について、race/date/venue/race number、全entryの一意性、started/nonstarterの互いに素な全件被覆、n_entries/n_started、NULLと非出走結果の矛盾を調べる。finished/stopped/disqualified/unknownを区別し、finishedの全順位・連続性・同着・馬番順とstopped tail集合を独立に導出する。未知を補完せず、非対応のstatusや非出走者の紙面行は保留とする。

単複の払戻馬集合はrank/statusから導出し、観測された自由長の正配当listと照合する。最終頭数からkを推測せず、表示行の先頭N件だけで的中集合を作らない。印字頭数の意味や発売開始時kを確認済みとしない。馬番・100円購入当たりの整数払戻（10円刻み、100円以上）と、全頭の対応を別に記録する。購入額もboolや小数でない整数100円かを独立に確認し、型違反があれば主処理の条件変更と混同せず追加所見へ残す。原画像金額QAは別工程で、未完了なら資格を昇格しない。

注記はtext stream上の位置・パネル所属、literalの有無と余剰を別に照合する。対応しない取消/中止/返還/他券種発売なし等の注記を、単複の特殊払戻だと断定しない。主処理と同じ保留範囲を維持し、意味の分類を実装していない部分は未確認として残す。

独立factsには検査済み、違反、依存条件未充足を区別して記録する。主処理のfirst-blocking reasonと、その後未到達の検査を分ける。主処理の最初の保留理由が独立に確認できたかを比較し、独立側が見つけた追加矛盾も隠さない。未到達をPASSと報告しない。主処理の一致集合・status・導出馬番/順位/注記との機械比較結果を私有台帳へ残す。

## 保存、実行、上限

source/tests/本計画/独立レビューと入力を実処理前にfreezeする。主protocol `9cc0874756f72e8c9dd63c5f306aa34b4446c8748a6f5966242d3863372efd5d`、主source `a9dc9d0d68e8c47e1d7f94fbfd75387e6f629c99ab92eb7b887feb06781e9a42`、別保存runtime `9775ab06909310c506c17f775f48c68314ee73fcefb3e071383d03c6bba52b4e`を来歴として拘束する。主資格ロジックへの依存は追加しない。

実runtimeは既存2,197ファイル/592 originsを使用する。version取得を先に行い、実loaded originsがruntimeと拘束repoの範囲内であること、各SHA・Python/executable/versionを検査する。未知originを無視せず、元記録を上書きしない。OS共有cacheまで網羅したという主張はしない。

max2 heavy workers、各1thread、当工程は1 child。主処理と同じ上限として840パネル/821通常候補、返却raw/dim各100,000行、出走頭出力14,778、source1ファイル512MiB/合計1GiB、projection compressed64MiB/uncompressed256MiB、rowgroup1,000,000行、source IO推定4GiB、child観察期限60秒/RSS1GiB、gzip行16MiB/stream512MiB/全2,500,000行を維持する。runtimeのhash IOはsource IOと別計上。物理的な対象行だけのdecodeや厳密な全体wall60秒を保証しない。

CLIは `--protocol --private-out --public-summary`、新exclusiveな私有child出力、公開はstatus・phase/errorclass・集計・SHAのみ。args/env/接続情報や個別race/horse/rank/amountを公開ログへ出さない。主ledgerを読む機械childは先行できるが、人による実結果の詳細監査は全A/B初回封印後に限る。全員が自分の担当を終えただけでは、この制限を解除しない。

入力・source・runtimeを前後SHA照合し、出力集合とSHAを封印する。初回失敗は保持し、独立診断後の有限1回以外は再試行しない。既存の資格・原画像初回・主ledgerは書き換えない。

## 最小の合成検査と完了境界

unknown/NULL/bool、同着・順位gap、非出走結果矛盾、stopped tail、identity/duplicate、自由長単複対象集合、note所属、first-blockingと未到達、primary値への早期非access、private/public境界を中心に、外部データを読まない小さい合成だけを行う。実装の写しとなる大量テストや成功後の無目的な再実行はしない。

この監査が通過しても金額QA、settlement fact、予測時点k、モデル入力の時点、購入時点価格、未参照/前向き成績は別の資格である。`can_adopt=false`、新規ラベル・fit・ROIは0のまま、後段の明示した資格統合へ渡す。

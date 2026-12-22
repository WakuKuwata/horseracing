# 全70文書の文字コード対応と独立照合

回収率・的中頻度・購入機会の同時条件は未達。今回は過年配当の復元に必要な文字コード対応を進めた。追加収益screenは6件90条件、採用候補0のまま。配当ラベル公開・学習・ROI再採点は今回0である。

## 実処理の結果

主処理と独立saved-output照合は、ともに初回で完走した。固定70文書・499頁の全てを確認し、数字がない頁も省かなかった。頁単位の保留理由は0で、対象fontのraw操作列とPDFium非生成文字列がfont別・頁全体の両方で全順一致した。

| 対応した単位 | 整数の意味候補 | 非数値 | 保留 | 合計 |
| --- | ---: | ---: | ---: | ---: |
| 文書/頁/font/codeの組 | 14,111 | 11,597 | 19 | 25,727 |
| 個々の対象文字 | 45,438 | 26,680 | 19 | 72,137 |

保留19文字の理由はすべて、前段で字形の確信度が一致しなかった意味候補の保留である。行列・生成文字・raw順序・scope解釈を緩めて認めたものではない。配当や馬番の役割に必要かどうかは次段で判断する。これらの数をレース数・馬数・配当ラベル数へ読み替えない。

対象外のfontを使う2,001,699文字は、この数値字形対応の対象にしていない。原記録の総数2,073,836文字と、対象72,137文字＋対象外2,001,699文字は一致した。対象外の普通の文字まで同じ方法で意味を再認証したという主張ではない。

## 認めた対応と残る制約

同じfont bytesでもEncodingが異なる場合をfont SHAだけで統合せず、同じ文書・頁・font・codeについて未使用も含む全resource候補を残した。全候補が同じexact署名と全canonical payloadを指す範囲だけを意味候補へ結合した。raw列の位置一致からnative text objectへresource所属を移植してはいない。

意味は旧15字形の二者読取と、新135字形の初回読取2件から再構築した。数値は旧15＋新21種だけ。新112非数値・2保留に数字を付けず、同じ数値を表す異なる輪郭は別に保持した。新21の囲み19/通常2と、種別未再認定のlegacy来歴も区別する。

codeの意味対応と、個々の文字の生成状態・正向き有限行列・native font来歴の利用可否を別に記録した。codeが認められても、文脈を満たさない文字を認める仕組みにはしていない。

保存操作列はq/Q/Tf/textshow/Do等を中心とし、全PDF演算の完全記録ではない。今回の照合は保存済み記録間の再計算であり、独立した二度目のPDF本文解読や全配当の原画像転記ではない。馬番・配当欄・全出走者の役割はまだ認証していない。

## 固定入力と検証履歴

主処理は833個のrepo入力/コードと591個のruntimeを固定して1回実行した。原70PDFはSHA/サイズの前後検査だけで、PDF engineで開いていない。出力は492 manifest項目とmanifest自身の計493ファイル。

独立監査は主sourceをimportせず、1,280個のrepo入力/出力と591個のruntimeを前後照合した。原7stream×70と新5stream×70、全scope、全payload、意味の二者合意、raw順序、native/行列/生成状態、全code/文字/頁、保留・null値を別式で再現してPASS。実出力集合493ファイルと失敗marker不在も前後で確認した。独立側は原PDFのSHA/サイズを再読せず、凍結済み原本manifest・原inventory監査・主処理の証拠を継承した。

主sourceの合成検査初回は13件中11件reported PASS・2件ERRORだった。一時ディレクトリの未正規化パスで成功fixtureが処理前に止まっており、負検査1件も早期パス拒否を拾っていたためguardの証拠として不十分だった。初回を保存し、親/独立診断後にテスト2箇所だけ直した限定1回で13件PASSとなった。その後に追加したnative来歴guardは別の補足1件で初回PASS、旧13件を再実行していない。RuffもPASS。

実行前protocolの点検補助も、ASTのName PLANをliteralとして解決できない初回停止を保存した。既知PLAN定数1箇所だけを解決する限定修正で点検を完了した。実データ主処理の失敗や再実行ではない。

独立監査sourceは初回の合成10確認、型区別追加3確認、実ファイル集合の補足1検査をそれぞれ区別して保存した。protocolをparseしたbytesと公表SHAを一致させる限定guardも静的差分で確認した。既存検査の反復で合格数を増やしていない。監査の実70処理は1回だけでPASSした。

## 次の検証

認証済み文字の文脈を、全840予定枠・839通常見出し・中止/補助頁の領域へ結合し、まず単複の正数配当候補を復元する。全出走者・非出走・全順位同着・不明状態を別に照合してから、完全なレースだけで非的中0円を作る。全839レースのラベル化を保証した段階ではない。

普通の整数を一律に馬番の符号へ変換せず、囲み/通常/legacyと領域の役割を分ける。また複勝の対象順位について、発売開始時の予定頭数と最終出走者を区別する[別補足](../plan/highhit-pdf-payout-sale-headcount-20261107.md)を追加した。原画像監査と別式全頭joinが揃った後で、過去年学習・後年評価へ進む。過去の再利用を未参照・前向き確認とは呼ばず、購入時点価格の不足も維持する。

既存pilot143頭のみが研究用ラベルとして利用可能という状態は変わらない。今回の処理成功を予測精度・回収率の改善として数えない。

## 証跡

- [固定計画](../plan/highhit-pdf-scoped-code-bridge-20261107.md)
- [主処理の結果](../../artifacts/highhit-pdf-scoped-code-bridge-20261107/run01/summary.json)
- [初回実行と19保留の確認](../../artifacts/highhit-pdf-scoped-code-bridge-20261107/execution-first.json)
- [実行前のsourceレビュー](../../artifacts/highhit-pdf-scoped-code-bridge-20261107/final-source-review.json)
- [実行前protocol点検](../../artifacts/highhit-pdf-scoped-code-bridge-20261107/protocol-review.json)
- [独立出力監査](../../artifacts/highhit-pdf-scoped-code-bridge-independent-20261107/run01/audit.json)
- [監査sourceのレビュー](../../artifacts/highhit-pdf-scoped-code-bridge-independent-20261107/source-review-metrics.json)
- [次の配当復元計画](../plan/highhit-pdf-payout-bulk-20261107.md)
- [次段の独立設計と制約](../../artifacts/highhit-pdf-payout-bulk-design-20261107/parent-design-acceptance.json)

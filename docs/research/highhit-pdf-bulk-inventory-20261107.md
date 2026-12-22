# 全70公式PDFの字体・構造棚卸し

## 判断

高い的中頻度・十分な購入機会・回収率100%超の同時条件は未達。今回は実配当ラベルを増やすための棚卸しであり、追加収益screen累計6件90条件・候補0は変わらない。新しい配当ラベル公開・モデルfit・ROI採点は0。

## 実施結果

前回独立raw-sealを通った2024Q4の全70原本を再検証し、入力・source等107項目と実行環境591ファイルを固定してから、単一workerで本文の字体・文字位置・原text-show・見出し・罫線を調べた。主処理は初回exit0、70文書全てINVENTORIED、途中保留文書0。499頁・2,073,836文字・839件の通常競走見出しを保存した。

839見出しの開催日・会場・回次・日次は保存metadataと一致し、見出しから診断用に組み立てたID集合も、各文書の保存済みoriginal_race_idsと完全一致した。重複・余分・欠落は0。これは見出しと元レース集合の確認であり、馬ごとの結果・配当の結合はまだ行っていない。

主runのSHAは `run01/summary.json` が `9fc5dd908f23d0c5612a2b1d5b5e75c37fef7c166b00f18a2b34515689eaf3d9`、出力manifestが `227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993`。原本・コード・実行条件は前後不変だった。

## 字体と未対応の意味

頁ごとのfont resourceを4,855記録、埋込font bytes SHAを3,111種観測した。PDFium側の頁ごとの使用font handle記録4,855件は、candidate mode2,666件・その他mode2,189件に分かれ、どちらも埋込bytesに一致した。件数は馬・レース数と区別する。

CFFから保存した輪郭は、既存15種のexact形状に一致する2,565記録と、意味未割当の23,162記録、notdef2,666記録だった。異なる輪郭署名は合計150種で、そのうち135種が既存15種に未一致。払戻領域に限定していないため、次段階で各字体の利用箇所と必要な対応を特定する。同じfont bytesで異なるEncoding/ToUnicodeを持つという診断も312記録あった。これは診断行数であり、独立した312種のfont数ではない。

頁×candidate font SHA単位で、既存pilotの非空・既知modeで適用可能なraw-byte照合12記録と、適用未確立modeの2,654記録を分離した。後者のexactフラグだけで数字の意味や単複抽出対応が確立したとは扱わない。今回の全70一括抽出としてのfuture_extraction_supportは全件falseで、新69文書のラベル公開は0。旧pilot143頭の研究ラベルは保持している。Form等の未走査によるnested-coverage不足頁は今回0だった。

## 代表22頁の構造確認

頁寸法・Box・回転・UserUnit・列ごとの見出し数/払戻marker数で文書を粗く分類すると3型だった。各型の最小catalog indexを代表に固定し、その全頁をscale1.5で一度だけPNG描画した。

| 型 | 文書数 | 代表index | 頁数 | 主な構成 |
|---|---:|---:|---:|---|
| 通常7頁 | 60 | 0 | 7 | 6成績頁＋日別集計 |
| 通常8頁 | 9 | 5 | 8 | 6成績頁＋日別集計＋開催集計 |
| 通常見出し11件 | 1 | 53 | 7 | 6パネル頁に中止案内を含み、日別集計あり |

親・別担当は同じ22画像を全て見て、構造を確認した。別担当は親の読みを受け取る前に指定2画像を先に確認し、その後の20画像も確認した。画像SHAは全件一致。これは粗い構造の確認であり、全70文書の細かなlayout同一性や全配当ペアの画像QAを証明するものではない。

元のnominal840枠と保存839レースの差1は、京都第6回第1日の第8競走の中止案内で説明できた。原画像には降雨による天候不良と安全な競馬実施が困難という注記があり、通常結果・単複払戻欄はない。最終集計も競走回数11回だった。予定馬の掲載行を出走した負例へ変換しない。[該当原本](../../artifacts/highhit-place-pdf-acquisition-20261107/raw/2024-6kyoto1.pdf)

同じ粗い頁構成でも、福島第1日12Rの3着同着と第6日8Rの1着同着が見える。次段階でも既存のレース単位同着除外を維持し、通常の単勝1組/複勝2～3組だけを全レースへ仮定しない。[第1日原本](../../artifacts/highhit-place-pdf-acquisition-20261107/raw/2024-3fukushima1.pdf)・[第6日原本](../../artifacts/highhit-place-pdf-acquisition-20261107/raw/2024-3fukushima6.pdf)

## 検査と独立監査

主sourceの初回13合成検査はPASS。Ruffはtest alias名IのE741だけで一度停止し、原source/test/logを保持して独立診断後に57個の名前tokenだけを変更した。逆変換した全test ASTは同一。Ruffの限定再検査はPASS、数値検査13件は繰り返していない。

最終レビューでprotocolファイル自身の変更検知をrunへ追加し、run以外の既存関数・classと元13testの不変を確認した補足1検査も初回PASS。別scopeのRuffも初回PASS。最終source・tests・runtime・protocolの独立静的レビューを通ってから、実70処理を初めて実行した。

実出力の独立別式監査は、816個のrepo入力と591runtimeファイルを固定した初回で、最初のfont mode hash照合により停止した。監査側が主sourceの4項目からToUnicode_modeだけを落としていたためだった。元の失敗・source・protocolを保持し、親も全4,855font記録を4項目で再構成して不一致0と独立診断した。

計算の修正をその1項目に限定し、出力先と証跡参照以外の全module AST一致を逆変換で確認した別sourceを作成した。補足schema検査1件と新scopeのRuffは初回PASS。826個のrepo入力と591runtimeを新たに固定した限定1回の再検証はPASSとなった。主run01を変更・再実行していない。独立監査が最初から通過したとは扱わない。

別式監査は全70文書・490圧縮streamのfile/content SHA・件数、2,073,836文字、150輪郭署名、見出し/body/罫線、328,401件のfont状態記録、750,578件のtext-showとfont結合を確認した。839件の見出しID集合は全70の元集合と一致し、欠落・余分・重複0。candidateのraw-code/PDFium列の診断不一致0、既知・非空・非曖昧modeに限った12照合でも不一致0。本文取得やfont bytesの起点は主実装の保存記録に依存するため、原PDFの第二decodeと呼ばず、保存済み記録の独立整合監査と明記する。

独立監査protocolは `4b4182926e672411dd13b868fed4e68a352bb2edada0b0423450f784126b5e41`、結果SHAは `bbdf034a24c139650f17533dfad25c75adecd64ed4eb7930d451ec959555d679`。全70への配当抽出一般化と新規ラベル公開は未成立のままで、新規ラベル・fit・ROIは0。旧pilotの復元済みラベルを取り消したものではない。

## 次の作業と利用制限

次段階の設計比較では、払戻領域を先に選ぶ案と、全135未知signatureを先に確認する案を検討した。領域選別で必要字形を落とす危険を減らすため、有限集合135種をまず二読者で分類し、その後に払戻欄での実使用と厳密なfont/code対応を確かめる案を優先する。明瞭な値・非数値・不明を分け、不一致や不明を数字へ強制割当しない。字形の意味が読めてもEncoding/textobject/rawcodeの対応が一意でなければ保留する。

この意味対応はまだ実施していない。原形状・原頁位置に基づく契約を別protocolで固定し、教師や期待配当から補完しない。その後、通常競走・同着・中止・補助頁を区別した単複抽出を教師から独立して保存し、別処理で全頭・順位・的中集合を照合する。

元839レース、全頭整合821、価格正常819は異なる段階の母数。今回の見出し839件をそのまま配当ラベル819レースの復元完了と呼ばない。新69件の配当ラベル公開はまだ0で、既存pilot1件143頭の復元状態だけを引き継ぐ。成功しやすい文書だけで学習・ROIを試さない。

ラベル公開と必要な画像/別式監査の後、別の事前固定計画で過去年学習→翌年評価を行う。既読2025/26の歴史検証と未参照/前向き検証、確定単勝オッズqによる近似と購入時点価格を引き続き分ける。本番・DB・追加HTTP・新installの変更は0。

## 証跡

- [計画](../plan/highhit-pdf-bulk-inventory-20261107.md)
- [実行前protocol](../../artifacts/highhit-pdf-bulk-inventory-20261107/protocol.json)
- [主run](../../artifacts/highhit-pdf-bulk-inventory-20261107/run01/summary.json)
- [全出力SHA](../../artifacts/highhit-pdf-bulk-inventory-20261107/run01/files-sha256.json)
- [親の集計観測](../../artifacts/highhit-pdf-bulk-inventory-20261107/parent-inventory-observation.json)
- [font handle件数の保存集計](../../artifacts/highhit-pdf-bulk-inventory-20261107/parent-font-handle-classification.json)
- [全70の見出しID集合照合](../../artifacts/highhit-pdf-bulk-inventory-20261107/parent-header-set-check.json)
- [合成13＋変更検知1の検査](../../artifacts/highhit-pdf-bulk-inventory-20261107/source-validation/validation-protocol-guard.json)
- [最終source独立レビュー](../../artifacts/highhit-pdf-bulk-inventory-20261107/final-source-review.json)
- [描画選択](../../artifacts/highhit-pdf-bulk-inventory-20261107/render-representative-selection.json)
- [22頁PNG描画とreceipt](../../artifacts/highhit-pdf-bulk-inventory-20261107/render01/summary.json)
- [親の構造目視](../../artifacts/highhit-pdf-bulk-inventory-20261107/visual-structure-parent.json)
- [独立構造目視](../../artifacts/highhit-pdf-bulk-inventory-20261107/visual-structure-independent.json)
- [両者の照合](../../artifacts/highhit-pdf-bulk-inventory-20261107/visual-structure-comparison.json)
- [独立監査の初回停止](../../artifacts/highhit-pdf-bulk-inventory-independent-20261107/failure.json)
- [全fontに対する親のschema診断](../../artifacts/highhit-pdf-bulk-inventory-20261107/parent-font-mode-diagnosis.json)
- [限定再検証の独立監査結果](../../artifacts/highhit-pdf-bulk-inventory-independent-20261107/retry01/audit.json)
- [826入力とruntimeを固定した独立protocol](../../artifacts/highhit-pdf-bulk-inventory-independent-20261107/retry01/protocol.json)

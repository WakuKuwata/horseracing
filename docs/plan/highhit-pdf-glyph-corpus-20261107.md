# 全135未登録字形の意味確認準備

## 現在地と目的

直前のgoal turnは進捗。70文書499頁・839通常競走見出しの棚卸し、保存記録の独立整合監査、代表22頁の2者構造目視を終えた。主runは初回完走。独立監査はschema1項目欠落の初回を保持し、独立診断後の限定1回再検証でPASSした。元データ・失敗・全protocolは変更しない。

回収率・高い的中頻度・十分な購入機会の同時条件は未達。追加収益screen6件90条件・候補0、既存pilot143頭のみラベル利用可能、新69文書のラベル公開0を継承する。今回の字形確認自体をROI検証へ数えない。

## 採用する順序

払戻領域を先に選んで必要字形だけ読む案と、有限集合135種を全件読む案を比較した。領域選別の取りこぼしを防ぐため、全135の匿名contact sheetを先に作り、二読者の独立記録を固定してから照合する。払戻領域・Encoding・rawcode・textobjectの厳密対応は後段に分離する。

数字への強制割当は禁止。各読者は明瞭な値/非数値/不明と確信・根拠を記録し、他読者の読値、教師、払戻額、ROIから推測しない。不一致・不明は保持して保留。字形の意味が一致しても、馬番・通貨額・全頭教師ラベルを生成しない。

## 固定入力と範囲

- 独立監査 `artifacts/highhit-pdf-bulk-inventory-independent-20261107/retry01/audit.json` SHA `bbdf034a24c139650f17533dfad25c75adecd64ed4eb7930d451ec959555d679` とprimary filemanifest SHA `227861dbe77932368b46702c3b09aa7ed66e54e94b9e166f28586650ff2ea993` に結合する。
- 全70のoutlines/fonts/stream-manifest、既存15種のexact-outline metadata、source/tests/plan/review/runtimeのSHAを本文読取前に固定する。703個の既存主出力も開始時に再確認する。
- 原70PDFはfile SHA/sizeだけを前後照合し、PDF engineでは開かない。70組の入力indexは0～69で一意、各stream pathはprimary manifestの対応indexへ結合する。
- 全CFF輪郭の異なる150署名から既存15を除いた135署名を過不足なく扱う。署名が同じ場合は完全なpayloadのcanonical bytesも一致することを要求する。
- 署名のSHA昇順だけでcell001～135へ並べる。金額・教師・馬番・predictions・出現頻度で選別/順序変更しない。
- 全fontresource scopeの出所を記録し、代表は最小(catalog index,page0,resource,glyph)。これは字形を保有するfontresourceの来歴であり、実char使用回数や払戻欄での使用証明ではない。
- 原135 payloadのfontMatrix/advance/全制御点/閉路は無丸めで保持。既存anchor値・font名・glyph名・codeを意味として転用しない。

## 描画と判読

既存PILとstdlibだけで保存輪郭を描画し、PDF parser/engine・DB・HTTP・教師/予測を呼ばない。PDFを作成/編集しない。元probeは参照だけとし、変更・再実行しない。

表示ではFontMatrixの全affineを適用し、bboxのaspect比を保って145px範囲へ配置し、画面のy方向へ反転する。元cubicを24分割して線で表示する。この表示の離散化・bbox調整をexact署名へ使わない。5列×3行、180×190px/cell、900×570px/sheetの9枚を固定する。画像ラベルはcell IDだけ。署名・font・glyph・原code・読値はsheetへ表示しない。

cells.jsonは匿名cell→署名/sheet/row/column、provenance.jsonは署名→exactpayload/全出所/代表として別保存する。入力/出力SHA、画像寸法とcell総数、非truncation、明示上限、前後hash一致を記録する。

二読者は同じ9枚を全て見て、それぞれ135cellの初回記録を別ファイルへ保存する。親の読みを独立担当へ渡す前に両記録を固定する。親の判読も独立担当の記録を読む前に保存する。読めないcellを黙って省かない。判読が不一致なら原画像の追加確認を別witnessとして保存し、初回記録を書き換えない。

判読schemaは各cellのimage SHA・cell ID・visible_reading・numeric_value(intまたはnull)・kind(enclosed_integer/plain_integer/non_numeric/ambiguous)・confidence(clear/uncertain)・ambiguous(bool)を必須とする。字形のcaption番号を読値にしない。非数値と不明のnumeric_valueはnull。二読者の数値・kind・明瞭性が揃った場合にだけ意味候補とし、数字の値域から矯正しない。馬番の妥当域・払戻欄との関係は後段のrole検証で判断する。

## 実行と確認

新sourceは `scripts/roi_explore/highhit_pdf_glyph_corpus_20261107/`、成果物は `artifacts/highhit-pdf-glyph-corpus-20261107/`。1worker/1thread・既存隔離Python/runtime591ファイルを使用し、新install・本番/DB変更なし。

新moduleの必要な小合成検査・Ruff・独立設計/sourceレビューを実データ読取/描画前に行う。初回失敗を保存し、再試行前に独立診断を取る。全135読取/描画はfreeze後に1回だけ。入力変化・I/O不整合・非有限/未対応path・caps超過で明示停止し、truncateや推測で成功扱いしない。

描画後、9枚135cellの全coverage、画像/manifest/元payload・provenance・前後SHAを確認する。二者の判読が一致した意味だけを将来の字形対応候補として保存し、単複抽出対応/label資格/ROI改善へ昇格させない。全70の払戻領域、同着/取消/中止/補助頁、同bytes異Encoding scopeとraw-byte bridgeは別契約・別検証が必要。

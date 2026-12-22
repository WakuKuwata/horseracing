# 2024Q4全70原本の字体・構造棚卸し

## 目的と現在地

高的中頻度・十分な購入機会・回収率100%超を同時に満たす手法は未確認。追加収益screen6件90条件・候補0は維持する。直前のgoal turnは、残69原本の取得と全70原本の独立raw-only sealを完了した進捗である。今段階では収益モデルや閾値を変更せず、過去の実配当ラベルを増やす前提を調べる。

独立raw sealは `artifacts/highhit-place-pdf-acquisition-20261107/seal-independent/audit.json` SHA `979adb7bf9a251cc897d2f2e35ae3c81625fae4116996ce5eb4bc7ad3e3db42d`、全70manifestは同dir `raw-only-manifest.json` SHA `9067a49ad80281bdca1b4022e3110a02d3361d36ecbbd75f07ca628cf4e7627b`。既存pilot49は配当復元済み143頭であり、新規69件だけが未復元である。元pilot/retry/groundtruth/失敗・訂正witnessは変更しない。

## 固定範囲

- manifest記載順の70文書を全て対象にし、成功prefixへ対象を縮めない。
- 実本文を開く前にraw seal status、manifest SHA、70のindex/URL/path/bytes/SHA、pilot、source/runtime/test/plan/reviewを固定・照合する。
- 1worker・1threadで各文書を逐次処理する。既存 `/tmp/highhit-pdf-glyph-20261107-venv/bin/python` のpypdf/PDFium/fontToolsを使い、追加install、通信、DB、本番変更はしない。
- 新sourceは `scripts/roi_explore/highhit_pdf_bulk_inventory_20261107/`、新成果物は `artifacts/highhit-pdf-bulk-inventory-20261107/`。既存freeze対象を変更しない。
- 教師・保存予測・odds・配当DBは読まない。PDFの文字・原operand・字形・位置は棚卸しのため読むが、単勝/複勝の円額ペアを生成せず、全頭ラベル・ROI・fit・採用判定も生成しない。

## 観測と保存

1. 全70を事前ハッシュ照合した後に初めてPDF parserを開く。文書ごとにも前後SHA・sizeを照合する。原本を上書きしない。
2. 各頁の寸法、回転、resources/font/XObject、全text-show演算子、graphics font stackを記録する。Tj/TJだけでなくquote演算子・Form・未解決resourceを明示する。未対応を黙って省かない。
3. 全fontの種類・Encoding/ToUnicode・embedded stream SHA・使用数を記録する。少なくとも全Type1C/Differences/no-ToUnicode候補を新font SHAも含めてCFF輪郭へ分解する。font名・rawcode・glyph名を文書間で意味として共用しない。
4. PDFiumのtext object font bytes SHA、各charのUnicode/生成flag/原座標/変換/所属objectを保存する。実際のcandidate font使用とembedded fontのbyte対応、raw演算子のcode列との照合可能性を記録する。非candidateのCID/fontData未取得も別分類する。対応未成立は保留とし、旧12SHA以外をcontinueする方式は禁止。
5. CFFのfontMatrix・advance・全制御点と閉路を無丸めのまま保持し、既存15数字のexact payloadへ一致するもの/未知/非候補を分ける。新しい数字の意味付け・近似一致は行わない。
6. 見出しは既存header3pt/body1ptのmax-minus-min groupingを継承し、明示6会場の候補を記録する。実年月日・回次・日次・競走番号とcatalog metadataの一致/不一致を観測する。欠損を教師やnominal12枠で補完しない。
7. 実path/水平罫線・頁/列ごとの見出し・払戻markerなど、次段階のlayout契約を作る材料を保存する。pilot7頁/6×2を全件の正解と仮定せず、未知構造をledgerへ残す。
8. 大きいraw/char/outlineは文書ごとに圧縮・逐次耐久保存し、全70分の全charを一括メモリ保持しない。安全上限はsource/protocolで事前固定し、超過時は明示保留。truncateして成功扱いしない。

## 失敗・coverage・目視

全70のledgerにはraw-seal、parser、font、raw-code、layout、見出し候補の各状態/理由/出力量を分離する。未知fontやlayoutの保留も観測結果であり、未処理文書として消さない。実行の例外は原failureを保存し、独立診断前に同一実行を繰り返さない。対応契約を変更する場合は旧source/結果を保持した別version/有限計画とする。

独立設計意見として、`inventory_completed` と将来の抽出対応可否を別fieldにする。文書固有の未知構造は全70の棚卸しを続け、source/raw/runtimeのハッシュ不一致・出力I/O不整合は全体停止する。同じfont bytesでもEncoding/ToUnicodeの異なるaliasは別scopeまたは曖昧として記録する。page geometryにはMediaBox/CropBox/Rotate/UserUnitを含め、Form内部を走査しない場合は全actual-used font/raw-show coverage未完了を明記する。圧縮出力はfile SHAに加えて展開content SHAとrecord数も保存する。全文の払戻行や円額regexは生成しない。

全70文書と元839レース、全頭整合821、価格正常819は異なる母数。棚卸しだけでレースラベルの完全性を主張しない。新規69件についての本文readは今回発生し得るが、配当ラベルの公開は0を維持する。既存pilot143頭の復元状態は不変。

目視用renderは棚卸し後に検出された構造型ごとの最小indexを機械的に代表として選ぶ。頁番号/選定理由を保存してから既存PDFiumで画像化し、全関連頁を確認する。これは構造確認であり、全配当ペアの画像監査に代わるものではない。未知字形の追加意味付けや全配当画像QAは後の別protocolで行う。

## 実行前後の独立確認

新sourceの合成テスト・static checkと独立レビューを実70処理前に行う。初回失敗のログを残し、再試行前に独立診断を取る。実処理前protocolには70rawと原seal・pilot根拠・source/tests/依存runtime/plan/reviewのSHAを固定する。固定確認後に1回の全70棚卸しを行い、別式で原本集合・coverage・font/layout分類・保存出力SHA・前後入力不変を監査する。

実処理後も `can_adopt=false`。完全な配当復元、全頭join、全画像/別式監査を経た研究ラベルの公開と、翌年の収益評価は次段階であり、この棚卸しの成功条件へ混同しない。

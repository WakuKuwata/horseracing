# 2024年の公式複勝配当を追加するための資料調査

2026-11-07。2024Q4の既存予測839レースに対応する公式成績表70件が、[JRAの2024年成績表目次](https://www.jra.go.jp/datafile/seiseki/report/2024.html)に実リンクとして存在することを確認した。70件の全体を結果やGIで絞らず固定し、予測全頭・ラベル等の既存条件に適合する最大819レースが価格正常な追加候補。これは配当ラベルを819レース回収できたという意味ではない。

公式目次上のリンクから[2024年第5回京都第5日](https://www.jra.go.jp/datafile/seiseki/report/2024/2024-5kyoto5.pdf)の原PDFをブラウザのファイル保存機能で1件取得した。632,644 bytes、SHA256 `c932eda63ab5dc32cd2edf642658505c1e0e35050fd6d248607dad53bf86b1ef`、7ページ。本番・DB変更なし、HTTPクライアントの新実装なし、追加の69件は未取得。

初回Poppler描画はAdobe-Japan1の文字マップ不足で日本語や数字が欠落し、pypdf文字抽出も不正だった。原本と失敗出力を残し、独立したfont診断後に既存PDFiumへ1回切替えた。日本語・数字・丸付き馬番を含む描画は正しくなったが、文字抽出では丸付き馬番が欠落・制御文字となる。壊れた文字から推測して配当を割り当てない。

描画1ページを目視したところ、京都1Rは④120円・②110円・⑤210円、2Rは⑨220円・①210円・③290円。両レースの日付・12桁race_id・全出走馬番・着内集合は保存全頭データと一致した。この2例だけで全PDFの自動抽出の正しさは確認できないため、学習に昇格させた配当は0行。

PDF内部にはフォントが埋め込まれており、欠落は主としてUnicode対応表と抽出エンジンの問題だった。成績表の単勝人気と払戻の丸数字は別font object・別subsetであり、同じ文字コードでも異なる数字になる反例を独立診断で確認した。この橋渡しは成立せず、自動復元は未検証のまま。複勝票数欄の人気も単勝人気とは異なるため、単勝オッズ順位で補わない。着順の順番だけに依存する割当ては採用していない。

70件を取得する新しい静的研究手順は独立レビューで条件付き支持となった。ただし、既存JRA取得経路との競合回避やブラウザ内部通信の可視性は別途確認が必要で、一括取得は未開始。既存176取得クライアントの共有スロット規律を変更したものではない。この調査を待たず、既存2025公式配当を学習、2026を評価に使う2fitの直接収益回帰を別計画で準備する。単年診断を複数期間の目標達成とは扱わない。

- [原本・取得記録](../../artifacts/highhit-place-pdf-pilot-20261107/acquisition.json)
- [70件の観測済みリンクと元の固定候補の一致](../../artifacts/highhit-place-pdf-pilot-20261107/observed-q4-links.json)
- [初回の独立font診断](../../artifacts/highhit-place-pdf-pilot-20261107/independent-font-diagnosis.json)
- [PDFiumへの限定切替](../../artifacts/highhit-place-pdf-pilot-20261107/renderer-retry01.json)
- [2レースの目視照合](../../artifacts/highhit-place-pdf-pilot-20261107/visual-sample-check.json)
- [ブラウザ取得手順の独立レビュー](../../artifacts/highhit-place-payout-acquisition-review-20261107/browser-route-review.json)
- [直接収益回帰の固定計画](../plan/highhit-place-return-20261107.md)

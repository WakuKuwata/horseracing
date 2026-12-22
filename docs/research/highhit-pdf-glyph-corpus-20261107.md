# 未登録135字形の二者読取

回収率・的中頻度・購入機会の同時条件は未達。今回の進捗は過年公式配当を復元するための字形対応であり、追加の収益検証ではない。追加収益screenは累計6件90条件、採用候補0のまま。

## 結果

全70文書の保存済み輪郭150種から、既存15種をexact payloadで除いた135種すべてを匿名画像9枚にした。主生成は初回で完走。親担当と独立担当が全画像を別々に読み、互いの値を読む前に135件ずつの初回記録を保存した。

| 照合結果 | 字形数 | 扱い |
| --- | ---: | --- |
| 囲まれた整数・二者一致 | 19 | 数値の意味候補 |
| 通常の整数・二者一致 | 2 | 数値の意味候補 |
| 非数値・分類と明瞭性が一致 | 112 | 数値を付与しない |
| 確信度に不一致 | 2 | 保留、数値はnull |
| 合計 | 135 | 全件を保持 |

保留はcell013とcell027。両者とも非数値/nullと読んだが、親clearに対し独立担当uncertain/ambiguousだった。初回記録を変更せず、数字へ矯正しなかった。この分類は漢字の正確なUnicode転記が一致したという証明ではない。

二者で整数の値・囲み/通常・clear/非ambiguousが一致した21種だけを、署名と全canonical payloadへ結び付けて保存した。旧15種とは別の来歴で保持しており、今回の出力へ旧15種を再認定して混ぜてはいない。

## 確認した範囲

生成前に795個のrepo入力/コードと591個のruntimeファイルを固定した。保存font 4,855行・outline 28,393行を読み、150署名/旧15/新135を完全なpayloadで照合した。文字や金額の出現頻度を選別に使わず、署名SHAの昇順だけでcell番号を決めた。

表示はFontMatrixを適用し、縦横比を保って収めた輪郭線である。表示用の曲線分割やサイズ調整をexact署名の比較には使わない。9画像は900×570px、15cellずつ。captionはcell識別子だけ。

生成器の初回8合成検査はPASS。テストの未使用import1個を限定除去し、Ruffを確認した。主生成は再実行していない。保存出力の構造確認では全70圧縮入力、全135payload/順序/表示metadata、9画像SHA/寸法/全cellの非空を別式で照合した。この構造確認担当は生成器の作者でもあり、独立した二度目のPDF読取とは呼ばない。意味の初回読取は生成器作者と別の二担当で行った。

独立照合監査は、全135の一意性、全画像SHA、初回読取2件のSHA、21/112/2の分類、全差分を再計算してPASS。数値候補と全payloadの機械的結合は別source/1,399入力の固定後に初回exit0となった。結合出力の独立監査も、135個すべてのpayload hash/canonical bytesとcell対応、21/112/2、非数値/保留null、全1,399入力の前後不変を確認してPASS。

結合sourceの静的レビューでprotocol同一性guardを追加した。補助の旧source逆変換SHA検査は停止したが、最初のレビューのhash観測が編集後だったことを確認し、原記録と時点補足を保持した。旧bytes同一の証明とは扱わず、最終source全読によるレビューでPASSとしてから実結合を1回行った。実データ結合の失敗や再試行ではない。

## まだ確認していないこと

字形の意味一致は、PDFのrawcode、font resourceのEncoding、text object、馬番、払戻欄の関係を保証しない。所有font resourceの来歴は、実際の文字使用回数や配当欄での使用証明でもない。同一font bytesでEncodingが異なる場合をfont SHAだけで統合しない。

新規配当ペア・全頭教師ラベルの公開、PDF engine処理、HTTP、DB操作、学習、ROI採点は今回すべて0。既存pilotの143頭のみ利用可能という状態は変わらない。購入時点価格と未参照/前向き標本の不足も残る。

次は保存済み操作列と文字列を照合し、頁・font・codeごとに全resource候補が同じexact字形を指す範囲だけを認証する。その後、配当欄の役割、全出走者、同着/取消/競走中止を確認し、完全レースの全頭ラベルを監査してから時系列の収益検証へ進む。

## 証跡

- [生成計画](../plan/highhit-pdf-glyph-corpus-20261107.md)
- [生成結果](../../artifacts/highhit-pdf-glyph-corpus-20261107/run01/summary.json)
- [初回読取の照合](../../artifacts/highhit-pdf-glyph-corpus-20261107/reading-comparison.json)
- [照合の独立監査](../../artifacts/highhit-pdf-glyph-corpus-20261107/reading-comparison-independent-audit.json)
- [保存出力の構造確認・作者留保付き](../../artifacts/highhit-pdf-glyph-corpus-20261107/output-audit-metrics.json)
- [意味候補と全payload](../../artifacts/highhit-pdf-glyph-corpus-20261107/meaning-candidate-bindings.json)
- [意味候補結合の独立監査](../../artifacts/highhit-pdf-glyph-corpus-20261107/meaning-bindings-independent-audit.json)
- [結合source最終レビュー](../../artifacts/highhit-pdf-glyph-corpus-20261107/meaning-binding-source-review-final.json)
- [レビューhash観測時点の補足](../../artifacts/highhit-pdf-glyph-corpus-20261107/meaning-binding-review-timing-clarification.json)
- [次段の符号化対応計画](../plan/highhit-pdf-scoped-code-bridge-20261107.md)

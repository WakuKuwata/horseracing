# 保存済み全70文書の保守的な符号化対応

## 目的と範囲

全70文書の保存済みfont・outline・content操作・PDFium文字を使い、数字字形の意味候補を実際の文字コードへ結合する。今回は符号化の認証までとし、配当抽出・全頭ラベル・モデル学習・ROI判定を行わない。回収率と的中頻度と購入機会の同時条件は未達のまま。

匿名135字形の二者初回読取は固定済み。整数21字形が値・囲み/通常・明瞭性とも一致した。非数値112と確信度不一致2を区別し、保留2に値を付けない。既存15字形の元画像・二者読取・全payload対応を別来歴として継承する。21と15は異なるexact署名であり、数値が同じ別字形を重複誤りとはしない。

## 二案と第一候補

案Aは、同一文書・頁・埋込font SHA・rawcodeについて、全resource候補で同じexact字形へ解釈できる場合だけ認証する。使用しなかったresourceも候補に含める保守条件とし、font SHA単独でEncodingを共有しない。案Bはraw操作列とPDFium文字列の位置対応だけでresourceを移植する。重複byteの並びが一致してもresource所属の一意性を保証しないため、まず案Aを検討する。独立意見で穴が判明した場合は実処理前に契約を改める。

## 満たすべき条件

- 文書index、頁、resource、font object、埋込bytes SHA、完全Encoding/ToUnicode modeを保持する。異mode aliasを落として都合のよいresourceだけ残さない。
- alias候補集合は全font rowsから再構築し、保存済みwhole-document final alias-mode記録と照合する。個々のembedded.alias_mode_ambiguous_observedは逐次保存時点の値であり、最終状態の真値として使わない。
- 全候補scopeが単一byte Type1C/no-ToUnicode/明示Differencesモードであることを要求する。それ以外は保留し、名前や文字のUnicode値だけから推測しない。
- raw操作のq/Q/TfとTj/TJ/quoteの状態を検査し、fontごとの非生成文字code列と全順で一致することを要求する。加えて、対象fontを横断した頁全体の(font SHA, code)列も非生成PDFium文字列と全順で照合し、font間の並びの差を見落とさない。既存のfont別parityだけを再利用して済ませない。保存記録にあるForm・生成状態異常・回転/反射等の未対応条件を黙って許可しない。
- operations保存はq/Q/Tf/textshow/Doを中心とした観測であり、全PDF演算の完全記録ではない。検査と主張は保存されたfont/codeに関係する状態・unsupported理由・頁全体parity・文字の実object matrixの範囲に限る。未知演算をすべて除外したという証明にはしない。この限界は認証出力と後段の原画像監査に引き継ぐ。
- 使用codeが全候補scopeのDifferencesに存在し、参照glyphと保存CFF exactpayloadが解決できることを要求する。全候補が同じ署名/full canonical payloadへ解釈される場合だけcodeの意味候補を結合する。scope間の意味一致だけで別geometryを合併しない。
- 頁を跨いでscopeを混ぜない。same font bytes/different Encodingを認証済みと扱うのは、使用codeごとに上の同一性を満たした範囲に限る。
- 数値は二者一致候補または既存15の独立証跡へ結合する。非数値・不明・notdef・未解決はその状態を出力する。caption・glyph名・code値・馬番の値域・教師から矯正しない。
- 「rawbyteとPDFium Unicode列が等しい」は符号化橋の検査条件であり、それ単独を文字の意味や配当roleの証明にしない。

## 実行方法と制限

まず保存schemaと原sourceを独立レビューする。source・必要な合成検査・計画・意味候補・全入力・既存runtimeを固定してから有限70文書を1回処理する。保存streamを読むstdlib処理とし、PDF engine再読・新install・HTTP・DBアクセスを行わない。1worker/1thread。原70PDFと既存全出力は変更しない。

不整合は原失敗を保存して停止し、自動再試行しない。期待される未対応modeや解釈不一致は理由付きHELDとして記録し、認証範囲を過大にしない。保留の多さに合わせて条件を事後緩和しない。

出力には文書/頁/resource/codeの来歴、全候補scope、raw/PDFium列照合、認証/非数値/保留と理由、数値候補の元読取SHA、全入力前後SHAを含める。独立監査で保存記録から再計算する。抽出可能レース数や新規教師数はこの段階で主張しない。

次の配当role検証では、競走見出し・実罫線・全出走者・単複欄・取消/除外/中止/同着・補助頁を別途扱い、完全なレースだけで非的中0を作る。そこで原画像と別式全頭joinの監査を行ってから、過去年学習・後年評価へ進む。

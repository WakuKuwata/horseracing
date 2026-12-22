# 保存した公式PDFの複勝配当復元：1文書限定試行

2026-11-07。前turnは複勝金額回帰2fit/18条件と独立監査を完了し、収益条件は不通過だった。過年配当を追加する前提として、既に保存した2024年第5回京都第5日の原PDF1件だけをオフラインで復元する。追加取得・本番/DB変更・ML fit・ROI採点0。全体目標の達成を判定する試行ではない。

## 原本と意味対応の固定

原本 `artifacts/highhit-place-pdf-pilot-20261107/raw/2024-5kyoto5.pdf` はSHA `c932eda63ab5dc32cd2edf642658505c1e0e35050fd6d248607dad53bf86b1ef`、632644bytes/7頁。初回Poppler/CMap失敗とpypdf文字化け、独立診断後のPDFium描画成功は既存証跡を保つ。

人気と払戻のfontobject間でbyteや/cNNN名を移植する方法は成立しない。代わりに埋込CFFのfontMatrix、advance、全絶対座標のmoveTo/lineTo/cubic curveTo/closePathを、正規化・丸めなしに署名化する。`.notdef`/空glyph/未知命令は拒否。署名は元座標JSONのfloat canonical値（符号0の表現等で一致しなければ保守的に未対応）であり、近似距離/最近傍認識は使わない。

候補12払戻fontの36glyphは15署名に分かれ、親と独立担当がCFF輪郭contactsheetを別々に読み、値は完全一致した。signature→整数1..15の対応を固定する。同じglyph名でも署名が異なるものを区別し、異なる数字を同一署名へ対応させない。contactsheetは表示のための曲線近似で、照合には元control pointsを使う。16〜18や別styleなど未対応署名を推測しない。

既知6字形の元PDFium画面照合は完了済み。全15字形が実際の原PDFの当該fontセルと一致することは、後述の独立画面照合まで未完了であり、まだ正式学習用配当を作らない。

## PDFiumの文字とCFFを結ぶ

PDFiumは日本語/通常数値を正しく復元し、対象丸数字はUnicode欄に元の小さな文字コードが残る。この文書でのみその対応を検証する。各文字のtextobjectからfontを得てFPDFFont_GetFontDataで原font bytesを読み、pypdfのFontFile3展開bytesのSHAと完全一致させる。初回1例はfont176の533bytes/SHA完全一致を確認した。font名だけでの推測をしない。

一致fontのEncoding Differencesで文字コード→glyph→完全一致署名→整数を結ぶ。同じfont bytes SHAに複数PDF font objectが対応する場合、Encoding/ToUnicode modeの完全同値を要求し、異なるaliasは拒否。対象fontにToUnicodeがある等、この限定modeと違う場合は停止。PDFium側の文字コード列とpypdf raw Tj/TJ文字列の文字コード列をfont/頁単位で独立に照合する。生成改行・空白をraw文字と混同しない。fontなし/IsGenerated等を記録し、対象fontの本物codeをstrip/isspaceで消さない。不一致は修復せず文書を保留する。

出力文字には `[h4]` のような明示tokenを使い、NFKCで丸数字が通常数字へ潰れて金額と接合することを防ぐ。全char index/fontSHA/元Unicode/token/originを保存し、払戻セルの元位置へ戻せるようにする。通常フォントの不明文字を対象fontの数字へ置換しない。

## 12レースの抽出と結合

headerから年・月日・会場・回次・日次・競走番号を取り、公式会場コードを使い固定12桁race_idを構成する。日付だけからIDを作らない。同一頁の左右各columnに1レースの本PDFのlayoutだけを対象とし、別layoutは拒否する。6/7競走には番組の順序変更の副文があるため、headlineの競走番号と番組番号の注記を両方保存し、教師へ合うよう自動入替しない。7頁目は対象12header/fontがない補助頁として保持し、全12header/6頁を要求する。

PDFiumの文字originからheaderの行/columnを確定し、印刷された `(n頭)` を読む。headerの先頭行の左端をbaseとして、horse-number stripはx=base+8〜base+18pointに固定する。yの上端はvector罫線から決める。PATHの実水平線分（矩形の上辺・閉路を含む）で、幅350point以上・左端base±2・右端も同column内・header baseline−10より下かつn頭baselineより上にある候補の最大yを表上端とする。horizontal判定は両端y差<=0.01point、stroke込みbboxのtop値そのものを使わず実線分yを用い、全候補を保存する。空候補/不明瞭な構造は拒否する。数字のyは表上端−1より下かつn頭baseline+1より上、数字baselineの0.1point以内だけを同じ行にまとめ、x順に馬番を読む。全n頭・馬番1..18・重複なしを要求する。範囲や許容差を既存教師へ合うまで調整しない。layout不一致なら元画面と独立診断を先に行い、原失敗を残す。12競走のn頭以後に印刷された除外馬はstarted stripに混ぜない。

復元した文字列の `払戻金・給付金` 以後の最初の単勝/複勝/枠連行を完全一致文法で読む。単勝は1組、複勝はn5〜7で2組、n>=8で3組の `[h番号]整数円`。整数円>=100・10円単位、馬番はfieldに含まれ重複なし。未対応記号や複数単勝等は拒否。表示順で馬番と直後の金額を結び、着順や払戻の大きさから対応を推測しない。給付を別途加算せず印刷値だけを採る。

抽出結果を保存してから凍結済み `highhit-place-subset-20261107/score/prepared.parquet` と原started結果に結び、日付/会場/回次/日次/競走番号/全馬番/頭数/単勝馬/複勝着内馬集合を完全照合する。印刷馬番列は全finished順位prefixも一致、後続stopped馬は順位を捏造せず集合一致を要求する。全頭complete/同着除外など元cohort条件を維持する。既存教師をglyph認識や金額補完へ使わない。レース単位の不明は不明のまま、部分的な正解馬だけ残さない。joinの入力SHA/required binding/前後不変は最適化Pythonでも無効化されないif/raiseで検証する。

## 検証と昇格条件

新sourceは `scripts/roi_explore/highhit_pdf_payout_recovery_20261107/`、出力は `artifacts/highhit-pdf-payout-recovery-20261107/`。本体/計画/原PDF/署名と2視認記録/runtimeを処理前SHA固定。fontTools4.68.0のみ隔離 `/tmp/highhit-pdf-glyph-20261107-venv` に追加し、既存bundled PDFium/pypdf/PILを利用。本番/共有環境を変更しない。

意味ある小規模検査は未知/多義署名・別font同codeの区別・閉路/座標/advance/fontMatrix変更の拒否・rawcode不一致・金額整数/重複/欠落・field欠落を対象とする。実PDFは1回の抽出で元char/復元text/12構造結果/失敗を全保存する。失敗時は新設定で即再試行せず独立診断する。

独立監査は原PDFiumの当該頁/払戻行を別に描画して全15字形・全単複金額/馬番を確認し、別raw operandの読み方でglyph対応を照合する。全頭joinはtraining Pythonで行い、描画/抽出runtimeにはDB接続を渡さない。未検証のtemplateや不完全raceを学習へ昇格させない。pilot成功しても70文書の取得/一般化を証明したことにはならず、後続の取得契約・欠損監査・過年学習計画を別途固定する。

独立設計は、初期のbbox正規化round8より原座標exact署名、fontMatrix/advance/閉路、一意対応と元PDF画面照合を要求した。これらを採用。独立blindreadと原座標payload再計算は既存証跡で一致済み。

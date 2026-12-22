# PDF復元の見出しだけを修正する1回限定再処理

2026-11-07。元計画 `highhit-pdf-payout-recovery-20261107.md`、原run.py/16合成検査/35binding protocol e97c0e…、初回extract/失敗logは不変で保管する。初回はsemantic署名/font bytes/全rawcode列照合まで通り、fixed_layoutで `Payout column without supported header` として停止した。正式配当の学習昇格・教師join・MLfit・ROI採点・DB/通信は0。

親・実装担当・独立担当が保存charactersだけで別々に診断し、全12見出しの14ptの競走番号が通常8pt文字よりbaselineで2.28point下にあると確認した。原grouping幅1pointでは「第5日第競走」と数字が別行になり、全12headerが不成立。最大baseline spanは2.660003662point。原文字index順では競走番号1..12が存在し、glyph情報欠落や補助頁誤分類ではない。n頭の12行は旧幅で完全、補助頁の対象font/払戻markerは0。

再処理sourceは `scripts/roi_explore/highhit_pdf_payout_recovery_20261107/retry01.py`。原sourceのコピーに、見出し専用 `HEADER_LINE_TOL=3.0` を加え、header候補だけをmax−min<=3pointの別groupingへ替える。通常本文は1point、馬番行は0.1pointのまま。geometry/strip幅/罫線/金額文法/font署名/全rawcode照合/12桁ID/全12header条件を変えない。文字や金額の補完、教師・画像groundtruthを使った結果調整をしない。

元計画は変更せず、本補足をretryのPLANとして束縛し、元35bindingも全て継承する。元16合成検査の対象で不変の関数はAST一致を示し、変更した見出しに14pt数字のbaseline差の再現・3point超の分割維持・本文幅が不変という小さな補足検査を処理前に行う。補足source/tests/診断/限定差分を新protocolへ固定する。

独立診断がn頭/補助頁/fieldvectorと払戻文法の構造にも別の不具合がないか、保存metadataだけで確認してから1回だけ再処理する。出力は新 `extract-retry01/`。再び失敗した場合は原失敗を保持し、同じ修正を2回目として試さない。成功しても、先に固定した画像独立groundtruthとの単複全数照合と、別の全頭/順位/教師joinを終えるまで正式学習へ昇格させない。

独立側のheader-only幅3point案を採用。実装側の全文indexからparseして物理行へ再bindする案は変更が大きいため、この限定処理では使わない。収益の条件・確率/価格モデルには変更なし。

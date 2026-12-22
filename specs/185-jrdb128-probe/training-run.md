# 185 学習実行記録

2026-11-16 JSTに実行を開始。新規fit前の独立監査PASS、31合成テストとRuffを通過した。

- registration semantic SHA: `d978d57525d6a05faeb3a09423885f107a448620eff1ffc28ef29922bc62d585`
- DATA_READY: 937475行・172保存列、eligible895515行、モデル128列。P16有値837308行。
- 登録source36、本番source48、朝自動化source17、旧112研究source31を固定。
- 旧112の30保存モデルを独立float32入力で再予測し、最大差0。
- pre-fit review物理SHA: `aa7a9897dacfeac1e13e0bfe8cf4fbc8fcd18b941b7f505303046eb87e9c9cc3`。
- 学習controller: `scripts.jrdb_feature_probe185.cycle`、単worker・各1thread。
- 出力: `artifacts/jrdb-feature-probe185/training/controller.log` と全attempt/receipt。

独立重みoracleで、NumPy powerとexp2のbit一致を要求した監査側仮定を、数学的に等価な独立計算としてatol/rtol1e-12へ是正した。最大絶対差4.44e-16・学習重み総和差0を確認し、source・登録・評価閾値・モデルは変更していない。修正は最初のfit前に実施し、pre-fit reviewに保存した。

実際の開始・完了数、終了理由、選択、費用は研究ledgerと最終 `cycle-complete.json` を正とする。実行中であることと、予測精度が改善したことは区別する。

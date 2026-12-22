# 186 学習実行記録

2026-11-17に独立pre-fit PASSを確認し、比較cycleを開始した。新研究の実行先は `artifacts/jrdb-feature-probe186/training/`。

- 登録semantic SHA: `3fd9e841d7f9ddee66480fc901d862fdb38ec95e3476eec5f774cb3bc3ee7586`
- pre-fit review物理SHA: `f81af11467df4f9b4f2007f1041285f93cd52e7a4c61af7b7c39cc1082f460c3`
- 59合成テストとRuff成功、独立pre-fit 5713906 check PASS。
- KYI2144原本/972296行。元172列・937475行・eligible895515行を維持し、F3/D6追加後181保存列。
- 施設原名有値848468行、直前施設比較可能745852行、変更95712行。直前native出走の条件成立832249行。
- 新研究47source、親研究36/31、本番48、朝自動化17を固定。新規に必要なdecoder/ID依存6本は生成前後のSHAを検査して登録へ含めた。
- 親11230モデル/P12830モデルは全receipt/ファイルを再照合し、185の独立native予測最大差0証跡を再利用。
- 混合B25/B50の2021seed1は実親44329行で生成・cache再読一致、新fit0・model.txt無しを学習前に確認。

学習前レビューで、starter限定のrace内相対特徴を除外した。新施設列のpandas3保存型を明示strへ固定し、全NA/混合NAのParquet再読を検査した。これらはデータ・登録・最初のfit前に解消し、旧研究・本番sourceは変更していない。

まず6学習候補の開発54fitと固定混合2候補を比較し、1候補だけを確認・最終診断へ進める。最大75実fit、保守予約6開始/120秒込み81開始・36000worker秒、単worker/各1thread、失敗自動再試行0。全開始・成功・失敗の正本はattempt/receipt、最終完了状態と費用は `cycle-complete.json`。

controllerログ: `training/controller.log`。終了するまで「実行中」と精度改善の有無を区別し、未完成fitを成功扱いしない。

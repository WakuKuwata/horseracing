# 前向き評価器のregime監査dict契約と限定再実行

2026年11月7日。原評価器の初回 `score01` は保存予測を検証する段階で停止し、DB接続・当日結果値/払戻値の照会・買い目保存・精算は行われなかった。原 `run.py`、379 bindingsのsource protocol、sourceコピー、score01のログと実行記録を変更せず保持する。

## 原因と証拠

原5予測について、aggregateとの一致、race_id、new_fits=0、computed_at≤forecast_ready<保存postはすべて正常だった。一方、評価器は `prediction.regime` を文字列`preweight`と比較していたが、実際の捕捉sourceは `prepare_race_inputs` の監査dictをそのまま保存する。5件すべてがこの型契約だけで不通過となった。

実dictのキーは `regime/n_started/n_weighed_before/weight_normalised/diagnostic_only`。全5件でregime=preweight、n_started=保存全頭数、n_weighed_before=0、両flag=falseであり、prediction.audit内の同項目とも一致する。捕捉はweight3列を明示的にmaskしてからprepare_race_inputsを呼ぶため、この新file-onlyレシピではn_weighed_before=0が正しい。実5ファイルの各OR述語とSHAを別証拠に残す。結果・払戻・馬名は診断に使用しない。

## 限定修正

原sourceは変更せず、新 `retry01.py` を静的派生として作る。`verified_capture` の文字列比較1述語だけを、厳密監査dict検証helperへ置換する。dictのexact5キー、preweight、非bool整数の全頭数一致、非bool整数のn_weighed_before=0、両flagが厳密false、top-level auditの同値を確認する。文字列への変換、欠損の補完、別レジームの許可は行わない。

時計・発走前登録・耐久receipt・全capture/監査SHA・全頭確率と価格・18方策・精算・保留・母集団・統計・金額・判定はすべて原sourceのまま。新helper除去と1述語のAST逆変換により、元モジュール全体との一致を証明する。原予測/価格/receiptファイルのSHA不変も確認する。

新しい合成テストでdictの正例、文字列/欠損/追加キー/全頭数不一致/boolの数値偽装/flag不整合/audit不一致の拒否、元数値入力・買い目の不変、時計guardの維持を確認する。独立レビュー後、新補足計画/source/test/証拠を別source protocolに固定し、親だけが `score02` へ1回実行する。結果未取込または未postの対象は、既存仕様のpending/nullのまま保留する。新fit・DB書込・HTTP・本番変更は0。

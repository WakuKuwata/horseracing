# 構成6モデルの不一致：独立検算完了

**追加特徴による予測精度・回収率の同時改善は確認できず、今回の方式は採用しない。** 8,973レース122,934頭、6個の較正器、固定18条件の検証と独立検算が完了した。追加の実fitは合計6、監査側のfitは0。

独立担当がproducer/libraryをimportせず、補正済み6構成からのdescriptor、過年だけの標準化、保存6係数の目的式・勾配と中央差分、全頭確率、別式stage条件付確率、18条件の全選択23行・整数会計・日別値を再構成した。年別の開催日40,000drawと134比較family（絶対108・品質8・同条件ROI差18）、全gateも初回で一致した。29,567確認を実施し、source/protocolと172repo入力・出力のSHAは前後一致した。

勝馬NLLの候補−対照差−0.000125816は、補正区間[−0.001276131,+0.001051241]で0を含む。勝率Brier差は+0.000005893で微悪化。品質継続gateは4つ中2つ不成立。単勝の最も広い候補条件は9点・2的中・ROI62.22%、7レース/7日（全レースの0.078%）にとどまった。3点/ROI186.67%の少数黒字を採用候補にしていない。絶対・増分収益gateは通過0、全18のpaired ROI差区間は0分母repがあるためnullだった。

既往7screen/108policyと合わせて、独立検算済み8screen/126policy評価・採用可能候補0。今回の条件や特徴を結果から調整して再試行しない。比較期間同士は重なり、過去全研究の選択バイアスを解消した証拠でもない。

監査のruntime確認は、開始時の既存external manifest全7163file SHA・loaded Python originsと、前後の172repo入力/出力閉包である。監査自身が全native imageとexternal runtimeを前後再認証したとは呼ばない。producerの別runtime guardは実行前後に通過済み。当時の年次native booster未保存、歴史的特徴の事後再構成、確定価格×100円の精算近似、既読歴史という制約を継承する。正式adopt/goalはfalse。

次の優先対象は、事前に固定した予測に対する、時計付き全頭価格・発走までの残り時間・公式払戻の追加観測。朝の推定EVと直前の価格変動を分ける。1日・少数レースで閾値を最適化したり、過去の元snapshotを上書きしたりしない。

- [全18条件と検算前snapshot](highhit-member-disagreement-20261108.md)
- [独立監査](../../artifacts/highhit-member-disagreement-independent-20261108/run-first/audit.json)
- [監査完了証跡と実範囲](../../artifacts/highhit-member-disagreement-independent-20261108/completion-first.json)
- [前向き予測の2レース補足精算](highhit-forward-primary-supplement-20261108.md)

目標active・未達。本番/DB変更・購入・追加のnativeモデル予測は0。

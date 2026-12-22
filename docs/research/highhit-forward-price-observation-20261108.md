# 11月8日11:31：固定予測に対する別時点価格の観測

**回収率改善・条件達成の証拠ではない。** 朝に保存した36レース497頭・29登録と全18条件の選択は固定したまま、11:31:27 JSTに現在DBにある全頭価格・元source時計を1回だけ別記録へ保存した。予測・登録・選抜・元34pendingのsnapshotは変更していない。

| 観測 | 件数 |
| --- | ---: |
| レースmetadata | 36 |
| 全頭の単勝/複勝レンジ | 497 |
| 単複provenance行 | 72 |
| 保存/現在のpost両方より前の観測 | 25レース353頭 |
| 少なくとも片方のpost以降 | 11レース144頭 |
| 元とID・馬番・statusが変化したレース | 0 |

5つのREAD ONLY/REPEATABLE READ SELECT（制御SETは別）だけで取得。COUNT windowによる対象内全件数と返却数は36/497/72で一致し、上限による切り捨てなし。開閉のDB-host時計・transaction同一性・rollback/close・source/input/runtime前後SHAは通過した。sourceと3個の新境界検査を独立reviewし、Ruff・3検査・実観測はすべて初回PASS。結果表・払戻表・特徴表のquery、HTTP再取得、モデル推論・fit・EV/選抜の再計算は0。自動スケジュールは作っていない。

## 朝から変わった値

発走前と時点確認できた25レース353頭だけを、朝の保存値と同じ全頭キーで比較した。単勝345頭、複勝下限305頭、複勝上限323頭で値が変わっていた。単勝は上昇192・低下153、複勝下限は上昇175・低下130、上限は上昇211・低下112。各列とも比較可能353、未知0。これは価格変動件数の記述だけで、変動を利益、実的中率や期待回収率の改善へ置き換えていない。25レースは発走までの残時間が異なり、すべてを締切直前と呼ばない。

後postの11レースの値を発走前や朝へ遡って付与していない。少数の黒字条件を新たに選ぶ、元条件の閾値を変更する、未精算を0円にする処理も行っていない。

## 来歴の限界

発走前25レースの両pool50件は、raceとprovenanceのofficial/observed時計が一致し、official<=source取得<=今回DB取得の順序だった。後post11レース22poolでは一致12・不一致10。**時計やsourceラベルが一致していても、現在DBの価格値がそのsource取得時の値そのものだというpayload/value-hashの対応証明は今回持っていない。** 全poolをdeclared metadataのみ・value-link未証明と記録した。公式原表示による価格認証、約定価格、最終価格や払戻、購入可能性の保証とは呼ばない。

producerをimportせず保存JSONから、5 SELECTの表・対象・cap/COUNT、開閉時計、全36のfield集合、before/after区分、全頭価格変動件数を別式で確認した。元9:32のforecasts/selectionは元receiptのSHAに一致し、確認入力も前後SHA不変。確認による追加DB/HTTP/model/fit/EV/ROI計算は0。

8検証126条件で採用候補0という結論は不変。今後の有効な確認は、こうした別時点観測を元の固定予測と公式精算へ接続し、朝の推定値が発走前にどれだけ維持されるかを調べること。今回の1観測や同日2レースの補足精算だけで閾値を最適化しない。目標active・未達、全adopt/正式判定/goalフラグfalse。

- [観測summaryと全36台帳](../../artifacts/highhit-forward-price-observation-20261108/coordinator-private/run-first/observation.json)
- [保存JSONの別式確認](../../artifacts/highhit-forward-price-observation-20261108/saved-observation-independent-check-first.json)
- [回収率の8番目の検証・独立完了](highhit-member-disagreement-independent-completion-20261108.md)
- [事前予測の2レース補足精算](highhit-forward-primary-supplement-20261108.md)

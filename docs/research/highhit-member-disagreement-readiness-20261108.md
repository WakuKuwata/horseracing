# 構成6モデルの不一致：追加検証前の素材確認

**新しい精度・回収率の改善はまだ確認していない。** 次候補は、平均6mixに加えて構成6本の評価の割れ方を使う方法。既往の平均scoreの非線形較正、構成モデルの較正、race baggingとは問いを分ける。確認した既往資料の範囲で未検証であり、全履歴での未実施を網羅証明したものではない。

原first3f研究の保存control6構成を調べ、既存highhitの19,106レース261,443頭で、全頭キー・日付・馬番が一致した。6構成の平均と保存control勝率、controlの勝率・Top2・Top3と既存highhit原確率は、すべて最大差0だった。新たに構成モデルを学習する必要はない。

独立担当は、2022〜2026の30cache、年次補正30件、86入力SHAを初回で確認した。各年6本の全頭キーと順序が同じで、勝率欠損・0値なし、勝率和の最大誤差4.44e-16。OOF・年次補正・stage係数は適用年より前の期限。構成順序はjoint42/43/44、anchor42/43/44。これは保存出力と来歴の確認であり、保存されていない当時のnative boosterの再推論ではない。歴史的特徴の再構築と購入時点価格の未証明も継承する。

追加情報は固定2列だけとする。各構成のレース内centered log勝率について、joint3本−anchor3本の平均差と、6構成分散×市場乖離を使う。6本を独立標本とせず、分散を較正済み不確実性とは解釈しない。対照は平均6mixと市場の2特徴のまま維持する。

独立レビューの指摘を受け、絶対黒字に加えて同条件の候補−対照ROI差も判定する計画にした。134比較family、同じ開催日drawによるratio後差、主・後期とも同じ候補条件の増分を要求する。少数黒字や品質だけで収益改善としない。レビュー済み計画に沿って、2022〜2023をwarmupにした3年×2arm、計6個の小さな較正器を実装する。

このsnapshot時点では新descriptor・較正fit・ROI評価0。本番/DB変更・購入0。条件達成候補は依然0、目標active・未達。

- [レビュー済み計画](../plan/highhit-member-disagreement-20261108.md)
- [独立素材確認](../../artifacts/highhit-member-disagreement-inventory-20261108/independent/inventory-first.json)
- [全19,106レースの保存確率A/A](../../artifacts/highhit-member-disagreement-inventory-20261108/root-component-AA-first.json)
- [計画の最終独立レビュー](../../artifacts/highhit-member-disagreement-inventory-20261108/independent/plan-review-final.json)

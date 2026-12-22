# 2024年Q4の単複追加データ：全頭・配当照合の完了時点

回収率・的中頻度・購入機会を同時に満たす候補は、既存90条件では引き続き0件。本工程は追加検証用データの整備であり、回収率改善や本番採用を示す結果ではない。新規教師・学習・ROI採点は、この記録時点で0。

70原本PDF、840物理レース枠について、A/Bそれぞれ840件、全210初回記録の固定担当・ID順序・重複なし・保存SHAを確認した。旧A-only metadata補助の2失敗は保持し再実行せず、事前に予定した最終A/B共通閉包検査を別工程で初回PASSした。全105バッチの初回配当比較は、通常候補821件が全件一致、既定例外17件、保留2件。保留は通常の不的中へ変換しない。B029の追加証言後も、原候補は同着除外のため通常へ昇格しなかった。

出走全entryを起点にresultをLEFT JOINした保存データの13列と、レース属性4列を使い、全頭の一意性・日付/競走対応・出走/非出走・全finished順位・stopped末尾集合・公式単複対象集合を照合した。主処理で631レース/8,971出走頭が整合候補、190レースは非対応注記・非出走行等で保留、既定同着18枠/全体中止1枠は除外。保留の最初の理由以降を確認済みとは呼ばない。

別実装の独立監査は、保存抽出streamとraw全頭データから先に840件のfactsを確定・保存し、その後に主台帳を比較した。初回実行で全840件の差0、追加所見0、入力前後SHA一致。主処理の8,971出走頭とも一致した。独立側のpredicate違反230/依存未到達20は保留側も含む検査件数であり、新たな230レースの不具合という意味ではない。実行32.58秒、監視peak RSS約523MiB。12件の合成検査とRuffは初回PASS。

独立監査のsource-only reviewで見つかった2点（払戻領域外の数字を解釈しない、払戻組/領域の文字位置を完全照合する）を実データ処理前に修正した。同じ保存抽出を共有するため、別実装の一致だけで原本の独立性を保証しない。原画像からの二者読取りと保存pixel独立照合は別の根拠として保持する。

次は、金額一致・pixel・全頭主/独立処理の共通部分に限って公式settlement教師を作成する。非出走や保留を0とせず、確認済みstarted全頭だけに公式positive集合から0/1と100円当たり払戻を付ける。発売開始頭数/予測時kは未確認のまま、購入時点価格や予測確率の正しさへ昇格しない。2024年Q4は過去読済みの研究データで、未参照/前向き評価ではない。

証拠：

- [全A/B初回記録の最終閉包](../../artifacts/highhit-pdf-payout-image-qa-20261107/final-initial-closure/result-first.json) — SHA `2ac23b833dcc6316693a76c8bc4f4bb960e010036824431580e7fa52e36eab52`
- [全105配当比較集計](../../artifacts/highhit-pdf-monetary-comparison-20261108/all105-comparison-progress-first.json) — SHA `3048f745a47cfd19366b6453fefe5d1f0dc91574bb0ba91e1ecd43755af92e27`
- [独立全頭監査集計](../../artifacts/highhit-pdf-fullfield-independent-audit-20261108/public/summary-first.json) — SHA `fa10c0477edf662834bdc91b2ec42827adbd8521aa15ab530849ee44a31ba8b3`
- [監査checkpoint](../../artifacts/highhit-pdf-fullfield-independent-audit-20261108/actual-audit-stage-checkpoint.json) — SHA `8c552716b733aa492a44dcdb519449434d3dc97a2c617e713d71c0b1dea81fbe`
- [教師資格統合計画（レビュー中）](../plan/highhit-pdf-qualified-labels-20261108.md)

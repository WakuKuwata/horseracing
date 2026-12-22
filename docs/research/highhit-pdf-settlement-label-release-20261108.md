# 2024年Q4・単勝複勝の追加検証用教師の出力

回収率・的中頻度・購入機会の同時条件を満たす候補は、既存90条件では引き続き0件。本工程で新しい回収率の採点や学習は行っていない。追加検証の基礎となる、631レース・8,971出走頭の単勝/複勝settlement教師を保存した。

|工程|確認済み範囲|
|---|---:|
|A担当チーム・B担当による独立初回読取り（各ID二者）|各stream840件、全210記録|
|通常候補の配当額一致|821レース全件|
|全頭主処理と別実装の一致|840物理枠、差0|
|全資格の共通部分からの教師出力|631レース・8,971出走頭|
|教師に含めない保留・例外|209物理枠|

新しいParquetは、確認済みstarted全頭について `official_win_hit` / `official_place_hit` と、100円購入当たりの公式払戻（非的中0円）を保存する。単勝target・複勝targetは各8,971値であり、教師行数を二重に数えない。公式の完全なpositive集合を値源とし、最終出走頭数から複勝の的中対象を推測していない。非出走・同着・全体中止・保留を不的中0へ変換していない。

読込済みraw範囲では非出走56頭を確認した。資格通過レース内の非出走は0頭で、未走査の既定例外19枠はNOT_SCANNED/nullのまま。これは全840枠に非出走が56頭しかいないという主張ではない。教師内の発売開始頭数・予測時kはnull/未確認、モデル学習入力の時点適格性も別監査とし、`model_training_eligible=false` を維持する。精算事実の資格を予測確率・購入時点価格・将来収益へ昇格させない。

sourceは独立静的レビューを受け、8件の合成検査とRuffを初回PASS。実データ初回は、固定checkpointが要求するmetadata証跡2ファイルのprotocol登録漏れで教師生成前に停止した。原失敗を保持し、独立診断後にexact2証跡と失敗来歴を追加した別protocolで1回だけ再実行し成功した。科学的source・判定条件・runtime・上限は不変。別件のmetadata freezeでは、継承検査PNGを一律禁止した過剰guardも独立診断後に修正している。いずれも採否や結果に合わせた条件変更ではない。

成功runは1.79秒、監視peak RSS約315MiB。全入力/source/runtimeの前後SHAが一致し、明示Arrow schema、キー集合と全値digestのParquet readback、出力閉包を確認した。DB/HTTP/PDF描画・新学習・新ROI採点は0。本データは過去読済みの研究資料であり、未参照/前向き評価ではない。追加の独立全教師検算は別工程で進めている。

後段は、[固定18条件の時系列拡張](../plan/highhit-place-return-temporal-extension-20261108.md)に進むための入力監査である。2025/26既存2,995レースは内部整合を確認できる一方、公開払戻一覧の完全保存を示す来歴が未確認。保存HTMLの有限lookupではnetkeiba mirror候補が2025年0/797、2026年140/2,198だった。HTML本文や払戻はこのlookupでは読んでおらず、候補の存在だけで公式完備資料とは呼ばない。次に[最大2 SELECTのread-only来歴診断](../plan/highhit-official-provenance-readonly-20261108.md)を準備する。接続・queryはこの記録時点で未実行。

- [教師出力集計](../../artifacts/highhit-pdf-qualified-labels-20261108/public/summary-retry01.json) — SHA `13e2bd0eecea16da20e50c22605f85bca1a321c2918bd6eddb39fe500d6c942b`
- [実行protocol](../../artifacts/highhit-pdf-qualified-labels-20261108/protocol-pipeline-retry01.json) — SHA `fb14ae1912e0d5a8e0e263dbd7c93e28f53824f84f4a0718117e263b07c87236`
- [教師Parquet](../../artifacts/highhit-pdf-qualified-labels-20261108/coordinator-private/retry01/qualified-started.parquet) — SHA `36a53527e4fd08a4fd69b618366ec9d432a87c472d8fd233c30236f9e8683221`
- [出力manifest](../../artifacts/highhit-pdf-qualified-labels-20261108/coordinator-private/retry01/files-sha256.json) — SHA `66ee215d77b5f3d21b5a46bbc638a41ae4ebcdf45648259151e808379e4f294f`
- [原画像・全頭照合の記録](highhit-pdf-fullfield-qualified-inputs-20261108.md)

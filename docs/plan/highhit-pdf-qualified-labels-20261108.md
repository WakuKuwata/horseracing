# 保存済み原本照合からの単複settlement教師

回収率検証のため、2024年Q4の公式払戻・全頭対応を、明示した資格の共通部分に限って教師へ変換する。本番/DB・購入・新予測・学習・ROI採点は行わない。既存の失敗記録や台帳は書き換えない。

## 入力と通過条件

各840 IDについて、固定reader manifestのcatalog/page/columnから物理slotを一意に対応させる。A/B全210初回記録の最終metadata閉包PASS、全105初回比較の通常金額一致、保存pixel独立監査PASS、原PDF/raw/extraction/bridge/payout監査の固定SHA付き来歴、主全頭joinと別実装の独立監査PASSをすべて要求する。実装前にplan/source/test/review/protocolと全入力・出力台帳のSHAを固定する。全体SHA・被覆不整合は停止し、個別保留を全体PASSへ変えない。

新規教師を作れるのは、両全頭計算で `JOIN_CONSISTENT_PENDING_QA` が一致し、金額比較が `AMOUNT_MATCH_PENDING_PIXEL_AUDIT_AND_FULLFIELD` であり、独立factsの当該通常レースの全predicateがPASS、追加所見なし、注記なしの共通部分だけである。現在の主集計は631レース/8,971出走頭だが、この件数へ合わせる条件調整をしない。既定の同着・全体中止、未知・非対応注記、矛盾・未到達は除外/保留のまま保持する。追加証言を理由にB029等の例外を通常へ戻さない。

## 教師の意味

全entryの一意性・started/nonstarter・rank/status・原紙面の全頭順序を検査済みのレースだけ、started全頭を出力する。非出走頭は教師へ含めない。公式の完全な単勝/複勝positive集合に入る頭は1、残りの検証済みstarted頭だけ0。rankからpaid集合を推測せず、各positive馬番・整数10円刻み100円以上の払戻・整数100円stakeを再確認する。WIN集合=finished rank1、PLACE集合=finished rank<=観測positive件数、WIN⊆PLACE、全頭被覆を再確認する。stopped頭は原集合にないことを確認して0にできる。

払戻は100円購入当たりの公式整数値、非的中は0。`official_win_hit`, `official_place_hit`, `win_return_yen_per100`, `place_return_yen_per100` を明示する。キーはrace_id/horse_id/horse_number、date、result_status、finish_orderと観測paid件数、来歴キーを付ける。教師は結果事実であり予測入力には入れない。

`settlement_fact_qualified=true`、`official_amount_image_QA=true` はこの統合の通過分に限る。発売開始頭数・予測時kは未確認のままnull/false、予測確率や校正・購入時点価格の妥当性へ昇格しない。最終頭数やpaid件数からasof kを逆算しない。過去読済みの研究データであり未参照/前向き評価とは呼ばない。モデル学習への適格性も別途時点監査を要する。

## 実装・検査・出力

既存immutable台帳を読み、新exclusive artifact directoryへレース資格台帳（840件、採否と理由）、全entryの非出走除外件数、qualified started教師Parquet、manifest・集計を保存する。個別金額/馬/順位を公開stdoutへ出さず、公開は件数/SHA/資格範囲のみ。入力とsource/runtimeの前後SHA、ファイル閉包を確認する。runtimeは主全頭joinの2197ファイル/592originsを固定継承、1worker/1thread、同じrow/byte/RSS上限を超えない。新たなPDF描画・OCR・DB/HTTPは使わない。

少数の合成検査で、HELD/例外を0にしない、非出走を出力しない、重複/金額型/集合矛盾で停止、stopped、physical PLACE2/3とasof k不明の分離、全件被覆・SHA変更の停止を確認する。独立sourceレビューと初回合成検査PASS後に実行し、初回失敗は保持・独立原因診断後の有限1回以外は再試行しない。ROI/fit/adoptionは0のまま次の固定時系列検証に渡す。

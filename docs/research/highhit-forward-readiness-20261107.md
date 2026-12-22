# 高的中・価格条件検証の前向き材料と6mix保存経路

2026年11月7日14:41時点の調査。追加の読取監査と将来材料の保存を実施した。**複勝価格の候補は見つかったが、厳格な既存契約を満たす追加検証対象は得られていない。新しいoffline予測保存CLIは未実装・未稼働である。** 以下は当初の準備状況を残した記録であり、最新状況は末尾の追記と継続検証レポートを参照する。回収率改善の結果ではない。

## 過去の複勝価格候補

| 確認段階 | 件数 | 解釈 |
| --- | ---: | --- |
| 最新複勝観測時刻が発走前 | 375レース | 全started馬に有効なlow/highあり。現在値を当時の価格と直ちに同一視しない |
| 上記のうち11月7日より前 | 342レース | 341レースに結果・両券種払戻の存在を確認。金額・成績は採点していない |
| 全頭予測・特徴行の利用時刻と学習期限を満たす6mix候補 | 237レース | price観測以前のrun、全started集合、全3head、行のcreated/updated時刻を照合した候補 |

過去342レースには`race_field_provenance/place_odds`行がなく、保存133 captureにも複勝価格自体がない。価格が同じ観測の全頭値であることを結ぶ原本・来歴が不足するため、**237レースを適格対象に数えていない。** 単勝chaos snapshotには複勝価格がなく、`exotic_quotes`にもplaceはない。既存の凍結`decision_quotes`は21レースのままである。[SQL・全件数・留保](../../artifacts/highhit-next-inventory-20261107/metadata.json)

## 今日保存した未来レースの状態

2026年11月7日**14:38:12 JST**、READ ONLY・REPEATABLE READの単一snapshotで、DB開始時計より発走が5分以上先の9レース・133頭を保存した。全頭複勝価格、観測/公式時刻、価格provenance、モデル・校正器の実ファイルSHAを保存し、結果・払戻テーブルは参照していない。

**適格は0レース。** 全9レースで、複勝価格の観測以前に計算・保存された`mix-129-nj6` prediction_runがなかった。推測や後付け予測で補完せず、`no_eligible_prior_prediction_run`を残した。28個のsource/model bindingは前後一致、静的検査と合成4件もPASS。[保存概要](../../artifacts/highhit-forward-snapshot-20261107/summary.json)・[全頭原本](../../artifacts/highhit-forward-snapshot-20261107/snapshot.json)・[検査記録](../../artifacts/highhit-forward-snapshot-20261107/validation.json)

さらに**14:41:47 JST**の読取診断では、今日の`prediction_runs`が全モデル合計0件だった。混合名・familyのregistry検索ではactiveの`mix-129-nj6`のみを確認した。bundle/各memberの学習期限は2026-08-23、補正係数の学習期限は2025-12-31。最後の保存runは11月1日14:45:03 JST。旧094はcandidateで、学習/校正期限8月16日、最後のrunは9月6日10:13:43 JSTだった。少なくとも当日の6mix予測はprediction_runsに保存されていない。プロセスの起動状態そのものを監査した結果ではない。[SQL・登録情報・実ファイルSHA・cutoff](../../artifacts/highhit-forward-diagnosis-20261107/diagnosis.json)

## 最小offline wrapper案：2つのsnapshotによる新しい判断定義

6mixは今走の単勝・複勝価格を特徴に使わないため、**予測の耐久保存がquote観測より後でも、判断時に両方が利用可能なら新しい判断方式を定義できる。** 旧snapshotの「quote以前の保存予測」という規則を変更したり、過去9レースを昇格させたりはしない。

1. 最初のREAD ONLY・REPEATABLE READ snapshotで、`load_frames(end_date=D−1)`により過去履歴を読み、対象日の`Race/RaceHorse`だけ別SELECTで追加する。当日の結果・払戻はSELECTしない。rawの`races/race_horses/race_results/horses`4表、対象全頭、SQL・時計・モデル/source SHAを保存してDBを閉じる。
2. 保存ファイルだけから既存`assemble_feature_matrix`で138列を作り、厳密過去started履歴を照合する。既存6本体・校正器・補正係数を読み、`predict_mixture(..., regime='preweight')`で勝率を出す。当日体重・体重差・斤量体重比は既存規約どおりmaskする。
3. 表示Top2/Top3は勝率平均から`assemble_predictions(eps=0)`で導出する。原132の2026/preweight過去年λを固定する場合は、新しい**固定研究レシピ**として扱い、現行runtime λとの完全一致を主張しない。学習・λの再fitはしない。
4. raw全頭入力、履歴、member出力、全頭3head、SHAを耐久保存し、fsync/readback後の実時計を`forecast_ready`にする。
5. 別の新しいREAD ONLY・REPEATABLE READ snapshotで、未発走race、全started ID/馬番、最新複勝価格、core/provenance時刻を取得する。最初のfield・日付・レース識別条件と一致することを確認し、`forecast_ready <= decision < post`を満たす別decision recordを保存する。

判断時には次を固定する。

- 発走は判断時計より5分以上先、quoteの観測時刻・配信元公式時刻は判断以前かつ30分以内。元時刻を現在へ付け替えない。
- 全頭ID/馬番、価格の全頭被覆、core/provenanceのbindingを照合する。距離・芝ダートなどの識別条件の変更、field変更、価格不足・古さがあれば不適格。
- decision自体の耐久保存完了も発走前であることを確認する。途中で発走時刻を過ぎたものを遡って前向き記録にしない。
- 複勝オッズ下限は最終払戻の保証ではない。保存後に固定した公式精算で成績を確認する。

通常の`run_serving`/`predict` CLIは`persist_run`へ進むため使わない。165/166の既存readerや`load_frames(end_date=D)`も当日結果をSELECTするので無条件再利用しない。再利用するのは既存のfile-only feature/predict部品で、DB書込・本番worker設定変更・外部取得は行わない。

参考の既存166実測は、全履歴読込約6秒、旧138特徴生成約5.5秒、6本推論と保存約0.27秒。21本と両特徴を含む全工程は約60秒・peak約4GiBだった。raw4表の全値保存を追加する新wrapperの時間は未計測である。[166の実測と限界](../../specs/166-readonly-db-runtime/result-review.md)

本資料の時点では設計前調査と独立意見までで、新wrapperの実装・推論・稼働は行っていない。新規学習0、当日結果/払戻のSELECT0、DB書込0、外部取得0。親担当による設計・資料レビューの対象とする。

## 15:55時点の追記

当初の未実装状態から進み、新しいfile-only記録CLIを実装・実行した。15:26までに5レース76頭を保存し、時刻・価格鮮度等を満たす正式admissionは京都11Rの1レース16頭。他4レースは価格が古く除外した。原9レースを後付けで適格化していない。独立監査も成功済み部分と限定補足を合わせてPASSした。

発走前15:29に単勝9＋複勝9条件を登録し、15:55に評価器を実行した。発走済み2レースはDB結果未取込、残り3レースは未postで結果参照を保留。全5レースpending、精算0、ROI未確定である。新規学習・DB書込・本番変更・HTTP取得・自動定期実行登録は0。詳細と証跡は[継続検証](highhit-continuation-20261107.md)を参照。

16:20:41 JSTの新しい照合でも全5レースpending。発走済み4レースの結果が未取込で、未発走1レースの結果は参照していない。正式admissionの京都11Rも単複払戻0行のまま。予測・買い条件は変更していない。[最新照合](../../artifacts/highhit-forward-evaluation-20261107/score03/summary.json)

## 発走後の公式確認の追記

16:25:57のDB snapshotは全5レースpendingのままだったが、公式Web結果では京都11Rの5着同着が判明した。全16頭の独立identity照合と凍結済みresult_stateでもレース単位の同着除外に当たる。主DB成果物は不変で、Web補足を別保存した。残4レースの古い価格は昇格させない。現在の正式価格記録は1レース/1日で有効な収益標本は得られていない。公式結果は公開済みなので、全世界で結果が未公開とは扱わない。[根拠と限界](highhit-continuation-20261107.md#発走後の原本調査と公式結果補足)

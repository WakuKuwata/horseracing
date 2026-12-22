# テン3F欠損学習の保存付き再検証

2026年11月3日。ユーザーは、元136Cのモデル本体・校正器・全頭予測を保存する形で再検証し、Top2/3 loglossとwin ECEを含めた精度改善の継続条件を判定するよう依頼した。全42外側条件の再学習を実行する。本番・DB・元成果物・取得方針は変更しない。

## 固定する比較

111 snapshotのSHA `58397ba94dc685c6e49b509619fb447106702d869adebc38889b021f3be6859a`、2007年〜2026年8月23日の958,011行・67,923レースを使用。元136 driverと事前登録を参照し、2020〜2026年×seed42/43/44×control/candidateの42外側predictorを固定する。125列scope・PL topk・900round要求、馬体重mask0.5/seed20260810、jockey/trainer TE smoothing10、strict-past OOF isotonic8blocksをそろえる。正常経路は外側42＋内側294＝公称336booster fit。実fit数・roundは新receiptで記録する。

controlは元入力で学習、candidateは3列のテン3F由来特徴を元規則どおり馬単位で欠損注入して学習。年別率の目標0.417283、mask seed20260922、keyはrace_id/horse_id、3列同じ抽選。元136のapply_scarcityを再利用し、独立監査済みmaskと一致させる。主scarceは両腕とも欠損入力、副naturalは両腕とも自然入力。2026年の追加mask0を維持する。母集団・時点・分類・mask・seed・年・レシピを新結果で変更しない。

学習は各検証年より前まで。OOF教師lookupは元frozen outcome patchのみ使用しDBへ接続しない。元sourceと既存損失21JSONは上書きせず、今回のsource/runtime/native/全依存を凍結した新しい復元実験とする。旧結果との一致を当時の全来歴の遡及証明と呼ばない。

## 保存と再現

新sourceはscripts/roi_explore/first3f_scarcity_recheck_20261103/、出力はartifacts/first3f-scarcity-recheck-20261103/。元predictorを学習し、既存pure serializer経由で外側model.txt、校正器、前処理・TE・カテゴリ仕様・feature scope・fit_info/oof_infoを保存する。既存DB登録関数は呼ばない。内側の各fitについても時点・train keys・actual rounds・source/runtimeを観測し記録する。可能なら内側本体/前処理も保存し、校正の根拠を追跡可能にする。観測は元fitを呼ぶwrapperで行い、学習式・順序・乱数を変えない。

全valid raceの全STARTED馬について両regimeのwin/top2/top3、教師、complete_results/eligible、日付とhorse identityを保存する。入力行列とfeature仕様/カテゴリ・encoderも復元できる形で保存する。未完備レースを黙って削除せず、採点フラグと除外理由を残す。外側本体/校正器/前処理をファイルだけで再読込し、全validの全headが元predictorと一致することを確認する。独立側でも全42本体を読み、非負・単調・sum1/2/3（atol1e-8）・全頭集合・時点・教師を検算する。

旧NLL損失差/平均を全year/seed/regimeで照合する。最初の2026seed42の両腕を再現検査に使い、その2本は42本の一部として保存する。差が1e-10を超える場合は残りの学習へ進む前に独立診断し、原因と解釈を明記する。データ・規則を数字に合わせて変更しない。

## 数値を変えないOOF行検索の整理

最初の小規模試行は元の全matrix検索で成功した。観測付きのnative学習計1.5〜2.7秒に対し外側処理16.5〜23.2秒で、全958,011行の検索を含むOOF推論が主な待ち時間となった。この成功出力と当時sourceを保存したうえで、freeze前にinnerの推論時だけrace行へのindex投影を加える場合は、別smoke attemptで検証する。

固定されたshared frameのrace_id→行位置を一度作り、candidateも同じkey/orderであることを確認する。fitやOOF分割は変更せず、inner原raw_win_probs呼出の間だけ同一race全行・同順・同dtypeへ投影し、finallyで元_dataを復元する。outerの既存race-only投影へglobal位置を再適用しない。各innerの複数raceで元fullframe経路とのraw bit一致を確認し、smokeは全OOF rawと観測無しwrapperの全3headを照合する。既存OOF順序・特徴・TE・校正・乱数を変えず、full旧NLL1e-10照合と全予測再読込一致を維持する。この整理を採用しても新しい特徴/学習法の候補とは扱わない。

## 指標と補完定義

元のwinner NLLは、結果完備かつ単独勝馬のeligible raceを等重みにする。同じraceのcandidate-control損失差を3seedで平均し、全raceへpoolする。確率をseed平均した新ensembleへ読み替えず、race/dayを3倍にしない。区間はrace_day_cluster_bootstrap_ci_v1、4000回、seed20260907、alpha0.0125（98.75%）の開催日paired方式。年別・seed別・scarce/naturalを全て報告する。

未保存だったquality指標の詳細は、既存accuracy_batch_common.summarize_predictionsとeval.metricsにそろえ、今回の全頭予測を見る前に固定する。これは元登録で未指定だった集計詳細の補完であり、新しい未参照事前登録とは呼ばない。

- Top2/3はcomplete_resultsの全STARTED馬を対象とする。DNF/失格は0、完備なら同着レースも含む。clip1e-15後のbinary loglossを全頭等重みで計算する。各seedで全7年poolした候補−対照差を求め、3seedの差の平均を継続判定に使う。
- win ECEも同じcomplete_results全STARTEDを対象に、正準ece_equal_massの10bin・stable sort・境界tieを分割しない定義を使う。各seedで全7年poolしたECEの候補−対照差を求め、3seed平均を判定値にする。年ECE平均、seed確率平均、3seed全頭を連結したECEは代用しない。
- 各armの絶対指標、全期間・年別・seed別の差、対象race/row/day数を残す。品質guardは元登録どおり点推定の上限。CIや新たな分割条件を合否へ追加しない。

## 継続条件

元登録の全条件をANDする。scarce主NLL差≤−0.002、98.75%区間上端<0、natural差≤+0.002、scarce主Top2/3 logloss差各≤+0.0005、win ECE差≤+0.001、2026主NLL差<0、7年中5年以上の主NLL差<0。未保存・未再現・未検算の必須値はUNKNOWNでありPASSにしない。FAILならSTOP、未確認が残ればNO_DECISION。全PASSでも研究継続候補であり、can_adopt=false/eligible_for_verdict=false。混合全体や回収率への改善を主張しない。全年度は既読探索であり、2020〜2025年のscarceは模擬欠損、2026年だけ実欠損という限界を維持する。

## 実行と独立検証

2worker・各1thread以内、重い処理は全agent合計2process以内。小規模smokeで観測wrapperの学習/予測不変、保存再読込、欠損/カテゴリ/全頭制約を先に確認する。smokeは別ディレクトリに本学習と分けて計上。source・tests・本計画・入力・旧比較・runtime/nativeをSHA固定後に本学習し、各job完了時にcreate-once receiptを残す。失敗・再試行は旧出力を保存し、独立診断後に別attemptを使う。重い独立再生は学習枠の解放後に実行する。

独立担当は指標の正準定義・学習保存コードを先にレビューし、元snapshot・mask・全本体再生・再読込・指標集計・区間・全継続条件を別実装で検算する。報告はdocs/research/first3f-scarcity-recheck-20261103.md。途中の良いseed/年で止めず、合意した全比較と失敗記録を残して完了する。

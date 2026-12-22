# 馬場差補正の能力予測に合わせた市場混合係数の年次再学習

2026年11月5日。既往結果を踏まえて別の介入を有限個の固定検証として実施する。旧source/成果物、本番、DBは変更せず、新研究ディレクトリだけを使用する。

## 選定理由と独立レビュー

馬場差補正Vの6member差替えは主能力NLL差−.002012、98.75%CI上端も負だったが、151旧係数固定移送ではROI103.40→103.39%、利益差−110円、判断時能力直接購入−860円で旧継続条件に不通過だった。異質U追加も能力NLL改善を支持した一方、151ROI103.40→104.01%の改善区間は0を跨ぎ、判断時直接利益−610円で継続しなかった。これらの旧判定を変更しない。

今回の優先1は、Vの過去年OOS能力予測を用いて市場q/MEV/能力pの下流151係数を再学習する方法。既往は制御比較のため原F用の係数を移送しただけであり、能力モデルを変えた完成pipelineとしての年次適合は未検証だった。新特徴の探索より、精度信号が確認済みの予測と下流学習の不一致を先に測る。馬場差V自体や購入条件は再調整しない。

優先2の固定PL stage重みは未測定の値があるが、099の着差stage変調や市場77のPL top3は負結果で、次の重みを選ぶ根拠が弱い。優先3の休養明け順序/人のrecent pairも、081のtataki_2・前走回帰、9/30のrest_second/third文脈、10/1残差モデル、030の人のrecent/365/allpairや市場77の人統計と近接する。完全な未検証と呼ばず保留する。今回Uの再fitも同時に試して良い方を選ぶことはしない。Vは年次本体/前処理/OOF/校正器が保存・監査済みという再現性を選定理由とする。

AGENTS.mdに従い独立担当が候補を調査し、rootと同じV-only再fitを推奨した。独立指摘「今回の精度は最終市場混合pで測る」「能力直接購入の既知−860円をANDに置くと新介入を測る前から不通過になる」を採用。今回のestimandと判定を旧研究から明確に分ける。新25fitを完遂し、拡大学習は行わない有限研究で、旧条件の救済ではない。

## 固定する構成と比較

F=元6member能力勝率、V=既存track-variant-mixture-20261105の能力勝率。q=保存価格逆数の全頭正規化、MEV=151元unweighted15seed raw平均後clip、全頭正規化しない。3入力のsoftmax(a log q+b log MEV+c log ability)を使用する。

- control: Fを使い原151と同じ年次係数fitを再現するA/A。
- transfer: Vを使い原F用151係数を固定移送した前回の出力。
- candidate: Vの過去年OOSを使い同じ手続きで係数を再fitする新出力。
- reduced: q/MEVのみ。共通初期値作成と原151再現のための対照で、今回の新採用候補ではない。

主比較C1=candidate−transferは係数再fitの純増分。実用参照C2=candidate−controlは完成pipelineの現行比。両方を必ず報告し、良い比較へ主を変更しない。能力V自体は固定され、能力NLLが今回さらに改善したとはしない。

学習は2020以降expanding、評価は2022〜2026-06-21。各年yのfitはy未満のみ、最初の2020/21は学習専用。原151と同じNLL最小化、bounds[0,5]、L-BFGS-B、ftol1e-13、gtol1e-8、maxiter1000。reduced初期[1,0]、full/preweight両armの初期はその年のreduced係数+[0]。探索/正則化変更/直近窓選択なし。

5年×(reduced1+F pre/full2+V pre/full2)=25回の主係数最適化。うちF10回とreduced5回は原方式再現、V10回が新候補。作者の合成smoke5回、独立最適性監査25回は別計上する。作者の単体テストでは実最適化fitを増やさない。独立solverの合成確認は2fit後に十進fixtureのexact比較が5.55e-17差で停止し、rootの独立算術診断後にfixtureだけbinary-exact .25へ変えて1回再実行するため合成fitは計4回。歴史データ/候補/solver本体は未変更で、この失敗と診断も本fit前に固定する。booster/isotonic/特徴量fitは全工程0。全係数・fit対象key/ID/SHA・時点・初期値・収束・projected gradient・全頭予測を保存する。

## 入力準備と再現性

元151inputs.load_inputs()の全21,535race/298,217頭をローカル保存物から再構成する。2020/21の6,642race/92,431頭はcomparison/predictions.parquetに無いため、後年行から補ったり省略しない。V両regimeの保存全頭予測をfullfieldのexactkey/date/馬番で結合し、元F値/全元列/結果/eligible/completeを保持する。同じ21,535raceの原151構造auditを再現し、評価14,893race/205,786頭/482日は保存151と一致させる。

原151のsnapshot/cache/MEV素材・仕様・価格来歴と、Vの旧protocol/完了manifest/混合完了/保存SHAを検査する。旧direct_return_model.pyの履歴上の変更は既存のoriginal-source-recovery証跡で扱い、旧driverを実行/importして現行sourceを過去コードと偽らない。元151の入力層/純fit関数は再利用できるが依存sourceを凍結し、学習の真正性や価格来歴の既存限界を継承する。

control再fitの係数は原151へabs1e-8、全頭確率はabs1e-10、EV1/EV1.2の買い目と会計は完全一致を要求する。transferは前回Vの全頭下流p・全購入会計へ照合する。合成smoke・独立入力preflightとA/A用テスト後に、本fit前の計画/source/runtime/入力/QA sourceをSHA固定する。

## 採点と価格

主精度は最終市場混合pのpreweight・2022〜2026-06-21、14,893race。勝者NLL、win logloss/Brier/equal-mass10 ECE、Top2/3 logloss/Brier/ECEを両比較・両regime・年度別に報告する。Top2/3は同じ原132年度/regimeの過去年λと131eps0を両腕へ適用した派生診断で、新たにmarket用stage校正をfitしない。非勝者同着のrank≤k教師とtie-freeな和kの留保を維持する。

主購入はpreweight・EV>1・各100円・EV順最大10頭・上限1000円・余り現金。EV1.2/fullは固定感度。両比較×2regime×2閾値の8条件の全頭/race/day台帳を保存する。決済は保存価格×winnerによる参考払戻で、発走前実行利益や公式実収益と呼ばない。

判断時診断は保存111内の131race/1,761頭/4日(2026-08-15〜23)に限定。能力F/VとO_J逆数q・元O_J入力MEV15の保存値、2025末までの各2026係数を使い、最終151pで同じEV1/1.2政策を比較して公式payout_yenで精算する。学習に2026やquote結果を入れない。保存q/MEVの原15本体由来/全頭parity来歴も固定する。判断時の全頭/race/day8条件も保存する。

quoteは当時捕捉された能力入力ではなく年次snapshot由来の事後再構築で、4日だけの診断である。389raceや10/31へ広げない。V能力直接購入の既知損益は今回変わらないため、旧結果として引用するだけで今回の成功/失敗guardにはしない。

## 不確実性・判定・費用

両比較ともpaired開催日bootstrap4000・seed20261105・98.75%CIを固定する。収益は同regimeの2比較×2閾値内の補正として用い、fullは感度として主へ切り替えない。精度CIも同じ保守的水準。過去研究全体や再学習/候補選択の多重性を解消しない。係数最適化を含む保存pipeline条件付き標本変動で、係数をbootstrap内で再fitした不確実性ではない。

NLL差<0かつCI上端<0、Top2/3 LL差≤+.0005・win ECE差≤+.001をその比較の精度改善支持とする。主政策ROI差と共通1race当たり利益差の両CI下端>0をその比較の歴史ROI改善支持とする。C1/C2の支持と点差、quote最終151の支持と点差を分け、今回の方法による両改善を認めるにはC1とC2の両方で精度/歴史ROI支持と独立PASSが必要。

無購入日/レースを共通母数に含む。ROIは各反復の払戻/投資で再計算し、0投資反復が一つでもあればROI差CI=null、利益差は全反復。投資/払戻/損益/買い目/的中、年度別、DD、上位5払戻0、追加/除外/共通買い目を報告する。DD長期は日付/race_id、quoteは保存post_time/race_id順。

25主fitを全て完遂、結果後の追加モデル/係数探索0。すべて既読開発期間で`can_adopt=false / eligible_for_verdict=false / untouched_holdout=false`。本番切替/新規収集/購入/自動化なし。max2 heavy process・各1thread。失敗source/入力/ログ/traceを保全し、独立診断前に再試行せず、2回目の再試行は禁止。

## 独立検証と出力

source: scripts/roi_explore/track_variant_stack_refit_20261105/、OUT: artifacts/track-variant-stack-refit-20261105/、QA: artifacts/track-variant-stack-refit-independent-20261105/。独立担当はbuilder/scorer/元fit_stackをimportせず、素材の全field結合、q/MEV/F/V/教師・時点・SHA、別式勾配/Hessianとbounded SLSQPによる全25解の目的値/KKTを確認する。係数が非一意/数値誤差を持つ場合に独立solverの馬券を正解へ置かず、最適性が確認されたauthor係数から別式で全確率・台帳・指標・CI・判定を検算する。

最終報告: docs/research/track-variant-stack-refit-20261105.md。core sourceを本fit前に固定し、報告/最終化の補助sourceと閉じたログも最終SHAへ保存する。未通過なら今回の固定手法を終了し、後付けで閾値や期間を変えない。

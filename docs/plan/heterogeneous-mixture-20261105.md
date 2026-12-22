# 異なる木構造の保存候補を加えた混合の精度・回収率検証

2026年11月5日。過去の結果を踏まえ、有望な未評価の用途から実検証する。新source/成果物だけを作成し、旧成果物、本番、DBは変更しない。

## 選定と独立意見

馬場差による速度補正の6混合差替えは勝者NLL差−.002012、98.75%CI上端も負だったが、151回収率103.40→103.39%、判断時直接購入49.90→46.40%で継続条件を満たさなかった。テン3F欠損学習、member別preweight校正、strict-past TE、BT順位履歴、速度状態推定、相対能力、race bagging、正規化、オッズ変化の既往負結果も維持する。

優先1は136の既存異質member A(extra_trees_joint)・B(leaves63_child100_joint)を加えた正準Uの未評価の回収率である。A/Bには7年・3seedの保存予測があり、既往のseed別損失差平均は精度改善を示す。136の構成規則amendmentはUの配分を既に固定しており、新しい利益結果で比率を選ぶ必要がない。今回は一つのensemble確率として品質と購入を測る。既往のseed別NLL平均−.002009を今回のensemble成績と呼ばない。

優先2は異なる固定PL stage重みを用いる学習、優先3は休養明けの叩き回数など過去走の順序情報である。両者は新学習/新特徴の費用があり、近接したPL・速度・相対能力の負結果に比べ優越する証拠はない。今回は先にUを完遂し、結果を見ながら同じ期間で次の閾値/配分探索へ移らない。馬場差候補に合わせた151係数の再fitも別の研究として保留する。

AGENTS.mdに従い、独立担当が既往・136の構成規則を別途調査した。root/独立双方ともUを優先し、独立側から「12実体を1/12にしない」「全A/B seedへjoint-42係数」「年次本体の欠落」「seed別損失平均と確率平均の区別」を指摘され、採用した。builderも別担当が実装し、独立監査はbuilder/scoreをimportせず演算を照合する。

## 介入と対照

F=現行年次6member混合。元joint42/43/44とanchor42/43/44を固定する。A/Bは2020〜2026×seed42/43/44の42年次保存cacheで、元OOF校正後winを利用する。136で登録済みのjoint-42年別残差補正を全A/Bに移送し、それぞれ自身のcentered logpを使う。新係数/校正器fitは0。

候補は `U=.75F+.125 mean_s A_s+.125 mean_s B_s`。元6実体は各1/8、A/Bの6実体は各1/24で、12実体・8枠の登録配分である。A/B単独、12各1/12、馬場差との併用、seed選択、重み探索は今回の採点対象にしない。winを全seed平均してから一つのNLLと購入集合を計算し、seed数をrace数に足さない。Top2/3は131eps0と132同年/同regimeの過去年λを双方固定して混合winから導く。head平均を代用しない。

追加booster/校正器/補正/回帰fitは全て0。42年次cacheの本体・前処理・校正器は当時保存されておらず、今回native再生や学習真正性の遡及証明はできない。9月の別cutoff本体を年次の代用にしない。preserved306件manifest、42cache/receipt、recipe、cutoff/学習・評価ID、元snapshot/130来歴を検査し、検証範囲は保存予測とreceiptに限定する。

## 時点・母集団・価格

年次学習は2007年〜前年末、2026評価は8/23まで。full/preweight両方の全23,030race/316,426頭を保存する。preweight主精度は2021〜2026、19,574race/268,368頭、単独勝者NLL19,543race/606日、品質完備19,573race/268,352頭。2020はλ初期化年として全7年/年度別を併記する。既往と同じ結果適格集合を変えない。非勝者同着に伴うrank≤k教師とtie-free Topkの不一致は参考診断の留保として残す。

主購入は151の2022〜2026-06-21の14,893race/205,786頭/482日、preweight・EV>1・各100円・EV順最大10頭・上限1000円・余り現金。q/MEVと元過去年係数を双方同一固定し、能力winだけF→Uへ変える。元能力・stack・全購入会計を151の既存保存値へ照合する。EV>1.2とfullは固定感度で、良い方へ主を切り替えない。保存価格×winnerによる払戻proxyであり、発走前実行利益/公式実収益とはしない。

補助は能力winの直接購入、EV>1.2・flat100とbudget1000、closing共通18,213race。判断時オッズと公式払戻の共通範囲は131race/1,761頭/4日(8/15〜23)。判断時直接flat100を継続guardに用い、budgetを補助にする。389や10/31まで検証したと呼ばない。保存年次入力/予測は当時捕捉した判断入力ではない。

同131の判断時151診断はO_J逆数の全頭正規化q、元unweighted MEV15本体のO_J入力raw平均後clip(正規化なし)、元2026係数を使用する。元current_ens15との全頭parityを要求し、closing MEVを代用しない。価格による選抜を先に固定して公式payout_yenで決済する。flat100cap10・EV1/1.2も固定感度。全16購入条件の全頭/race/day台帳を保存する。

## 指標・停止・判断

勝者NLLを主精度とし、win/Top2/Top3 logloss・Brier・equal-mass10 ECE、両regime・全年度を報告する。主精度改善支持はNLL差<0かつCI上端<0、Top2/3 LL差≤+.0005・win ECE差≤+.001。主151 ROI差/共通1race当たり利益差の両CI下端>0を歴史ROI改善支持とし、精度だけで利益改善を宣言しない。

paired開催日bootstrap4000・seed20261105・各98.75%CI。保存モデル条件付きの標本変動で、再学習分散/選択分散/過去研究全体の多重性は解消しない。無購入日も共通母数に残す。ROIは各反復の払戻/投資比を使い、片腕0投資反復が一つでもあればROI CI=null、利益差は全反復。買い目/的中・投資/払戻/損益・年度別・DD・上位5払戻0感度・追加/除外/共通買い目も報告する。

点推定による追加継続条件は主NLL差負・品質guard・主151 ROI/利益差とも正・判断時直接flat100利益差≥0かつU買い目>0・固定配分/元6再現・独立監査PASSのAND。統計的支持と区別する。結果後に条件・期間・配分・係数・seedを変更しない。失敗した場合はsource/出力/traceを保全し、独立診断前に再試行しない。二度目の再試行は禁止。

全評価期間は反復参照済み開発データ。`can_adopt=false / eligible_for_verdict=false / untouched_holdout=false`。継続通過でも本番採用/配備はしない。

## 固定・監査・出力

新source: scripts/roi_explore/heterogeneous_mixture_20261105/。OUT: artifacts/heterogeneous-mixture-20261105/、QA: artifacts/heterogeneous-mixture-independent-20261105/。本採点前に計画・全source/tests・QA source・runtime・全入力/cache/receipt/価格・係数・元証跡をSHA固定する。prepareは前後hashを照合し、候補生成後に独立component/head preflightを行う。freeze後にscoreを一回実行し、全指標/台帳/CI/判断を独立再計算する。最大2heavy process・各1thread。

最終報告はdocs/research/heterogeneous-mixture-20261105.md。最終成果物・閉じたログとsourceをhash保存し、元の開発期間で得た利得を将来保証へ言い換えない。

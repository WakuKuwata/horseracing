# 過去走日の時計残差補正を現行6メンバーへ移植する増分検証

2026年11月5日。ユーザー依頼により、前回の馬場差補正screenで継続条件を通過した固定候補を現行6メンバーレシピで検証する。新研究source/成果物のみを作成し、本番・DB・旧source/成果物は変更しない。結果を読む前に以下を固定する。

## 仮説・変更範囲

前回weighted77/static84の機序screenでは、補正84の長期NLLと参考回収率の点推定が改善したがCIはゼロをまたぎ、判断時主損益差は+100円にとどまった。今回その結果を本番採用の根拠へ昇格せず、現行joint125×seed42/43/44＋anchor138×同3seed、各1/6という構成で増分を測る。

joint125の061速度5列（avg/best/recent3/last/count）だけを補正値へ置き換える。SD/日齢/KF/相対能力/厳密過去TE/テン3F欠損学習等は合成しない。joint3本を差替えた6本混合であり、anchor3本まで速度補正して再学習した全6本ではない。anchor3は元130年次cache固定で、年次本体未保存のため再学習/再推論しない。

## 原指数のA/Aと履歴差の分離

事前の入力診断はモデルfit/採点0で実行した。111の固定source-framesから元061を再構築し、snapshot全958,011行の5列がfloat64値/有限bit/NaN/float32とも完全一致した。元観測から静的集約する経路も全bit一致した。

一方、前回143系では不整合history 202504040406/202504040407を除外していた。後者は15有効観測があり、除外した素材をそのまま用いると124行/106raceの元5列が変化する。共通740,371観測のうち47観測/3raceにも原セルmu/std/zの差がある（時計自体は同じ）。したがって前回の補正zを絶対値でコピーせず、**race別補正V（秒/km）だけを移植し、元111の時計とセルで再標準化する**。除外による履歴QA差を補正効果へ混ぜない。

元111の740,386有効観測を全て保持する。原z/time/mu/std/距離/キー/日付を保存し、前回の固定race-auditから同raceのVを完全キーで参照する。race_idだけでなくdate/venue/surface/going/distanceの同値を確認する。通常raceの参照欠落を0で埋めずfailとする。登録済み不整合2raceはdonor/回帰統計へ入れない元screenを維持し、その原111観測15件はV=0で残す。障害・前回の冷開始/他race不足等のV=0もそのまま保持する。

補正時計=t+V×distance/1000、新z=clip((元111セルmu−補正時計)/元111セルSD,±5)。V=0は元zをbit-copy。前回のridge/クラス/先行能力/同日LORO/縮約/clip等の定義・定数・推定済み日次Vを変更せず、新たな回帰fitや閾値選択は行わない。Vはclean history由来の時計残差proxyを移送するもので、原111上で馬場差を再推定した同一アルゴリズムや、純粋な物理馬場差の同定ではない。共通47観測のセル値の差も元111側を保持する。

原/補正の同じ740,386観測から旧061と同じpandas演算順で5列を集約する。対象日Dより厳密に前の履歴dだけを使い、個馬のcount/欠測位置/最後の観測日を変えない。元111と前回cleanで共通原時計が一致すること、Vの移植先/元セルを監査する。過去走dのV推定はprior/回帰が<d、他donorは同日dで自己race除外、最終特徴はd<Dという二段時点条件を維持する。前回の固定source・監査証跡もSHAで参照する。

replacement経路は元FeatureMatrixのindex/全キー/順序/feature_cols/カテゴリ辞書・codes/その他全列をbit保持する。zeroモードは原5列を同じ代入経路で戻し、全matrixの完全不変を確認する。準備source/input/計画を計算前固定し、出力と入力不変を保存する。診断source/log/全差分キーも保持する。

## 学習と校正

旧first3f再検証controlのjoint125・2020〜2026×seed42/43/44の21outer、168保存本体を対照に再利用する。候補も21outer×（outer1＋過去校正inner7）=168booster、900roundを新規学習する。2007〜前年末、PL Top3、125列/列順、元TE10/元chronological OOF方式、自然テン3F、当日体重mask .5/seed20260810、colsample1.0、元の結果完備/同着/DNF/STARTED契約、native LightGBM4.6.0を固定する。

全outer/innerの入力5列へ同じ補正を適用する。OOF各予測日の特徴はその日より前の既知履歴を更新してよいが、treeと予測時TE finalencoderはblock開始前のfit行だけを使う。元のtraining TE bindingを変更しない。非速度列、TE finalencoder/maps、fit時点/行数/キー/分割が元対応本体と一致することを全fitで確認する。

候補の過去OOF full rawから元の日付8分割isotonicを21器再fitする。旧校正閾値の移送や不採用のpreweight専用校正はしない。full/preweightの両方で新モデル・新校正器を使うためfullはA/Aではない。preweightはweight/weight_diff/carried_weight_ratioだけmaskし、prev_weightを保持する。

native marginだけbatch推論し、race softmaxは元の各race演算を保つ。5round/2OOFのplain perrace、zero batch、candidate batchを各2booster・1isotonic、合計6booster/3器で比較する。zeroのmodel bytes/全raw・校正・headをplainと照合し、candidateの保存/再読込も確認する。別に実2026seed42のzero入力900round outerを1本だけfitし、旧model bytes/finalencoder/full・preweight全予測をA/Aする。このA/Aは旧calibratorを使い、新isotonic fit0とする。主168/21器と別計上する。

全outer/innerの本体・preprocessor/calibrator・metadata/recipe・fit trace・OOF全頭margin/raw/教師/キー・全outer full/preweight全頭3headを保存する。max2 heavy process・各1threadを全agent合計で守る。失敗時はsource/log/部分成果物を保持し、独立診断前の再試行は禁止する。

## 固定混合

元130の同seed・年別joint補正β/γを両腕へ使い、候補自身のcentered_logpで補正する。anchor3成分、順序、各1/6、132の同年/同regimeの過去年λ、131 eps0表示演算を固定する。新しい補正係数/λ/市場混合係数はfitしない。対照jointの全full/preweight予測を元130/旧保存本体へ照合し、元6本混合の全頭3headも全件parityを要求する。

## 母集団と指標

snapshotは2007〜2026-08-23の958,011行、67,924matrix race（EvalRace67,923＋元未採点1race）。元fold/結果契約を変えない。精度出力は2020〜2026の23,030race/316,426頭。主preweightは2021以降（2020は表示λ初期化年）、単独勝者完備19,543race/606日、品質は元完備19,573race。full副、全7年/年度別/2026も併記する。

主winner NLL、win ECE equal-mass10、win/Top2/Top3 logloss/Brierを保存する。元の非勝者同着とtie-free派生headの不一致を維持した参考診断で、今回教師を変更しない。seed平均の新6本ensembleを採点し、race/dayを3倍にしない。

主ROIは151/preweight/EV>1.0/各100円/EV順最大10頭/1race上限1000円。2022〜2026-06-21の14,893race/205,786頭/482日、市場q・unweighted MEV15・原過去年係数を固定し、能力pだけ差替える。EV>1.2/fullは固定感度で主へ昇格しない。保存価格×勝者の参考決済で、発走前の実収益とは呼ばない。

直接能力pのEV>1.2 flat100/budget1000も診断する。長期保存価格は2021〜2026-06-21の18,213race。判断時O_J＋公式払戻はsnapshotと完全field一致する131race/1,761頭/4日（2026-08-15〜08-23）だけ。主flat100、副budget1000。同131raceへ元MEV15をO_J版77入力で適用した151購入も再現する。qだけ全頭正規化し、p_mevはraw15平均後clipで全頭正規化しない。元current_ens15とのparityを確認する。389全race/10月31日へ拡張したとは呼ばず、不足する125/138列を未来情報で埋めない。

全16購入条件・32race/day会計、購入/的中/賭金/払戻/利益/ROI/年別/DD/上位5払戻除去感度/追加・除外・共通購入を保存する。歴史DDはday/race_id、判断時は保存発走時刻/race_id順。無購入を含む全共通日をpaired bootstrap4000回・seed20261105で再抽出する。NLL/ROI/共通race利益差に98.75%CIを固定し、局所family4の扱いと過去全探索・再学習分散の限界を記す。片腕0投資が1反復でもあればROI CIはnull、利益CIは全反復を使う。1日だけのCIは算出しない。

## 支持・継続・独立監査

精度支持は主NLL差<0かつCI上端<0、Top2/3 LL差各≤+.0005、win ECE差≤+.001。歴史ROI支持は主ROI差と共通race利益差の両CI下端>0。精度と利益の結論を分ける。

追加継続は主NLL点差<0/品質guard通過/主151ROI・利益点差>0/判断時直接flat100利益差≥0かつ候補買目あり/元混合parity・anchor不変/全入力・時点・本体・会計独立監査PASSのAND。fullの差0は要求しない。結果後にV/列/時点/期間/seed/閾値/購入規則を再選択しない。既往参照済み開発期間で未使用holdoutではなく、can_adopt=false/eligible_for_verdict=falseを維持する。

AGENTS.mdに従い独立担当が設計・全入力・新旧336joint本体とquote用15本体・校正/OOF・混合/購入/CI/判定を別計算する。anchor年次本体は未保存のためcache来歴と混合成分不変を検証し、再推論したと称しない。全source/input/runtime/recipeと独立preflightを主学習前に固定する。

独立意見を受け、float32だけでなく元float64入力の全行A/A、過去走dと対象日Dの二段cutoff、新OOF校正再fit/元係数移送の区別、5列だけの置換、quote131の限定、zero代入経路の実モデルA/Aを採用した。原料差を黙って取り込まず、Vのみを元111セルへ移植する方針は結果を読む前に独立確認する。

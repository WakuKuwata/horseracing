# 各memberの校正を馬体重公表前の入力に合わせる検証

2026年11月4日。ユーザー依頼は、既往検証を踏まえ他の予測精度・回収率改善法を検討し、有望順に実検証すること。以下の1候補を結果集計前に固定する。本番・既存source/成果物・DBを変更しない。新研究ディレクトリだけに保存する。

## 優先順位と既往との差

第一候補はjoint125側memberのOOF isotonic校正をpreweight条件に合わせること。calib_split.pyはOOF校正をfull入力でfitし、その後だけpredict maskを有効にする。134候補7とdocs/accuracy-doubt-and-proposals-20260914.mdの提案12では未検証だった。先行テン3F再検証でouter/innerの本体と前処理が保存されたため、boostersを学習せず検証できるようになった。

第二候補は、学習行のtarget encodingを過去日のprefixに限定する変更。現状は他foldの未来行も使うためtrain/serveの表現差があり得る。ただしouter評価への直接リーク修正とは呼ばず、再学習が必要な別研究とする。第三候補は過去走日の馬場差を同日他raceから推定して時計観測を再評価する方法。061はclass混合セル、前回の逐次推定も同じ観測であり、日次差そのものは未評価だが、class/相手強度との交絡が大きく優先度を下げる。

混合後の温度/2パラメータ/isotonic、固定/学習pool、市場log線形混合、softmax/earlystop、行重み、race bagging、relative ability、脚質統一、テン3F欠損学習、BT順位履歴、速度状態推定を新候補として再包装しない。直近2案は長期ROI点上昇だけでは精度・判断時条件を満たさなかった。追加列探索より、未対応の入力と校正の構造差を優先する。

## 固定する介入

元control joint125のseed42/43/44×2020〜2026の21outerだけを使う。テン3F欠損対応candidateのboosterは使わない。各outerの900round本体とinner7本、各固有TE/vocab/前処理、学習レシピと自然テン3F入力を保持する。追加booster学習0、新preweight isotonic21fit。原器の再現確認用full isotonic21fitは別計上する。

明示preweight regimeでだけ新器を使用し、full regimeでは原器を維持する。実際の欠測値を見てregimeを推測しない。変更する入力はweight/weight_diff/carried_weight_ratioの3列だけをレース全馬でNaNにする操作。prev_weightと他122列を保持する。新isotonicはmember内の順序を逆転させないが、plateauや尺度が変わり6本平均後の順位・勝率分布を変え得る。混合後に1つの写像を当てる過去134/P4とは異なる。

## OOFと時点の契約

原111 snapshotの2007〜2026-08-23をSHA固定し、outer train race IDsと元8dayblocksを再構成する。OOFはsort(day,race)→block1..7、innerはstrict-before-day学習。各traceのtrain IDs/開始末日/予測開始末日/n_callsと一致し、inner prediction末日<outer年初を要求する。対象年や判断時結果を校正fitに入れない。

原のOOF教師はsnapshotの結果が全STARTED分そろい、winner非空なら採用する。DNF/失格は0、1着同着は全winnerを1とし、元と同じ除外と馬順を維持する。勝者NLLの適格母集団とは異なる点を記録する。原dead_heat=falseは非勝者同着を除外する保証ではないため、Top2/3はrank≤k教師とtie-freeな派生確率との参考診断であると明示する。今回教師の手直しはしない。

保存147inner本体からfull/preweightの両OOF scoreを再生する。inner固有TEとカテゴリ辞書を使い、nativeの未正規化marginだけをblock単位でbatch予測してよい。複数raceをServingModel.raw_predictへ渡して1fieldとして正規化してはならない。数値規約は各race sliceに原race_softmax(slice,[N])を適用し、元のSTARTED順で連結する。

原full rawから再fitしたisotonicのx/y/clip・threshold checksumを元21器と完全一致させる。新器は同じsample keys/教師/orderに対するpreweight rawだけでfitする。clip1e-6、sklearn IsotonicRegression(out_of_bounds=clip,y_min0,y_max1)、等馬重みなど全設定を維持する。OOFの全頭keys/date/block/train_through/教師/full&preweight rawとmargin、新器pickle/params/receiptを保存する。AA再fit器を原器として配信せず、元器そのものを基準に使う。

先に2026/seed42/inner01の32race×2regimeで、batch margin→perrace softmaxを原perrace予測経路とbit照合するsmokeを行う。smokeの校正fitは0。合成テストの小規模isotonicは別扱い。AAやsmokeが不一致なら失敗source/log/outputを保全し、独立診断前に再試行しない。

## 外側予測と6本混合

新器の適用先は既保存first3f-mixture-incrementのcontrol-preweight raw softmax全頭。元器で元5列をbit再現してraw来歴を確認した上で、新器だけを適用しassemble eps1e-6と原head算式を使う。boosters・preprocessors・raw値は不変。fullは元control予測をそのまま使う。

anchor138の3本は保存130cache固定。joint/anchorの元年次補正β/γ、混合比1/6、132の同年同regime表示λ、131 eps0表示処理を双方で固定する。candidate自身の校正後centered_logpでjoint温度項を計算する。係数再推定は別介入なので行わない。2020のstage λは既定fallback1/1、2021以降は過去年のみ。全6member分の補正成分・混合3head・結果フラグ・全頭予測を保存する。

主精度は2021〜2026のpreweight、全2020〜2026と年度別も併記。2026は8/23まで。母集団は旧23,030race/316,426頭と一致させ、主全体19,574race/268,368頭、主適格19,543race/606日、品質完備19,573race/268,352頭を再現する。full側は全頭・全member・3head・下流購入をA/A完全一致させ、非劣化を当然の新しい精度利得とは呼ばない。

## 回収率

主下流は151の保存市場q・MEV・6本能力予測の年次係数を固定し、能力pだけを差し替える。2022〜2026-06-21の14,893race/205,786頭/482日。主はpreweight・EV>1.0・各100円/EV順最大10頭・上限1000円・未使用現金。EV>1.2とfullは固定感度。基準151予測・全購入会計のparityを要求する。保存価格からの払戻近似で、公式実収益とは呼ばない。

補助は6本能力勝率の直接購入。長期2021〜2026-06-21の共通18,213race/251,807頭、EV>1.2、budget1000とflat100。保存判断時価格と公式払戻は111snapshot内に限定した131race/1,761頭/4日（8/15〜8/23）で同じ規則。389全raceや10/31まで125/138入力を復元できたとは呼ばない。

今回、同131raceに151の判断時入力を使う下流診断も追加する。qは全頭O_J逆数正規化、p_mevは151が使うunweighted mev-ens15-v1の同15本をO_J版77入力で再予測しraw p平均後clip1e-6（全頭正規化しない）。③weightedで代用しない。judged保存current_ens15との全頭parity・同started/馬番/date・元body/spec/cutoffを検証する。保存2026 plus_prediction βを双方に固定し、ability pだけを差し替え、ev1/ev1.2_flat100cap10を公式払戻で決済する。closingのp_mevをO_Jの代用にしない。この診断は主closing151から分離し、4日小標本・125/138入力は当時捕捉でなく年次snapshot由来という制限を残す。

価格での選抜を先に行い、公式payout_yen>0だけで的中/払戻を決める。won placeholderを用いない。全arm同じfield・価格・購入規則・タイブレークを使い、買い目/race/day台帳、賭金・払戻・損益・的中・DD・上位5払戻0感度を保存する。DDの日内順も明示する。

## 判定

精度主は勝者NLL。win ECE equal-mass10、win/Top2/Top3 binary logloss/Brier、全年度・両regimeを報告する。主NLL差<0かつpaired開催日CI上端<0、Top2/3差≤+.0005・ECE差≤+.001を精度改善支持とする。Top2/3の同着留保を記録し、単独の改善から採用を決めない。

paired開催日bootstrap4000/seed20261104、accuracyとROIの区間は保守的に各98.75%を固定する。151EV1/EV1.2と両regimeの4条件内の補正に対応するが、過去研究全探索の多重性は解消しない。保存モデル条件付きCIで、再校正・選択・再学習全分散を確定推定したものではない。

主151のROI差・合計利益差とも正を点改善とする。ROI改善支持はROI差CI下端と1race利益差CI下端がともに正。片腕投資0のbootstrapが1件でもあればROI差CIはnullとし、利益差は全反復を使う。無購入日も含む共通開催日・共通race数を保持する。quote4日は診断で、長期と同じ強さの証拠にしない。

継続は主NLL点差負・品質guard通過・主151ROI/利益点差正・quote131直接flat100利益差非負かつcandidate買い目>0・full全経路A/A・独立監査PASSの全AND。精度支持/歴史ROI支持/判断時支持を別表示し、継続条件と混同しない。結果後に校正法・route・sample選択・mask・期間・係数・購入閾値を変更せず、負結果なら今回の固定候補を終了する。can_adopt=false/eligible_for_verdict=falseを維持し、本番反映しない。

## 保存と独立監査

研究sourceはscripts/roi_explore/member_preweight_calibration_20261104/、成果物はartifacts/member-preweight-calibration-20261104/、独立監査はartifacts/member-preweight-calibration-independent-20261104/。source/input/runtime/native/preprocessor/校正器/既存cache・係数を学習前にSHA固定する。依存元を変更しない。既存21outer＋147innerとMEV15を参照し、新器と全頭予測を保存する。smoke→全21AA/新校正→6本混合→主/補助ROI→独立全値監査→固定判定の順。

max2heavy worker、各1thread。独立担当は設計時から並走し、OOF block・キー/日付/教師・全full/preweight native予測・PAV校正・全21器params/変換・外側21raw・6本演算・OOFとouterの時点・151係数移送・MEV15判断時・全会計/CI/判定を別式で再構成する。原fullの完全再現を新preweightの効果と混同しない。全器保存/再読込、未来/outer結果のfit混入拒否、routing/full A/A、同sampleのweight3列だけ変更、複数race誤正規化拒否、seed/role/cutoff誤接続拒否をテストする。

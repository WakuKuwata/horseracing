# 固定基準に対する競馬場別残差の有限検証

目標は未達。既往8screen/126policyの通過0を維持する。価格・公式精算観測を優先し、その待ち時間に行う低優先度のkill-testとして、一仕様だけ競馬場別の予測誤差を検証する。121の頭数・entropy・topgapによる文脈温度は不改善であり、条件付き較正一般を新規とは呼ばない。venueのみの同一仕様は既存文書で見つかっていない。独立意見は、各年最大9自由度と季節/クラス/馬場構成の代理になる危険を指摘した。

素材は8th member-disagreementの独立監査済みrun-retry01に保存したpredictor-inputs、forecasts、3年度control.json、whole-field-disposition。2022〜23をwarmup、2024/25/26の各年に前年末以前のみを学習し、適用は元と同じ8,973レース122,934頭・2026-08-23末まで。価格健全性・whole-field・原教師・母集団を変えず、当該研究の成績からvenue群を選ばない。基準3モデルのfitは0。基準予測全頭を再構成し、保存対照と一致を先に確認する。

基準logitはlog(q)+standardize_train(a,c)・保存thetaを固定offsetにする。c=log(p_mix/q)の定義・統計・尺度も保存controlのまま。候補はoffsetにz_c・b_venueのみ追加する。venueは12桁race IDの位置4:6にある01〜10の固定コード、未知コードは停止。過年学習にない合法venueは追加補正0。

各年、学習レース数のvenue比率wを固定し、w・b=0とする。観測済みvenueのwの直交補空間をcomplete QRで作るHとしてb=Hθ、最大9実効自由度。平均race-softmax NLLに.01/2・sum(b²)を足す。縮小はcoding係数でなく実効slopeへ掛け、Hの取り方によらない。初期0、L-BFGS-B・maxiter500/ftol1e-12/gtol1e-8、boundsなしを固定する。凸目的の勾配、平均ゼロ、未知venue0、前年度cutoffを限定検査する。各年1fit、合計最大3、booster/stage/基準の追加fit0。係数・H・w・学習ID/教師/特徴SHA・目的/勾配と全頭予測を保存する。

収益の選抜は単勝p>=.2/.3/.4×p*保存価格>=1/1.1/1.2の9条件×対照/候補18、inclusive100円、上限なし。元8th評価器の純計算をarm名だけvenueへ機械的に置換し、数学AST同一を確認して再利用する。Top2/3は同年の固定過年lambdaを両armへ適用。全頭予測/選択の耐久保存後、既存教師をjoinする。既読歴史/確定価格代理のままで、購入可能価格や未参照検証には昇格させない。

評価・主/後期・18条件会計・開催日40,000draw・seed20261107・134family（絶対108、品質差8、ROI増分18）・ゼロ分母null・0購入日の分母・品質/収益gateは8thと同一。品質は勝馬NLL差の補正上限<0、win logloss/Brier点差<=0、ECE悪化<=.002。収益は同じ候補条件が主2024〜26と後期2025〜26の両方で300点以上・50購入日以上・的中20%以上・レース被覆10%以上・ROI>1かつ補正下限>1、同閾値の候補−対照ROI差補正下限>0を全て要求する。条件・縮小・venue群・年を結果から再選択しない。

既読歴史であるため、仮に探索gateを通ってもcan_adopt/eligible_for_formal_verdict/goal_achieved=false。独立側は新fitなしで保存係数・勾配・全頭・18選抜/会計/CI/gateを別式再現。固定runtime、入力/source/test SHAを実行前に束縛し、初回失敗を保存、独立診断後の有限1retryまで。本番/DB変更・購入0。

この文書作成時点で新特徴・fit・成績評価0。独立計画review後にsourceを作り、source確認と限定テストが通った一回だけ実行する。

# 同じV84入力で学習器を変えるCatBoost固定レシピと固定50%混合

2026年11月7日。新規研究source/docs/artifactsのみ。本番・DB・旧成果物・既存venv/lockを変更しない。

## 選定と独立意見

直近の月齢2列はNLL点改善でも主CIが0を跨ぎ、V84比の長期主ROI117.55→111.62%、損益−209470円で継続条件を満たさなかった。条件速度・相手次走・実3走・騎手馬・距離応答・相手基準時計・四半期更新でも同時改善を確認できていない。追加特徴を積み上げず、異なる木構造を持つ学習器を試す。

CatBoostはaccuracy-improvement-review-20260913とmodel-accuracy-roi-redesign-proposalに提案だけがあり、source/実験結果を検索しても実施を確認できなかった。LambdaRankは039でNLL悪化、extra_trees等のLightGBM異質枝は20261105に検証済み。市場校正や既存stage重みの再探索より優先する。rootと独立担当は全期間24本と直近2年6本を比較し、同じ24855レースを保つ24本を選んだ。

CatBoostのhas_timeだけで同日ラベルを除く保証はない。公式仕様を確認し、今回の全11カテゴリ（既存年次辞書のcardinality最大10）をone-hotで処理し、ターゲット統計CTRを無効化するPlain/SymmetricTreeの固定構成を選ぶ。ordered CTRの検証とは呼ばない。内部欠損処理・木・正則化・量子化等も変わるレシピ全体の比較であり、木構造だけの純粋な因果効果ではない。

一次資料: https://catboost.ai/docs/en/references/training-parameters/common 、https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_get_all_params 、https://pypi.org/project/catboost/1.2.10/ 。仕様は機構の根拠で、本データでの改善を保証しない。

## 原料・前処理・時点

元track-variant-20261104の3frameをbyte copyする。prepared918187行/64701race、実2007-01-06..2026-06-21（設定上限6/26と区別）、評価2019..2026は343883行/24855race/807日。判断時389race5254行15日（8/15..10/4）、nearpost21race265行1日（10/31）。旧全列・行順・dtype・float bits・教師・価格・STARTED集合を保持する。新特徴0、月齢・四半期・不通過特徴の併用0。

入力は元V84のNUM73+CAT11。数値は元designと同じfloat32、NaNを保持。各年yは同じ元行順の2007..y−1で学習し、辞書もその学習行だけから作る。catは同じ既存辞書のコードkを文字列C{k}、欠損/未知は同じMへ変換する（追加情報を増やさない）。全カテゴリのtrain辞書size+1≤255をguard。one_hot_max_size=255により対象カテゴリは全てone-hot、target-free。元行順を変えず、has_time=Trueを同日境界証明とは呼ばない。

元143 OOF重みとinformative complete-race規則・正規化・利用不可neutral1を保持する。2019..2026各年のtrain KEY/辞書/数値float32/重みvectorbytesが旧V84と一致することを準備と独立監査で証明する。2018 AAの重みは全neutral1。外側の予測年/判断時教師はfitへ入れない。新しいフィルタやTop2/3教師availabilityによる学習行選別をしない。

## 固定レシピ・runtime

CatBoost1.2.10をartifacts/catboost-runtime-20261107/siteにno-depsで隔離導入し、既存numpy2.5.0/pandas3.0.3/scipy1.18.0を再利用した。headless学習/推論を使用し、描画用optional依存は導入しない。基の全distribution inventoryが不変であることを確認済み。CB native SHA5b0fffd2f3fd9aa3f9bfbf3b1c7e28bd067c475dd8247adce5cfdc50be60b6ec、旧LGB4.6.0 native SHA50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92を固定。隔離siteのsource/metadata/native全SHAとinstaller閉ログを保存する。

iterations300、learning_rate.05、depth6、l2_leaf_reg10、loss_function/eval_metric Logloss、grow_policy SymmetricTree、boosting_type Plain、bootstrap_type Bernoulli、subsample.8、rsm.8、random_strength1、sampling_frequency PerTreeLevel、sampling_unit Object、one_hot_max_size255、has_timeTrue、border_count254、nan_mode Min、leaf_estimation_method Newton、leaf_estimation_iterations10、score_function Cosine、boost_from_averageFalse、thread_count1、task_type CPU、use_best_modelFalse、allow_writing_filesFalse、verboseFalse。seed1/2/3。検証set/early stopping/od/HPO/結果によるround調整は使わない。requestedとget_all_paramsのresolved値を保存する。min_data_in_leaf等の無効なパラメータを渡さない。

## 3条件と有限27fit

ARMS=(baseline,catboost,hybrid)。baseline=旧年次V84×3seed、catboost=同84列の新CB×3seed、hybrid=両系列の固定50%混合。両系列のraw marginへexpitを適用したpを各3seed平均し、hybridは厳密に.5*(mean3(CB p)+mean3(V p))を計算してから全fieldで和1にする。baseline/catboostも各mean3(p)の後に和1。正規化後混合や混合比の学習をしない。

2比較 catboost_minus_baseline / hybrid_minus_baseline を事前登録する。旧77との比較は今回設けない。単独が勝たなくても混合が改善する可能性があるため各候補を別々に評価し、二つを同時通過するANDは要求しない。両方が事前固定した代替候補であり、事後に混合比を選択しない。

新CB主学習2019..2026×seed1/2/3=24、smoke2026seed1×3round=1、repeat-AA2018seed1×300round=2、計27CBbooster/calibrator0。旧V24本体は再利用、LGB新fit0。smokeは構造のみで採点しない。AAは2007..2017学習/2018予測（主2019..26の外）、同じ2回のCBモデルの予測payload {oblivious_trees,features_info,scale_and_bias}と全2018 raw/pのbit一致を要求する。model UUID/時刻等のmetadata bytes一致を要求せず、V84本体の再現とも呼ばない。

各本体model.cbm/model.json・feature_spec・receipt・train/target KEY/辞書/重みSHA・resolved params・全頭raw/pを保存。再ロードraw/p bit一致、native Probabilityとの誤差≤1e-14を確認し、実適用pは常にexpit(raw)へ統一する。model.jsonのfeatures_info.ctrsは空/不存在、実split typeはFloatFeature/OneHotFeatureのみ（metadataにctrという文字があることだけで失敗にしない）。実tree_count300（smoke3）を確認する。

主独立監査は旧V24+CB24=48native本体、保存raw48本体。replayは2系列×3seed×2cohort=12native推論で、hybridは算術合成。各系列の12seed raw/pと3arm全頭予測を保存。AA2/smoke1は主48監査と別計上する。

## 精度・会計・判定

これまでと同じwinner NLL主、win binaryLL/Brier/ECE、同勝率からHarvilleλ=(1,1)由来Top2/3 LL/Brierは診断。専用head/校正を学習しない。長期主budget1000（strictEV>1.2、最大10頭、EV降順/馬番/ID同点順、100円単位均等floor、残金現金）、副flat100。判断時主flat100/副budget1000、公式払戻とy_winを使いplaceholder wonを使わない。長期は確定側価格proxy精算で発走前の実行利益ではない。3cohort×3arm×2policy=18購入条件・36race/day台帳、年度・上位払戻感度・購入入替を保存する。

paired開催日bootstrap4000/seed20261107、NLL2比較97.5%CI、ROI/共通1race損益差は2比較×2policy98.75%CI。無購入race/dayを保持し比率を反復ごとに再計算、0投資反復あればROI CI null、単日CI UNKNOWN。保存seed条件付きの標本変動で再学習分散・全研究探索を解消しない。既読開発期間でuntouched holdoutではない。

候補ごとに精度支持=NLL点差<0/CI上端<0+ECE差≤+.001+Top2/3 LL差≤+.0005、長期ROI支持=主ROI差と共通race損益差の両CI下端>0。次段階資格は長期NLL点負/品質guard/主ROI損益点正、判断時NLL非正/主損益非負/候補購入あり、独立PASSのAND。各候補の資格・支持を保存し、全体は事前固定のeligible_any/support_anyを表示（他候補の不通過で通過候補を消さない）。点推定資格と統計的支持を分ける。有限24本screenを完遂して停止、現行6混合へ自動延長0。本番採用不可can_adopt=false/eligible_for_verdict=false/untouched_holdout=false。

## 実行証跡

source scripts/roi_explore/catboost_family_20261107/、QA source scripts/roi_explore/catboost_family_independent_20261107/、OUT artifacts/catboost-family-20261107/、QA artifacts/catboost-family-independent-20261107/。準備前と主24本前に入力/source/計画/runtimeをSHA固定。units/smoke/repeat-AA/独立preflight PASS後に主学習freeze。独立に入力bytes・全年辞書/重み・CB前処理/unknown・noCTR・AApayload・全48本体/12replay/3arm算術・全指標/CI/会計/固定判定を照合する。

root統括で全agent合計max2heavy、各native/BLAS/NUMEXPR1thread。失敗source/log/outputを保存し、独立診断後の限定retry1のみ。unit sourceはexplicit numerical coreと対象testsだけ、補助report/completeをglobへ巻き込まない。prepare-sourceと最終frozen-sourceを分け、自己hashと開いたlogの自己束縛を避ける。閉ログ・全source copies・最終manifestを保存。最終報告docs/research/catboost-family-20261107.md。

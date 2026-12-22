# 同じV84入力によるCatBoostと固定50%混合の検証

2026年11月7日。既存V84の特徴量・対象レースを保ち、CatBoost単独と既存V84との固定50%混合を、事前固定した二つの代替候補として検証した。

## 結論

CB−V84: 勝者NLL差 0.004153、長期主回収率差 -82.63pt、長期損益差 -4,064,790円、判断時損益差 +3,260円。精度支持=False、長期ROI支持=False、点推定の次段階候補資格=False。

固定混合−V84: 勝者NLL差 0.000067、長期主回収率差 -87.03pt、長期損益差 -1,784,830円、判断時損益差 +4,320円。精度支持=False、長期ROI支持=False、点推定の次段階候補資格=False。

全体のeligible_any=False、support_any=False。各候補を独立に判定し、他方の不通過で通過候補を消すANDは要求しない。本番採用不可、現行6混合への自動延長0本。

## 選定と検証した介入

直近の追加特徴群・四半期更新・月齢2列では、同じV84に対する精度と回収率の共同改善を確認できなかった。CatBoostは過去の改善提案にあったが実験結果が見当たらず、市場校正や既存stage重みの再探索より優先した。LambdaRankやLightGBMのextra_trees等の既往実験とも分ける。全期間24本と直近2年6本を独立に比較し、同じ24855レースを保つ24本を選んだ。

baseline=保存年次V84の3seed、catboost=同じ84列を使う新CatBoostの3seed、hybrid=両系列の固定50%混合。旧77対照は今回設けない。新特徴0、月齢・四半期・不通過特徴の併用0。

両系列のraw marginへexpitを適用し、それぞれ3seedのpを平均する。hybridは厳密に0.5×(mean3(CB p)+mean3(V p))を作り、その後全STARTED field内で和1にする。baseline/CBも3seed平均の後に和1。正規化後混合や混合比の学習は行わない。単独と固定混合を事後選択した混合比として扱わない。

## 同じ材料と学習時点

原Vの3frameをbyte copyし、旧全列・行順・dtype・float bits・教師・価格・STARTED集合を保持した。prepared918187行/64701レース、実日付2007-01-06〜2026-06-21（設定上限6/26と区別）。長期採点は2019〜2026の343883頭/24855レース/807日、判断時389レース/5254頭/15日（8/15〜10/4）、直前21レース/265頭/1日（10/31）。

入力はNUM73＋CAT11の元V84。数値は元designと同じfloat32でNaNを保持する。各年yの学習は2007〜y−1、元行順と既存年次辞書を使う。カテゴリの辞書コードkは文字列C{k}、未知/欠損は共通Mに変換し、追加情報を増やさない。全カテゴリのtrain辞書size+1≤255をguardする。

元143 OOF重みとinformative complete-race規則・正規化・利用不可neutral1を維持。各8年のtrain KEY・辞書・数値float32・重みvector bytesと旧V84の一致を準備・独立監査で確認する。Top2/3教師availability等による新しい学習行選別はしない。外側の予測年や判断時教師はfitへ入れない。

後から保存した原料の学習時点を保守的に再構築したもので、当時の全入力の捕捉時刻まで認証しない。旧Vのclock・教師・ID・metadata・クラス混合の留保を継承する。保存判断時価格O_Jは保持するが、静的条件の同時刻捕捉までは保証しない。既読開発期間で未使用holdoutではない。

## 固定レシピと隔離runtime

CatBoost1.2.10をartifacts/catboost-runtime-20261107/siteへno-depsで隔離導入し、既存numpy2.5.0/pandas3.0.3/scipy1.18.0を再利用した。基の全distribution inventory不変、既存venv/lock変更0。headless学習・推論で描画用optional依存を導入しない。隔離siteのsource/metadata/native全SHAとinstaller閉ログを保存する。

iterations300、learning_rate0.05、depth6、l2_leaf_reg10、Logloss、Plain/SymmetricTree、Bernoulli/subsample0.8、rsm0.8、random_strength1、PerTreeLevel/Object、one_hot_max_size255、has_time=True、border_count254、nan_mode=Min、Newton10、score_function=Cosine、boost_from_average=False、CPU/thread1を固定。検証set・early stopping・od・HPO・結果によるround調整なし。requestedとget_all_paramsのresolved値を保存した。

全11カテゴリはone-hotで処理し、model.jsonのfeatures_info.ctrsが空/不存在、実splitがFloatFeature/OneHotFeatureだけであることを検証する。ordered CTRの実験とは呼ばない。has_timeだけで同日ラベルを除外する保証はなく、今回のカテゴリ処理はtarget-freeである。内部欠損処理・木・正則化・量子化も変わる固定レシピ全体の比較で、木構造だけの純粋な因果効果とは分離しない。

仕様の一次資料: [共通学習パラメータ](https://catboost.ai/docs/en/references/training-parameters/common)、[resolved parameters](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_get_all_params)、[CatBoost1.2.10](https://pypi.org/project/catboost/1.2.10/)。機構の根拠であり、本データでの改善を保証する資料ではない。

## 長期精度

| 指標（小さい方がよい） | 年次V84 | CatBoost84 | 固定50%混合 |
| --- | --- | --- | --- |
| 勝者NLL | 1.926405 | 1.930558 | 1.926472 |
| 勝率ECE | 0.001322 | 0.001390 | 0.001357 |
| 勝率binary logloss | 0.202943 | 0.203285 | 0.202951 |
| 勝率Brier | 0.057272 | 0.057333 | 0.057275 |
| Top2 logloss | 0.320607 | 0.320725 | 0.320287 |
| Top3 logloss | 0.408697 | 0.407746 | 0.407566 |
| Top2 Brier | 0.098702 | 0.098738 | 0.098632 |
| Top3 Brier | 0.130708 | 0.130531 | 0.130463 |

Top2/3は同勝率からHarville λ=(1,1)で導いた診断で、専用head/校正を学習していない。complete教師・非勝者同着の旧留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 年次V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | CatBoost84 | 7995 | 16 | 5,154,300円 | 1,799,840円 | -3,354,460円 | 34.92% | 3,476,960円 |
| budget1000 | 固定50%混合 | 1935 | 39 | 1,546,500円 | 472,000円 | -1,074,500円 | 30.52% | 1,074,500円 |
| flat100 | 年次V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | CatBoost84 | 8004 | 16 | 800,400円 | 253,790円 | -546,610円 | 31.71% | 546,610円 |
| flat100 | 固定50%混合 | 1938 | 39 | 193,800円 | 65,620円 | -128,180円 | 33.86% | 128,180円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| CB−V84 | 0.004153 | [+0.002325, +0.006060] | -82.63 | [-124.33, -32.92]pt | -4,064,790円 | [-242.41, -61.90]円/race |
| 固定混合−V84 | 0.000067 | [-0.000857, +0.001048] | -87.03 | [-115.72, -59.84]pt | -1,784,830円 | [-114.75, -32.37]円/race |

strict EV>1.2。長期主budget1000はEV降順/馬番/IDの順で最大10頭、100円単位均等floor、残金現金。副flat100は全該当100円。長期は100×確定側保存odds×y_winのproxy精算で、発走前の実行利益ではない。DDは保存日/race ID順。結果を見て副方策を主へ変更しない。

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| CB−V84 | 0.004153 | [+0.002325, +0.006060] | -83.09 | [-119.14, -44.08]pt | -618,020円 | [-34.01, -13.34]円/race |
| 固定混合−V84 | 0.000067 | [-0.000857, +0.001048] | -80.94 | [-108.20, -56.01]pt | -199,590円 | [-13.07, -3.66]円/race |

## 年別結果

| 年 | NLL CB−V | NLL混合−V | ROI V | ROI CB | ROI混合 |
| --- | --- | --- | --- | --- | --- |
| 2019 | 0.008140 | 0.001876 | 141.67% | 3.27% | 34.68% |
| 2020 | 0.002531 | -0.001027 | 62.98% | 25.50% | 21.57% |
| 2021 | 0.006296 | 0.001118 | 146.45% | 120.96% | 72.24% |
| 2022 | 0.004112 | 0.000077 | 109.27% | 80.66% | 30.31% |
| 2023 | 0.003504 | -0.000249 | 107.35% | 0.23% | 32.12% |
| 2024 | 0.003072 | -0.000054 | 105.82% | 13.82% | 10.61% |
| 2025 | 0.002314 | -0.000828 | 153.83% | 0.00% | 27.05% |
| 2026 | 0.002294 | -0.000855 | 159.51% | 117.17% | 0.00% |

## 判断時389レース

| 指標（小さい方がよい） | 年次V84 | CatBoost84 | 固定50%混合 |
| --- | --- | --- | --- |
| 勝者NLL | 2.015678 | 2.002388 | 2.007718 |
| 勝率ECE | 0.010237 | 0.011046 | 0.010160 |
| 勝率binary logloss | 0.215726 | 0.214680 | 0.215090 |
| 勝率Brier | 0.060159 | 0.060006 | 0.060060 |
| Top2 logloss | 0.345624 | 0.343703 | 0.344358 |
| Top3 logloss | 0.443823 | 0.441023 | 0.441961 |
| Top2 Brier | 0.105597 | 0.105135 | 0.105288 |
| Top3 Brier | 0.142118 | 0.141278 | 0.141552 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 年次V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | CatBoost84 | 13 | 0 | 1,300円 | 0円 | -1,300円 | 0.00% | 1,300円 |
| flat100 | 固定50%混合 | 10 | 1 | 1,000円 | 760円 | -240円 | 76.00% | 700円 |
| budget1000 | 年次V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | CatBoost84 | 13 | 0 | 11,000円 | 0円 | -11,000円 | 0.00% | 11,000円 |
| budget1000 | 固定50%混合 | 10 | 1 | 9,000円 | 7,600円 | -1,400円 | 84.44% | 6,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| CB−V84 | -0.013290 | [-0.022382, -0.004374] | -38.38 | UNKNOWN | +3,260円 | [-14.48, +20.56]円/race |
| 固定混合−V84 | -0.007961 | [-0.012593, -0.003511] | 37.62 | UNKNOWN | +4,320円 | [-6.39, +19.94]円/race |

保存判断時オッズで選抜し、公式payout_yenとy_winで精算する。placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。

| 購入入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| CB−V84 | 10/0 | 71/2 | 3/0 |
| 固定混合−V84 | 3/0 | 67/1 | 7/1 |

## 直前21レース

| 指標（小さい方がよい） | 年次V84 | CatBoost84 | 固定50%混合 |
| --- | --- | --- | --- |
| 勝者NLL | 1.436173 | 1.486119 | 1.458500 |
| 勝率ECE | 0.032046 | 0.034997 | 0.024692 |
| 勝率binary logloss | 0.173723 | 0.178429 | 0.175856 |
| 勝率Brier | 0.048880 | 0.050084 | 0.049456 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 年次V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | CatBoost84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 固定50%混合 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 年次V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | CatBoost84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 固定50%混合 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| CB−V84 | 0.049946 | UNKNOWN | 0.00 | UNKNOWN | +0円 | UNKNOWN |
| 固定混合−V84 | 0.022327 | UNKNOWN | UNKNOWN | UNKNOWN | +100円 | UNKNOWN |

1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。

## 不確実性と固定判定

paired開催日bootstrap4000/seed20261107。NLL2比較97.5%CI、ROI/共通1レース損益差は2比較×2方策98.75%CI。無購入レース/日を共通母数に保持し、各反復で比率を再計算する。0投資反復があればROI CI=null、単日はCI UNKNOWN。保存seed条件付きの標本変動で、再学習分散や研究全体の多重探索は解消しない。

| 候補 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| CB−V84 | 支持なし | 支持なし | 支持なし | 不通過 |
| 固定混合−V84 | 支持なし | 支持なし | 支持なし | 不通過 |

CB−V84の不通過条件: long_nll_negative, long_primary_roi_positive, long_primary_profit_positive。

固定混合−V84の不通過条件: long_nll_negative, long_primary_roi_positive, long_primary_profit_positive。

最大5払戻をゼロにした感度診断（選択条件へ使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 年次V84 | +218,930円 |
| budget1000 | CatBoost84 | -5,009,160円 |
| budget1000 | 固定50%混合 | -1,223,800円 |
| flat100 | 年次V84 | +12,720円 |
| flat100 | CatBoost84 | -738,750円 |
| flat100 | 固定50%混合 | -146,100円 |

候補ごとの精度支持はNLL点差<0/CI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通レース利益差の両CI下端>0。次段階は長期NLL点負/品質guard/主ROI損益点正、判断時NLL非正/主損益非負/候補購入あり、独立PASSのAND。二つの候補間にはANDを要求せず、eligible_any/support_anyを表示する。点推定資格と統計的支持を分ける。

## 保存と再現性

新CatBoost主24＋smoke1×3round＋repeat-AA2×300round＝計27CB fit、新LightGBM fit0/calibrator0。作者unit 48件とRuff、独立synthetic/preflight/fullがPASS。成否・失敗があった場合のsource/閉ログ/独立診断・限定retryを証跡に保存する。

作者unit初回はmaterials9件PASS、runner39件中36件PASS/3件失敗だった。paired_policyの共通会計に旧条件名records[control]が残り、今回のbaseline名で参照できなかったのが原因。失敗source・閉ログ・初回結果を変更せず保存し、独立診断後にbaselineへ1行修正した。全core7のSHAが変わるため両groupを一度だけ限定再実行し、9＋39＝48件PASS。準備・実データ採点・fitの前の修正で、結果による条件調整ではない。

補助report/completeのRuff初回には未使用summary1件があり、別に旧sourceと閉じたtool出力を保存。rootの独立診断後、入力summaryのPASS/bytecopyを報告前に確認するguardへ使い、限定retryでRuff PASS。数値coreのunit失敗とは別の補助source検査である。

主24本の学習と長期採点はPASSしたが、判断時replayの初回は再ロードしたget_all_paramsと学習時resolved辞書の厳密比較で停止した。全24モデルのrequested paramsは固定recipeとexact一致し、相違はbayesian_matrix_reg/learning_rate/rsm/subsampleの4項目に限られた。全96差分がloaded==float(format(saved,'.10g'))かつfloat32 bits一致であることを独立診断した。任意の許容幅へ緩める修正ではない。

凍結した作者7core・独立QA7core・主計画・主protocol・モデル・入力・混合・指標・判定は変更しない。別の補助adapterはキー集合と他値のexact一致を保ち、4項目だけに10桁表示とのexact一致とfloat32 bits一致の両条件を認める。specとreceiptのtraining resolved辞書、requested paramsは従来どおりexact一致。

さらに主24/smoke1/AA2の全27CB本体を再ロードしてJSONへ再出力し、元JSONの予測payload {oblivious_trees,features_info,scale_and_bias}との完全一致を確認する。保存直後の全頭raw/p再ロードbit一致に、この独立したpayload証明を追加した。再学習や予測規則の変更は0。

初回の失敗source・閉ログ・診断・部分的なbaseline cache3件を保存し、退避前後SHAを記録した。補助source/tests/追補計画/主protocolとモデルSHAを別compatibility protocolへ固定した後、補助adapterを通す唯一の限定replay再実行を行う。独立fullは別実装の厳密な表現検査と全27payload照合を通し、残りの凍結済み数値監査関数を実行する。今回の失敗を含めて保存し、すべて初回成功だったとは報告しない。

repeat-AAは主採点の外の2018年、2007〜2017学習/seed1を同じ条件で2回実行する。予測payload {oblivious_trees,features_info,scale_and_bias}と全2018 raw/pのbit一致を要求し、UUID/時刻等のmetadata bytes一致は要求しない。CBの再現性検証で、旧V84のneutral-AAではない。

各モデルmodel.cbm/model.json/feature_spec/receipt/train・target KEY/辞書/重みSHA/requested・resolved params/全頭raw・pを保存。実tree_count300（smoke3）、再ロードraw/p bit一致、native Probabilityとexpit(raw)の誤差≤1e-14を照合し、実適用pはexpit(raw)へ統一する。

独立full PASS: 旧V24＋CB24の計48native本体と保存raw48本体を再推論。replayは2系列×3seed×2集合の12組のモデル×集合評価で、hybridは算術合成。12個のseed raw/p保存と3条件全頭予測、18会計/36race・day台帳、全指標/年度/CI/固定判定を照合する。AA2/smoke1は主48監査と別計上。

成功したreplayは12組のモデル×集合評価（旧V6組＋CB6組）。初回停止前のbaseline3組を含めると作者replayは15組の評価である。CB各評価はRawFormulaValとProbabilityの2回のpredict API呼出しを含むため、低水準のpredict呼出しは成功時18回、初回失敗分も含め21回（主学習中の確認や独立QAを除く）と区別する。初回3cacheと再実行のbaseline3cacheはparquet bytesおよびraw/p bitsが一致することを、追加native推論0の保存比較で確認した。CB fitは27本のまま増えていない。

独立QA補助sourceでoptional signed-zero検査の草案作成がcompatibility freezeと競合したため、実データのQA準備・full実行前に、凍結済みの12ケース版とexact同じbytesへ復元した。13ケース版は純粋selftestのみ実行した未使用草案としてsource/logを別保存し、実際のQA推論へ適用していない。source-restorationのSHA・復元時点・新fit/実予測0を証跡に残す。

作者core7と対象testsをunit sourceに明示し、補助report/completeをglobへ巻き込まない。prepare-sourceと最終frozen-sourceを分け、runtime/siteを含む全source・閉ログ・最終manifestを保存。本番/DB/旧source・成果物・既存venv/lockを変更しない。can_adopt=false/eligible_for_verdict=false/untouched_holdout=false、有限24本screenで停止する。

## 証跡

- [docs/plan/catboost-family-20261107.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/catboost-family-20261107.md)
- [docs/plan/catboost-family-compatibility-20261107.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/catboost-family-compatibility-20261107.md)
- [artifacts/catboost-runtime-20261107/runtime.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-runtime-20261107/runtime.json)
- [artifacts/catboost-family-20261107/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/protocol.json)
- [artifacts/catboost-family-20261107/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/input-summary.json)
- [artifacts/catboost-family-20261107/annual-reuse-proof.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/annual-reuse-proof.json)
- [artifacts/catboost-family-20261107/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/fit-complete.json)
- [artifacts/catboost-family-20261107/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/report.json)
- [artifacts/catboost-family-20261107/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/replay-report.json)
- [artifacts/catboost-family-20261107/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/decision.json)
- [artifacts/catboost-family-independent-20261107/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-independent-20261107/preflight/result.json)
- [artifacts/catboost-family-independent-20261107/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-independent-20261107/full/result.json)
- [artifacts/catboost-family-20261107/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/completion-validation.json)
- [artifacts/catboost-family-20261107/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/catboost-family-20261107/completion-output-sha256.json)

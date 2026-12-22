# 学習行の騎手・調教師TEを過去日だけに揃える検証

2026年11月4日。固定1候補を全7年×3seedで実検証した。**追加継続条件は不通過。**

主勝者NLLは2.03280524→2.03237272（差-0.00043252）。主151回収率は103.40%→102.32%、利益差-8,520円。

## 比較した変更

現行TEは自分のrace foldを除く他foldのラベルを使い、その学習行より後日の成績も含む。outer/innerの検証日自体はfit範囲外なので、旧外側評価が検証ラベルを直接見たという意味ではない。今回測るのは、学習行と予測時の情報条件の不一致を減らす効果である。

候補はjockey_id/trainer_idの学習行を暦日strict prefixへ変更した。過去全体勝率prior、過去category勝数w/件数nからTE=(w+10×prior)/(n+10)。履歴がない最初の日のみ固定prior=1/16。初期定数を推定値や最適値とは呼ばない。同日全会場を除外し、当日の全行をencodeしてから更新する。NaN/未見IDはprefix priorそのものへfallbackし、NaN固有のcategory統計は持たない。

global priorには欠測IDを含む全model-fit STARTED行を用い、category統計だけ欠測IDを除外する。callerから渡される全fit平均priorは学習行の候補TEに使わない。予測用のfinal encoderは元のfit_target_encoderで全model-fit過去行から作る。同じfit行なら旧controlのmapping/priorと一致し、全予測日がfit末日より後であることを確認した。

研究process内だけでpredictor.oof_target_encodeを差し替え、finallyで元bindingへ戻す。既存sourceやDBは変更していない。変更はouterと校正inner7本の全てに適用した。

## 固定した学習と現行構成への差替え

2020〜2026年×seed42/43/44の21outerを新規学習。各outerに内部7本を含め計168booster、各900round。全125列・PL Top3・2007〜前年末・元ラベル/行順/カテゴリ辞書・馬体重mask .5/seed20260810・colsample1.0・native4.6.0・1threadを固定した。旧control保存metadataの実paramsは1.0であり、別候補126の.7を移送していない。テン3F入力は自然欠損のままで、過去の欠損学習/BT/速度特徴は合成しない。

新rawに対し元の日付単位8分割・full入力による過去OOF isotonicを21器再fitした。前回不採用のpreweight専用校正器は合成しない。新モデル/校正器はfull/preweight双方で使うため、fullは今回A/Aではない。preweightでは当日weight/weight_diff/carried_weight_ratioのみmaskし、prev_weightを保持する。

原joint3本を候補3本へ差し替え、anchor138の130保存cache3本と各1/6で混合した。anchor本体を今回再推論したわけではない。補正β/γ・132年度/同regimeの過去年λ・131表示eps0・151市場混合係数は双方固定。候補自身のcentered_logpで補正し、係数/λは再推定しない。従って固定係数を移送した差替え増分であり、TE変更の最適性能の上限ではない。

## 予測精度

| 条件 | NLL適格race | 元NLL | 候補NLL | NLL差 | 98.75%CI | Top2 LL差 | Top3 LL差 | win ECE差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| preweight/primary | 19543 | 2.032805 | 2.032373 | -0.000433 | [-0.001161, +0.000272] | -0.000050 | -0.000042 | -0.000075 |
| preweight/all | 22990 | 2.040479 | 2.040159 | -0.000320 | [-0.001007, +0.000343] | -0.000048 | -0.000057 | -0.000090 |
| full/primary | 19543 | 2.031135 | 2.030834 | -0.000301 | [-0.001028, +0.000409] | -0.000050 | -0.000046 | 0.000022 |
| full/all | 22990 | 2.039080 | 2.038806 | -0.000274 | [-0.000941, +0.000399] | -0.000058 | -0.000062 | 0.000017 |

primaryは2021〜2026-08-23。2020は表示λ初期化年として事前に主から除き、allとして全7年も報告した。主全19,574race/268,368頭、NLL適格19,543race/606開催日、品質完備19,573race/268,352頭。同じ6メンバー混合の1予測を比較し、seed数を独立race数にしない。

品質の二値指標は同着を含む元の完備STARTEDラベルを維持し、勝者NLLだけ単独勝者に限定する。Top2/3は同じλから作る派生head。非勝者同着を含み得る元rank≤kラベルとtie-free確率和kの参考診断であり、教師や除外は今回変更していない。win ECEはequal-mass10、loglossはclip1e-15。

### 年別preweight

| 年 | NLL差 | 98.75%CI | Top2 LL差 | Top3 LL差 | ECE差 |
| --- | --- | --- | --- | --- | --- |
| 2020 | 0.000318 | [-0.001584, +0.002125] | -0.000036 | -0.000146 | -0.000803 |
| 2021 | -0.001932 | [-0.003803, -0.000095] | -0.000063 | -0.000139 | 0.000074 |
| 2022 | -0.000109 | [-0.001587, +0.001347] | 0.000000 | 0.000064 | -0.000428 |
| 2023 | 0.000037 | [-0.001734, +0.001765] | -0.000115 | -0.000088 | -0.000046 |
| 2024 | -0.000083 | [-0.001562, +0.001259] | -0.000023 | 0.000013 | 0.000310 |
| 2025 | -0.000396 | [-0.002024, +0.001155] | -0.000079 | -0.000060 | -0.000094 |
| 2026 | 0.000045 | [-0.002113, +0.002312] | -0.000005 | -0.000034 | -0.000457 |

## 主の市場混合151購入

| 条件 | race | 元買目/的中 | 候補買目/的中 | 元回収率 | 候補回収率 | 元利益円 | 候補利益円 | ROI差CI・pt | 共通race利益差CI・円 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| preweight/ev1_flat100cap10 | 14893 | 7809/560 | 7780/552 | 103.40% | 102.32% | +26,570 | +18,050 | [-3.59, +1.00] | [-1.891, +0.520] |
| preweight/ev1_2_flat100cap10 | 14893 | 576/31 | 577/31 | 128.89% | 126.64% | +16,640 | +15,370 | [-21.51, +11.50] | [-0.852, +0.471] |
| full/ev1_flat100cap10 | 14893 | 7796/560 | 7768/558 | 103.46% | 102.96% | +26,950 | +23,010 | [-2.22, +0.74] | [-1.164, +0.381] |
| full/ev1_2_flat100cap10 | 14893 | 580/33 | 578/30 | 133.40% | 123.67% | +19,370 | +13,680 | [-29.39, +0.88] | [-1.138, +0.027] |

2022〜2026-06-21、14,893race/205,786頭/482日。主はpreweight・EV>1.0、各100円・EV順最大10頭・上限1000円、余りは現金。EV>1.2/fullは固定感度で、結果後に主へ昇格しない。元unweighted MEV15・市場q・原過去年係数を双方固定し、能力pだけ変更した。保存価格による払戻proxyで、発走前の実収益とは呼ばない。

主戦略の買い目は追加63点（4的中）、除外92点（12的中）。払戻差-11,420円、投資差-2,900円から、利益差-8,520円となった。

## 判断時オッズの151購入

| 条件 | race | 元買目/的中 | 候補買目/的中 | 元回収率 | 候補回収率 | 元利益円 | 候補利益円 | ROI差CI・pt | 共通race利益差CI・円 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| preweight/ev1_flat100cap10 | 131 | 98/4 | 98/4 | 32.14% | 32.14% | -6,650 | -6,650 | [-1.82, +0.45] | [-2.239, +2.290] |
| preweight/ev1_2_flat100cap10 | 131 | 5/0 | 5/0 | 0.00% | 0.00% | -500 | -500 | UNKNOWN | [+0.000, +0.000] |
| full/ev1_flat100cap10 | 131 | 98/4 | 99/4 | 32.14% | 31.82% | -6,650 | -6,750 | [-3.53, +0.40] | [-4.478, +2.290] |
| full/ev1_2_flat100cap10 | 131 | 5/0 | 5/0 | 0.00% | 0.00% | -500 | -500 | UNKNOWN | [+0.000, +0.000] |

同じsnapshot内の131race/1,761頭/4日（2026-08-15〜08-23）へ限定。qはO_J逆数の全頭正規化、p_mevは元unweighted mev-ens15-v1の15本をO_J版77入力へ適用したraw確率平均のpostmean clipで、全頭正規化しない。保存current_ens15とのparityと15本の2025末cutoff/schema/300roundを確認し、2026市場混合係数を固定して公式払戻で精算した。

## 能力pから直接購入する参考診断

長期保存価格：

| 条件 | race | 元買目/的中 | 候補買目/的中 | 元回収率 | 候補回収率 | 元利益円 | 候補利益円 | ROI差CI・pt | 共通race利益差CI・円 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| preweight/budget1000 | 18213 | 78901/1951 | 79006/1974 | 76.65% | 76.32% | -3,558,780 | -3,612,700 | [-2.18, +1.59] | [-18.458, +13.173] |
| preweight/flat100 | 18213 | 79068/1960 | 79183/1983 | 73.92% | 74.12% | -2,061,790 | -2,049,390 | [-0.96, +1.33] | [-4.328, +5.625] |
| full/budget1000 | 18213 | 78026/1979 | 78117/1971 | 77.95% | 78.41% | -3,365,830 | -3,297,380 | [-2.03, +3.59] | [-17.217, +29.993] |
| full/flat100 | 18213 | 78186/1982 | 78275/1974 | 75.18% | 75.01% | -1,940,860 | -1,956,170 | [-1.48, +1.27] | [-6.582, +5.388] |

判断時オッズ＋公式払戻：

| 条件 | race | 元買目/的中 | 候補買目/的中 | 元回収率 | 候補回収率 | 元利益円 | 候補利益円 | ROI差CI・pt | 共通race利益差CI・円 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| preweight/budget1000 | 131 | 399/17 | 393/14 | 53.04% | 33.73% | -52,640 | -75,280 | [-54.50, +1.70] | [-452.761, +9.398] |
| preweight/flat100 | 131 | 399/17 | 393/14 | 49.90% | 33.38% | -19,990 | -26,180 | [-60.84, +0.81] | [-136.194, +6.767] |
| full/budget1000 | 131 | 392/17 | 390/15 | 54.50% | 46.75% | -49,640 | -58,100 | [-15.32, +1.93] | [-127.917, +20.219] |
| full/flat100 | 131 | 392/17 | 390/15 | 50.79% | 45.62% | -19,290 | -21,210 | [-18.44, +5.72] | [-50.859, +21.679] |

直接購入はEV>1.2のflat100/budget1000を固定。長期は2021〜2026-06-21の18,213race。予測勝率と判断時オッズで選抜し、その後公式payout_yenで精算する。won placeholderを使わない。389全raceや10/31までを測ったという意味ではない。125/138入力は事後snapshotからの再構築で、当時捕捉済み特徴ではない。

## 不確実性と固定判定

paired開催日bootstrap4000・seed20261104・98.75%CI。利益差は共通race当たり、ROI差は各反復の払戻/投資比から計算する。無購入日も含め、片腕0投資の反復が1つでもあればROI CIはnullとし、利益CIは全反復を残す。保存学習結果に条件付きの区間であり、再学習分散や過去全研究の探索多重性を解消しない。

| 判定 | 結果 |
| --- | --- |
| 主NLL＋品質の精度改善支持 | False |
| 主151 ROI/利益の改善支持 | False |
| 両方の改善支持 | False |
| 点推定の追加継続条件 | False |

| 継続条件 | 結果 |
| --- | --- |
| nll_negative | True |
| accuracy_quality_guards | True |
| primary_151_roi_positive | False |
| primary_151_profit_positive | False |
| quote_direct_profit_nonnegative | False |
| quote_direct_nonzero_bets | True |
| fixed_mixture_integrity | True |

精度支持は主NLL差<0かつCI上端<0、Top2/Top3 LL差≤+.0005、win ECE差≤+.001。歴史ROI支持は主ROI差CI下端>0かつ共通race利益差CI下端>0。継続は主NLL点差負・品質guard・主151ROI/利益点差正・判断時直接flat100利益差非負/候補買目あり・固定混合/独立監査PASSのAND。full差0は要求しない。結果後にprior/smoothing/列/年/seed/閾値を変更していない。

## 保存・監査・限界

39単体テストと対象RuffがPASS。日付/未来/同日/NaN/未見/順序、hookの例外時復元、frozen保存モデルの再生、混合の全頭必須metadata、価格だけによる選抜と公式払戻の精算を確認した。

全168新本体・preprocessor・校正器・metadata、各fitのTE prefix監査表、全OOF raw margin/softmax/教師/キー、全outer全頭予測、6混合成分、16購入条件と32race/day会計を保存した。小smoke6boosterとneutral real900round AA1boosterは主168本と別計上する。native marginのbatch後もsoftmaxは元の各race単位演算を維持した。

初回の補助確認はfrozen ServingModelのbooster/calibrator直接代入2箇所で停止した。原source/log/部分成果物を保持し、独立診断後にdataclasses.replaceへ限定修正した。初回smokeの2小booster/1校正器は追加実費。成功smokeは6小booster/3校正器、neutral900は保存済み1本を追加学習0で再検算した。研究全体は177booster/25isotonicで、主168本/21器と区別する。主の比較条件は変更していない。

独立監査helperの候補予測ディレクトリ記載1件を、監査実行・主採点前の静的レビューで訂正した。初版source/固定manifestを保持し、修正後v2を採点前に固定した。式・対象・判定の変更ではない。

最後の証跡検査の初回は、v2のmetadata wrapperをflatなSHA一覧と取り違えて停止した。失敗source/traceを保持し、独立診断後にsources内だけを検査する限定修正を1回行った。保存本体・入力・精度/会計・独立監査の再実行はない。

学習実装と独立した処理で日次prefix/過去prior/finalencoder、保存native本体/OOF曲線/全頭予測、混合/全会計/CI/判定を検証した。既往参照済み開発期間と4日の判断時診断であり、can_adopt=false/eligible_for_verdict=false。本番・旧成果物・DBは変更していない。

- [固定計画](/Users/kuwatawaku/workspace/horseracing/docs/plan/strict-past-te-20261104.md)
- [全依存固定](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/protocol.json)
- [小規模smoke](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/smoke-report.json)
- [旧保存本体への900round A/A](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/neutral-aa-report.json)
- [全21outer/168本体の完了](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/fit-complete.json)
- [全精度・会計・CI](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/score-report.json)
- [最終固定判定](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/decision.json)
- [保存仕様の点検](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/selfcheck-report.json)
- [独立監査](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-independent-20261104/full/result.json)
- [最終検証](/Users/kuwatawaku/workspace/horseracing/artifacts/strict-past-te-20261104/completion-validation.json)

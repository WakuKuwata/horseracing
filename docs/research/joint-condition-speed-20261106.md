# 同じ過去走の距離・馬場・速度を今走条件で集約する検証

2026年11月6日。研究用の固定1候補・3seed×8年の24モデルを検証した。

## 結論

条件88−V84（主）: 勝者NLL差 0.000181、長期主回収率差 -10.43pt、長期損益差 -420,950円、判断時損益差 -500円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=False。

条件88−基準77（副）: 勝者NLL差 -0.000897、長期主回収率差 0.31pt、長期損益差 +14,240円、判断時損益差 +1,370円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=True。

両比較の次段階候補資格=False。精度とROIの共同支持=False。本番採用不可、未使用holdoutではない。追加96本・6メンバー混合への自動拡張は0本。

## 何を優先したか

旧Vと異質混合Uには一部精度改善があったが、6混合・判断時回収率との共同改善は確認されなかった。再び係数や閾値を探す前に、過去走の条件と速度を同じ観測の組として保存する表現を優先した。既存の距離別/馬場別勝率と全体速度の別々の集計にはない情報を使う。次点は相手馬の最初の次走で過去走水準を見直す方法、その次は縮約した騎手×調教師の市場超過成績。今回は第1候補だけを実行した。

同一馬・同surface・対象日の前日以前の補正済み速度zを使う。経過日数（対象日−過去走日）の重みexp(−経過日数/365)、距離重みexp(−0.5×((過去距離−今走距離)/400)^2)、既知going一致1/不一致0.5/unknown中立1。重み付き平均、同surfaceの経過日数で重み付けした平均との差、有効標本数、重み総量の類似度比を追加した。365日はe-fold、定数を結果から選んでいない。履歴なしは平均/差NaN・数/比0、無効targetは全NaN。診断用最終参照日はモデルへ入れない。

4列はsurface filter・recency・条件kernelを合わせたbundleであり、joint interactionだけの因果効果ではない。同じ速度系列・距離別/going別周辺平均でも距離×goingの対応が違うと値が変わる合成例を、学習前に独立検証した。原料747,430観測は削除/再推定せず、元入力の全列・順序・dtype・float bitsを維持した。

## 同じ条件の比較

基準77と旧V84の保存本体各24本を再利用し、新88だけ24本学習。2007開始、各評価年の前年末cutoff、カテゴリ辞書・OOF重みbytes・300round・元params・LightGBM4.6.0 nativeを一致させた。3seedのraw確率を平均した後、レース全頭で和1へ正規化した1ensembleとして評価する。staticという保存schema名は今回は旧V84を意味する。市場特徴を含むbinary screenであり、現行joint/anchor6メンバーの増分とはしない。

| 集合 | 期間 | レース | 頭 | 開催日 |
| --- | --- | --- | --- | --- |
| 長期 | 2019〜2026-06-21 | 24855 | 343883 | 807 |
| 判断時 | 2026-08-15〜10-04 | 389 | 5254 | 15 |
| 直前 | 2026-10-31 | 21 | 265 | 1 |

全準備入力918,187行の平均/差あり699,576行、履歴なし218,611行。判断時は4,279/5,254行に履歴あり。直前は194/265行、goingは全265行unknownなので1,380対応を中立重みとし、一致したとは呼ばない。今走条件は履歴からの事後再構築で、判断時のgoing等がオッズと同時刻に捕捉されたという認証はない。直前入力の元の捕捉欄を変更していない。

## 長期精度

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 条件集約88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.927483 | 1.926405 | 1.926586 |
| 勝率ECE | 0.001283 | 0.001322 | 0.001110 |
| 勝率binary logloss | 0.203045 | 0.202943 | 0.202963 |
| 勝率Brier | 0.057306 | 0.057272 | 0.057284 |
| Top2 logloss | 0.320708 | 0.320607 | 0.320616 |
| Top3 logloss | 0.408689 | 0.408697 | 0.408711 |
| Top2 Brier | 0.098744 | 0.098702 | 0.098718 |
| Top3 Brier | 0.130723 | 0.130708 | 0.130741 |

Top2/3は勝率からHarville λ=(1,1)で導いた診断で、専用headや校正器を学習した結果ではない。元complete-results集合とrank≤kラベルの非勝者同着の留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 基準77 | 4827 | 241 | 4,045,600円 | 4,320,740円 | +275,140円 | 106.80% | 268,040円 |
| budget1000 | 馬場補正V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | 条件集約88 | 4849 | 259 | 4,067,800円 | 4,357,180円 | +289,380円 | 107.11% | 186,120円 |
| flat100 | 基準77 | 4833 | 242 | 483,300円 | 535,420円 | +52,120円 | 110.78% | 25,900円 |
| flat100 | 馬場補正V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | 条件集約88 | 4851 | 259 | 485,100円 | 506,140円 | +21,040円 | 104.34% | 19,790円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 条件88−V84（主） | 0.000181 | [-0.000744, +0.001084] | -10.43 | [-33.08, +13.62]pt | -420,950円 | [-54.13, +22.06]円/race |
| 条件88−基準77（副） | -0.000897 | [-0.002056, +0.000184] | 0.31 | [-24.23, +25.96]pt | +14,240円 | [-39.42, +42.33]円/race |

strict EV>1.2。長期主budget1000はEV順最大10頭に100円単位の均等配分、余りは現金。flat100は全該当100円。長期は保存確定側オッズ×勝者による参考精算であり、発走前の実行利益を示さない。DDは保存日付/race_id順。

## 年度別の結果

| 年 | NLL条件−V | NLL条件−基準 | ROI基準 | ROI V | ROI条件 |
| --- | --- | --- | --- | --- | --- |
| 2019 | 0.001846 | -0.002861 | 118.53% | 141.67% | 91.11% |
| 2020 | -0.000678 | -0.000217 | 90.42% | 62.98% | 108.52% |
| 2021 | 0.000603 | -0.003154 | 123.04% | 146.45% | 128.38% |
| 2022 | -0.002313 | -0.001373 | 95.40% | 109.27% | 128.94% |
| 2023 | 0.000616 | 0.001410 | 103.47% | 107.35% | 110.03% |
| 2024 | -0.000867 | -0.000753 | 85.21% | 105.82% | 115.99% |
| 2025 | 0.002093 | 0.000683 | 120.31% | 153.83% | 58.21% |
| 2026 | 0.000107 | -0.000945 | 126.21% | 159.51% | 99.41% |

## 判断時389レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 条件集約88 |
| --- | --- | --- | --- |
| 勝者NLL | 2.023508 | 2.015678 | 2.014329 |
| 勝率ECE | 0.008889 | 0.010237 | 0.009556 |
| 勝率binary logloss | 0.216444 | 0.215726 | 0.215594 |
| 勝率Brier | 0.060342 | 0.060159 | 0.060128 |
| Top2 logloss | 0.346416 | 0.345624 | 0.345256 |
| Top3 logloss | 0.444845 | 0.443823 | 0.443409 |
| Top2 Brier | 0.105810 | 0.105597 | 0.105489 |
| Top3 Brier | 0.142421 | 0.142118 | 0.142048 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 97 | 3 | 9,700円 | 3,270円 | -6,430円 | 33.71% | 6,770円 |
| flat100 | 馬場補正V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | 条件集約88 | 79 | 2 | 7,900円 | 2,840円 | -5,060円 | 35.95% | 5,800円 |
| budget1000 | 基準77 | 97 | 3 | 81,800円 | 32,700円 | -49,100円 | 39.98% | 53,500円 |
| budget1000 | 馬場補正V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | 条件集約88 | 79 | 2 | 63,900円 | 24,600円 | -39,300円 | 38.50% | 46,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 条件88−V84（主） | -0.001349 | [-0.008469, +0.005817] | -2.43 | [-17.45, +12.72]pt | -500円 | [-5.28, +3.47]円/race |
| 条件88−基準77（副） | -0.009179 | [-0.016153, -0.001643] | 2.24 | [-14.49, +35.65]pt | +1,370円 | [-1.32, +9.12]円/race |

判断時はflat100を主とし、保存判断時オッズで選抜して公式payout_yenで精算した。placeholder wonを使わない。15開催日の少標本である。DDは日付/保存発走時刻/race_id順。

| 判断時購入の入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| 条件88−V84（主） | 32/0 | 27/0 | 47/2 |
| 条件88−基準77（副） | 33/0 | 51/1 | 46/2 |

## 直前21レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 条件集約88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.455039 | 1.436173 | 1.444151 |
| 勝率ECE | 0.032018 | 0.032046 | 0.039432 |
| 勝率binary logloss | 0.175461 | 0.173723 | 0.174588 |
| 勝率Brier | 0.049403 | 0.048880 | 0.049238 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| flat100 | 馬場補正V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 条件集約88 | 2 | 0 | 200円 | 0円 | -200円 | 0.00% | 200円 |
| budget1000 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 馬場補正V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 条件集約88 | 2 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 条件88−V84（主） | 0.007977 | UNKNOWN | 0.00 | UNKNOWN | -100円 | UNKNOWN |
| 条件88−基準77（副） | -0.010888 | UNKNOWN | UNKNOWN | UNKNOWN | -200円 | UNKNOWN |

1開催日の診断。開催日CIはUNKNOWN、Top2/3も元ラベル未取得のためUNKNOWN。無購入時のROIはnullで、0%や改善成功にはしない。

## 固定判定と不確実性

paired開催日bootstrap4,000反復、seed20261106。NLLは2比較を考慮した97.5%CI、ROIと共通レース当たり利益差は2比較×2policyを考慮した98.75%CI。無購入レース/日も共通母数へ含め、ROI比を反復ごとに再計算する。ゼロ投資反復があればROI CIはnull。固定保存seed条件付きで、再学習分散・過去全研究の探索多重性を解消しない。

| 比較 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| 条件88−V84（主） | 支持なし | 支持なし | 支持なし | 不通過 |
| 条件88−基準77（副） | 支持なし | 支持なし | 支持なし | 通過 |

条件88−V84（主）の不通過条件: long_nll_negative, long_primary_roi_positive, long_primary_profit_positive, judged_primary_profit_nonnegative。

条件88−基準77（副）の不通過条件: なし。

最大5払戻をゼロにした感度診断（選択条件へ使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 基準77 | -220,760円 |
| budget1000 | 馬場補正V84 | +218,930円 |
| budget1000 | 条件集約88 | -233,820円 |
| flat100 | 基準77 | +2,530円 |
| flat100 | 馬場補正V84 | +12,720円 |
| flat100 | 条件集約88 | -31,280円 |

## 再現性と独立監査

主24本＋smoke1本3round＋neutral A/A1本300round、計26 booster、校正器0。初回smokeは4モデル列に診断日付列が加わるschemaの接続不整合で学習前に停止しfit0。source/log/実schemaを保存し独立診断後、診断列だけをallowlistへ加えた1回限りのretryで通過した。診断列はXへ入れない。準備・特徴・計画・原料は変更していない。

専用57テストとRuff PASS。neutralは旧V84の2026seed1本体bytes/全頭raw/pを完全再現。学習前に561 input/source bindingsをSHA固定した。独立全特徴計算は918,187＋5,254＋265行、元全列bit不変、strict-past日付一致、float64最大差1.776e−14≤1e−10。float32 cast差は長期deltaの1行のみ1ULP/4.44e−16で、計画通り診断だけに用いnativeには固定作者入力を使った。

独立に新旧72本体を再読込し、全72本体の全頭sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを照合した。基準77旧24本体には保存raw_scoreがないためrawの保存値parityは主張しない。18購入条件と36race/day台帳・年度別精度・指標/CI・固定判定も照合した。監査の新fitは0。full status=PASS。

原Vのz補正を実測馬場差として同定したとはしない。元履歴/教師/metadataの既知範囲を継承する。本番・DB・外部取得・旧source/成果物・購入操作の変更0。

## 証跡

- [docs/plan/joint-condition-speed-20261106.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/joint-condition-speed-20261106.md)
- [artifacts/joint-condition-speed-20261106/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/protocol.json)
- [artifacts/joint-condition-speed-20261106/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/input-summary.json)
- [artifacts/joint-condition-speed-20261106/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/fit-complete.json)
- [artifacts/joint-condition-speed-20261106/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/report.json)
- [artifacts/joint-condition-speed-20261106/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/replay-report.json)
- [artifacts/joint-condition-speed-20261106/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/decision.json)
- [artifacts/joint-condition-speed-independent-20261106/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-independent-20261106/preflight/result.json)
- [artifacts/joint-condition-speed-independent-20261106/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-independent-20261106/full/result.json)
- [artifacts/joint-condition-speed-20261106/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/completion-validation.json)
- [artifacts/joint-condition-speed-20261106/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/joint-condition-speed-20261106/completion-output-sha256.json)

# 年次固定から四半期ごとの再学習への変更

2026年11月6日。特徴量を増やさず、同じV84を各四半期より前の全履歴で学び直す方法を固定条件で検証した。

## 結論

四半期−年次V84（主）: 勝者NLL差 -0.000431、長期主回収率差 -9.83pt、長期損益差 -406,540円、判断時損益差 -200円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=False。

四半期V84−基準77（副）: 勝者NLL差 -0.001509、長期主回収率差 0.92pt、長期損益差 +28,650円、判断時損益差 +1,670円。精度の統計的支持=True、長期ROIの支持=False、点推定の次段階候補資格=True。

両比較の次段階候補資格=False、精度とROIの共同支持=False。本番採用不可、未使用holdoutではない。現行6混合への自動延長0本。

## 優先順位と検証した介入

直近の相対能力・相手次走・実3走・騎手馬経験・距離応答・相手事前能力時計補正は、V84への追加による精度と回収率の同時改善を確認できなかった。今回は特徴量の積み増しを止め、未検証だった学習更新頻度を優先した。出生月/正確な年齢、過去ラップ形状は原料と捕捉時点の確認が先になる。市場log(q)offsetは060で既に検証済み。

月次・直近18か月の案と四半期・全期間の案を独立に比較し、既知の直近成績だけを選ばず同じ24,855レースを保てる後者を採った。今回の結果は四半期更新の検証であり、月次更新を試した結果とは呼ばない。

control=元143 weighted77、static=保存された年次V84、variant=四半期V84。主比較variant−staticが更新手続きの増分、副比較variant−controlは既存V7も含む全体差。主比較を基準77との差だけで判定しない。

2019〜2026の各Q1は旧年次V84の3seedを再利用。2019〜2025の4月1日/7月1日/10月1日と2026年4月1日、計22締切×3seed=66本を新学習した。各締切Cの学習は2007年開始の元データからdate<Cだけを元行順で抽出し、C≤date<次四半期にだけ適用する。後の締切による過去四半期の予測上書きは行わない。

判断時確認には2026年7月1日締切の別3本を用い、実学習末日2026年6月21日の同じモデルを8〜10月に固定適用した。10月再学習を含む四半期運用の再現ではなく、7月固定モデルの診断である。

元84列・binary300round・3seed・params・nativeを固定し、新特徴量0。辞書は各締切前の学習値だけから作り直し、OOF重みは同じ計算式を各学習集合で再正規化する。したがってbooster、辞書、同じ重み手続きの更新bundleを評価し、係数だけの純粋効果とは呼ばない。

## 原料・学習時点・再利用証明

原prepared918187行/64701レースの実日付は2007-01-06〜2026-06-21。設定上限6月26日と実末日を区別する。旧3frameをbyte copyし、全欄・行順・dtype・float bits・KEY・価格・教師を保持した。Top2/3教師availabilityによる新たな学習行選別は行わない。

| 集合 | 頭 | レース | 日 |
| --- | --- | --- | --- |
| 長期採点 | 343883 | 24855 | 807 |
| judged389 | 5254 | 389 | 15 |
| nearpost21 | 265 | 21 | 1 |

固定143 OOF重みは2019〜2025の321271行で、teacherは各年の前年まで。先に学習KEYへ限定し、present値のoof_train_through<当該行のyearを要求する。2026追加行はcoverageがなくneutral1。同じEV重み式(center1.2/width.2/amplitude1)、complete-race規則を使い、締切ごとのvector SHAとcoverageを保存した。異なる学習集合に旧重みvector bytes不変は要求しない。

各8年のJan1について、date<Jan1とyear<Yの集合・順序・float bits、辞書、float32 design、重みvector、params、旧77/V84のmatched48receiptを照合した。Q1はこの同一条件の旧年次モデルを再利用し、追加fit0。将来のlabel/category/OOFを変更しても、それより前のtrain/maps/weightsが変わらない純関数テストも独立に確認する。

学習締切より前だけを使うことと、後から保存された原料が当時すべて捕捉されていたことは別。元Vのclock・教師・ID・metadata・クラス混合の留保を継承する。判断時価格O_Jは保持するが、静的条件の同時刻捕捉までは認証しない。既読開発期間であり未使用holdoutではない。

## 長期精度

各seedのraw binary sigmoid pを先に平均し、その後全STARTED field内で和1にする。

| 指標（小さい方がよい） | 基準77 | 年次V84 | 四半期V84 |
| --- | --- | --- | --- |
| 勝者NLL | 1.927483 | 1.926405 | 1.925974 |
| 勝率ECE | 0.001283 | 0.001322 | 0.001206 |
| 勝率binary logloss | 0.203045 | 0.202943 | 0.202911 |
| 勝率Brier | 0.057306 | 0.057272 | 0.057269 |
| Top2 logloss | 0.320708 | 0.320607 | 0.320568 |
| Top3 logloss | 0.408689 | 0.408697 | 0.408605 |
| Top2 Brier | 0.098744 | 0.098702 | 0.098693 |
| Top3 Brier | 0.130723 | 0.130708 | 0.130681 |

Top2/3は同勝率からHarville λ=(1,1)で導いた診断であり、専用head/校正を新学習したものではない。complete教師・非勝者同着の旧留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 基準77 | 4827 | 241 | 4,045,600円 | 4,320,740円 | +275,140円 | 106.80% | 268,040円 |
| budget1000 | 年次V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | 四半期V84 | 4677 | 264 | 3,936,400円 | 4,240,190円 | +303,790円 | 107.72% | 289,740円 |
| flat100 | 基準77 | 4833 | 242 | 483,300円 | 535,420円 | +52,120円 | 110.78% | 25,900円 |
| flat100 | 年次V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | 四半期V84 | 4678 | 264 | 467,800円 | 507,160円 | +39,360円 | 108.41% | 31,290円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 四半期−年次V84（主） | -0.000431 | [-0.001134, +0.000357] | -9.83 | [-31.91, +11.14]pt | -406,540円 | [-52.65, +17.29]円/race |
| 四半期V84−基準77（副） | -0.001509 | [-0.002636, -0.000357] | 0.92 | [-25.21, +25.37]pt | +28,650円 | [-40.58, +40.62]円/race |

strict EV>1.2。長期主budget1000はEV順最大10頭、同点馬番/馬ID、100円単位均等floor、余り現金。副flat100は全該当100円。長期は100×保存確定側odds×y_winのproxy精算で、発走前の実行利益ではない。DDは保存日/race ID順。

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 四半期−年次V84（主） | -0.000431 | [-0.001134, +0.000357] | -6.39 | [-25.02, +10.94]pt | -32,050円 | [-4.87, +1.96]円/race |
| 四半期V84−基準77（副） | -0.001509 | [-0.002636, -0.000357] | -2.37 | [-28.09, +22.71]pt | -12,760円 | [-5.47, +4.26]円/race |

## 年別結果

| 年 | NLL四半期−年次 | NLL四半期−基準 | ROI基準 | ROI年次 | ROI四半期 |
| --- | --- | --- | --- | --- | --- |
| 2019 | -0.001097 | -0.005804 | 118.53% | 141.67% | 102.75% |
| 2020 | -0.001054 | -0.000593 | 90.42% | 62.98% | 91.41% |
| 2021 | -0.000837 | -0.004593 | 123.04% | 146.45% | 130.48% |
| 2022 | -0.000017 | 0.000923 | 95.40% | 109.27% | 148.50% |
| 2023 | -0.000162 | 0.000631 | 103.47% | 107.35% | 74.49% |
| 2024 | -0.000463 | -0.000349 | 85.21% | 105.82% | 125.96% |
| 2025 | -0.000455 | -0.001866 | 120.31% | 153.83% | 86.56% |
| 2026 | 0.001797 | 0.000745 | 126.21% | 159.51% | 96.98% |

## 判断時389レース

| 指標（小さい方がよい） | 基準77 | 年次V84 | 四半期V84 |
| --- | --- | --- | --- |
| 勝者NLL | 2.023508 | 2.015678 | 2.015424 |
| 勝率ECE | 0.008889 | 0.010237 | 0.009308 |
| 勝率binary logloss | 0.216444 | 0.215726 | 0.215725 |
| 勝率Brier | 0.060342 | 0.060159 | 0.060187 |
| Top2 logloss | 0.346416 | 0.345624 | 0.345720 |
| Top3 logloss | 0.444845 | 0.443823 | 0.444007 |
| Top2 Brier | 0.105810 | 0.105597 | 0.105693 |
| Top3 Brier | 0.142421 | 0.142118 | 0.142244 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 97 | 3 | 9,700円 | 3,270円 | -6,430円 | 33.71% | 6,770円 |
| flat100 | 年次V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | 四半期V84 | 76 | 2 | 7,600円 | 2,840円 | -4,760円 | 37.37% | 5,300円 |
| budget1000 | 基準77 | 97 | 3 | 81,800円 | 32,700円 | -49,100円 | 39.98% | 53,500円 |
| budget1000 | 年次V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | 四半期V84 | 76 | 2 | 60,000円 | 28,400円 | -31,600円 | 47.33% | 41,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 四半期−年次V84（主） | -0.000254 | [-0.006832, +0.005975] | -1.01 | [-13.36, +12.74]pt | -200円 | [-3.99, +2.87]円/race |
| 四半期V84−基準77（副） | -0.008084 | [-0.015759, -0.000758] | 3.66 | [-14.49, +35.61]pt | +1,670円 | [-0.46, +9.00]円/race |

保存判断時オッズで選抜し公式payout_yenで精算、placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。四半期側は7月固定モデルであり、10月更新の効果は未検証。

| 購入入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| 四半期−年次V84（主） | 29/0 | 27/0 | 47/2 |
| 四半期V84−基準77（副） | 28/0 | 49/1 | 48/2 |

## 直前21レース

| 指標（小さい方がよい） | 基準77 | 年次V84 | 四半期V84 |
| --- | --- | --- | --- |
| 勝者NLL | 1.455039 | 1.436173 | 1.457536 |
| 勝率ECE | 0.032018 | 0.032046 | 0.032235 |
| 勝率binary logloss | 0.175461 | 0.173723 | 0.175840 |
| 勝率Brier | 0.049403 | 0.048880 | 0.049446 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| flat100 | 年次V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 四半期V84 | 3 | 0 | 300円 | 0円 | -300円 | 0.00% | 300円 |
| budget1000 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 年次V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 四半期V84 | 3 | 0 | 900円 | 0円 | -900円 | 0.00% | 900円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 四半期−年次V84（主） | 0.021363 | UNKNOWN | 0.00 | UNKNOWN | -200円 | UNKNOWN |
| 四半期V84−基準77（副） | 0.002498 | UNKNOWN | UNKNOWN | UNKNOWN | -300円 | UNKNOWN |

1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。

## 不確実性と固定判定

paired開催日bootstrap4000回/seed20261106。NLL2比較97.5%CI、ROI/共通1レース利益差は2比較×2policy98.75%CI。無購入日/レースも共通母数に保持し各反復で比率を再計算、0投資反復ならROI CI=null、単日はCI UNKNOWN。保存3seed所与の標本変動で、再学習分散や研究全体の多重探索は解消しない。

| 比較 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| 四半期−年次V84（主） | 支持なし | 支持なし | 支持なし | 不通過 |
| 四半期V84−基準77（副） | 支持あり | 支持なし | 支持なし | 通過 |

四半期−年次V84（主）の不通過条件: long_primary_roi_positive, long_primary_profit_positive, judged_primary_profit_nonnegative。

四半期V84−基準77（副）の不通過条件: なし。

最大5払戻をゼロにした感度診断（選択条件には使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 基準77 | -220,760円 |
| budget1000 | 年次V84 | +218,930円 |
| budget1000 | 四半期V84 | -138,710円 |
| flat100 | 基準77 | +2,530円 |
| flat100 | 年次V84 | +12,720円 |
| flat100 | 四半期V84 | -17,140円 |

精度支持はNLL差の点推定<0/CI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通1レース利益差の両CI下端>0。次段階は両比較で長期NLL負/品質guard/主ROI利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。統計的支持と点推定資格を分ける。結果を見て期間・seed・学習頻度・購入規則を選び直さない。

## 保存と再現性

主66booster＋7月固定replay3＋smoke1×3round＋neutralAA1×300round＝計71、calibrator0。neutralAAは旧V84の2026seed1本体bytesと全頭raw/pがbit一致。作者unit 54件/Ruff、独立synthetic/preflight/fullがPASS。各実行の成否と閉ログを保存する。

作者materials/prepareの初回は26件中1件でfixtureの整数→浮動小数dtype差が起き、Ruffも未使用import3件を検出した。失敗source・閉ログと独立診断を保存し、fixtureの期待dtypeと未使用importを修正した唯一の限定retryで26件PASS。run/replay/metrics/decideの28件は初回PASS。学習条件や結果に基づく再試行ではない。

unit wrapperは作成中で未importの補助complete.pyもglobでSHA採取していた。元unit結果・manifestを変更せず、source-scope.jsonで数値core7モジュールと対象testsを明示して現sourceとの一致を確認し、当時の補助sourceも元SHAとexact一致するbytesで保存した。最終補助sourceは別に最終manifestへ束縛する。

独立syntheticの初回にもfixtureのindex不備があった。indexが3以降のOOF表に.loc[0]で変更するとNaN KEYの新行が作られ、正しいKEY事前選別で除かれるため、意図した不正teacher検査になっていなかった。失敗QA source・閉ログを保存し、rootの独立診断に基づき対象をbad.index[0]へ直す2か所だけの限定retryを認めた。実データ採点・学習の失敗ではない。

独立preflightは全frame/route/四半期範囲/strict-prior辞書/重み/Jan再利用証明を別実装で照合する。cutoff-schedule.jsonと3routing parquetに各行のmodel_cutoff/reuse_annual/schedule_roleを保存した。主学習前に数値core/計画/入力/runtimeをSHA固定し、その後にcore/計画を変更しない。

独立full PASS: 長期114本体(旧77の24＋年次V84の24＋四半期66)、7月固定3本体を加えたunique117本体をnativeで再推論。長期保存rawを持つV24＋新66=90本体のmarginも照合する。旧77の24本体は保存rawがないため、全114本のraw保存一致とは呼ばない。replayは3条件×3seed×2集合の18推論であり18本のfitではない。

18購入条件/36race・day台帳、全精度/年度/CI/固定判定を照合。2026replay年度aggregate witnessは追加fit/score/bootstrap0。本体/spec/receipt/全対象raw/p/全会計/source copies/閉ログ/最終SHAを保存する。監査・report・最終化はfit0。

本番/DB/旧source・成果物を変更しない。can_adopt=false/eligible_for_verdict=false/untouched_holdout=false。有限69本screenであり、月次や現行6混合へ自動延長しない。

## 証跡

- [docs/plan/quarterly-refresh-20261106.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/quarterly-refresh-20261106.md)
- [artifacts/quarterly-refresh-20261106/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/protocol.json)
- [artifacts/quarterly-refresh-20261106/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/input-summary.json)
- [artifacts/quarterly-refresh-20261106/cutoff-schedule.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/cutoff-schedule.json)
- [artifacts/quarterly-refresh-20261106/annual-reuse-proof.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/annual-reuse-proof.json)
- [artifacts/quarterly-refresh-20261106/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/fit-complete.json)
- [artifacts/quarterly-refresh-20261106/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/report.json)
- [artifacts/quarterly-refresh-20261106/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/replay-report.json)
- [artifacts/quarterly-refresh-20261106/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/decision.json)
- [artifacts/quarterly-refresh-independent-20261106/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-independent-20261106/preflight/result.json)
- [artifacts/quarterly-refresh-independent-20261106/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-independent-20261106/full/result.json)
- [artifacts/quarterly-refresh-20261106/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/completion-validation.json)
- [artifacts/quarterly-refresh-20261106/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/quarterly-refresh-20261106/completion-output-sha256.json)

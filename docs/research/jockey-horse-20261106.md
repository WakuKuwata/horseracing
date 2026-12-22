# 騎手と当該馬の過去騎乗経験・乗替相互作用の検証

2026年11月6日。ユーザー指定の1候補を固定し、3seed×8年の24モデルで比較した。

## 結論

騎乗88−V84（主）: 勝者NLL差 0.000310、長期主回収率差 -16.42pt、長期損益差 -664,530円、判断時損益差 -100円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=False。

騎乗88−基準77（副）: 勝者NLL差 -0.000768、長期主回収率差 -5.67pt、長期損益差 -229,340円、判断時損益差 +1,770円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=False。

両比較の次段階候補資格=False。精度とROIの共同支持=False。本番採用不可・未使用holdoutではない。自動追加96本/現行6メンバー混合への拡張0本。

## 既往との差と固定した方法

既存のjockey_changeは変更有無、combo率は騎手×調教師の全体成績で、馬hと今走騎手jが以前に組んだかを区別しない。107の騎手時変切片や市場残差系とも情報が異なる。独立設計レビューを経て、結果/時計/価格を一切使わない純粋な騎乗履歴4列に限定した。成長や騎手選定の交絡と疎性を増やす速度成績差、365日窓、縮約、streak等は追加していない。

全surfaceの全STARTED履歴からR日<Tだけを使い、取消は除外、中止/結果なしでも実走なら含む。N=馬hの全prior実走数、n=今走騎手jとhのprior組合せ数。4列は①log1p(n)、②n/N、③同pairの最終騎乗日からTまでの日数、④最新実走騎手と今走騎手が既知で異なりn>0なら1の復帰乗替indicator。継続/保存履歴内未観測pairへの乗替は④0、履歴なし/最新過去騎手不明は④NaN。

既知current jでN0はlog0/shareNaN/gapNaN/returnNaN。current jがNone/NaN/空なら4列すべてNaN。過去騎手不明行もNへ残しpairにはmatchせず、latest不明を古い既知騎手で補充しない。LAST=jh_last_prior_run_dateはpair/currentIDの有無に関わらず全prior実走の最大日、N0ならNaT。Xへ入れず、LAST<Tを入口でも検査した。

IDは保存文字列の先頭0/nk:prefixを維持し、alias推測・strip・数値への変換をしない。『初組合せ』は保存履歴内の未観測pairで、生涯初騎乗ではない。復帰indicatorは他列と厳密な乗替情報から派生する交互作用を木へ明示しており、4列が全て独立情報とは主張しない。相性能力や騎手変更の因果効果を同定する研究ではない。

合成例ではhの過去A,C,BとC,C,B、Tcurrent A、latest B、過去日時/実走数を固定。別馬fの同日別raceのA/Cを逆swapしglobal騎乗数も保つと、既存binarychange1は同じでもpairn1/0・return1/0となる。同trainer/同結果0/q等も保つ構成で旧人/コンビ要約との違いを説明するが、旧77pipeline全列の実計算bit一致を証明したとは呼ばない。

## 原料・今走騎手の来歴・coverage

保存race68,498、entry970,647、全STARTED965,617（取消5,030）、全過去騎手ID既知。全surfaceを保持し4列rider-history.parquetを保存。元V補正747,430観測は不変でcopyし、新4列の計算には結果/clock/オッズを読まない。

長期preparedにはraw jockey_idがないため、同じ(race_id,horse_id)の保存STARTED entryへexact key/day joinして別target-context表へ復元した。全918,187行一致、欠損0。今走の事前属性を事後保存表から再構築したもので、当時の予測時刻以前に捕捉済みとは認証しない。

判断時5,254行と直前265行は元のraw jockey_idを保持した。判断時はhistoryと全ID一致しても元R02静的再構築の来歴を継承し、O_J同時捕捉とは認証しない。直前は10/31でhistory末10/30より後の全265行がhistory外、当時保存されたIDをそのまま使った。履歴集計はすべてR<Tだが、全入力の捕捉有効時刻・後日訂正・保存外実走を保証するものではない。

| 準備集合 | 頭 | 馬の履歴なし | pair経験あり | 継続 | 未観測pairへの乗替 | 復帰乗替 |
| --- | --- | --- | --- | --- | --- | --- |
| judged389 | 5254 | 693 | 2442 | 1739 | 2119 | 703 |
| long | 918187 | 97054 | 437354 | 297204 | 383779 | 140150 |
| nearpost21 | 265 | 54 | 135 | 97 | 76 | 38 |

| 集合 | targetID来歴 | history同key | history外 | overlap ID差 | currentID不明 |
| --- | --- | --- | --- | --- | --- |
| judged389 | saved_raw_target | 5254 | 0 | 0 | 0 |
| long | reconstructed_exact_history_entry | 918187 | 0 | 0 | 0 |
| nearpost21 | saved_raw_target | 0 | 265 | 0 | 0 |

old jockey_changeはbit保持したまま、全prior実走から厳密なchangeを別計算しstrict-switch別表と差を保存した。長期にだけ差があり、全surface等の範囲差が示唆されるが原因と同定せず、この診断で定義や列を調整しない。

| 集合 | old/strict finite値差 | NaN位置差 | 両finite |
| --- | --- | --- | --- |
| judged389 | 0 | 0 | 4561 |
| long | 297 | 74 | 821059 |
| nearpost21 | 0 | 0 | 211 |

元の全列・順序・dtype・float bitsは不変。long currentIDをmodel frameへ新規追加せず、元frame+4特徴+LASTだけを学習へ渡す。context5列とstrict-switch5列は別保存。準備918,187行/64,701race、共通評価母集団は下表を保持した。

| 評価集合 | 期間 | レース | 頭 | 開催日 |
| --- | --- | --- | --- | --- |
| 長期 | 2019〜2026-06-21 | 24855 | 343883 | 807 |
| 判断時 | 2026-08-15〜10-04 | 389 | 5254 | 15 |
| 直前 | 2026-10-31 | 21 | 265 | 1 |

参照済み開発期間の事後再構築で未使用holdoutではない。元Vの時計補正/教師/ID/metadataの留保を継承する。

## 同じ条件の対照

control=元143 weighted77、static=旧馬場差V84、variant=V84+今回4列の88。前回の新4列や本体を流用しない。主は今回4列のV84への増分、副はV7も含む元77への全体差。元77/V84保存本体各24を再利用し、新候補だけseed1/2/3×2019〜2026の24本・各300round。2007開始/前年末cutoff、行順・カテゴリ辞書・OOF重みbytes・params・LightGBM4.6.0 nativeを一致させる。3seed raw binary pを平均後、全STARTED頭で和1へ正規化した1ensembleとして採点する。市場特徴を含むbinary初期screenで、現行joint/anchor6混合の増分ではない。

## 長期精度

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 騎乗経験88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.927483 | 1.926405 | 1.926715 |
| 勝率ECE | 0.001283 | 0.001322 | 0.001256 |
| 勝率binary logloss | 0.203045 | 0.202943 | 0.202971 |
| 勝率Brier | 0.057306 | 0.057272 | 0.057282 |
| Top2 logloss | 0.320708 | 0.320607 | 0.320623 |
| Top3 logloss | 0.408689 | 0.408697 | 0.408687 |
| Top2 Brier | 0.098744 | 0.098702 | 0.098714 |
| Top3 Brier | 0.130723 | 0.130708 | 0.130721 |

主はwinner NLL。Top2/3は同じ勝率からHarville λ=(1,1)で導いた診断で、専用headや校正器の学習ではない。元complete-results集合と非勝者同着の留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 基準77 | 4827 | 241 | 4,045,600円 | 4,320,740円 | +275,140円 | 106.80% | 268,040円 |
| budget1000 | 馬場補正V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | 騎乗経験88 | 4842 | 238 | 4,060,400円 | 4,106,200円 | +45,800円 | 101.13% | 354,360円 |
| flat100 | 基準77 | 4833 | 242 | 483,300円 | 535,420円 | +52,120円 | 110.78% | 25,900円 |
| flat100 | 馬場補正V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | 騎乗経験88 | 4844 | 238 | 484,400円 | 488,450円 | +4,050円 | 100.84% | 35,430円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 騎乗88−V84（主） | 0.000310 | [-0.000644, +0.001221] | -16.42 | [-39.21, +5.82]pt | -664,530円 | [-63.54, +9.51]円/race |
| 騎乗88−基準77（副） | -0.000768 | [-0.001883, +0.000356] | -5.67 | [-29.45, +16.94]pt | -229,340円 | [-47.46, +27.44]円/race |

strict EV>1.2。長期主budget1000はEV順最大10頭へ100円単位均等floor、余り現金。副flat100は全該当100円。長期は保存確定側odds×勝者による参考決済で、発走前に実行できた利益ではない。DDは保存日付/race_id順。

事前固定の副flat100の差も併記し、結果後に主へ昇格しない。

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 騎乗88−V84（主） | 0.000310 | [-0.000644, +0.001221] | -13.96 | [-35.66, +5.84]pt | -67,360円 | [-6.93, +1.17]円/race |
| 騎乗88−基準77（副） | -0.000768 | [-0.001883, +0.000356] | -9.95 | [-31.77, +10.20]pt | -48,070円 | [-6.15, +1.94]円/race |

## 年別結果

| 年 | NLL騎乗−V | NLL騎乗−基準 | ROI基準 | ROI V | ROI騎乗 |
| --- | --- | --- | --- | --- | --- |
| 2019 | 0.002219 | -0.002487 | 118.53% | 141.67% | 71.12% |
| 2020 | -0.000064 | 0.000397 | 90.42% | 62.98% | 100.38% |
| 2021 | 0.000282 | -0.003475 | 123.04% | 146.45% | 137.74% |
| 2022 | 0.000740 | 0.001680 | 95.40% | 109.27% | 125.07% |
| 2023 | 0.001047 | 0.001840 | 103.47% | 107.35% | 98.35% |
| 2024 | -0.001609 | -0.001495 | 85.21% | 105.82% | 93.23% |
| 2025 | -0.000521 | -0.001932 | 120.31% | 153.83% | 99.65% |
| 2026 | 0.000473 | -0.000579 | 126.21% | 159.51% | 60.92% |

## 判断時389レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 騎乗経験88 |
| --- | --- | --- | --- |
| 勝者NLL | 2.023508 | 2.015678 | 2.017250 |
| 勝率ECE | 0.008889 | 0.010237 | 0.009614 |
| 勝率binary logloss | 0.216444 | 0.215726 | 0.215867 |
| 勝率Brier | 0.060342 | 0.060159 | 0.060201 |
| Top2 logloss | 0.346416 | 0.345624 | 0.345784 |
| Top3 logloss | 0.444845 | 0.443823 | 0.444121 |
| Top2 Brier | 0.105810 | 0.105597 | 0.105678 |
| Top3 Brier | 0.142421 | 0.142118 | 0.142362 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 97 | 3 | 9,700円 | 3,270円 | -6,430円 | 33.71% | 6,770円 |
| flat100 | 馬場補正V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | 騎乗経験88 | 75 | 2 | 7,500円 | 2,840円 | -4,660円 | 37.87% | 5,700円 |
| budget1000 | 基準77 | 97 | 3 | 81,800円 | 32,700円 | -49,100円 | 39.98% | 53,500円 |
| budget1000 | 馬場補正V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | 騎乗経験88 | 75 | 2 | 60,000円 | 28,400円 | -31,600円 | 47.33% | 43,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 騎乗88−V84（主） | 0.001571 | [-0.003956, +0.007032] | -0.51 | [-19.05, +21.64]pt | -100円 | [-7.39, +5.11]円/race |
| 騎乗88−基準77（副） | -0.006258 | [-0.012280, +0.000229] | 4.16 | [-14.49, +40.07]pt | +1,770円 | [+0.32, +9.85]円/race |

判断時主flat100、副budget1000。保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。15開催日の少標本、DDは日付/保存発走時刻/race_id順。

| 判断時購入入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| 騎乗88−V84（主） | 30/0 | 29/0 | 45/2 |
| 騎乗88−基準77（副） | 26/0 | 48/1 | 49/2 |

## 直前21レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 騎乗経験88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.455039 | 1.436173 | 1.438830 |
| 勝率ECE | 0.032018 | 0.032046 | 0.024227 |
| 勝率binary logloss | 0.175461 | 0.173723 | 0.173917 |
| 勝率Brier | 0.049403 | 0.048880 | 0.048954 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| flat100 | 馬場補正V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 騎乗経験88 | 3 | 0 | 300円 | 0円 | -300円 | 0.00% | 300円 |
| budget1000 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 馬場補正V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 騎乗経験88 | 3 | 0 | 2,000円 | 0円 | -2,000円 | 0.00% | 2,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 騎乗88−V84（主） | 0.002656 | UNKNOWN | 0.00 | UNKNOWN | -200円 | UNKNOWN |
| 騎乗88−基準77（副） | -0.016209 | UNKNOWN | UNKNOWN | UNKNOWN | -300円 | UNKNOWN |

1開催日の診断。開催日CIとTop2/3はUNKNOWN。無購入ROIはnullで0%や改善成功とはしない。

## 不確実性と固定判定

paired開催日bootstrap4,000回、seed20261106。NLL2比較の97.5%CI、ROIと共通1race利益差は2比較×2policyの98.75%CI。無購入日/レースを残しROI比は反復ごとに再計算、0投資反復があればROI CI=null。保存モデル/seed所与の標本変動で、再学習分散や全研究探索の多重性を解消しない。

| 比較 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| 騎乗88−V84（主） | 支持なし | 支持なし | 支持なし | 不通過 |
| 騎乗88−基準77（副） | 支持なし | 支持なし | 支持なし | 不通過 |

騎乗88−V84（主）の不通過条件: long_nll_negative, long_primary_roi_positive, long_primary_profit_positive, judged_nll_nonpositive, judged_primary_profit_nonnegative。

騎乗88−基準77（副）の不通過条件: long_primary_roi_positive, long_primary_profit_positive。

最大5払戻をゼロにした感度診断（選択条件には使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 基準77 | -220,760円 |
| budget1000 | 馬場補正V84 | +218,930円 |
| budget1000 | 騎乗経験88 | -381,900円 |
| flat100 | 基準77 | +2,530円 |
| flat100 | 馬場補正V84 | +12,720円 |
| flat100 | 騎乗経験88 | -43,500円 |

## 保存・再現性・実費

新boosterは主24本＋smoke1本3round＋neutral A/A1本300round＝計26本、calibrator0。実準備/smoke/A/A/主学習は各初回。A/Aは旧V84 2026seed1本体bytes/全頭raw/pを完全再現。専用features/prepare33件とrunner27件は初回PASS、最終一括73テスト/Ruffと独立36syntheticもPASS。

主学習前に569 input/source bindingsをSHA固定。以後core/plan/params変更0。独立preflightは全965,617history4列、3target-context/strict-switch、全918,187+5,254+265行の新4列/NaN/LAST/旧全列bits/全監査数を別の辞書/bisect/log1p式で検算。float64差0、float32cast差0/ULP0。元V747,430観測copy bytesも一致した。

独立fullは新旧72本体の全頭保存sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを再推論しPASS。元77旧24には保存rawがなく、全72の保存raw parityとは呼ばない。18購入条件・36race/day台帳、全精度/年度別/CI/固定判定を照合し監査fit0。

本体/spec/receipt/全頭raw/p/全会計/閉ログとsource copies・最終SHAを保存。本番・DB・旧source/成果物・外部取得・購入・自動化の変更0。

## 証跡

- [docs/plan/jockey-horse-20261106.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/jockey-horse-20261106.md)
- [artifacts/jockey-horse-20261106/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/protocol.json)
- [artifacts/jockey-horse-20261106/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/input-summary.json)
- [artifacts/jockey-horse-20261106/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/fit-complete.json)
- [artifacts/jockey-horse-20261106/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/report.json)
- [artifacts/jockey-horse-20261106/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/replay-report.json)
- [artifacts/jockey-horse-20261106/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/decision.json)
- [artifacts/jockey-horse-independent-20261106/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-independent-20261106/preflight/result.json)
- [artifacts/jockey-horse-independent-20261106/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-independent-20261106/full/result.json)
- [artifacts/jockey-horse-20261106/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/completion-validation.json)
- [artifacts/jockey-horse-20261106/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/jockey-horse-20261106/completion-output-sha256.json)

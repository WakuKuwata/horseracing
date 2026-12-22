# 相手馬の保存履歴内初回次走から過去走の相手水準を表す検証

2026年11月6日。ユーザー指定の1候補を固定し、3seed×8年の24モデルで検証した。

## 結論

相手88−V84（主）: 勝者NLL差 -0.000191、長期主回収率差 -10.57pt、長期損益差 -428,990円、判断時損益差 +330円。精度の統計的支持=False、長期ROIの支持=False、点推定による次段階候補資格=False。

相手88−基準77（副）: 勝者NLL差 -0.001269、長期主回収率差 0.17pt、長期損益差 +6,200円、判断時損益差 +2,200円。精度の統計的支持=True、長期ROIの支持=False、点推定による次段階候補資格=True。

両比較の次段階候補資格=False。精度とROIの共同支持=False。本番採用不可、未使用holdoutではない。追加96本・現行6メンバー混合への自動拡張0本。

## 何を検証したか

前回の距離・馬場・速度の条件集約4列はV84への増分を確認できなかったため引き継がない。今回は過去走Rの相手が後にどの水準で走ったかを利用する。BTのR時点順位やVの当日時計とは異なる情報である。検討したS−R速度差は採用せず、絶対S速度の1bundleだけを成績確認前に固定した。独立担当の提案を反映して時点と初回次走の選び方を決めた。

対象馬h・予測日Tについて、保存IDが同じ全STARTED平地履歴からR<Tの最新3走を取る。Rは速度値の有無で絞らない。各Rの相手o≠hの次走Sは全surfaceの全STARTED出走から先に一意に決め、その後で0<S−R≤60日・S<T・RとSが同じcanonical芝/ダート・Sの補正速度zが有限の条件を適用する。中止/時計欠損/別surfaceのSを飛ばして次々走を拾わない。取消は実出走と数えない。同日情報もすべて除外する。

各Rの適格相手数nと相手水準L=ΣzS/(n+5)を計算する。対象馬自身を必ず除き、n0はL=NaN。4列は①最新3Rの有効Lをexp(−(T−R日)/365)で重み付けした平均、②最新RそのもののL、③適格peer link数Σn、④Σn/Σ(R全STARTED数−1)。最新Rのn0を古い有効Rへ置き換えない。365日はe-foldであり、60/3/5/365は設計値で、探索しない。

Rなしは平均/最新NaN・count0・coverageNaN、Rあり分母>0でn0ならcoverage0。LASTは適格Sの最大日付でXへ入れない。件数は同じ相手/Sが異なるRに重複し得るlink数で、独立した馬数ではない。成長・状態・クラス/距離等の変化や再出走選択の影響を含み、真のレース水準の因果補正と同定しない。

## 素材と時点監査

保存race68,498、entry970,647、STARTED965,617、cancelled5,030。結果なしSTARTED14件も初回Sの選定から落とさない。旧V補正済みz747,430観測の全ファイルbytesを保ち再推定しない。地方・海外等の未収録出走は保証できず、『保存履歴内の初回次走』である。別prefixの同一馬推定をせず保存IDだけを使う。

| 予測日を適用する前のlink分類 | 件数 |
| --- | --- |
| different_or_nonflat_surface | 97590 |
| eligible | 411130 |
| missing_next_speed | 115379 |
| no_next_start | 99561 |
| outside_60_days | 241957 |

上記eligibleはTの切戻し前。実際の各行ではさらにS<Tと自己除外を適用した。

| 準備集合 | 頭 | 過去Rなし | 次走根拠あり | 最新RのLあり | 適格link使用数 | 除いた自己link |
| --- | --- | --- | --- | --- | --- | --- |
| judged389 | 5254 | 693 | 4458 | 3767 | 66449 | 4524 |
| long | 918187 | 97128 | 765566 | 622249 | 10850294 | 692696 |
| nearpost21 | 265 | 54 | 198 | 167 | 2377 | 168 |

全準備入力は2007〜2026-06-26の918,187行/64,701race。元の全列・順序・dtype・float bitsを保持し、新4列と診断日付だけappendした。長期・判断時・直前の共通評価母集団は変更しない。

| 評価集合 | 期間 | レース | 頭 | 開催日 |
| --- | --- | --- | --- | --- |
| 長期 | 2019〜2026-06-21 | 24855 | 343883 | 807 |
| 判断時 | 2026-08-15〜10-04 | 389 | 5254 | 15 |
| 直前 | 2026-10-31 | 21 | 265 | 1 |

全て参照済み開発期間の事後再構築で、当時保存された新特徴や将来未使用holdoutではない。保存結果/metadataが後日修正された有効時刻や全外部出走までは認証しない。原Vの時計zを実測馬場差として同定したとはしない。

## 同じ条件の対照

control=元143 weighted77、static=旧馬場差V84、variant=V84+今回4列の88。前回条件集約の新88モデルを使わない。元77/V84保存本体各24本を再利用し、新88だけ3seed×2019〜2026の24本を300round学習した。2007開始/前年末cutoff、行順・カテゴリ辞書・OOF重みbytes・元params・LightGBM4.6.0 nativeを一致させた。3seed raw binary pを平均してから全STARTED頭で和1へ正規化した1ensembleとして採点する。市場特徴を含むbinary screenで、現行joint/anchor6混合の増分ではない。

## 長期精度

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 相手次走88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.927483 | 1.926405 | 1.926214 |
| 勝率ECE | 0.001283 | 0.001322 | 0.001338 |
| 勝率binary logloss | 0.203045 | 0.202943 | 0.202926 |
| 勝率Brier | 0.057306 | 0.057272 | 0.057268 |
| Top2 logloss | 0.320708 | 0.320607 | 0.320550 |
| Top3 logloss | 0.408689 | 0.408697 | 0.408657 |
| Top2 Brier | 0.098744 | 0.098702 | 0.098686 |
| Top3 Brier | 0.130723 | 0.130708 | 0.130699 |

勝者NLLを主とする。Top2/3は同勝率からHarville λ=(1,1)で導いた診断で、専用head/校正器をfitした結果ではない。元complete-results集合とrank≤kの非勝者同着の留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 基準77 | 4827 | 241 | 4,045,600円 | 4,320,740円 | +275,140円 | 106.80% | 268,040円 |
| budget1000 | 馬場補正V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | 相手次走88 | 4805 | 251 | 4,034,100円 | 4,315,440円 | +281,340円 | 106.97% | 321,760円 |
| flat100 | 基準77 | 4833 | 242 | 483,300円 | 535,420円 | +52,120円 | 110.78% | 25,900円 |
| flat100 | 馬場補正V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | 相手次走88 | 4809 | 251 | 480,900円 | 487,740円 | +6,840円 | 101.42% | 49,940円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 相手88−V84（主） | -0.000191 | [-0.001053, +0.000707] | -10.57 | [-32.20, +10.69]pt | -428,990円 | [-52.99, +17.30]円/race |
| 相手88−基準77（副） | -0.001269 | [-0.002366, -0.000136] | 0.17 | [-20.79, +20.52]pt | +6,200円 | [-33.59, +33.24]円/race |

strict EV>1.2。長期主budget1000はEV順最大10頭に100円単位の均等配分、余り現金。副flat100は全該当100円。長期の払戻は保存確定側オッズ×勝者の参考精算であり、発走前の実行利益ではない。DDは日付/race_id順。

## 年別結果

| 年 | NLL相手−V | NLL相手−基準 | ROI基準 | ROI V | ROI相手 |
| --- | --- | --- | --- | --- | --- |
| 2019 | 0.000496 | -0.004211 | 118.53% | 141.67% | 95.42% |
| 2020 | -0.000548 | -0.000087 | 90.42% | 62.98% | 67.75% |
| 2021 | 0.001917 | -0.001840 | 123.04% | 146.45% | 138.62% |
| 2022 | -0.001085 | -0.000144 | 95.40% | 109.27% | 119.14% |
| 2023 | 0.000209 | 0.001003 | 103.47% | 107.35% | 98.84% |
| 2024 | -0.001929 | -0.001815 | 85.21% | 105.82% | 100.60% |
| 2025 | -0.000811 | -0.002222 | 120.31% | 153.83% | 168.86% |
| 2026 | 0.000683 | -0.000369 | 126.21% | 159.51% | 98.83% |

## 判断時389レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 相手次走88 |
| --- | --- | --- | --- |
| 勝者NLL | 2.023508 | 2.015678 | 2.015554 |
| 勝率ECE | 0.008889 | 0.010237 | 0.008611 |
| 勝率binary logloss | 0.216444 | 0.215726 | 0.215777 |
| 勝率Brier | 0.060342 | 0.060159 | 0.060249 |
| Top2 logloss | 0.346416 | 0.345624 | 0.345813 |
| Top3 logloss | 0.444845 | 0.443823 | 0.443555 |
| Top2 Brier | 0.105810 | 0.105597 | 0.105747 |
| Top3 Brier | 0.142421 | 0.142118 | 0.142165 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 97 | 3 | 9,700円 | 3,270円 | -6,430円 | 33.71% | 6,770円 |
| flat100 | 馬場補正V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | 相手次走88 | 75 | 3 | 7,500円 | 3,270円 | -4,230円 | 43.60% | 5,270円 |
| budget1000 | 基準77 | 97 | 3 | 81,800円 | 32,700円 | -49,100円 | 39.98% | 53,500円 |
| budget1000 | 馬場補正V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | 相手次走88 | 75 | 3 | 58,700円 | 30,550円 | -28,150円 | 52.04% | 39,550円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 相手88−V84（主） | -0.000124 | [-0.005790, +0.005440] | 5.22 | [-19.24, +29.95]pt | +330円 | [-5.17, +6.48]円/race |
| 相手88−基準77（副） | -0.007953 | [-0.013100, -0.002539] | 9.89 | [+0.00, +40.84]pt | +2,200円 | [+0.52, +11.39]円/race |

判断時主はflat100。保存判断時オッズで選抜し公式payout_yenで精算、placeholder wonを使わない。15開催日の少標本。DDは日付/保存発走時刻/race_id順。

| 判断時購入入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| 相手88−V84（主） | 30/1 | 29/0 | 45/2 |
| 相手88−基準77（副） | 29/0 | 51/0 | 46/3 |

## 直前21レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 相手次走88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.455039 | 1.436173 | 1.457044 |
| 勝率ECE | 0.032018 | 0.032046 | 0.032355 |
| 勝率binary logloss | 0.175461 | 0.173723 | 0.175690 |
| 勝率Brier | 0.049403 | 0.048880 | 0.049366 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| flat100 | 馬場補正V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 相手次走88 | 2 | 0 | 200円 | 0円 | -200円 | 0.00% | 200円 |
| budget1000 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 馬場補正V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 相手次走88 | 2 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 相手88−V84（主） | 0.020871 | UNKNOWN | 0.00 | UNKNOWN | -100円 | UNKNOWN |
| 相手88−基準77（副） | 0.002006 | UNKNOWN | UNKNOWN | UNKNOWN | -200円 | UNKNOWN |

直前は1開催日の診断。開催日CIとTop2/3はUNKNOWN。無購入ROIはnullで、0%や改善成功としない。

## 不確実性と固定判定

paired開催日bootstrap4,000回、seed20261106。NLLは2比較を考慮した97.5%CI、ROIと共通1race利益差は2比較×2policyの98.75%CI。無購入レース/日も分母へ残しROI比は各反復で再計算、0投資反復があればROI CIはnull。固定保存seed所与の標本変動で、再学習分散・研究全探索の多重性を解消しない。

| 比較 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| 相手88−V84（主） | 支持なし | 支持なし | 支持なし | 不通過 |
| 相手88−基準77（副） | 支持あり | 支持なし | 支持なし | 通過 |

相手88−V84（主）の不通過条件: long_primary_roi_positive, long_primary_profit_positive。

相手88−基準77（副）の不通過条件: なし。

最大5払戻をゼロにした感度診断（選択条件には使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 基準77 | -220,760円 |
| budget1000 | 馬場補正V84 | +218,930円 |
| budget1000 | 相手次走88 | -192,760円 |
| flat100 | 基準77 | +2,530円 |
| flat100 | 馬場補正V84 | +12,720円 |
| flat100 | 相手次走88 | -40,570円 |

## 再現性・中断と限定修正

新boosterは主24本＋smoke1本3round＋neutral A/A1本300round＝計26本、calibrator0。モデル接続smoke・A/A・本学習はそれぞれ初回実行。A/Aは旧V84の2026seed1本体bytes/全頭raw/pを完全再現した。70専用テスト/Ruffと独立25syntheticケースPASS。

準備前のfeatures/prepare unit初回は空観測dateのpandas解像度差で31PASS/1FAIL、fit/実採点0。旧sourceと失敗receiptを保全し、独立診断後に日付比較1条件をdatetime64[ns]配列の厳密比較へ変更、限定retry1回で32PASS。初回stdoutは非redirectだったため、保存抜粋はtool出力からの転記と明記し完全live logと称しない。

実準備初回はArrow文字列のrace_id全配列をhorse×lagごとに変換して遅延した。独立小probeで原因と同値性を確認後SIGINTで中断しexit130、source/原料SHA一致を確認して部分出力・閉ログを保全。レースID配列の一度のcacheと同index参照への2行差だけで特徴実装を修正した。定義/式/定数/時点/コホートを変えず、70テストを再検証。中断時fit/実採点0、長期特徴未保存。準備は限定retry1回で約44秒・全件PASSし、初回を成功扱いしない。prepare側の追加変更は中断証跡をSHAへ含める列挙だけ。

独立QAの初回lintは継承sourceの未使用import1件を検出し、独立診断で当該importだけ削除して限定再checkでPASS。数学変更・fit0。main前に603 input/source bindingsを固定した。以後core source/params/plan変更なし。

独立preflightは全965,617linkの13列と全準備918,187＋判断時5,254＋直前265行を別の辞書/bisect/math.fsum式で検算。全旧列bits・NaN・LAST一致、float64最大差8.882e−16≤1e−10、float32cast差は全cohort0。自馬除外/R<S<T/元観測pool不変も確認した。

独立fullは新旧72本体の保存sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを再推論した。旧77の24本体には保存rawがないため保存raw parityとはしない。18購入条件・36race/day台帳、全精度/年別/CI/固定判定を照合しPASS。監査fit0。

本番・DB・旧source/成果物・外部取得・購入・自動化の変更0。新モデル本体/spec/receipt/全頭raw/p/全会計と閉ログを保存した。最終source copiesとSHA manifestも保存する。

## 証跡

- [docs/plan/opponent-next-20261106.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/opponent-next-20261106.md)
- [artifacts/opponent-next-20261106/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/protocol.json)
- [artifacts/opponent-next-20261106/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/input-summary.json)
- [artifacts/opponent-next-20261106/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/fit-complete.json)
- [artifacts/opponent-next-20261106/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/report.json)
- [artifacts/opponent-next-20261106/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/replay-report.json)
- [artifacts/opponent-next-20261106/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/decision.json)
- [artifacts/opponent-next-independent-20261106/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-independent-20261106/preflight/result.json)
- [artifacts/opponent-next-independent-20261106/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-independent-20261106/full/result.json)
- [artifacts/opponent-next-prepare-attempt01-20261106/interruption.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-prepare-attempt01-20261106/interruption.json)
- [artifacts/opponent-next-20261106/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/completion-validation.json)
- [artifacts/opponent-next-20261106/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opponent-next-20261106/completion-output-sha256.json)

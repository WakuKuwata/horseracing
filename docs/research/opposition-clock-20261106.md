# 相手の事前能力を基準にした過去走時計の再評価

2026年11月6日。ユーザー指定の相手事前能力による時計再評価4列を固定し、24モデルで比較した。

## 結論

相手88−V84（主）: 勝者NLL差 -0.000405、長期主回収率差 -12.39pt、長期損益差 -500,380円、判断時損益差 +330円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=False。

相手88−基準77（副）: 勝者NLL差 -0.001483、長期主回収率差 -1.65pt、長期損益差 -65,190円、判断時損益差 +2,200円。精度の統計的支持=True、長期ROIの支持=False、点推定の次段階候補資格=False。

両比較の次段階候補資格=False、精度とROIの共同支持=False。本番採用不可、未使用holdoutではない。現行6混合への自動延長0本。

## 固定した仮説と既往との差

既存Vは別レースの時計残差による馬場差proxy、相手次走法はR後の成績、BTは順位、rel_timeはR内の時計差を使う。今回は過去Rの相手のR以前の能力を当日の時計と対応させ、対象馬の時計指数を再評価する。前回の距離応答4列を積み重ねず、元V84へ今回4列だけを追加する。

原料は旧Vのcorrected z全747430観測とrace metadata。元観測pool/z/時計/セル/全入力を不変に保ち、canonical flat surfaceはNFKC/strip後の芝/turf、ダ/ダート/dirtのみ。nonflat/unknownは補正0、元zを保持する。

各(o,R)のA_o,Rは同馬・同flat surfaceのS日<R日の最新3valid V z平均、require3、再評価z*を再帰投入しない。focal h以外の同R相手でAがfiniteのdonorについてe_o=z_o,R−A_o,R、n=donor数。n>=3ならc_h=n/(n+3)*clip(median(e),−2,+2)、n<3ならexact0、z*_h=z_h−c_h。最後のz*を再clipせず±7まで許容。c==0のz*は元z bitcopy、後付けsnapなし。

h自身の当日zや事前Aは自身cから除外する。n1/2でもcount/median/maxpeerSを診断として保持し、n0はmedianNaN/maxpeerSNaT。n>=3でmedian0もeligible=trueとし、支持不足のc0と観測されたc0を分ける。

SのV補正がS日全体の別レースを見る場合もS日<R日、RのV補正がR日全体を見る場合もR日<T日を保つ。全参照はS<R<T。相手のRより後の成績や予測対象Tの結果・価格は新特徴に使わない。R当日の相手時計はTより前の履歴として使う。

target(h,T)は元V7と同じ全surfaceのvalid観測R<Tから最新最大3を選ぶ。4列は①選択z*平均、②最新z*、③n>=3の選択観測割合、④選択n平均（n1/2含む）。履歴0はmean/lastNaN、share/count0、LASTNaT。oc_last_observation_dateは診断専用でXには使わない。targetsurface/distance/goingは新4列へ使わず、actual-start3への履歴選択変更もしない。

補正には相手の当日の不調/成長/選抜/クラス混合z尺度の差も入り、真のpaceや物理的時計水準を同定したとは呼ばない。4列は補正とsupportのbundleで、個別有効性や因果効果は分離しない。新特徴計算のglobal係数fit/HPO/rowwise regression fit0。

新規性fixtureはfocal R z=.2、相手R z=.1/.2/.3を固定し、相手のR前3走を全0から全1へ変える。前者はc=.1/z*=.1、後者はc=−.4/z*=.6。focal履歴/R時計・順位/R後初回次走を不変にしても今回だけ変わる。固定V観測層のfixtureであり、元77/V全raw pipelineを再計算してbit同一と証明したとは呼ばない。

## Coverageと情報の時点

| 観測graph指標 | 件数/値 |
| --- | --- |
| history_rows | 747430 |
| flat_history_rows | 737970 |
| eligible_prior_ability_rows | 419163 |
| eligible_correction_rows | 575879 |
| peer_count_one_or_two_rows | 64402 |
| nonzero_correction_rows | 575879 |
| zero_correction_rows | 171551 |
| max_abs_correction | 1.7 |

prior-ability-graphは最新1/2/3のsource race ID/暦日、A/count/maxSを保存し、3未満でも存在slotsを残す。clock-revaluation-graphは各観測のA/e/n/中央値/c/z*/maxpeerSを保存する。同Rのexact IDと全A/eからfocal除外集合を復元できる。全747430観測でS<Rを検査し、全targetでR<Tを検査した。

| 集合 | 頭 | 履歴なし | 補正eligible履歴あり | 全選択eligible | 選択観測uses | eligible uses |
| --- | --- | --- | --- | --- | --- | --- |
| judged389 | 5254 | 705 | 3852 | 3394 | 12263 | 10718 |
| long | 918187 | 160068 | 595059 | 439395 | 1981054 | 1501996 |
| nearpost21 | 265 | 54 | 119 | 109 | 511 | 342 |

旧全列/順序/dtype/float bitsを保持、frameは旧欄＋新4列＋LASTのみ。prepared918187行/64701race。共通採点は長期2019〜2026-06-21の24855race/343883頭/807日、判断時389race/5254頭/15日、直前21race/265頭/1日。

履歴S<R<Tは全件検査するが、後から保存した原料の訂正・全target metadataの当時の捕捉時刻までは認証しない。判断時価格は保存O_Jを維持し、静的条件の同時刻捕捉を保証しない。nearpost旧保存欄も不変。元Vの教師/clock/metadata・class混合z・物理馬場差の同定の留保を継承する。

## 同条件対照と長期精度

control=元143 weighted77、static=旧馬場補正V84、variant=V84+今回4列の88。主はvariant−static、副はvariant−control。保存対照48本体を再利用し、新88のみ3seed×2019〜2026の24本/300round。同じ2007開始/前年末cutoff・行順/辞書/OOF重みbytes/params/nativeを使う。3seed raw binary pを平均してから全STARTED fieldで和1正規化する。市場特徴を含むbinary初期screenで、現行joint/anchor6混合の増分ではない。

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 相手基準88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.927483 | 1.926405 | 1.926000 |
| 勝率ECE | 0.001283 | 0.001322 | 0.001087 |
| 勝率binary logloss | 0.203045 | 0.202943 | 0.202912 |
| 勝率Brier | 0.057306 | 0.057272 | 0.057270 |
| Top2 logloss | 0.320708 | 0.320607 | 0.320590 |
| Top3 logloss | 0.408689 | 0.408697 | 0.408672 |
| Top2 Brier | 0.098744 | 0.098702 | 0.098708 |
| Top3 Brier | 0.130723 | 0.130708 | 0.130722 |

Top2/3は同勝率からHarville λ=(1,1)で導いた診断で専用head/校正学習ではない。complete教師/非勝者同着の旧留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 基準77 | 4827 | 241 | 4,045,600円 | 4,320,740円 | +275,140円 | 106.80% | 268,040円 |
| budget1000 | 馬場補正V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | 相手基準88 | 4826 | 261 | 4,073,400円 | 4,283,350円 | +209,950円 | 105.15% | 498,590円 |
| flat100 | 基準77 | 4833 | 242 | 483,300円 | 535,420円 | +52,120円 | 110.78% | 25,900円 |
| flat100 | 馬場補正V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | 相手基準88 | 4827 | 261 | 482,700円 | 521,490円 | +38,790円 | 108.04% | 46,250円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 相手88−V84（主） | -0.000405 | [-0.001286, +0.000464] | -12.39 | [-34.42, +7.47]pt | -500,380円 | [-56.32, +12.35]円/race |
| 相手88−基準77（副） | -0.001483 | [-0.002624, -0.000332] | -1.65 | [-25.50, +19.88]pt | -65,190円 | [-41.76, +32.83]円/race |

strict EV>1.2。主budget1000はEV順最大10頭/100円単位均等floor/余り現金、副flat100は全該当100円。長期は100×保存確定側odds×y_winのproxy精算で、発走前実行利益ではない。DDは保存日/race ID順。副policyを結果後に主へ変更しない。

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 相手88−V84（主） | -0.000405 | [-0.001286, +0.000464] | -6.76 | [-29.65, +12.35]pt | -32,620円 | [-5.72, +2.36]円/race |
| 相手88−基準77（副） | -0.001483 | [-0.002624, -0.000332] | -2.75 | [-23.75, +17.23]pt | -13,330円 | [-4.59, +3.36]円/race |

## 年別結果

| 年 | NLL相手−V | NLL相手−基準 | ROI基準 | ROI V | ROI相手 |
| --- | --- | --- | --- | --- | --- |
| 2019 | 0.000012 | -0.004695 | 118.53% | 141.67% | 74.26% |
| 2020 | -0.000715 | -0.000254 | 90.42% | 62.98% | 67.76% |
| 2021 | -0.000960 | -0.004717 | 123.04% | 146.45% | 155.76% |
| 2022 | -0.000631 | 0.000309 | 95.40% | 109.27% | 125.72% |
| 2023 | 0.001642 | 0.002435 | 103.47% | 107.35% | 120.10% |
| 2024 | -0.002393 | -0.002279 | 85.21% | 105.82% | 136.47% |
| 2025 | -0.000267 | -0.001678 | 120.31% | 153.83% | 81.38% |
| 2026 | 0.000588 | -0.000464 | 126.21% | 159.51% | 85.15% |

## 判断時389レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 相手基準88 |
| --- | --- | --- | --- |
| 勝者NLL | 2.023508 | 2.015678 | 2.016722 |
| 勝率ECE | 0.008889 | 0.010237 | 0.009303 |
| 勝率binary logloss | 0.216444 | 0.215726 | 0.215828 |
| 勝率Brier | 0.060342 | 0.060159 | 0.060199 |
| Top2 logloss | 0.346416 | 0.345624 | 0.345843 |
| Top3 logloss | 0.444845 | 0.443823 | 0.444134 |
| Top2 Brier | 0.105810 | 0.105597 | 0.105709 |
| Top3 Brier | 0.142421 | 0.142118 | 0.142332 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 97 | 3 | 9,700円 | 3,270円 | -6,430円 | 33.71% | 6,770円 |
| flat100 | 馬場補正V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | 相手基準88 | 75 | 3 | 7,500円 | 3,270円 | -4,230円 | 43.60% | 5,170円 |
| budget1000 | 基準77 | 97 | 3 | 81,800円 | 32,700円 | -49,100円 | 39.98% | 53,500円 |
| budget1000 | 馬場補正V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | 相手基準88 | 75 | 3 | 59,800円 | 30,550円 | -29,250円 | 51.09% | 39,650円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 相手88−V84（主） | 0.001044 | [-0.004089, +0.006679] | 5.22 | [-11.75, +35.66]pt | +330円 | [-4.57, +6.36]円/race |
| 相手88−基準77（副） | -0.006786 | [-0.013638, +0.000455] | 9.89 | [+0.00, +52.37]pt | +2,200円 | [+0.69, +11.31]円/race |

保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。

| 購入入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| 相手88−V84（主） | 28/1 | 27/0 | 47/2 |
| 相手88−基準77（副） | 23/0 | 45/0 | 52/3 |

## 直前21レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 相手基準88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.455039 | 1.436173 | 1.453887 |
| 勝率ECE | 0.032018 | 0.032046 | 0.031831 |
| 勝率binary logloss | 0.175461 | 0.173723 | 0.175536 |
| 勝率Brier | 0.049403 | 0.048880 | 0.049496 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| flat100 | 馬場補正V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 相手基準88 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| budget1000 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 馬場補正V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 相手基準88 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 相手88−V84（主） | 0.017714 | UNKNOWN | 0.00 | UNKNOWN | +0円 | UNKNOWN |
| 相手88−基準77（副） | -0.001151 | UNKNOWN | UNKNOWN | UNKNOWN | -100円 | UNKNOWN |

1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。

## 不確実性と固定判定

paired開催日bootstrap4000回/seed20261106。NLL2比較97.5%CI、ROI/共通1race利益差は2比較×2policy98.75%CI。無購入日/レースも保持し各反復で比率再計算、0投資反復はROI CI=null、単日はCI UNKNOWN。保存seed所与の標本変動であり、再学習分散や既読期間の全研究探索の多重性は解消しない。

| 比較 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| 相手88−V84（主） | 支持なし | 支持なし | 支持なし | 不通過 |
| 相手88−基準77（副） | 支持あり | 支持なし | 支持なし | 不通過 |

相手88−V84（主）の不通過条件: long_primary_roi_positive, long_primary_profit_positive, judged_nll_nonpositive。

相手88−基準77（副）の不通過条件: long_primary_roi_positive, long_primary_profit_positive。

最大5払戻をゼロにした感度診断（選択条件には使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 基準77 | -220,760円 |
| budget1000 | 馬場補正V84 | +218,930円 |
| budget1000 | 相手基準88 | -222,250円 |
| flat100 | 基準77 | +2,530円 |
| flat100 | 馬場補正V84 | +12,720円 |
| flat100 | 相手基準88 | -7,630円 |

精度支持はNLL差CI上端<0/点負、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通race利益差の両CI下端>0。次段階は両比較で長期NLL負/品質guard/主ROI利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。支持と点推定資格を分ける。

## 保存と再現性

主24booster＋smoke1×3round＋neutralAA1×300round＝計26、calibrator0。neutralは旧V84 2026seed1本体bytes/全頭raw/p bit一致。作者unit 77件/Ruffと独立synthetic/preflight/fullがPASS。実準備・smoke・AA・主24の各段階の成否/閉ログは証跡に保存する。

独立syntheticは22ケースPASS。初回はoracle sourceの余分な閉じ括弧1文字でimport停止し、実履歴読込/fit/score0。失敗source/閉ログを保存しroot独立診断後の限定retry1で修正・PASS。モデルや定数を変更した再試行ではない。

独立oracleは辞書で馬/surface履歴を再構成し、相手を別に列挙してstatistics.medianで自己除外中央値を計算する。Aの3値平均は古い→新しいscalar左加算の基本丸めrecipeを共有するが、作者builderはimportしない。target meanはmath.fsumでabs1e-10検算。全graph/4列/NaN/LAST/元全列bitsを照合し、float32差は診断とする。主学習前SHA固定後にcore/planを変更しない。

独立full PASS: 保存72本体の全頭sigmoid pをnative再推論し、新88/旧V84の保存rawを持つ48本体のmarginも照合。元77旧24はraw未保存なので全72のraw保存一致とは呼ばない。18購入条件/36race・day台帳、全精度/年度/CI/固定判定を照合。監査fit0。

本体/spec/receipt/全頭raw/p/全会計/source copies/閉ログ/最終SHAを保存。新特徴のglobal target-trained係数fit/rowwise regression fitは0。本番/DB/旧source・成果物を変更しない。既読開発期間でcan_adopt=false/eligible_for_verdict=false/untouched_holdout=false。

## 数値監査の範囲

独立graph/targetの最大float64絶対差=8.8817841970012523e-16、c==0の元z bitcopy検証=171551観測。参照slots3/graph2表と全監査数を一致確認。

| 集合 | 特徴 | float32差行数 | cast最大絶対差 | 最大ULP |
| --- | --- | --- | --- | --- |
| long | oc_spdfig_recent3 | 0 | 0.0 | 0 |
| long | oc_spdfig_last | 0 | 0.0 | 0 |
| long | oc_adjusted_share3 | 0 | 0.0 | 0 |
| long | oc_donor_count_mean3 | 0 | 0.0 | 0 |
| judged389 | oc_spdfig_recent3 | 0 | 0.0 | 0 |
| judged389 | oc_spdfig_last | 0 | 0.0 | 0 |
| judged389 | oc_adjusted_share3 | 0 | 0.0 | 0 |
| judged389 | oc_donor_count_mean3 | 0 | 0.0 | 0 |
| nearpost21 | oc_spdfig_recent3 | 0 | 0.0 | 0 |
| nearpost21 | oc_spdfig_last | 0 | 0.0 | 0 |
| nearpost21 | oc_adjusted_share3 | 0 | 0.0 | 0 |
| nearpost21 | oc_donor_count_mean3 | 0 | 0.0 | 0 |

float64数式一致とcast/native再現は別の契約。cast bit一致や近ゼロの木分岐まで不変とは主張せず、native72監査は作者の凍結入力から行う。主24本前のprotocolと全実行ログ/失敗履歴が証跡であり、本文で成功した結果だけを選び直さない。

## 証跡

- [docs/plan/opposition-clock-20261106.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/opposition-clock-20261106.md)
- [artifacts/opposition-clock-20261106/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/protocol.json)
- [artifacts/opposition-clock-20261106/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/input-summary.json)
- [artifacts/opposition-clock-20261106/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/fit-complete.json)
- [artifacts/opposition-clock-20261106/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/report.json)
- [artifacts/opposition-clock-20261106/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/replay-report.json)
- [artifacts/opposition-clock-20261106/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/decision.json)
- [artifacts/opposition-clock-independent-20261106/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-independent-20261106/preflight/result.json)
- [artifacts/opposition-clock-independent-20261106/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-independent-20261106/full/result.json)
- [artifacts/opposition-clock-20261106/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/completion-validation.json)
- [artifacts/opposition-clock-20261106/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/opposition-clock-20261106/completion-output-sha256.json)

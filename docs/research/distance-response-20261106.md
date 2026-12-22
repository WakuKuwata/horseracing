# 馬ごとの距離と速度の連続応答の検証

2026年11月6日。過去の検証結果を見直し、時間傾向も含めた距離応答4列を固定して24モデルで比較した。

## 結論

距離88−V84（主）: 勝者NLL差 -0.000196、長期主回収率差 -8.79pt、長期損益差 -352,670円、判断時損益差 +900円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=False。

距離88−基準77（副）: 勝者NLL差 -0.001274、長期主回収率差 1.96pt、長期損益差 +82,520円、判断時損益差 +2,770円。精度の統計的支持=True、長期ROIの支持=False、点推定の次段階候補資格=True。

両比較の次段階候補資格=False、精度とROIの共同支持=False。本番採用不可、未使用holdoutではない。現行6混合への自動延長0本。

## 候補比較と固定した仮説

独立担当と既往を横断し、①距離と速度の連続応答、②同レース相手の事前能力を基準にした時計評価、③前月末expanding再学習の順とした。市場log(q)offsetは060で既に評価済みなので新案としない。②はrelative timeとの近さと測定誤差、③は学習費用から今回は下げた。出生月・過去200mラップは原料と捕捉時点の確認が必要で下位とした。①だけを固定して完遂し、複数結果から選ばない。

距離帯率やjoint条件近傍平均は未経験距離への変化の方向を直接表さない。今回は同馬・同flat surfaceのcorrected zと距離を連続回帰する。距離延長と成長の共変動があるため、独立指摘に従い時間nuisance付き2変量centered ridgeとした。生理的適性や因果効果を同定するものではない。

原料は旧Vのcorrected z全747430観測と一意のrace metadata。exact ID/日付でsurfaceと距離を付与し、観測pool・z・元V7と旧全入力を不変に保つ。同馬、同canonical flat surface、R日<Tの有効zだけを使う。target結果・価格・当日/未来履歴は新4列に使わない。

x=距離m/400、xT=今走距離m/400、t=(R−T)/365、w=exp(−(T−R)/365)。weighted center後のSxx,Sxt,Stt,Sxz,Stzから、A=Sxx+5−Sxt²/(Stt+5)、βd=(Sxz−Sxt*Stz/(Stt+5))/A。λdistance=λtime=5を採点前固定。4列は①βd、②βd(xT−xbar)、③(xT−xbar)²/A、④(Σw)²/Σw²。③は支持の弱さの指標で、較正済み予測分散ではない。βtや時間projectionは追加しない。

true wを保持してridge momentsを計算し、means/neffだけmaxlogで安定化する。正規化重みでλの強さを変えない。全true w underflow時はS=0、βd=0、A=5、xbar/neffはmaxlogで定義。slope/deltaのみabs≤1e-12を+0へsnap。global target-trained係数fit/HPOは0だが、行ごとの局所2係数ridge計算は実施する。

surface aliasesはNFKC/strip後の芝/turf、ダ/ダート/dirt。goingは新4列へ使わない。valid targetで同surface履歴0ならslope/delta/leverage NaN・neff0。1観測/距離一定はslope/delta0でleverage公式を保つ。unsupported surface/不正距離なら4列全NaN。LAST=dr_last_observation_dateは最後のprior有効日で診断専用、Xに含めない。

新規性fixtureはT距離2000m、同z=[1,−1,.5,0]・age=[30,60,90,120]・surface/goingを固定し、距離A=[1600,2400,2800,2000]とB=[2400,1600,2800,2000]を比較する。各行のtarget距離絶対差は同じなので旧V7/recency平均/joint4は同一だが、距離係数とtarget deltaは異なる。旧全77pipelineを全て再計算してbit同一と証明したとは呼ばない。

## Coverageと情報の時点

| 集合 | 頭 | 対象条件不明 | 履歴なし | 局所ridge計算行 | 1観測 | 距離一定 | true w全underflow |
| --- | --- | --- | --- | --- | --- | --- | --- |
| judged389 | 5254 | 0 | 975 | 4279 | 621 | 955 | 0 |
| long | 918187 | 0 | 218611 | 699576 | 123723 | 202012 | 0 |
| nearpost21 | 265 | 0 | 71 | 194 | 53 | 84 | 0 |

旧全列/順序/dtype/float bitsを保持し、frameは旧欄＋4特徴＋LASTのみ。長期prepared918187行/64701raceを保つ。共通採点は長期2019〜2026-06-21の24855race/343883頭/807日、判断時389race/5254頭/15日、直前21race/265頭/1日。

履歴R<Tは全行検査済みだが、後から保存した原料の訂正・全target metadataの当時の捕捉時刻までは認証しない。判断時の価格は保存O_Jを保持し、距離/surface等の静的再構築が同時刻捕捉だったとはしない。nearpost旧保存欄も不変。旧Vの教師/clock/metadata・class混合z・物理馬場差の同定の留保を継承する。

## 同条件対照と長期精度

control=元143 weighted77、static=旧馬場補正V84、variant=V84+今回4列の88。主はvariant−static、副はvariant−control。保存対照48本体を再利用し、新88のみ3seed×2019〜2026の24本/300round。同じ2007開始/前年末cutoff・行順/辞書/OOF重みbytes/params/nativeを使う。3seed raw binary pを平均してから全STARTED fieldで和1正規化する。市場特徴を含むbinary初期screenで、現行joint/anchor6混合の増分ではない。

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 距離応答88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.927483 | 1.926405 | 1.926209 |
| 勝率ECE | 0.001283 | 0.001322 | 0.001254 |
| 勝率binary logloss | 0.203045 | 0.202943 | 0.202925 |
| 勝率Brier | 0.057306 | 0.057272 | 0.057267 |
| Top2 logloss | 0.320708 | 0.320607 | 0.320649 |
| Top3 logloss | 0.408689 | 0.408697 | 0.408741 |
| Top2 Brier | 0.098744 | 0.098702 | 0.098716 |
| Top3 Brier | 0.130723 | 0.130708 | 0.130742 |

Top2/3は同勝率からHarville λ=(1,1)で導いた診断で専用head/校正学習ではない。complete教師/非勝者同着の旧留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 基準77 | 4827 | 241 | 4,045,600円 | 4,320,740円 | +275,140円 | 106.80% | 268,040円 |
| budget1000 | 馬場補正V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | 距離応答88 | 4819 | 276 | 4,083,000円 | 4,440,660円 | +357,660円 | 108.76% | 146,940円 |
| flat100 | 基準77 | 4833 | 242 | 483,300円 | 535,420円 | +52,120円 | 110.78% | 25,900円 |
| flat100 | 馬場補正V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | 距離応答88 | 4821 | 276 | 482,100円 | 522,390円 | +40,290円 | 108.36% | 22,740円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 距離88−V84（主） | -0.000196 | [-0.001167, +0.000754] | -8.79 | [-29.16, +11.28]pt | -352,670円 | [-46.85, +18.58]円/race |
| 距離88−基準77（副） | -0.001274 | [-0.002498, -0.000123] | 1.96 | [-19.57, +23.12]pt | +82,520円 | [-31.63, +37.88]円/race |

strict EV>1.2。主budget1000はEV順最大10頭/100円単位均等floor/余り現金、副flat100は全該当100円。長期は100×保存確定側odds×y_winのproxy精算で、発走前実行利益ではない。DDは保存日/race ID順。副policyを結果後に主へ変更しない。

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 距離88−V84（主） | -0.000196 | [-0.001167, +0.000754] | -6.44 | [-28.10, +15.32]pt | -31,120円 | [-5.49, +2.96]円/race |
| 距離88−基準77（副） | -0.001274 | [-0.002498, -0.000123] | -2.43 | [-24.66, +21.01]pt | -11,830円 | [-4.77, +4.04]円/race |

## 年別結果

| 年 | NLL距離−V | NLL距離−基準 | ROI基準 | ROI V | ROI距離 |
| --- | --- | --- | --- | --- | --- |
| 2019 | 0.001461 | -0.003245 | 118.53% | 141.67% | 114.03% |
| 2020 | -0.000259 | 0.000202 | 90.42% | 62.98% | 93.18% |
| 2021 | 0.000013 | -0.003743 | 123.04% | 146.45% | 123.91% |
| 2022 | -0.000856 | 0.000084 | 95.40% | 109.27% | 120.22% |
| 2023 | -0.000743 | 0.000050 | 103.47% | 107.35% | 94.77% |
| 2024 | -0.000532 | -0.000417 | 85.21% | 105.82% | 102.62% |
| 2025 | -0.000960 | -0.002371 | 120.31% | 153.83% | 117.61% |
| 2026 | 0.000864 | -0.000188 | 126.21% | 159.51% | 101.79% |

## 判断時389レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 距離応答88 |
| --- | --- | --- | --- |
| 勝者NLL | 2.023508 | 2.015678 | 2.015297 |
| 勝率ECE | 0.008889 | 0.010237 | 0.011017 |
| 勝率binary logloss | 0.216444 | 0.215726 | 0.215737 |
| 勝率Brier | 0.060342 | 0.060159 | 0.060204 |
| Top2 logloss | 0.346416 | 0.345624 | 0.345746 |
| Top3 logloss | 0.444845 | 0.443823 | 0.444207 |
| Top2 Brier | 0.105810 | 0.105597 | 0.105664 |
| Top3 Brier | 0.142421 | 0.142118 | 0.142322 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 97 | 3 | 9,700円 | 3,270円 | -6,430円 | 33.71% | 6,770円 |
| flat100 | 馬場補正V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | 距離応答88 | 84 | 5 | 8,400円 | 4,740円 | -3,660円 | 56.43% | 4,670円 |
| budget1000 | 基準77 | 97 | 3 | 81,800円 | 32,700円 | -49,100円 | 39.98% | 53,500円 |
| budget1000 | 馬場補正V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | 距離応答88 | 84 | 5 | 66,900円 | 43,450円 | -23,450円 | 64.95% | 37,750円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 距離88−V84（主） | -0.000381 | [-0.006451, +0.005478] | 18.05 | [-10.10, +67.96]pt | +900円 | [-4.79, +12.80]円/race |
| 距離88−基準77（副） | -0.008211 | [-0.016201, -0.001507] | 22.72 | [+0.00, +68.96]pt | +2,770円 | [+1.98, +14.27]円/race |

保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。

| 購入入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| 距離88−V84（主） | 38/3 | 28/0 | 46/2 |
| 距離88−基準77（副） | 34/2 | 47/0 | 50/3 |

## 直前21レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 距離応答88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.455039 | 1.436173 | 1.457187 |
| 勝率ECE | 0.032018 | 0.032046 | 0.032099 |
| 勝率binary logloss | 0.175461 | 0.173723 | 0.175710 |
| 勝率Brier | 0.049403 | 0.048880 | 0.049425 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| flat100 | 馬場補正V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 距離応答88 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| budget1000 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 馬場補正V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 距離応答88 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 距離88−V84（主） | 0.021014 | UNKNOWN | 0.00 | UNKNOWN | +0円 | UNKNOWN |
| 距離88−基準77（副） | 0.002149 | UNKNOWN | UNKNOWN | UNKNOWN | -100円 | UNKNOWN |

1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。

## 不確実性と固定判定

paired開催日bootstrap4000回/seed20261106。NLL2比較97.5%CI、ROI/共通1race利益差は2比較×2policy98.75%CI。無購入日/レースも保持し各反復で比率再計算、0投資反復はROI CI=null、単日はCI UNKNOWN。保存seed所与の標本変動であり、再学習分散や既読期間の全研究探索の多重性は解消しない。

| 比較 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| 距離88−V84（主） | 支持なし | 支持なし | 支持なし | 不通過 |
| 距離88−基準77（副） | 支持あり | 支持なし | 支持なし | 通過 |

距離88−V84（主）の不通過条件: long_primary_roi_positive, long_primary_profit_positive。

距離88−基準77（副）の不通過条件: なし。

最大5払戻をゼロにした感度診断（選択条件には使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 基準77 | -220,760円 |
| budget1000 | 馬場補正V84 | +218,930円 |
| budget1000 | 距離応答88 | -123,840円 |
| flat100 | 基準77 | +2,530円 |
| flat100 | 馬場補正V84 | +12,720円 |
| flat100 | 距離応答88 | -18,320円 |

精度支持はNLL差CI上端<0/点負、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通race利益差の両CI下端>0。次段階は両比較で長期NLL負/品質guard/主ROI利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。支持と点推定資格を分ける。

## 保存と再現性

主24booster＋smoke1×3round＋neutralAA1×300round＝計26、calibrator0。neutralは旧V84 2026seed1本体bytes/全頭raw/p bit一致。作者unit 65件/Ruffと独立synthetic/preflight/fullがPASS。実準備・smoke・AA・主24の各段階の成否/閉ログは証跡に保存する。

独立oracleはmath.fsumのcentered momentsから2×2連立方程式を解き、作者Schur式をimportせず全新4列/NaN/LAST/旧全列bitsを検算。true weightsを保持し、float32 cast差は診断として記録する。主学習前のSHA凍結後にcore/planを変更しない。

独立full PASS: 保存72本体の全頭sigmoid pをnative再推論し、新88/旧V84の保存rawを持つ48本体のmarginも照合。元77旧24はraw未保存なので全72のraw保存一致とは呼ばない。18購入条件/36race・day台帳、全精度/年度/CI/固定判定を照合。監査fit0。

本体/spec/receipt/全頭raw/p/全会計/source copies/閉ログ/最終SHAを保存。局所ridgeは記述量計算でglobal target-trained係数fitは0。本番/DB/旧source・成果物を変更しない。既読開発期間でcan_adopt=false/eligible_for_verdict=false/untouched_holdout=false。

## 証跡

- [docs/plan/distance-response-20261106.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/distance-response-20261106.md)
- [artifacts/distance-response-20261106/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/protocol.json)
- [artifacts/distance-response-20261106/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/input-summary.json)
- [artifacts/distance-response-20261106/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/fit-complete.json)
- [artifacts/distance-response-20261106/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/report.json)
- [artifacts/distance-response-20261106/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/replay-report.json)
- [artifacts/distance-response-20261106/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/decision.json)
- [artifacts/distance-response-independent-20261106/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-independent-20261106/preflight/result.json)
- [artifacts/distance-response-independent-20261106/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-independent-20261106/full/result.json)
- [artifacts/distance-response-20261106/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/completion-validation.json)
- [artifacts/distance-response-20261106/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/distance-response-20261106/completion-output-sha256.json)

## 数値と監査の補足

主24本前に574 bindingsを固定。protocol SHA=33e4dbda6c1a8ecd7fae1bd2f3854163c33d86ab2e8e9e97ba9e02b313ad346c。準備は初回42.96秒、neutral AA初回32.86秒、smoke/AA/主学習/採点のモデル・数値処理は各初回。局所ridge descriptor計算は3集合合計704049行（oracleは独立に再計算）、global target-trained parameter fit0。

独立全新特徴のfloat64最大絶対差=1.7763568394002505e-14。slope/delta/neffのfloat32 cast差0。leverageだけlong 3503行、judged 26行、nearpost 1行でcast差があり、最大絶対差=6.3108873358076425e-31、最大ULP=223136973。xbarの微小丸め差がdx²へ入るゼロ付近の差で、固定abs1e-10契約は満たすがcast bit一致や木のゼロ付近分岐まで不変とは主張しない。後付けsnap/再fitは行わず、native72本の監査は作者の凍結入力から行った。

独立syntheticは初回unknown surfaceがpandas mapでNaNへ変換されるcaseのoracle guard不足で失敗。root診断後の限定retry1でguard1行を修正し21case PASS、作者featureは初めからisna guardがあり変更0。commonのNUMEXPR1追加とannual補助source追加は式不変として来歴を保存し、syntheticの再試行2回目はしていない。

作者27feature/prepare testsと38runner testsは初回PASS、再実行0。root report草案のwith文同一行E701だけRuffで失敗し、独立診断後AST同一の改行で限定Ruff retry1 PASS。初回result/manifestをattempt01名で保全したため、原manifestは当時layoutの記録で現在のglobal path mappingとして検証済みとは呼ばない。transitionとactive evidenceが移動後の原失敗bytes、before/after report source、初回tests/ruff・retryruffログを固定する。これは学習・数値結果の変更ではない。

全2026 replayのaccuracy_by_yearと独立aggregate、policy年別armsも追加のfit/score/bootstrap0で一致を確認した。本文生成後の本補足追加だけをfinal-report-notes-receipt.jsonで記録し、最終本文を二者レビューしてからcompletionを作る。

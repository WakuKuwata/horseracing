# 直近3実走と直近3有効時計を分ける速度表現の検証

2026年11月6日。未検証の1候補を固定し、3seed×8年の24モデルで比較した。

## 結論

実走88−V84（主）: 勝者NLL差 0.000245、長期主回収率差 -3.65pt、長期損益差 -146,860円、判断時損益差 -100円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=False。

実走88−基準77（副）: 勝者NLL差 -0.000833、長期主回収率差 7.10pt、長期損益差 +288,330円、判断時損益差 +1,770円。精度の統計的支持=False、長期ROIの支持=False、点推定の次段階候補資格=True。

両比較の次段階候補資格=False。精度とROIの共同支持=False。本番採用不可・未使用holdoutではない。自動追加96本/現行6メンバー混合への拡張は0本。

## 今回の候補を優先した理由

前回の条件別速度と相手初回次走はV84へのROI増分を確認できなかった。今回は既存speed figureが欠損実走を落としてから有効時計のrolling3を取る点を変える。近走の時計がないと古い時計が残る機序は、valid観測だけのKF/V、テン3F欠損学習、111/113の観測日齢2列では解消していない。前回opponent-nextもownV7自体は変えていなかった。独立調査も提案15を未解決の最有力と評価した。

次点は騎手×当該馬の既存騎乗経験/乗替相互作用、その次は騎手×調教師365日市場超過成績。後者はraw combo率との差はあるが市場残差系の負結果と疎性がある。今回この2案や欠測streak等を追加せず、合意した4列の1bundleだけを実行した。

## 固定した4列と時点

対象馬h/予測日Tについて、保存IDが同じ全surfaceの全STARTED履歴のR日<Tから最新3実走を先に取る。その中の有限な旧V補正zだけで平均を計算し、欠測枠を古い有効走で補充しない。取消は枠に入れず、中止・結果なし・時計/セル不足・障害でもSTARTEDなら枠へ残す。同日・未来・今走結果/価格は新特徴へ読まない。

新4列は①actual3_spdfig_mean=枠内有効z平均、②actual3_spdfig_valid_count=有効件数0〜3、③actual3_spdfig_valid_fraction=有効件数/min(3,過去STARTED数)、④actual_last_spdfig_missing=最新実走のz欠測1/有効0。実走0はmeanNaN/count0/fractionNaN/flagNaN、実走があり選定枠内の時計が全欠測ならmeanNaN/count0/fraction0/flag1。観測z=0は有限値として扱う。LAST=actual3_last_run_dateはz欠測でも最新実走日でXへ入れず、LAST<Tも入口で検査する。

fractionとcountには決定関係があり、4列が独立情報とは主張しない。時計欠測は中止だけでなく供給不足・計算条件・ID来歴を含み、馬の状態の悪さとは同定しない。元V7の値/観測pool/補正/欠測は変更せず、今回4列を追加する。

合成証明ではvalid時計をd10:z0/d20:z1/d30:z2、T100、過去実走総数5/最新実走d90欠測で固定。Aの欠測実走d15/d90、Bをd80/d90にすると、oldV7/有効時計列/最終有効日齢は同じでもactual3はA平均1.5/件数2/率2/3、B平均2/件数1/率1/3となる。最新欠測flagは双方1。既存のageを足すだけとは異なる情報を、結果を見る前に確認した。

## 原料・coverage・窓の差

保存race68,498、entry970,647、全STARTED965,617（取消5,030）。結果なしSTARTED14件も枠へ残す。旧V補正z全747,430観測をファイルbytesごと保持し再推定/0埋め/削除しない。全STARTEDとleft joinした6列のstarted-history.parquetを保存し、218,187実走にzがないことも事実として保持する。保存IDの別prefix同定や外部・保存期間前の未収録実走までは保証しない。

| 準備集合 | 頭 | 実走なし | 枠内時計あり | 実走あり枠内全欠測 | 最新実走の時計なし |
| --- | --- | --- | --- | --- | --- |
| judged389 | 5254 | 693 | 4546 | 15 | 201 |
| long | 918187 | 97054 | 746605 | 74528 | 176686 |
| nearpost21 | 265 | 54 | 211 | 0 | 9 |

| 集合 | old窓が古い実走を補充 | 有限平均のexact差 | 有限平均の差>1e-12 | NaN位置差 | 有限平均の最大絶対差 |
| --- | --- | --- | --- | --- | --- |
| judged389 | 415 | 1400 | 412 | 3 | 2.071180 |
| long | 203791 | 304756 | 192277 | 11514 | 4.707187 |
| nearpost21 | 4 | 39 | 4 | 0 | 0.167716 |

構造上の補充件数と平均値差を区別した。exact差には集計順の丸め差があり、1e-12超も診断表示だけで特徴値をsnap/丸めしていない。独立preflightで検証済みの作者meanと元Vrecent3から、補足helperで上記診断metadataも再計算した。新fit/統計再採点0。

元全列・順序・dtype・float bitsは不変。新4列と診断日付だけappendした。全準備2007〜2026-06-26は918,187行/64,701race、評価母集団は下表を維持。

| 評価集合 | 期間 | レース | 頭 | 開催日 |
| --- | --- | --- | --- | --- |
| 長期 | 2019〜2026-06-21 | 24855 | 343883 | 807 |
| 判断時 | 2026-08-15〜10-04 | 389 | 5254 | 15 |
| 直前 | 2026-10-31 | 21 | 265 | 1 |

全て参照済み開発期間の事後再構築。新特徴を当時捕捉済み、真の前向きholdoutとは呼ばない。元Vの物理馬場差の同定、過去結果/metadata訂正の有効時刻、未収録外部走等の留保を継承する。

## 同条件対照

control=元143 weighted77、static=旧馬場差V84、variant=V84+今回4列の88。前回joint/opponentの新4列や本体は使わない。主は新4列のV84への増分、副はV7も含む元77への全体差。旧77/V84保存本体各24を再利用し、新候補だけseed1/2/3×2019〜2026の24本・各300round。2007開始/前年末cutoff、行順・カテゴリ辞書・OOF重みbytes・params・LightGBM4.6.0 nativeを一致させる。3seed raw binary pを平均後全STARTED頭で和1へ正規化した1ensembleを評価する。市場特徴を含むbinary screenで、現行joint/anchor6混合の増分ではない。

## 長期精度

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 実走窓88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.927483 | 1.926405 | 1.926651 |
| 勝率ECE | 0.001283 | 0.001322 | 0.001173 |
| 勝率binary logloss | 0.203045 | 0.202943 | 0.202965 |
| 勝率Brier | 0.057306 | 0.057272 | 0.057279 |
| Top2 logloss | 0.320708 | 0.320607 | 0.320605 |
| Top3 logloss | 0.408689 | 0.408697 | 0.408632 |
| Top2 Brier | 0.098744 | 0.098702 | 0.098707 |
| Top3 Brier | 0.130723 | 0.130708 | 0.130699 |

主はwinner NLL。Top2/3は同じ勝率からHarville λ=(1,1)で導いた診断で、専用headや校正器を学習した結果ではない。元complete-results集合と非勝者同着の留保を継承する。

## 長期回収率

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| budget1000 | 基準77 | 4827 | 241 | 4,045,600円 | 4,320,740円 | +275,140円 | 106.80% | 268,040円 |
| budget1000 | 馬場補正V84 | 4822 | 273 | 4,048,000円 | 4,758,330円 | +710,330円 | 117.55% | 326,340円 |
| budget1000 | 実走窓88 | 4782 | 258 | 4,054,800円 | 4,618,270円 | +563,470円 | 113.90% | 229,020円 |
| flat100 | 基準77 | 4833 | 242 | 483,300円 | 535,420円 | +52,120円 | 110.78% | 25,900円 |
| flat100 | 馬場補正V84 | 4825 | 273 | 482,500円 | 553,910円 | +71,410円 | 114.80% | 37,850円 |
| flat100 | 実走窓88 | 4783 | 258 | 478,300円 | 555,140円 | +76,840円 | 116.07% | 24,780円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 実走88−V84（主） | 0.000245 | [-0.000613, +0.001099] | -3.65 | [-25.13, +18.96]pt | -146,860円 | [-40.58, +30.63]円/race |
| 実走88−基準77（副） | -0.000833 | [-0.002017, +0.000328] | 7.10 | [-15.67, +29.55]pt | +288,330円 | [-25.12, +48.00]円/race |

strict EV>1.2。長期主budget1000はEV順最大10頭へ100円単位均等floor、余り現金。副flat100は全該当100円。長期は保存確定側odds×勝者による参考決済で、発走前に実行できた利益ではない。DDは保存日付/race_id順。

事前固定の副flat100の比較区間も併記する。点推定が主と逆方向でも主へ昇格せず、改善支持と点上昇を区別する。

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 実走88−V84（主） | 0.000245 | [-0.000613, +0.001099] | 1.27 | [-19.22, +25.01]pt | +5,430円 | [-3.68, +4.79]円/race |
| 実走88−基準77（副） | -0.000833 | [-0.002017, +0.000328] | 5.28 | [-18.89, +29.87]pt | +24,720円 | [-3.68, +5.72]円/race |

## 年別結果

| 年 | NLL実走−V | NLL実走−基準 | ROI基準 | ROI V | ROI実走 |
| --- | --- | --- | --- | --- | --- |
| 2019 | 0.000553 | -0.004153 | 118.53% | 141.67% | 110.02% |
| 2020 | 0.000275 | 0.000736 | 90.42% | 62.98% | 94.47% |
| 2021 | 0.000424 | -0.003332 | 123.04% | 146.45% | 171.99% |
| 2022 | -0.001289 | -0.000349 | 95.40% | 109.27% | 95.13% |
| 2023 | 0.002563 | 0.003356 | 103.47% | 107.35% | 108.74% |
| 2024 | -0.000485 | -0.000370 | 85.21% | 105.82% | 101.03% |
| 2025 | -0.000337 | -0.001748 | 120.31% | 153.83% | 97.35% |
| 2026 | 0.000272 | -0.000780 | 126.21% | 159.51% | 164.07% |

## 判断時389レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 実走窓88 |
| --- | --- | --- | --- |
| 勝者NLL | 2.023508 | 2.015678 | 2.015976 |
| 勝率ECE | 0.008889 | 0.010237 | 0.009956 |
| 勝率binary logloss | 0.216444 | 0.215726 | 0.215806 |
| 勝率Brier | 0.060342 | 0.060159 | 0.060225 |
| Top2 logloss | 0.346416 | 0.345624 | 0.345569 |
| Top3 logloss | 0.444845 | 0.443823 | 0.443589 |
| Top2 Brier | 0.105810 | 0.105597 | 0.105635 |
| Top3 Brier | 0.142421 | 0.142118 | 0.142126 |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 97 | 3 | 9,700円 | 3,270円 | -6,430円 | 33.71% | 6,770円 |
| flat100 | 馬場補正V84 | 74 | 2 | 7,400円 | 2,840円 | -4,560円 | 38.38% | 5,300円 |
| flat100 | 実走窓88 | 75 | 2 | 7,500円 | 2,840円 | -4,660円 | 37.87% | 5,500円 |
| budget1000 | 基準77 | 97 | 3 | 81,800円 | 32,700円 | -49,100円 | 39.98% | 53,500円 |
| budget1000 | 馬場補正V84 | 74 | 2 | 61,900円 | 28,400円 | -33,500円 | 45.88% | 41,900円 |
| budget1000 | 実走窓88 | 75 | 2 | 59,000円 | 28,400円 | -30,600円 | 48.14% | 41,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 実走88−V84（主） | 0.000298 | [-0.006979, +0.007600] | -0.51 | [-13.87, +23.95]pt | -100円 | [-6.17, +4.05]円/race |
| 実走88−基準77（副） | -0.007532 | [-0.015384, +0.000450] | 4.16 | [-14.49, +47.07]pt | +1,770円 | [-0.73, +9.95]円/race |

判断時主flat100、副budget1000。保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。15開催日の少標本。DDは日付/保存発走時刻/race_id順。

| 判断時購入入替 | 追加件数/的中 | 除外件数/的中 | 共通件数/的中 |
| --- | --- | --- | --- |
| 実走88−V84（主） | 25/0 | 24/0 | 50/2 |
| 実走88−基準77（副） | 28/0 | 50/1 | 47/2 |

## 直前21レース

| 指標（小さい方がよい） | 基準77 | 馬場補正V84 | 実走窓88 |
| --- | --- | --- | --- |
| 勝者NLL | 1.455039 | 1.436173 | 1.455268 |
| 勝率ECE | 0.032018 | 0.032046 | 0.024555 |
| 勝率binary logloss | 0.175461 | 0.173723 | 0.175444 |
| 勝率Brier | 0.049403 | 0.048880 | 0.049330 |
| Top2 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 logloss | UNKNOWN | UNKNOWN | UNKNOWN |
| Top2 Brier | UNKNOWN | UNKNOWN | UNKNOWN |
| Top3 Brier | UNKNOWN | UNKNOWN | UNKNOWN |

| 購入規則 | 条件 | 買い目 | 的中 | 賭金 | 払戻 | 損益 | 回収率 | 最大DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat100 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| flat100 | 馬場補正V84 | 1 | 0 | 100円 | 0円 | -100円 | 0.00% | 100円 |
| flat100 | 実走窓88 | 3 | 0 | 300円 | 0円 | -300円 | 0.00% | 300円 |
| budget1000 | 基準77 | 0 | 0 | 0円 | 0円 | +0円 | — | 0円 |
| budget1000 | 馬場補正V84 | 1 | 0 | 1,000円 | 0円 | -1,000円 | 0.00% | 1,000円 |
| budget1000 | 実走窓88 | 3 | 0 | 2,000円 | 0円 | -2,000円 | 0.00% | 2,000円 |

| 比較 | NLL差 | NLL 97.5%CI | 回収率差pt | 回収率 98.75%CI | 合計損益差 | 1race損益差 98.75%CI |
| --- | --- | --- | --- | --- | --- | --- |
| 実走88−V84（主） | 0.019095 | UNKNOWN | 0.00 | UNKNOWN | -200円 | UNKNOWN |
| 実走88−基準77（副） | 0.000229 | UNKNOWN | UNKNOWN | UNKNOWN | -300円 | UNKNOWN |

1開催日の診断。開催日CIとTop2/3はUNKNOWN。無購入ROIはnullで0%や改善成功とはしない。

## 不確実性と固定判定

paired開催日bootstrap4,000回、seed20261106。NLL2比較の97.5%CI、ROIと共通1race利益差は2比較×2policyの98.75%CI。無購入日/レースを共通母数へ残し、ROI比を各反復で再計算する。0投資反復があればROI CI=null。保存モデル/seed所与の標本変動で、再学習分散や全研究探索の多重性を解消しない。

| 比較 | 精度 | 長期ROI | 判断時ROI | 次段階候補資格 |
| --- | --- | --- | --- | --- |
| 実走88−V84（主） | 支持なし | 支持なし | 支持なし | 不通過 |
| 実走88−基準77（副） | 支持なし | 支持なし | 支持なし | 通過 |

実走88−V84（主）の不通過条件: long_nll_negative, long_primary_roi_positive, long_primary_profit_positive, judged_nll_nonpositive, judged_primary_profit_nonnegative。

実走88−基準77（副）の不通過条件: なし。

最大5払戻をゼロにした感度診断（選択条件には使わない）:

| 規則 | 条件 | 損益 |
| --- | --- | --- |
| budget1000 | 基準77 | -220,760円 |
| budget1000 | 馬場補正V84 | +218,930円 |
| budget1000 | 実走窓88 | +55,470円 |
| flat100 | 基準77 | +2,530円 |
| flat100 | 馬場補正V84 | +12,720円 |
| flat100 | 実走窓88 | +7,160円 |

## 保存・検証・実費

新boosterは主24本＋smoke1本3round＋neutral A/A1本300round＝計26本、calibrator0。実準備・モデル接続smoke・A/A・主学習は各初回。A/Aは旧V84 2026seed1本体bytes/全頭raw/pを完全再現した。70専用テスト/Ruffと独立29synthetic PASS。

専用features/prepare unit初回は完全空fixtureのID型推論不整合で30PASS/1FAIL、fit/実採点0。原source/全live閉ログ/失敗receiptを保存し、独立pandas probe診断後にfixture IDを文字列型へ統一するだけの限定retry1回で31PASSした。features.py本体は初回sourceからbyte不変、特徴数式・定数を変えていない。研究prepareにはunit証跡をSHAへ含める入力列挙だけを追加し、最終全70unitでも検証した。

最終閉鎖前に、初回unit保存manifestが自己項目1件へ空ファイルのSHAを記載している不整合を検出した。原一覧を修正せず、自己項目以外の7資料が全て一致し、外側17項目と本学習前578bindingが原一覧の実bytesを正しく固定していることを独立補足で確認した。元一覧全体を自己整合PASSとは呼ばず、最終validationのmetadata_exceptionsへ自己項目だけの不備を明示する。特徴・モデル・入力・集計・判定は不変で、追加fit/統計再採点0。補足: [unit archive manifest review](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-independent-20261106/unit-archive-manifest-review/result.json)。

主学習前に578 input/source bindingsをSHA固定。以後core/plan/params変更0。独立preflightは全965,617historyの6列、全918,187+5,254+265行の新4列/NaN/LAST/旧全列bits/監査件数を別の辞書/bisect/math.fsum式で検算した。float64最大8.882e−16≤1e−10、float32cast差は全cohort0。元747,430観測poolと実走選択時点も一致する。

独立fullは新旧72本体の全頭保存sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを照合してPASS。元77旧24には保存rawがなく、全72の保存raw parityとは呼ばない。18購入条件と36race/day台帳、全精度/年度別/CI/固定判定も照合し、監査fit0。

モデル本体/spec/receipt/全頭raw/p/全会計・閉ログ・source copies/最終SHAを保存。本番・DB・旧source/成果物・外部取得・購入・自動化の変更0。

## 証跡

- [docs/plan/actual3-speed-20261106.md](/Users/kuwatawaku/workspace/horseracing/docs/plan/actual3-speed-20261106.md)
- [artifacts/actual3-speed-20261106/protocol.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/protocol.json)
- [artifacts/actual3-speed-20261106/input-summary.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/input-summary.json)
- [artifacts/actual3-speed-20261106/fit-complete.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/fit-complete.json)
- [artifacts/actual3-speed-20261106/report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/report.json)
- [artifacts/actual3-speed-20261106/replay-report.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/replay-report.json)
- [artifacts/actual3-speed-20261106/decision.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/decision.json)
- [artifacts/actual3-speed-independent-20261106/preflight/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-independent-20261106/preflight/result.json)
- [artifacts/actual3-speed-independent-20261106/recent3-comparison-review/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-independent-20261106/recent3-comparison-review/result.json)
- [artifacts/actual3-speed-independent-20261106/full/result.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-independent-20261106/full/result.json)
- [artifacts/actual3-speed-20261106/completion-validation.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/completion-validation.json)
- [artifacts/actual3-speed-20261106/completion-output-sha256.json](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-20261106/completion-output-sha256.json)

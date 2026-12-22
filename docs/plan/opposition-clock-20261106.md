# 過去走相手の事前能力を基準にした時計の再評価

2026年11月6日。ユーザー指定の1候補を固定し、予測日より前の情報だけで精度と回収率を検証する。新規研究source/docs/artifactsのみ。本番、DB、旧source/成果物は変更しない。

## 既往との差と独立レビュー

既往のVは他レースの時計残差から同日馬場差proxyを作る。相手次走法は過去Rの後のSからRを見直す。BTは順位履歴、rel_timeはR内の時計差である。今回はR内の相手の実時計とその相手のR以前の能力を対応させ、focal hの時計を再評価する。R以前の相手能力だけで基準を置くので、相手次走のS>R情報は使わない。直前のdistance-response追加は継続不通過であり、その4列や88モデルを加算せず元V84へ今回4列だけを追加する。

AGENTS.mdに従い独立担当が式・符号・時点グラフ・新規性をレビューした。Aには再評価z*を再帰投入せず固定V corrected zを使う提案を採用。targetの観測選択は元V7と同じ全surface/最新3validまで揃え、履歴選択の変更を混ぜない。独立指摘に従いlow-supportと観測median0を分け、n1/2もcountとmaxpeerSを保存する。

補正は相手の不調/成長/クラス混合尺度のずれも含む。真のpaceや物理的時計水準を同定したとは呼ばない。定数・特徴・期間・seed・購入規則は採点前に固定し、結果で選び直さない。

## 原料と厳密な時点

旧track-variant-20261104のcorrected z全747430観測とhistory-class-metadataを固定し、exact race_id/暦日でsurfaceを付ける。元観測pool/z/時計/セル/V補正を一切変えない。canonical surfaceはNFKC/strip後のexact芝/turf→turf、ダ/ダート/dirt→dirt。他はnonflat/unsupportedとして相手補正0、元zを保持する。

flat観測(o,R)ごとに、同馬・同canonical surfaceのS日<R日の最新3valid V zを使う。3観測未満はA_o,R=NaN、3以上でA_o,R=mean(z_o,S1,z_o,S2,z_o,S3)。同日観測は全除外。馬IDは保存stringそのまま。Aの推定にz*を使わず、相手のR以後の成績/オッズ/targetラベルを読まない。

Vのz_SがS日全体の他レースを参照していてもS日<R日、Rのz_Rと同日他レースもR日<T日なら今回の履歴時点契約を満たす。全original V生成の留保は継承する。時点関係は各参照についてS<R<Tで、予測日Tと同日の結果を除く。

## 固定した補正と保存グラフ

focal hのRにおいて、同Rのo!=hでA_o,Rがfiniteの相手をdonorとする。全original観測はfinite z。e_o,R=z_o,R−A_o,R、n_h,R=donor数、m_h,R=median(e_o,R)。n>=3ならc_h,R=n/(n+3)*clip(m_h,R,−2,+2)、n<3ならc=exact0。再評価z*_h,R=z_h,R−c_h,R。clipはz尺度の残差にかけ、最後のz*はclipしない（±7まで許容）。c==0のz*は元zのbitcopyとし逆算/後付けsnapをしない。medianは通常の偶数中央2値平均。補正可能かはn>=3で判定し、median0でもeligible=trueとする。

自己hのz_R/A_h,Rは自身のcへ使わない。donorが1/2しかいない場合もn/m/maxpeerSを診断として保持しc0。n0はmedianNaN/maxpeerSNaT。nonflatはn0/c0/z*元z。

各観測のA/prior count・最新から1/2/3のsource race IDs/暦日・maxSを保存し、3未満でも存在slotsを残す。相手n/m/c/z*/maxpeerSも保存する。全観測のA/eと同Rのexact IDから自己除外したdonor集合を復元可能にし、全h×oの巨大な展開は不要。元欄はbit不変、派生欄だけ別名追加。厳密なS<Rと各target LAST<Tを監査する。

## 追加する4列

各target(h,T)について、旧V7と同じ全surfaceのvalid V観測R<Tから最新最大3を選ぶ。same-surface絞込みやactual STARTED3への変更を加えない。

- oc_spdfig_recent3: 選択したz*の平均。
- oc_spdfig_last: 最新z*。
- oc_adjusted_share3: 選択した観測のうちn>=3の割合。
- oc_donor_count_mean3: 選択したnの平均。n1/2も含む。

履歴0ならmean/last NaN、share/count0、LAST NaT。oc_last_observation_dateは最新選択Rの暦日で診断専用・Xには使わない。targetsurface/going/distanceの条件は新特徴計算に使わない。新4列はfloat64、frameは元全欄＋4列＋LASTだけ。新特徴計算のglobal係数fit/HPO0、決定論的prior/median算出は監査件数を別に記録する。4列の個別有効性や補正とsupportの因果効果を分離した実験とは呼ばずbundle増分とする。

## 合成契約と独立検証

focal hのR z=.2、相手a/b/cのR z=[.1,.2,.3]を固定し、その相手のR前3走をcaseA全部0、caseB全部1にする。n3でAはc=.1/z*=.1、Bはc=−.4/z*=.6。Rの時計/順位、全focal履歴、R後相手初回次走を不変にして、新再評価だけ変わることを確認する。BTは同rankで過去時計だけshiftする。固定V観測層の新規性であり、元77/元Vのraw全pipelineのbit同一を証明したとは呼ばない。

自己hのpriorやR zだけ変えてc_hが変わらないこと、他馬側cがhをdonorに使うなら変わり得ることを分ける。相手のR当日/未来の追加でA不変、T日/未来の変更でtarget特徴不変、permutation不変、別surface/S<R/unknown/lowcount/median0/奇偶数/符号/clip/±7/nohistory/fallbackbitcopyをテストする。

独立oracleは作者builder/学習/scorerをimportせず別実装でgraph全747430観測と全新特徴を検算。float64 abs1e-10、NaN/参照日一致、float32 cast差件数/maxabs/ULPを診断として保存しbit一致や1ULPを要求しない。旧全列/順序/dtype/float bits一致、全cohort件数維持を要求する。

## 同条件対照・学習・保存

control=元143 weighted77、static=旧V84、variant=V84+今回4列の88。主variant−static、副variant−control（V7も含む差）。旧77/V84各24保存本体を再利用し、新88だけ3seed(1/2/3)×2019〜2026の24本をbinary300round、2007開始/前年末cutoff、同学習行順/カテゴリ辞書/OOF重みvector bytes/params/native LightGBM4.6.0 SHA50f62eef…a92で学習する。

smoke1本3round、neutralAA1本300roundを別計上して計26booster/calibrator0。AAは追加4列を使わず旧2026seed1 V84本体bytes/raw/pへ一致させる。本体/spec/receipt/全頭raw/p/actualround/runtime/source/inputSHAを保存し再読込予測bit一致を要求する。3seed raw binary pを先に平均、その後全STARTED field和1正規化して1ensembleを評価。現行joint/anchor6混合の増分を検証済みとはしない。

prepared918187行/64701race、長期2019〜2026-06-21の24855race/343883頭/807日、判断時389race/5254頭/15日、nearpost21race/265頭/1日を保持する。後から再構築した新特徴であり、target静的metadataの当時の捕捉時刻や後日訂正を全て認証しない。判断時O_J価格は保存値を維持し、nearpostの旧保存欄も不変。既読開発期間でuntouched_holdout=false。

## 精度・購入会計・固定判定

主精度は長期winner NLL、win binaryLL/Brier/equal-mass10 ECE、同winのHarville λ=(1,1)由来Top2/3 LL/Brierを診断表示。専用Top2/3 headや校正を学習したと呼ばない。complete教師と非勝者同着の旧留保を継承し、nearpostはTop2/3 UNKNOWN。全cohort・年度・両比較を報告する。

strict EV>1.2。長期主budget1000はEV順最大10頭、同点馬番/馬ID、100円単位均等floor、余り現金。副flat100は全該当100円。判断時主flat100/副budget1000。判断時・nearpostは公式payout_yen精算、placeholder wonを使わない。長期は100×確定側odds×y_winのproxy精算で発走前の実行利益ではない。3cohort×3arm×2policyの18条件・全頭/race/day台帳を保存する。

paired開催日bootstrap4000/seed20261106。NLL2比較97.5%CI、ROI/共通1race利益差は2比較×2policy98.75%CI。無購入日/raceを共通母数に残し、ROI比は各反復で再計算、0投資反復ならROI CI=null、単日は全CI UNKNOWN。保存3seed所与の標本変動で、再学習分散・全研究探索の多重性は解消しない。

精度支持はNLL差<0/CI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通1race利益差の両CI下端>0。次段階の点推定資格は両比較で長期NLL負/品質guard/主ROI利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。支持と点推定資格を分ける。今回有限24本screenまで完遂し、結果で列/定数/期間/seed/買い方を選び直さず、自動96本/6混合への延長0。本番採用不可 can_adopt=false/eligible_for_verdict=false。

## 実行証跡

source scripts/roi_explore/opposition_clock_20261106/、QA source scripts/roi_explore/opposition_clock_independent_20261106/、OUT artifacts/opposition-clock-20261106/、QA artifacts/opposition-clock-independent-20261106/。準備前と本学習前にsource/計画/tests/入力/旧対照/runtimeをSHA固定、準備・unit・smoke・AA・独立preflight PASS後に主24学習。独立fullは全新旧72本体pと保存raw48、全会計/指標/CI/固定判定を検算する。2026 replay年度aggregate witnessはfit/score/bootstrap0。

全agent合計max2heavy・各native/BLAS/NUMEXPR1thread。実行はrootが統括する。失敗source/log/outputを保全し再試行前に独立診断、限定retry1まで。manifest自己参照を禁止、開いている実行logを自身へhashしない。補助report/review sourceは主数値coreへ追加せず最終source保存へ含め、QA auxiliaryは初めからsubdirへ配置する。最終報告 docs/research/opposition-clock-20261106.md と全source/閉ログ/最終SHAを保存する。

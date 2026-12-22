# 馬別の距離と速度の連続応答を過去情報だけで追加する検証

2026年11月6日。研究用の新規source・docs・artifactsだけを追加する。本番、DB、既存source・成果物は変更しない。

## 既往と候補の優先順位

正規化・締切オッズ変化・bagging・相対能力・脚質統一・テン3F欠損学習・速度KF・strict-past集計・異質混合・Vの6混合増分と下流再fit・joint条件集約・相手の初回次走・直近3実走・騎手馬経験は、精度と回収率の同時改善を確認していない。旧判定は保持する。旧060は市場log(q)をoffsetにするrace-softmaxを19fold評価済みなので、新案と数えない。

優先1は馬別距離とV補正速度の連続応答である。既存の距離帯率、周辺相対能力、条件kernel平均とは違い、距離の傾きと今走距離への方向付き外挿、距離支持の弱さを表す。優先2は過去走Rの同レース相手のR以前の能力を基準に時計共通残差を引く方法。Vの別レース馬場差と相手次走とは異なるが既存relative timeとの近さと測定誤差がある。優先3は前年末固定モデルと前月末expanding再学習の制御比較で、既往の短期窓や時間減衰とは介入が異なるがfit費用が高い。出生月・過去200mラップは原料の供給と当時の取得時点を確認する必要があり今回は下げる。

AGENTS.mdに従い独立担当が既往資料を横断し優先順位を提案した。rootは成長と距離延長の共変動を問題として確認し、独立提案の時間nuisance付き2変量centered ridgeを採用する。単変量傾きを採点後に変更する探索は行わない。正則化値や4列を結果前に固定する。時間交絡を完全に除いた生理的距離適性や因果効果とは呼ばない。

## 原料と時点

旧track-variant-20261104のcorrected z全747430観測とhistory-class-metadataを固定する。race_id一意・exact暦日で距離とsurfaceを付与し、観測pool・z・時刻・セル・元Vを変えない。馬IDは保存stringそのまま。同一馬・同一canonical flat surfaceで観測日R<Tの有効zだけを使い、同日・未来を全除外する。対象走の結果や価格を新4列の計算に使わない。

surfaceはNFKC/strip後のexact aliasesで芝/turf、ダ/ダート/dirt。他はunsupported。targetは既知flat surfaceと有限正距離を要求する。goingは新4列に使わない。旧入力列は変えない。履歴の原料と判断時metadataは後から保存した情報を含み、target条件の当時の捕捉時刻まで認証したとはしない。予測日より前の履歴のみを使うことと当時同じ入力を得たことは分けて報告する。

## 固定した計算

各prior observationについて x_j=距離m/400、xT=今走距離m/400、t_j=(R_j−T)/365、w_j=exp(−(T−R_j)/365)。365日はe-folding time。weighted meansでx,t,zを中心化し、Sxx=Σw(x−xbar)^2、Sxt=Σw(x−xbar)(t−tbar)、Stt=Σw(t−tbar)^2、Sxz=Σw(x−xbar)(z−zbar)、Stz=Σw(t−tbar)(z−zbar)。λdistance=λtime=5を固定し、

A=Sxx+5−Sxt²/(Stt+5)、βd=(Sxz−Sxt*Stz/(Stt+5))/A。

追加4列は次で固定する。

- dr_distance_slope = βd（時間nuisanceと同時推定した距離係数）。
- dr_target_delta = βd*(xT−xbar)。
- dr_target_leverage = (xT−xbar)^2/A（正則化した距離支持の弱さ。較正済み予測分散ではない）。
- dr_effective_n = (Σw)^2/Σw²。

βtや時間projectionを新特徴に加えない。目的変数を使ったglobal fit/HPOは0だが、各履歴からの局所2係数ridge計算は実施し、descriptor計算件数を記録する。true wを用い、ridgeのSをmaxlogで再正規化してλの意味を変えない。means/neffはmaxlogで安定化可能。true wが全underflow0ならS=0、βd=0、A=5とし、xbarとneffはmaxlog重みから定義する。slope/deltaだけabs≤1e-12を+0へsnapし、leverage/neffを後付け丸めしない。

valid targetで同surface観測0ならslope/delta/leverage NaN、neff0、LAST NaT。1観測や距離一定ならslope/delta0、leverageは公式を保つ。unsupported targetは4列全部NaN/LAST NaT。最後の有効prior日dr_last_observation_dateは診断列でXから除外する。

## 新規性と独立検算

今走2000m、z=[1,−1,.5,0]、age=[30,60,90,120]、同surface/同going、距離A=[1600,2400,2800,2000]とB=[2400,1600,2800,2000]を固定する。各rowのtarget距離の絶対差は等しく、旧V7・recency平均・joint4全列は同一だが、今回の距離係数/今走deltaは異なることをテストする。単なるkernel平均の言い換えではないことを合成契約で確認する。

独立oracleは作者Schur式を使い回さず、math.fsumでcentered momentsを作り2×2連立方程式を解く。全新特徴float64 abs1e-10/NaN/参照日を検算、旧全列/順序/dtype/float bits一致を検査。float32差は診断として記録し普遍bit一致や1ULPを要求しない。同日未来追加、対象結果改変、並び替え、未知surface/距離、nohistory、1観測、距離一定、時間と距離の共変動、underflowを検査する。

## モデル・対象・保存

control=元143 weighted77、static=保存V84、variant=V84+4の88。主比較variant−static、副比較variant−control。元77/V84各24保存本体を再利用し、新88だけseed1/2/3×2019〜2026の24本、binary300round、2007開始/前年末cutoff、同学習順/辞書/重みvector bytes/params/native LightGBM4.6.0 SHA50f62eef…a92で学習する。smoke1本3roundとneutralAA1本300roundは別計上、計26booster/calibrator0。neutralは追加4列を使わず旧2026seed1の本体bytes/raw/pへbit一致させる。

旧prepared918187行、長期2019〜2026-06-21の24855race/343883頭/807日、判断時389race/5254頭/15日、nearpost21race/265頭/1日を保持する。旧欄の価格/供給来歴は引き継ぎ、新4列は後から履歴を再構築したと明記する。モデル本体・spec・receipt・全頭raw/p・実round/runtime/source/input SHAを保存しnative再読込bit一致を要求する。3seed raw binary確率を先に平均し、その後全STARTED field内和1正規化して1ensembleを評価する。

## 精度・回収率と継続条件

長期winner NLLが主精度、win binaryLL/Brier/equal-mass10 ECE、同winのHarville λ=(1,1)からTop2/3 LL/Brierを診断として併記する。Top2/3専用headを学習した改善とはしない。長期・判断時・nearpost・年度・両比較を全報告、nearpost Top2/3が不足ならUNKNOWN。

strict EV>1.2。長期主budget1000（EV降順最大10、同点馬番/馬ID、100円単位均等floor、余り現金）、副flat100。判断時主flat100、副budget1000。判断時/nearpostは公式payout_yen精算、placeholder wonを使わない。長期は100×保存確定側odds×y_winのproxy精算。3cohort×3arm×2policyの全頭/race/day台帳を保存。長期の保存確定側オッズproxyは発走前の実現利益ではない。判断時入力の全metadataの捕捉時刻は未認証。

paired開催日bootstrap4000/seed20261106。NLLは2比較を考慮した97.5%CI、ROI/利益は2比較×2policyで98.75%CI。無購入race/dayも共通母数、ROIは各反復で比率再計算、0投資反復はROI CI=null、単日はCI UNKNOWN。保存3seed所与の標本変動であり、再学習分散・既読開発期間の候補探索全体の多重性は解消しない。

精度支持はNLL差<0かつCI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。ROI支持は長期主ROI差と共通1race利益差の両CI下端>0。次段階の点推定資格は両比較で長期NLL負/品質guard/主ROI・利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。個別支持と次段階資格を分ける。有限24本screenだけを完遂し、今回結果で定数/列/seed/期間/混合比を選ばず、自動96本/6混合へ延長しない。すべてcan_adopt=false/eligible_for_verdict=false/untouched_holdout=false。

## 実行と凍結

source scripts/roi_explore/distance_response_20261106/、QA source scripts/roi_explore/distance_response_independent_20261106/、OUT artifacts/distance-response-20261106/、QA OUT artifacts/distance-response-independent-20261106/。準備前と本学習前に原料・source・計画・tests・旧対照・runtimeをSHA固定。全特徴/旧列、smoke/neutral、独立preflight PASS後に24本へ進む。全新旧72native本体・全頭確率/会計/指標/CI/判定/2026 replayを独立照合。全agent合計max2heavy、各native/BLAS/NUMEXPR1thread。失敗source/log/outputを保全し再試行前に独立診断、限定retry1回まで。最終source・閉じたlogをSHAに含め、manifest自己参照は禁止。最終report docs/research/distance-response-20261106.md。

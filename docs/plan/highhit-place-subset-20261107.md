# 複勝着内集合を直接学習する較正の有限増分検証

2026年11月7日。blockedからの再開後、複勝を目的とする未検証の増分を1案だけ固定する。**分布そのものは新規ではない。** [旧joint診断](prereg-joint-calibration.md) §5の正規化独立積とθ=0のweighted-k-subset分布は同一。新しい比較は、実際の着内集合から過去年だけで1/2係数を学習し、q-only対照への原6mix複勝残差の増分を公式複勝で測ること。p_placeも原6mix勝率＋過年λの派生であり、新しい独立情報の追加とは呼ばない。旧PL-top3は順序付きstage損失から勝率を学習し単勝EVで精算しており、今回のunordered集合目標・複勝精算とは異なる。低期待の有限screenであり、成功するまで自由度や閾値を増やさない。

## 入力と時点

- `artifacts/highhit-win-place-20261107/win_proxy.parquet` の全頭確率・教師、原19,106レース/261,443頭。
- 全馬の価格は `artifacts/highhit-inventory-20261107/db-results.parquet` のstarted fieldからrace_id/horse_id/馬番/日付/頭数を完全一致させて結ぶ。負け馬価格をreturnから逆算しない。q=(1/O)/Σ(1/O)、Oは保存確定単勝proxy。
- 価格逆数和<1の25raceは全頭を主train/qualityから除外し、原preparedには理由とflagを残す。主19,081race/261,152頭。999.9は現highhitの有効上限値を継承し、5頭/5raceのcap flagを保存。旧joint診断の番兵除外とは異なる。qを実際の複勝市場確率や真値とは呼ばず、cap flagを選抜に使わない。
- 公式複勝は `place_official.parquet` の2,995race/41,542頭/179日。元の全着内馬・整数円・馬番対応を再検査済み。上の25raceは公式cohortに0なので件数は不変。公式の被覆母集団の限界を維持する。
- 既存30cache監査に加え2021の6cache、2021〜2026のTop2/3過年λの期限とSHAを照合する。6mix本体未保存・歴史特徴の後日再構成という限界は残る。原nativeを再推論できたとは主張しない。

## 固定モデルと小さな4fit

n=5〜7はk=2、n>=8はk=3。全startedを使い、Σy_place=kを要求する。k集合Sの確率は

`P(S | field) = exp(Σ_{i∈S} score_i) / Σ_{|T|=k} exp(Σ_{i∈T} score_i)`。

`score_i = log(q_i) + θᵀ z_i`。r0はscore=log(q)での固定inclusion確率でΣr0=k。a=log(q)、c=logit(p_place_original)−logit(r0)。対照marketの特徴は[a]、候補plus_abilityは[a,c]。学習全頭だけのmean/population std(ddof=0)で標準化し、std0は1と記録、共通a統計は両arm完全同値。logit用p_place/r0だけeps=1e-12でclipして件数を保存する。表示・選抜に使うinclusion/r0はclipや再正規化をしない。

学習は実現着内集合のNLLを1race同重みで平均し、`.01/2 * Σθ²`を加える。θ初期0、全係数bounds[-5,5]、L-BFGS-B/maxiter500/ftol1e-12/gtol1e-8固定。勾配はrace平均のΣ_i z_i(π_i−y_i)+.01θ。r0と特徴にはgradientを通さない。log-space elementary-symmetric prefix/suffix DPでlogZとinclusionを厳密計算できる。独立列挙oracleと照合する。収束失敗時は停止し、別設定で再fitしない。

年次2025は2021〜2024末の13,474race、2026は2021〜2025末の16,830raceで学習。2方式×2年=4実fit。trainは公式払戻の有無で絞らず、payout値/availabilityをfit関数へ渡さない。2021〜24のplace_returnがnullでも全列dropnaでwarmupを落とさない。係数・feature統計・train/apply範囲・キー/teacher SHA・optimizer目的/jac/projected-gradient/KKTをJSON保存する。booster新規学習0。

## 固定した評価と18条件

品質はall-label2025〜2026の5,607race/77,310頭/179日を主とし、公式2,995subsetも点診断で別記する。placeのmicro BCE/Brier/ECE20、race-mean BCE、setNLLを全期間/2025/2026で出す。**品質の唯一の主推論はall-labelのpaired race-mean BCE差(plus_ability−market)**。公式subset品質に追加の推論はしない。setNLLはfit目的でBCEとは区別する。全頭平均の一致がΣπ=kから生じることを較正の証拠にしない。

各方式で `π_place≥.5/.6/.7 × (π_place−r0)≥0/.05/.10`、2×9=18inclusive条件。各該当馬100円、頭数上限なし。π−r0は固定参考分布に対する差で、EV、複勝価格、割安さの証明とは呼ばない。選択関数には着順/教師/払戻/公式availabilityを渡さず、全予測と全買い目キーを保存してから公式完備cohortへ精算joinする。不足払戻を不的中にしない。

主収益は公式2,995race、後期は2026の2,198race/70日。全期間/2025/2026、全買い目・的中・平均p・ROI・投資/払戻/損益・race/day被覆・連敗/DD/上位5払戻0化を保存する。all-label全5,607raceに対する選抜数/被覆と公式被覆の不足も別記する。同じ購入馬を単勝closing proxyで精算した点診断も出すが、主条件の追加や選別に使わない。

all-label全開催日を共通母数とする同期multinomial開催日bootstrap40,000回/seed20261107。公式精算対象がない日はROI行を0で残す。18条件×ROI/実的中率/較正差=54とall-label paired BCE差1、計55指標に各両側alpha=.05/55。paired BCEは日別race-mean loss差合計/日別race数の比。分母0反復があれば区間null、件数を保存。年別/同馬単勝/公式subset品質は点診断、ROI差自体の有意性は主張しない。固定fit済みモデル条件付きで再学習分散や全研究の探索を解消しない。

## 判定と制限

歴史候補の暫定目安は全期間ROI>1・補正ROI下限>1、300点以上・購入50日以上・実的中率50%以上・公式cohort購入ありrace率10%以上。後期2026もROI>1、同じ点数/日数/的中率/被覆を要求する。これは検出力保証ではない。2025単年は被覆制約のある点診断。品質改善は主BCE差<0かつ補正区間上限<0で支持する。能力追加による同時改善はこの品質条件とplus_abilityの収益目安を両方満たす場合だけとし、market-only候補も別表示する。

既読歴史・closing単勝を入力した再評価であって未参照holdout/購入時点価格/複勝の期待収益保証ではない。本試行で候補が得られても別の購入時点確認が必要で、can_adopt=false。本番・DB・既存成果物を変更しない。条件を満たしたようにする閾値・L2・特徴の再調整はしない。

## 実行と独立監査

source `scripts/roi_explore/highhit_place_subset_20261107/`、成果物 `artifacts/highhit-place-subset-20261107/`。入力metadataは `artifacts/highhit-place-subset-inventory-20261107/`。plan/source/input/testをfit前SHA固定。予測・4modelJSON・raw/prepared・価格除外・全選択/精算・日会計/年別/区間/判定を保存する。各1thread、max2heavy worker、24GiB以内。

意味ある合成検証はDPと独立列挙(k2/k3)、θ0と旧normalized_independentの同値、解析勾配の有限差分、uniform π=k/n、score race定数不変、確率和k、logit端点clipの経路分離、未来ラベル改変が過年fit/予測へ影響しないこと、公式availabilityがfit/選抜に影響しないこと、strict field join/価格品質/無購入・0分母を対象とする。合成optimizer回数は4実fitと別記。独立監査は追加実fitなしで保存係数→全確率/logZ/勾配/KKT、18選抜/公式会計/55区間/ゲートを別式で照合する。

数学の基本形は[Chen/Dempster/Liu (1994)](https://doi.org/10.1093/biomet/81.3.457)の固定サイズ標本確率∝重み積と整合する。今回の固有の較正・選抜が回収率を改善する根拠としてこの文献を使わない。一次abstractを参照、本文のWeb取得はできていない。独立設計の、既存familyとの重複、2021期限追加、logit専用clip、払戻とfit分離、唯一の品質推論母集団の指摘を採用した。

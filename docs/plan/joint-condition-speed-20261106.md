# 今走に近い条件の過去走を同じ観測の組で集約する速度特徴

2026年11月6日。既往の固定混合や下流係数の再学習に続き、異なる履歴表現の1候補を実学習する。本番・DB・旧source/成果物は変更せず、新しい研究ファイルだけを追加する。

## 優先順位と独立レビュー

既往の正規化、オッズ変化、PL top3、race bagging、相対能力、脚質統一、テン3F欠損学習、BT順位履歴、速度KF、strict-past TE、preweight校正、異質U混合、馬場差Vと6混合増分、V下流再fitは、精度と回収率の両改善を確認できていない。VとUには能力精度の支持があったが、下流と判断時購入の結果をもって本番へ反映しなかった。この旧判定を変更しない。

今回は優先1を「同一の過去走の距離・surface・going・速度を組として保持し、今走への近さで集約する4列」とする。提案29(docs/accuracy-improvement-review-20260913.md)に対応する。既存059は距離帯/馬場の周辺勝率と全体速度を別々に相対化し、033は直前の条件変更×全体能力、061/Vは馬の全条件の速度履歴を集約している。今走条件に対して同じ過去走の組を再加重する表現はそれらと異なる。

優先2は、過去走Rの相手の最初の次走Sの成績をR<S<Tの範囲で使いRの水準を見直す方法。R時点の支持を使うBTやrating、R当日の時計残差Vとは情報が異なるが、後日の相手情報の時点監査費用が高い。優先3は騎手×調教師pairの365日Σ(win−q)/(n+20)とlog1p(n)で、既存raw combo率との差はあるが、既往市場残差の負結果を踏まえ優先度を下げる。固定PL重みや単純な叩き列の再調整はさらに下げる。今回は候補1だけを完遂し、複数案から良い結果を選ばない。

AGENTS.mdに従い、独立担当が既往を調査し同じ優先順位を推奨した。独立指摘を採用し、effective Nだけでは全過去走が遠い場合を検知できないためsimilarity shareを4列目とする。e-fold365日をhalf-lifeと呼ばない。unknown goingを一致と呼ばず、周辺情報と組の情報の違いを合成例で固定する。root/特徴実装/学習実装/独立監査を並走させる。

## 同じ条件で比較する3構成

control=元143 weighted77、static=旧track-variant-20261104のV84、variant=V84＋今回4列の88特徴。staticの名は保存比較schema上の役割であり、今回は未補正のspeed-state静的84ではなく、既存の馬場差補正V84を指す。

主比較variant−staticは新4列表現の増分、副比較variant−controlは元77への全体差。元V84の24保存本体と元77の24保存本体を再利用し、新88だけseed1/2/3×2019〜2026の24本を300roundで学習する。同じ2007開始/前年末cutoff・学習行順・カテゴリ辞書・OOF重みvector bytes・元params・native LightGBM4.6.0(SHA50f62eef…a92)を要求する。

旧V84は単独screenで一定の精度/ROI点改善があったが、現行6メンバーへ移した旧実験は継続不通過のまま。本研究も市場特徴を持つbinaryモデルの初期screenであり、現行joint/anchor6混合への増分を検証済みとはしない。旧Vの物理馬場差としての同定不十分、class混合z、raw履歴QA差等の限界も継承する。

## 固定した4列

原料は旧Vの全747,430 corrected z観測とhistory-class-metadata。race_id unique・exact日付でsurface/distance/goingを結合し、z/時刻/セル/観測poolは変更しない。旧Vを再推定しない。馬IDは保存IDそのまま、対象日Tに対しd<Tだけ、同じcanonical flat surfaceの有効観測を使う。同日結果は全て除外し、未来・対象走の結果/オッズは新特徴に読まない。

surfaceはNFKC後のexact aliases: 芝/turf→turf、ダ/ダート/dirt→dirt。goingは良0・稍/稍重1・重2・不/不良3、それ以外はunknown。障害等はunsupported。valid targetには既知flat surfaceと有限正距離を要求する。元のML入力列は変更せず、新列だけunknown/欠測規則を適用する。

各過去走jのage=T−d_j日、距離d_jm、今走距離Dに対し、

`w0_j=exp(-age/365)`、`Kdist_j=exp(-.5*((d_jm-D)/400)^2)`。

going factorは両方既知で一致1・不一致.5、どちらかunknownなら中立1とする。`w_j=w0_j*Kdist_j*Kgoing_j`。定数365/400/.5は結果を見る前の設計値で、学習/HPO/感度選択しない。

- jointcond_spdfig_mean = Σwz/Σw。
- jointcond_spdfig_delta = joint mean−Σw0z/Σw0（同surfaceの年齢重み平均との差）。
- jointcond_spdfig_effective_n = (Σw)^2/Σw²。
- jointcond_spdfig_similarity_share = Σw/Σw0。

log weightsを最大値でずらしてmean/effective Nを安定計算し、shareはlogsum比から真の縮小を保持する。極端に小さいshareのunderflow0は許可し、meanを0へ埋めない。mean_rawとdelta_raw=mean_raw−m0_rawを別々に計算してから各abs≤1e-12だけ+0へsnapし、丸め済みmeanからdeltaを計算しない。有効targetだが同surface過去観測0ならmean/delta NaN、effectiveN/share0。target core条件unknownなら4列全NaN。最後の参照観測日を診断列として保存し、Xへ入れない。

unknown goingのtarget/observation件数と既知率、同surface観測の有無、4列coverageを全cohortで記録する。unknown中立は同条件だったという証拠ではない。4列はsurface filter・recency・distance/going kernelを含むbundleの差であり、joint interactionだけの純粋な因果効果と呼ばない。

## 表現の違いと数値契約

合成例: 同surfaceの過去4走、age30/60/90/120日、z=[1,1,−1,−1]/exp(−age/365)、距離[1600,2400,1600,2400]。goingだけA=[良,重,重,良]、B=[重,良,良,重]と置く。元速度系列/全静的集約・same-surface年齢重み平均・距離別重み平均・going別重み平均を同一に保ち、今走1600良のjoint meanはA正/B負となることを検査する。これは固定観測の表現fixtureで、goingを変えた生時計の因果実験ではない。

旧84列を含む元の全列/順序/dtype/index/キー/欠測はbit不変。独立式で全新4列をfloat64 abs1e-10・NaN/参照日一致で検算する。float32へのcast差count/maxabs/ULPは診断として保存し、nearzeroの丸めで普遍bit一致や1ULP硬性を後付けしない。nativeの独立再推論はSHA固定した作者入力から行う。原料の改変・未来行注入・当日結果変更に対する不変性、同じsurfaceでも距離/goingの対応が異なる場合の差、unknownと0の区別をテストする。

## 対象・学習・保存

旧V prepared918,187行（2007〜2026-06-26）、長期評価2019〜2026-06-21の24,855race/343,883頭/807日を保持。判断時389race/5,254頭/15日、nearpost21race/265頭/1日は旧V保存frameへ4列だけ追加する。旧欄の判断時価格/市場派生特徴と当時保存nearpost入力の来歴は維持し、今回の新列は後から再構築した特徴だと明記する。judged389のgoing等の静的欄は価格と同時刻の捕捉値と認証せず、その時点で同じ馬場だった保証はない。nearpostは旧当時保存欄をそのまま保持する。

新24本はbinary/300round、元weighted77とV84と同params/重み/カテゴリ辞書/カットオフ。新モデル本体・spec・receipt・全頭raw score/p・actual rounds/runtime/sourceとデータSHAを保存し、保存後のnative再読込はbit一致させる。smoke1本3roundとneutral A/A1本300roundは主24と別計上する。neutralは追加4列を使わず旧V84の2026seed1本体bytes/全頭raw/pへ一致を要求する。booster計26本、calibrator0、特徴の推定parameter fit0。

元の馬単位baggingを維持。3seed raw binary確率を平均してから全STARTED fieldで和1へ正規化し、全体の1ensembleとして採点する。seed数をレース数へ足さず、15seedの過去成績を同3seedの対照に置かない。

## 精度・購入・不確実性

主精度は長期winner NLL。win logloss/Brier/equal-mass10 ECE、同winのHarville λ=(1,1)からのTop2/3 logloss/Brierを参考診断として報告する。Top2/3専用headの学習/校正改善としない。complete教師と非勝者同着の留保は旧契約を継承する。長期・judged・nearpost・年度別・両比較を全報告する。nearpost Top2/3が根拠不足ならUNKNOWN。

購入はstrict EV>1.2。長期主budget1000はEV降順最大10頭、馬番/馬ID同点順、100円単位均等floor、余り現金。flat100全該当は副。判断時主flat100、副budget1000、公式payout_yenで精算しplaceholder wonを使わない。nearpostは単日診断。長期は保存確定側オッズによる払戻proxyで、発走前の実行利益としない。3cohort×3arm×2policyの18条件/全頭・race・day台帳を保存する。

paired開催日bootstrap4000、seed20261106。NLLは2比較を考慮した97.5%CI、ROI/利益は2比較×2policyで98.75%CI。保存3seedと特徴/モデル所与の標本変動であり、再学習/候補選択の不確実性・研究全探索の多重性を解消しない。ROI比率は各反復で再計算、無購入レース/日も共通母数、0投資反復があればROI CI=nullで利益差は全反復、単日は全CI UNKNOWN。

主比較の精度支持はNLL差<0かつ97.5%CI上端<0、win ECE差≤+.001、Top2/3 LL差≤+.0005。ROI支持は長期主ROI差と共通1race利益差の両98.75%CI下端>0。両比較の精度/ROI支持、判断時結果/支持は別表示する。点推定による次段階候補資格は両比較で長期NLL負・品質guard・長期主ROI/利益正・judged NLL非正/主利益非負/候補購入あり・独立PASSのAND。

今回のscopeは有限24本screen完遂まで。次段階資格が出ても今回の結果で比率/列/定数/期間/seedを選び直さず、自動の追加96本や現行6mix再学習は行わない。すべて既読開発期間で`can_adopt=false / eligible_for_verdict=false / untouched_holdout=false`。本番切替/外部取得/DB更新/馬券購入/自動化はしない。

## 固定と独立検証

source: scripts/roi_explore/joint_condition_speed_20261106/、OUT: artifacts/joint-condition-speed-20261106/、QA: artifacts/joint-condition-speed-independent-20261106/。原料・source/計画/tests・旧対照・runtimeを準備前と本学習前にSHA固定。独立の全新特徴/原84不変とsmoke/neutral AAを確認してから主24学習へ進む。独立担当は特徴builder/学習/scorerをimportせず、別式で全特徴・全新旧72本体と全頭確率・全会計/指標/CI/判定を照合する。元source/成果物は変更しない。

全agent合計max2 heavy process・各1thread。失敗source/log/出力を保全し、再試行前に独立診断。2回目の再試行は禁止。最終報告はdocs/research/joint-condition-speed-20261106.md、sourceと閉じたログも最終SHAへ含める。

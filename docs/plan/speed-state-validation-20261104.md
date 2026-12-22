# 速度指数の逐次状態推定の固定比較

2026年11月4日。ユーザー依頼は、次点候補だった速度指数の逐次状態推定を実検証し、予測精度と回収率の改善を確認すること。比較結果を読む前に以下の1候補を固定する。本番・旧source・旧成果物・DBを変更しない。新研究source/成果物だけ作成する。

## 狙いと既往との差

061は過去セルで標準化した時計zの平均・最高・直近3・前走・件数。143の速度10列は予測NLLが改善方向でもROIは悪化した。111は観測zのSD/観測日齢、062は着順Elo、101は全学習行の時間重みであり、個馬時計zの潜在状態推定そのものではない。前回BT4も長期ROIの点改善だけでは精度・判断時損益条件を満たさなかった。今回も購入条件や閾値を結果後に変えない。

比較は3arm。同じweighted77の保存seed1/2/3をcontrol、77＋静的7列をstatic84、static84＋状態3列をstate87とする。主比較state−staticで逐次推定の追加効果、副比較state−controlでbundle全体の実用増分を評価する。static−controlは記述用で選択・追加探索に使わない。既存143 speed10は無重みのため公平な静的対照へ流用せずstatic/state各24本を新規学習する。

## 原観測を共有する

原061の観測式・QC・欠損規則を変えない。venue×track_type×exact distance×goingセルの過去レース完走馬平均時計を1race1sampleとし、過去日50race以上・人口SD>0のセルのみz=clip((past_mean−個馬秒)/past_SD, ±5)。自身のレース日を丸ごとセル統計から除外する。FINISHEDかつ原_to_secondsが非欠測の時計のみ観測し、未完走/欠損で代用観測を作らない。新しい日次馬場差・斤量・物理時間QC・クラス補正を混ぜない。

このzはクラス混合セルに対する能力寄り指標であり、純粋な馬場差補正値ではない。元historyの芝/ダ/障を双方共通で保持し、馬の状態はtrackをまたいで共有、track変更でresetしない。元143で登録済みの不正history2race除外を継承し、同馬同日重複は観測除外前にfailする。

static7は原061の5列＋過去有効zの標本SD(ddof1)＋最後の有効zから対象日までの暦日数。平均等は全有効観測/直近3有効観測であり、直近3出走ではない。原0615との全行NaN・count・float32学習入力一致を検査する。

## 1固定フィルタ

個馬の潜在速度を無ドリフトrandom walkと仮定し、観測zを加法ノイズ付き状態として扱う。単位はz²。Q_year=.25、R=1、初期mean=0、P=1を設計定数として固定する。Q/Rの推定・ハイパーグリッド・学習年やROIを見た再調整は行わない。年あたり状態SD=.5という仮定であり、R=1が個馬測定誤差の実測値だとは主張しない。後年fitしたQ/Rで過去学習行を遡及再計算する漏洩も避ける。

初期priorの時点は最初の有効観測日。未観測期間に2007年起点からQを積まない。初回もK=P/(P+R)で更新する。次の有効観測までΔ日ならP_prior=P_last+Q_year*Δ/365、K=P_prior/(P_prior+R)、change=K*(z−mean_last)、mean_post=mean_last+change、P_post=(1−K)*P_prior。対象日照会では最後の有効観測のmean/changeを維持し、state_SD=sqrt(P_last+Q_year*age/365)だけ投影する。照会・欠損・非完走によって保存posteriorを更新しない。

状態3列はasof_spdstate_mean、asof_spdstate_sd、asof_spdstate_change。changeは直近更新時のposterior平均差、初回はmean_post−0。age/件数はstaticに共通で与える。未観測ならcount0、他のstatic/stateはNaN、1観測なら標本SDだけNaN。全馬prefixで対象日の全レースと未来を除外する。state_SDは仮定モデル下の状態不確実性であり、実測能力誤差の較正済み信用区間や次走時計の予測SDではない。

## 材料と時点

2007〜2026-06-26の原143 raw3表とmarket_ev/rows_2007をSHA固定。元77列/キー/順序/dtypeを保持した918,187行を学習・年次予測対象とする。長期OOSは2019〜実最終2026-06-21、24,855race・343,883頭・807日。旧additionsの0615との一致を検証する。

6/27〜10/30の旧relative-full delta3表（全1,224race）は読み取り専用snapshot。欠けるgoingは平地1,184raceについて157保存rawからrace/date/venue/distance/track一致で補完する。残り障害40raceのgoingと同6metadata列だけを日付・40ID限定のrepeatable-read/read-only SELECTで新snapshotへ保存する。mutable Horseを読まず、DB更新・外部取得を行わない。全race metadata一致・欠測0を要求する。元期間のzが拡張historyでもbit不変であることを確認する。

判断時389race/5,254頭（15日、8/15〜10/4）と直前21race/265頭（10/31、1日）の元保存77入力を保持し、当該日より前の新列だけ事後再構築する。当時捕捉済みの新特徴とは呼ばない。後日の対象レースから見た既知過去走は履歴に使用できる。判断時勝者/決済は公式payout_yen>0を使用し、nearpostのplaceholder wonは使わない。Top2/3は結果完備のみ、nearpostはUNKNOWN。

## 学習と保存

2019〜2026各年×seed1/2/3×static/stateの48fullfit。2007〜前年末、binary300round、143と同じBASE_PARAMS/OOF-EV weights bytes/過去カテゴリ辞書/行順・stock LightGBM4.6.0 nativeを使用する。max2worker、各1thread。元77の24bodyは再利用し、全72bodyの予測を独立再計算する。新body・全頭raw score/probability・feature order/maps・weights SHA・receipt・runtime/native/source/input/protocol SHAを保存する。3round構造smokeは別計上する。

各armは同3seed raw probabilityを先に平均して全STARTED頭で正規化する。Top2/3は同じHarville(lambda1)から計算する診断で、新headや校正器をfitしない。既存6メンバー混合そのものの差替え効果とは呼ばない。raw/normalized・全年度の母集団をそろえる。

## 指標・購入・判定を事前固定

精度は勝者NLLを主とし、win equal-mass10 ECE、win/Top2/Top3 binary logloss・Brierも報告する。NLLはstate−staticとstate−controlの2比較に各97.5% paired開催日bootstrap CI、4000反復/seed20261104。ECE/Top2/3は点差診断で、未観測指標を成功扱いしない。改善支持はNLL差<0かつCI上端<0、ECE差≤+.001。Top2/3単独から採用を決めない。

購入は旧BTと同じstrict EV>1.2、全頭価格を用いるflat100とbudget1000。長期主はbudget1000、判断時主はflat100。長期の払戻は保存odds×勝者の参考決済、判断時/直前は価格O_Jで選び公式払戻で決済する。100円単位・配分/丸め・タイブレークは旧純関数と同じ。nearpostは1日の別診断で母数を水増ししない。

ROI・損益差は2比較×2policy family4として98.75% paired開催日CI（同4000反復）、95%も診断併記する。ROIは払戻/賭金の比、買い目ゼロならnullとする。利益支持は合計損益のCIではなく、再標本に含まれるrace数で割った1race当たり損益差のCI下端>0を要求する。全armの買い目・race/day会計・賭金・払戻・的中・最大DDを保存する。

追加検証の継続条件は両比較それぞれで、長期NLL差<0/ECE差≤+.001/主ROI差>0/主損益差>0、判断時NLL差≤0/主損益差≥0/state買い目>0、独立入力・本体・会計監査PASS。支持の強さはNLL、長期ROI/1race利益、判断時ROI/1race利益を各CIで別表示する。いずれか不通過なら現候補を継続せず、結果後にQ/R・列・閾値・seed・期間を変更しない。

過去期間は既往研究で参照済み、判断時も15日と少標本のため開発screenに留まる。全結果can_adopt=false/eligible_for_verdict=false。研究成功でも未使用将来期間と実運用入力の再現確認を経ず採用しない。

## 独立意見と検証

AGENTS.mdのML独立検証に従い、実装とは別担当が設計・raw観測・全prefix特徴・全72保存body・全購入会計を照合する。設計意見は「R=1を実測誤差と呼ばない」「後年推定Q/Rの遡及特徴化を避ける」「firstvalid日priorと照会時投影を区別」「原061の障害履歴も共有」を採用した。未識別のQ/R仮定を最適値としない点を報告にも残す。

特徴合成テストは手計算Kalman、日齢拡散、初回prior、未来/同日除外、欠測非更新、照会非更新、履歴追加prefix不変、static一致、空観測とsame-horse/day拒否を含む。準備freeze→独立preflight→saved-body smoke→全source/input/protocol freeze→48fit→固定score/replay→全body/会計独立監査→固定判定・報告の順とし、前工程の失敗記録を保存してから修正する。

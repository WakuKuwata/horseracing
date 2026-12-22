# 過去走日の他レース時計残差による速度指数補正

2026年11月4日。ユーザー依頼は次点の馬場差による過去走速度指数補正を実検証し、精度と回収率への増分を確認すること。結果を読む前に以下の1候補を固定する。新研究source/成果物のみ作成し、本番・DB・旧source/成果物は変更しない。

## 機序と比較対象

061の原観測はvenue×surface×exact distance×goingの過去日race平均時計を基準とするzで、当日馬場差を除いていない。前回の速度逐次状態推定は原zを変えないKFで、今回は観測時計自体の補正である。単純な当日平均にはクラス・出走馬能力・ペースが混ざるので、そのまま純粋な馬場差と呼ばない。

比較はcontrol77、旧static84、新variant84の3arm。前回speed-stateと同じweighted77、年別過去学習、seed1/2/3。旧static84の保存24本を主対照、旧weighted77の保存24本を副対照にし、新補正static84だけ24本学習する。主比較variant−static、副比較variant−control。static−controlは記述のみ。旧state87は不採用のため合成しない。

これは速度補正の機序を切り分ける開発screenであり、現行joint/anchor6メンバーへの差替え増分の確認とは区別する。joint125の0615列を変更する168本の再学習は、まずこのscreenで支持が出た場合の別実験とする。

## 原観測と情報時点

元061のFINISHEDかつ時計既知、過去日セル50race以上・人口SD>0、clip±5を維持する。元speed-state保存history3表・747,430有効観測とその旧入力SHAを再利用し、原時計→セルmu/std→原zを再計算して同じ観測pool・キー・欠損・値を照合する。元143の不正history2race除外、同馬同日重複のfailを継承する。障害を含む全元観測poolを保持する。

過去走日dの他レース（後半レースも含む）を使うのは、対象日D>dの履歴特徴としてのみ。対象日Dの結果はその日の特徴へ一切入れない。過去走自身のday補正は自己race丸ごとleave-one-race-out（LORO）。他raceの事前能力と期待値の推定もdより前だけなので、自己raceから他raceを経由する混入経路を断つ。

原061のクラス混合mu/stdは変えず、補正した時計を同じmu/stdで再標準化する。個馬zをクラス平均で直接中心化して、能力水準そのものを消す変更はしない。

## 固定した1つの残差モデル

### 事前能力とクラス

馬×同surfaceについて、dより前の原061有効clipped zを日付順に参照する。有効観測3件以上なら直近3件の平均をprior3とする。芝から初ダート等の能力移送を、馬場残差へ吸収しないためsame-surfaceとする。最終の馬単位static7は元方式どおり全surfaceの履歴を共有し、このnuisance用priorだけsame-surfaceとする。

各歴史race rで「現在FINISHED・原z有効・同surface prior3あり」の同じ馬集合が3頭以上なら、x_r=そのprior3のmedian、y_r=その原clipped zのmedianとする。xとyで別の馬集合を使わない。各raceは1票で、出走頭数で重み付けしない。

classはdebut/maiden/C1/C2/C3/OP/L/G1/G2/G3の10種類に固定。保存157/rawのgrade A/B/C→G1/G2/G3、G1/G2/G3/Lを優先し、race_classはNFKCと既存の新馬・未勝利・500万/1勝・1000万/2勝・1600万/3勝・OP表記を正規化する。曖昧な重賞でgrade不明等はunknown。既知schemaと未知classを混同せず、未知classはdonorにも回帰統計更新にも参加させない。

### 過去日だけのridge

芝/ダート別に、class onehot10列＋x_rの11列、追加global intercept無しの線形期待値を作る。prior係数β0=(class切片0、能力傾き1)、ridge λ=20を設計定数とする。A=ΣXX'、b=ΣXyについてβ=β0+solve(A+20I,b−Aβ0)。統計は元の有効raceごと1票、stable day/race_id順に1raceずつouter product/addして蓄積する。全raceの当日予測を終えた後に、その日の全統計を更新する。

donorとして使うのは過去の有効回帰raceがsurface内100以上、同class10以上の場合のみ。未達でもknown class・x/y有効raceは当日終了後の回帰統計には加える。既知classの初出を全期間平均で補完しない。係数・n・class別件数・最終学習日を保存する。λ/件数/priorのfit・grid・結果後の変更は行わない。

donor残差はv_r=(y_r−X_rβ)×cell_std_r×1000/distance_r（速い側が正）。yがwinsorized zなので、これは秒/kmへ換算した時計残差proxyであり、真の物理的馬場差ではない。ペース・調子・成長・距離による時間効果の違い等の交絡は残る。

### LORO当日補正

同day×venue×surface×goingでr自身を丸ごと除いたeligible donor残差を使う。他raceが3つ以上なら、V_r=clip(median(v_other)×n/(n+3),±2秒/km)。不足・該当donor無しならV_r=0。V_rは同じrの全馬へ共有する。unknown classの平地raceはdonorにはならないが、既知他raceから補正を受けられる。障害はdonorにせず、全てV=0で原061を保持する。

個馬時計はt_adj=t+V_r×distance/1000、補正z=clip((元cell_mu−t_adj)/元cell_std,±5)。V=0では再演算せず元zをbit-copyする。距離比例換算・同going内一定という仮定も限界として残す。未知や不足を理由に元の有効観測を削除しない。

## 特徴・素材・保存

補正zから同じstatic7（平均/最高/直近3/前走/件数/標本SD/最後の有効観測日齢）を作る。未観測count0・他NaN、1件ならSDだけNaN。元観測集合を変えないのでcount/age/欠測位置を維持する。旧prepared/replay全列をbit保持し、新7列をvariant_spdfig_*として追加する。旧state3列は入力へ選ばない。

素材は旧speed-stateのhistory-races/race_horses/race_results/observations/prepared-input/replay2、157保存rawのrace/class/grade metadata。新DB・外部取得0。157metadataはrace_id/date/venue/surface/distanceで照合し、全平地raceのgrade/classを補う。保存snapshotの歴史結果・metadataを使う事後再構築で、当時その新特徴を捕捉していたとは呼ばない。

学習行は2007〜2026-06-26の918,187行、年次OOSは2019〜実最終2026-06-21の24,855race/343,883頭/807日。判断時389race/5,254頭/15日（2026-08-15〜10-04）、直前21race/265頭/1日（10/31）。historyは10/30までで、各対象日より前の観測だけを使う。既往参照済み開発期間で未使用holdoutではない。

原time/mu/std/z、同surface priorと参照日、race x/y/同一対象馬数、ridge係数/統計cutoff、donor残差、LORO件数/median/shrink/V、補正観測と全特徴を保存する。元z・old static7との再現AA、zero correction AA、全coverage/clip/unknown/不足率を報告する。coverageを見た結果による閾値変更はしない。

## 学習・評価

2019〜2026各年×seed1/2/3の24新binaryモデル、300round、2007〜前年末、143と同一OOF-EV重みbytes・BASE_PARAMS・過去category maps・行順・native LightGBM4.6.0。旧48本は再利用。max2 heavy process、各1thread。校正器の新fitは0。小3round smoke1本とneutral static84の2026seed1/300round AA1本は主24本と別計上する。

モデル本体・feature spec/maps・weights/key/source/input/runtime/protocol SHA・全頭raw/p・receiptを保存する。3seed raw確率を先に平均し、全STARTED頭で正規化する。Top2/3は同じHarville λ1の派生診断。非勝者同着を含む元rank≤kラベルとの解釈問題を保持し、今回教師や母集団を変更しない。直前Top2/3はUNKNOWN。

勝者NLL主、win ECE(equal-mass10)、win/Top2/Top3 logloss/Brier、年別を報告する。paired開催日bootstrap4000・seed20261104。2比較に各97.5% NLL CI、2比較×2policyに各98.75% ROI/利益CI（95%も診断）。再学習分散や過去全研究探索の多重性を解消したとはしない。

購入はstrict EV>1.2、全該当馬100円のflat100、EV順最大10頭へ100円単位で等配分/端数現金のbudget1000を固定。長期主budget1000、判断時主flat100。長期は保存odds×勝者の参考決済、判断時/直前は予測勝率×O_Jで選抜して公式payout_yenで精算し、placeholder wonは使わない。買目0はROI null。全18購入台帳・36race/day会計、的中/利益/DDを保存する。

精度の改善支持は各比較で長期NLL差<0かつ97.5%CI上端<0、win ECE差≤+.001。ROI/利益の支持は主ROI差98.75%CI下端>0かつ共通race当たり利益差CI下端>0。

追加継続は両比較で長期NLL差<0/ECE差≤+.001/主ROI差>0/主利益差>0、判断時NLL差≤0/主利益差≥0/variant買目>0、独立入力/本体/会計監査PASSのAND。近接21raceは1日診断で主へ昇格しない。不通過なら本候補を継続せず、結果後に列/係数/閾値/期間/seedを調整しない。can_adopt=false/eligible_for_verdict=false。

## 検証順と独立意見

AGENTS.mdに従って独立担当が設計・全入力・全72本体・会計/CIを検算する。class-onlyより事前能力も除く案、same-surface prior、x/y同一集合、追加intercept無しridge、全当日予測後更新、物理馬場差ではない限定、原pool不変を独立意見から採用した。

pure fixtures→prepare-source/input固定→全素材準備/AA→独立preflight→保存body smoke/neutral AA→全source/input/runtime固定→24fit→固定採点/replay→全native/会計独立監査→判定/報告。数学tolの独立検査と、同演算順の有限精度規約によるfloat32学習入力一致を分けて確認する。未来append・同日除外・自己race変更時の自身V不変・donor除外・既知shift・冷開始/未知/clip・原pool/欠測維持をテストする。失敗時は旧source/log/部分成果物を保持し、独立診断前に再試行しない。

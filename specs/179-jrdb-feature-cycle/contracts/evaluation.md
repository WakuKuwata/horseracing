# Contract: 179学習・評価・判定

## 1. 対照と期間

- 実用参照V5: mev-ens15-jrdb-v5の保存manifestをhash固定し、既存loaderで同じ行の保存予測を再現する。比較数を増やす新規fitはしない。
- 主対照B179: v5と同じ基準列・パラメータだが、179の時点/版契約とfold train-onlyの辞書を使う。V5との差を別診断にし、新情報の改善と混同しない。
- 学習データ範囲は2007-01-01〜評価年Y−1年末、評価年はfeatures契約で固定、上限2026-11-08。古い履歴で追加列が未提供ならNA。日付・対象レースから未来を補完しない。
- historical_revisedとpoint_in_timeは別batch。前者は確定オッズを使う研究proxy、後者/前向きは同じ判断時価格の記録だけ。証拠区分別結果を混ぜない。

## 2. 学習

LightGBM4.6.0、objective=binary、learning_rate=.05、num_leaves=63、min_data_in_leaf=1000、feature_fraction=.8、bagging_fraction=.8、bagging_freq=1、lambda_l2=10、max_bin=255、num_threads=1、deterministic=true、force_row_wise=true、300round。seedだけ登録1..15で変える。

基準と候補のrow order、ラベル、辞書規則、foldを共通にする。新校正/early stopping/パラメータ探索なし。カテゴリは各Yのtrainだけで辞書作成。新カテゴリ処理の閾値等はfeatures契約。boosterは年exactのみ、fallback禁止。

同じ入力・schema・列順・辞書・train rows・params・seed・runtime/nativeが一致したjobだけ再利用する。旧v5辞書や旧runnerのモデルをB179のcacheへ流用しない。

## 3. 一次比較・本検証・上限

共通評価年数F≤8、READY群数G≤5。

- screen: B179＋G群、seed1/2/3、全F年。ensemble pは先に3seedを算術平均する。個別seedでも差を記録する。
- 継続: ensemble NLL差<0、raw LogLoss差≤0、ECE差≤+.001、3seed中2以上でNLL差<0。NLL差の昇順、同点はT1/T2/M1/M2/E1。最大2群。
- full: B179＋選抜C≤2群をseed1..15。screenの1..3を完全一致時のみ再利用する。
- union: C=2ならその和集合1候補までseed1..15。群を外す比較は同条件単体の保存結果を用いる。結果で選んだunionは探索専用。
- 最大fit = 3(G+1)F + 12(C+1)F + 15F（unionあり）。G=5/C=2では69F≤552。smoke最大12fit、全job開始試行≤564、失敗も時間/試行へ課金。
- max2 heavy worker、各1thread、合計RSS16GiB、総worker時間12h。予算超過はPARTIAL/BUDGET_EXHAUSTEDで止まり、群や期間を縮めて採用判定し直さない。新しい年の追加fitは次バッチ。
- 一次と本検証の年集合は同一。独立holdoutを消費したように表現しない。

## 4. 母集団と確率

started全馬で取消/除外を除き、中止/失格は残す。全頭結果が揃わないレース、馬番/馬ID不一致は結果依存指標からレース単位除外。新特徴欠測だけでは除外しない。

主NLL集合は完備かつ勝ち馬1頭。1着同着は主NLLから除外し、raw二値指標と経済の同着診断は別集合で併記。学習の主対照/候補は既存v5と同じ非同着の完全レースで揃え、同着有無の定義（1着同着と下位同着）とcountをmanifestに保存する。初回学習から除くのは1着同着のみで下位同着は残す。

p_rawはseed平均。finite・0≤p≤1・race sum>0を確認後、NLLだけ p_norm=p_raw/Σrace p_raw（許容sum誤差1e−12）。clipは有効値確認後のlog計算に限り1e−15。raw LogLoss/Brier/ECE/Σpと購入EVにはp_rawを使う。ECEはequal-mass10/tie-safe、emptyはnull（既存関数の0をそのまま合格に使わない）。

市場q（逆オッズのレース内正規化）を確率基準として同じ指標で比較し、人気順位のtop1的中と一様NLLも参照する。top2/3は既存主勝率経路を変更せず、179の採否に新しい派生headを足さない。

## 5. 区間と精度判定

主NLL差を日ごとの損失差合計/レース数として集約し、日を同期復元抽出する。race_block_ratio_bootstrap_ci_v1と同じ定義、B=20,000、seed=20261110、固定5仮説のBonferroniでalpha=.01（両側99%CI、分位0.5%/99.5%）。DATA_NOT_READY・screen停止群を分母から外さない。

補正区間上端<0、raw LogLoss差≤0、ECE差≤+.001、meanΣpの対照との差の絶対値≤.01の全通過で単体の歴史精度支持。探索専用入力ならHISTORICAL_PROXY_SUPPORTに限定。CI undefinedはNO_DECISION。区間は固定seed条件付きで過去全探索や再学習分散を保証しない。unionにはこの判定を付けずEXPLORATORY_ONLY。

年別、新馬/既走、休養56日未満/以上/不明、芝/ダートを事前固定診断として出す。部分群で良いところを選んで主判定を置き換えない。

## 6. 経済

主政策はraw p×共通価格>1.2の馬へ各100円、上限頭数/賭金調整なし。購入0も全共通race/day会計へ残す。市場混合係数の再fitやS1〜S5の変更はしない。

HIST: 選択価格は確定オッズproxy。整合する公式払戻があるレースの実額精算と、won×closing_odds×100の代理精算を別表。公式払戻欠落は前者の経済集合だけ除外し、精度から外さない。1着同着は各馬の公式額で精算し、単純proxyへ混ぜない。

SHADOW: 同じDecisionQuoteの価格で選び公式100円払戻で精算。後日価格で選び直さない。共通全開催日でROI/利益差を同期bootstrap20,000、seed20261110、単純95%CIは経済診断で採用証拠ではない。片腕投資0のreplicateがあればROI差CI=null・件数を出し、有限反復だけに条件付けない。利益差は全replicate。

投資・払戻・利益・ROI・的中・購入/見送り・最大DD・最大連敗・上位5払戻を0とする感度を報告。順序はrace_date/post_time/race_id/horse_number。post_time不明がある歴史DDはdate/race_idのproxy別表にし、実時刻順と称さない。

## 7. 前向き・175との境界

1. 凍結候補最大1を選ぶ規則: fullで§5の単体支持条件をすべて満たす群から主NLL差最小（同点は固定群順）。単体がなければ、登録済みunionがNLL点差<0、raw LogLoss差≤0、ECE差≤+.001、meanΣp差の絶対値≤.01を全通過した場合だけ探索候補として1つまで。unionに補正CI支持判定を付けない。いずれもなければNO_SHADOW_CANDIDATE。理由と既読状況を登録してから将来レースを待つ。
2. 朝追加freeze、既存174朝features、既存DecisionQuoteを結ぶ。既存朝特徴でv5を再予測し保存pとの差≤1e−12を要求。B179と追加候補は同じbaseline_feature_contractで既存朝行から77基準列を得られることを検査し、不一致ならINCOMPATIBLE_BASE_FEATURESで拒否する。V5/B179/追加候補の3予測を保存し、候補−B179を純増分、候補−V5を実用差として分ける。再現失敗はREFUSED_REPLAYで候補評価に混ぜない。
3. 候補は同じfieldとpriceで計算し、computed_at<当時のpost_time、quote後30秒以内を要求。遅れはLATE_PREDICTION。朝freeze欠落はNO_MORNING_INPUT。追加値だけの欠測なら登録済みNAで予測する。
4. 開始から12開催日を1つの評価horizonとして固定。途中成績は運用品質だけ確認し、成績による早期停止/延長/候補交換はしない。終端でデータ不足ならINSUFFICIENT。追加horizonは新登録で探索回数を記録する。
5. 179sidecarを作っただけで175対応済みや表示更新可能とは判定しない。handoffには候補manifest/朝入力/quote参照/独立検算/公式精算/互換性差分を含め、formal_display_eligibility=falseとする。既存174/175の最低300点＋候補−現行ROI差の95%下限>0の通常規則と閾値は変更しない。正式接続と表示切替は別作業。

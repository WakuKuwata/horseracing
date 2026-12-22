# 直近3実走と直近3有効時計を分ける速度表現の検証

2026年11月6日。ユーザー指定の継続調査として、未検証候補1つを成績確認前に固定し実検証する。研究ファイルだけを追加し、本番・DB・旧source/成果物を変更しない。

## 候補の優先順位と独立設計意見

直近の条件別速度4列と相手初回次走4列はV84への回収率増分を確認できなかった。相手次走88は元77比の精度支持があっても、主のV84比NLL CIは0を跨ぎ、長期主ROI/利益が下がったため不通過。この結果で定数/閾値/期間を調整しない。

1. 今回実行: 直近3実走を先に取り、その中の速度観測/欠測を表す。提案15（docs/accuracy-improvement-review-20260913.md）。元speed_figureは欠損zの実走を除外してから有効時計のrolling3を取り、KF/Vも同じpoolを保持するため、近走欠測でも古い有効時計を持ち越す。前回相手次走はownRを実走で選んでも、ownV7の集計は変えていない。
2. 次点・未実行: 騎手×当該馬の既存騎乗経験/乗替の縮約相互作用。既存030のjockey_changeと騎手×調教師raw率、107の騎手時変切片とは異なるが、ID同定/件数/既存列との差を別途固定する必要がある。
3. 低め・未実行: 騎手×調教師365日市場超過成績。raw combo率とは異なるが、127/R11等の市場残差不採用と疎性を踏まえる。校正温度/市場非線形の再探索はR10/149/151・preweight21器・stack再fitとの重複が強く、新機序が明確な今回を優先する。

AGENTS.mdに従う独立調査も候補1を最有力とした。111/113の観測日齢2列、テン3F欠損学習、KF state、相対能力059の単純再追加ではなく、3走窓の構成を変える。速度値の観測規則/補正は変えず、ストリーク案等を追加して複数結果から選ばない。4列に決定関係があることは認め、各列が独立した新情報とは主張しない。

## 原料と固定した4列

保存speed-state history全race68,498/entry970,647（STARTED965,617/cancelled5,030）、旧V補正z全747,430を使う。原料は既存SHA/元V completion・独立監査まで検証する。z観測ファイルの全bytesをcopyし、再推定/観測削除/欠測値0埋めをしない。保存IDそのまま、別prefixの同一馬推測なし。

対象h/予測日Tごとに、同IDの全surfaceの全STARTED履歴のうちR日<Tから最新3実走を先に選ぶ。取消は枠に入れない。中止/結果なし14件/時計やセル不足/障害でもSTARTEDなら実走枠へ残す。zが無い実走の代わりに古い有効走を補充しない。V staticも全surfaceを使うため新しいsurface絞込は加えない。同日結果は全て除外し、対象Tの結果/価格を新特徴へ読まない。

- actual3_spdfig_mean: 選んだ最新3実走内の有限補正zの単純平均。1件から計算、0件ならNaN。
- actual3_spdfig_valid_count: その有効z件数（0〜3）。
- actual3_spdfig_valid_fraction: 有効件数/min(3,過去全STARTED数)。実走0ならNaN。
- actual_last_spdfig_missing: 最新実走がありz欠測なら1、zありなら0、実走0ならNaN。

実走0はmeanNaN/count0/fractionNaN/flagNaN。実走があるが最新3内z0件ならmeanNaN/count0/fraction0/flag1。実測z=0と欠測を区別する。LAST=actual3_last_run_dateは最新実走日（zの有無に関わらず）でXへ入れない。全選定R<TとLAST<Tを要求する。

全STARTED履歴をleft joinしたstarted-history.parquetをhorse/date順の固定6列[race_id,horse_id,race_date,track_type,spdfig_z,has_spdfig]で保存する。元V全列/順序/dtype/float bits/欠測は不変で、4列+LASTだけappendする。全cohortの実走数/有効件数/欠測/old valid3との値の相違、元pool不変を監査する。欠測は中止だけでなく供給不足/計算条件/ID来歴を含み、馬の悪い状態とは同定しない。保存履歴より前/外部の未収録走、後日の訂正の有効時刻までは保証しない。

## 表現の差と合成証明

同じ有効時計系列d10:z0、d20:z1、d30:z2、予測日T100、過去実走総数5と最新実走d90欠測を固定。Aの欠測実走日をd15,d90、Bをd80,d90とする。全old V7/有効時計順/最終有効日齢は一致するが、最新3実走はA=[d20,d30,d90]でmean1.5/count2/fraction2/3、B=[d30,d80,d90]でmean2/count1/fraction1/3。latest missingは双方1。この差が新表現の情報であり、古い時計の0埋めではない。

空観測/履歴なし/0z/部分欠測/全欠測、実走1/2/3/4+、取消・DNF・結果なし・surface遷移、同日/未来追加変更不変、順序/ID exact/重複拒否を検証する。空日付はns明示の厳密比較、Arrow string配列はループ外1回cacheし前回の既知接続・性能不具合を再発させない。

## 対照・学習・対象

control=元143 weighted77保存24本、static=旧track-variant-20261104のV84保存24本、variant=V84+今回4列の88。前回joint/opponentの新4列や本体は流用しない。主variant−staticは4列増分、副variant−controlはV7+4列を含む全体差。市場特徴を含むbinary初期screenで、現行joint/anchor6メンバーへの増分とはしない。

seed1/2/3×2019〜2026の新候補24本、各300round。2007開始の前年末cutoff、学習行順/カテゴリ辞書/OOF重みbytes/元params/native LightGBM4.6.0（SHA50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92）を一致させる。既存の馬単位baggingを保持。全体max2heavy各1thread。

smoke1本3round＋neutral A/A1本300roundを別計上し計26booster、calibrator0。A/Aは追加4列なし旧V84の2026seed1本体bytes/全頭raw/pに一致を要求する。新本体/spec/receipt/全頭raw/pを保存し再読込bit一致。

準備918,187行/64,701race（2007〜2026-06-26）、長期2019〜2026-06-21の343,883頭/24,855race/807日、判断時389race/5,254頭/15日（2026-08-15〜10-04）、直前21race/265頭/1日（10/31）を保持する。3seed raw binary pを平均後、STARTED全頭で和1に正規化した1ensembleを採点する。seed数を母数へ足さない。

## 指標・購入・不確実性・固定判定

長期主精度winner NLL。補助win binary logloss/Brier/ECE equal-mass10、Harville λ=(1,1)由来Top2/3 logloss/Brier。Top2/3専用headの学習/校正ではない。元complete-results集合/非勝者同着の留保を保持し直前Top2/3はUNKNOWN。

strict EV>1.2。長期主budget1000=EV降順最大10頭、馬番/ID同点順、100円単位均等floor・余り現金。副flat100=全該当100円。判断時主flat100、副budget1000。判断時/直前は元保存時オッズで選抜し公式payout_yen精算、placeholder won不使用。長期は保存確定側odds×勝者の参考決済で、発走前実行利益ではない。3cohort×3arm×2policyの18購入/18race/18day台帳と全頭ensembleを保存。

paired開催日bootstrap4000/seed20261106。NLL2比較の97.5%CI、ROI/共通1race利益差は2比較×2policyの98.75%CI。無購入日/レースを残しROI比は反復ごとに再計算、0投資反復があればROI CI=null、単日CI=UNKNOWN。固定モデル/保存seed所与の標本変動で、再学習分散と過去全研究探索の多重性を解消しない。

精度支持はNLL差<0かつ97.5%CI上端<0、winECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差と1race利益差の両98.75%CI下端>0。両比較別に支持/点資格を報告。点資格は各比較で長期NLL負・品質guard・長期主ROI/利益正・判断時NLL非正/主利益非負/購入あり・独立PASSのAND。総合は両比較AND。

有限24本screenまで。比率/列/定数/期間/seedの結果後再選択なし、自動追加96本/6mix再学習0。can_adopt=false/eligible_for_verdict=false/untouched_holdout=false。全て参照済み開発期間の事後再構築で、当時の新特徴捕捉や真の実運用精度を認証しない。

## 固定と独立監査

source scripts/roi_explore/actual3_speed_20261106、OUT artifacts/actual3-speed-20261106、QA artifacts/actual3-speed-independent-20261106。準備前/主学習前にplan/source/tests/原料/対照/nativeをSHA固定し後検証。独立担当は作者builder/学習/scorerをimportせず、全history graphと全4列/LASTを別式float64 abs1e-10/NaN/日付一致で再計算し元全列bits不変を検証。float32差は件数/最大差/ULPを診断だけに用い、nativeは固定作者入力で照合。

新旧72保存本体のpと、保存raw有48本体のraw、全54台帳、全指標/年度別/CI/固定判定を独立照合する。監査fit0。失敗source/log/部分出力を保全し、再試行前に独立診断・限定retry1回、2回目retry禁止。最終報告docs/research/actual3-speed-20261106.md、source copiesと閉じた全ログを最終SHAへ含める。本番/DB/外部取得/購入/自動化変更0。

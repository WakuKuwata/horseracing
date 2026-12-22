# 騎手と当該馬の過去騎乗経験・乗替相互作用の検証

2026年11月6日。ユーザー指定の1候補を、成績確認前に定義して固定する。研究ファイルだけを追加し、本番・DB・旧source/成果物・取得方針は変更しない。

## 独立設計意見と既往との差

既存030/元77には騎手変更のbinary、騎手/調教師の成績、騎手×調教師combo率がある。107騎手時変切片や市場残差系と同じ案を回すのでなく、馬hと今走騎手jの既存の騎乗関係を表す。前回までのV84への条件速度/相手次走/実走3窓の追加は固定継続条件を満たさなかった。その4列や結果を今回の候補選択へ流用・再調整しない。

独立調査と協議し、まず成績/時計/価格を使わないfamiliarity4列に限定する。同騎手と他騎手の速度差は成長・騎手選定との交絡と疎性を増やすため今回は含めない。window365/成績の縮約/連続騎乗streak等も追加しない。騎手×当該馬の履歴の記述であり、騎手の真の相性や騎乗による因果効果とは同定しない。

## 保存原料と今走騎手IDの来歴

speed-stateの保存race68,498/entry970,647、全STARTED965,617を利用する。全surface、取消除外、中止/結果なしも実出走なら含む。過去行は同一保存horse_idのR日<Tだけ。原V84の全列・既存観測pool・補正・欠測・順序・dtype・float bitsは不変。新4列と診断日付だけappendし、元V84/control77の保存本体を対照とする。

長期prepared918,187行にはraw jockey_idがなく、名前やencodingから逆算しない。今走(race_id,horse_id)を保存entryへexact key/dayでjoinして別target-context表にする。全918,187件が同日同keyのSTARTED行に一致しrawID欠損0だった。これは事後保存entryから再構築した今走の事前属性で、当日の予測時刻に捕捉済みとは認証しない。

judged5,254行とnearpost265行には元のraw jockey_idがあるので値を保持して使う。judgedは同key/dayの保存historyと全ID一致したが、元R02の静的入力の事後再構築という来歴を変えず、O_Jと同時捕捉とはしない。nearpostはhistory末10/30より後の10/31で全targetがhistory外、当時の保存入力のrawIDを保持しhistoryから上書きしない。

rawentry全970,647件ではjockeyID欠損/空/非string0、5桁970,299件とnk:5桁348件を確認。正当IDの先頭0/prefixを削除・正規化せずexact stringで比較する。「未騎乗」は保存履歴内pair未観測で、生涯初騎乗の保証ではない。現在の騎手は今走の事前属性として与え、集計する過去騎乗履歴はすべてT前日以前に限定する。保存外の実走や後日の訂正・乗替確定の有効時刻までは保証しない。

## 固定した4列

対象馬hの全prior STARTED数をN、今走騎手jがhへ過去に騎乗した数をn、同pairの最後の騎乗日をd_pair、hの最新prior STARTED騎手をj_lastとする。

- jh_prior_starts_log1p = log1p(n)。既知current jで過去pair0なら0。
- jh_prior_ride_share = n/N。N0ならNaN。過去騎手不明行もNに残しpair matchしない。
- jh_days_since_pair_ride = T−d_pair日。pair0ならNaN。上限clip/減衰/期間選択をしない。
- jh_returning_switch = j_lastとjが既知で異なり、n>0なら1、継続/保存履歴内初pairへの乗替なら0。N0またはlatest prior騎手不明ならNaN。latest不明行を飛ばして前の騎手へ進まない。

current jがNone/NaN/空なら全4列NaN。非string非missingIDは拒否。既知currentでN0はlog0/shareNaN/daysNaN/returnNaN。LAST=jh_last_prior_run_dateはpairの有無/currentID不明に関わらず全prior STARTEDの最大日、N0ならNaT、Xに入れずLAST<Tを要求する。

returnは他列と厳密な乗替情報から派生する交互作用を木へ明示する列であり、4列それぞれ独立した情報とは主張しない。今走の結果、騎乗成績、clock z、オッズをnew featuresへ読まない。

rider-history.parquetは[race_id,horse_id,race_date,jockey_id]の4列をhorse/day順で保存。target-context-{long,judged389,nearpost21}.parquetはKEYS/race_date/jockey_id/rider_sourceの5列。runner入力にはcurrentIDを新規追加せず、元frame+4+LASTの契約を保持する。

厳密な乗替は全prior STARTEDから自前計算し、元jockey_change列は変更しない。strict-switch-{cohort}.parquet=KEYS/race_date/strict_jockey_change/old_jockey_changeも保存し、finite値差とNaN差を監査する。事前metadata確認ではlongでfinite297/NaN74、judgedで両0。全surface等の履歴範囲差が示唆されるが原因と同定せず、診断値で列/条件を変えない。

## 合成差と境界検証

hの過去騎手をA,C,B（d10,20,30）、別caseではC,C,B、T100のcurrent A、最新Bで固定。別馬fのd10をC↔A逆swapし、同日別race・同trainer・同結果0/同q等なら騎手/コンビのglobal counts/率・馬hの時計/成績・最新騎手と既存binary change1を保てる。一方新pair nは1/0、returnは1/0になる。該当旧要約が同じで新規乗替と復帰を区別できる証明であり、旧77pipeline全列を実計算してbit一致したとは主張しない。

同日/未来の履歴追加変更不変、取消除外/中止枠維持、全surface、継続/初pair/復帰、current/過去騎手unknown、N0/pair0/lastunknown、exactID先頭0/nkの区別、順序/重複拒否、context joinのキー/日付/元rawID不変を確認する。空fixture IDsは明示文字列、日付はns厳密比較、Arrow配列をループ外cache。manifestは作成前のfiles listから自己を除外し、初回unit一覧の自己hash不整合を再発させない。

## 同条件比較・学習・対象

control=元143 weighted77保存24本、static=旧track-variant-20261104のV84保存24本、variant=V84+今回4列の88。主variant−staticは4列の増分、副variant−controlはV7+4列を含む全体差。市場特徴入りbinary初期screenで、現行joint/anchor6混合の増分ではない。

新候補だけseed1/2/3×2019〜2026の24本・各300round。2007開始/前年末cutoff、行順/カテゴリ辞書/OOF重みbytes/元params/native LightGBM4.6.0（SHA50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92）を一致させる。元の馬単位baggingを保持、全体max2heavy各1thread。smoke1本3round＋neutral A/A1本300roundを別計上し計26booster・calibrator0。A/Aは追加4列なし旧V84 2026seed1本体bytes/全頭raw/pを再現。新本体/spec/receipt/全頭raw/pを保存し再読込bit一致。

準備918,187行/64,701race、長期2019〜2026-06-21の343,883頭/24,855race/807日、判断時389race/5,254頭/15日（2026-08-15〜10-04）、直前21race/265頭/1日（10/31）を保持。3seed raw binary pを平均後、全STARTED頭で和1へ正規化した1ensembleを採点し、seed数を母数へ足さない。

## 指標・購入・不確実性・固定判定

長期主winner NLL、補助win binary logloss/Brier/ECE equal-mass10、Harville λ=(1,1)由来Top2/3 logloss/Brier。専用Top2/3headの学習/校正ではない。元complete-results集合と非勝者同着の留保を保持、直前Top2/3はUNKNOWN。

strict EV>1.2。長期主budget1000=EV降順最大10頭、馬番/ID同点順、100円単位均等floor・余り現金。副flat100=全該当100円。判断時主flat100、副budget1000。判断時/直前は同じ元保存オッズで選抜し公式payout_yen精算、placeholder won不使用。長期は保存確定側odds×勝者の参考決済で、発走前実行利益ではない。3cohort×3arm×2policyの18購入/18race/18day台帳・全頭ensembleを保存。

paired開催日bootstrap4000/seed20261106。NLL2比較の97.5%CI、ROI/共通1race利益差は2比較×2policyの98.75%CI。無購入日/レースを残しROI比を反復ごとに再計算、0投資反復があればROI CI=null、単日CI=UNKNOWN。固定モデル/保存seed所与の標本変動で、再学習分散/過去全研究探索の多重性を解消しない。

精度支持はNLL差<0かつ97.5%CI上端<0、winECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差と1race利益差の両98.75%CI下端>0。両比較別に支持/点資格を報告。点資格は各比較で長期NLL負・品質guard・長期主ROI/利益正・判断時NLL非正/主利益非負/購入あり・独立PASSのAND、総合は両比較AND。

有限24本screenまで。結果で比率/列/定数/期間/seedを選び直さず、自動追加96本/6mix再学習0。can_adopt=false/eligible_for_verdict=false/untouched_holdout=false。参照済み開発期間の事後再構築で、当時の新特徴捕捉や全入力の真の実運用精度を認証しない。

## 固定と独立監査

source scripts/roi_explore/jockey_horse_20261106、OUT artifacts/jockey-horse-20261106、QA artifacts/jockey-horse-independent-20261106。準備前/主学習前にplan/source/tests/原料/対照/nativeをSHA固定し後検証。独立担当は作者builder/学習/scorerをimportせず、全history/context/strictswitchと全4列/LASTを別式float64 abs1e-10/NaN/日付一致で再計算し、元全列bits不変を確認。float32差はcount/maxabs/ULPを診断だけに用い、nativeは固定作者入力で照合。

新旧72保存本体のpとraw有48本体のraw、全54台帳、全指標/年度別/CI/固定判定を独立照合、監査fit0。失敗source/log/部分出力を保全し再試行前に独立診断、限定retry1回・2回目retry禁止。最終報告docs/research/jockey-horse-20261106.md、source copiesと全閉ログを最終SHAへ含める。本番/DB/外部取得/購入/自動化変更0。

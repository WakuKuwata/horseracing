# 生年月日による月齢・同出生年内の成熟差

2026年11月6日。新しい研究source/docs/artifactsのみ。本番・DB・旧source/成果物は変更しない。

## 候補の選択

直近の追加特徴群と四半期再学習では、同じV84に対する予測精度と回収率の共同改善を確認できなかった。四半期更新はNLL微改善でもCIが0を跨ぎ、長期主ROI117.55→107.72%、判断時38.38→37.37%だった。

市場乖離の再校正は048、141、R10、過去の文脈残差・二次元診断と重複が強い。独立担当も、名前だけ変えた再探索を優先しないと指摘した。accuracy-improvement-review-20260913の未検証候補27、生年月日の原情報を優先する。原CSV73列のindex72には日単位のDOBがあるが、通常ingestは出生年しか保持していない。区間ラップは供給不足、月次再学習は四半期の失敗を受けて即延長しない。

rootと独立担当は4列案と最小2列案を比較し、月齢と同出生年内の相対月齢の2列を選んだ。出生月と若齢ダミーの追加は既存年齢・日付との重複が強い。既存年齢との相互作用は木へ委ねる。若齢群の結果で列・月・年齢を選び直さない。

## 原料と時点

先に結果を読まない供給監査を行う。scripts/roi_explore/birthdate_inventory_20261106.py、artifacts/birthdate-inventory-20261106/に、raw_data/jra-van/1986..2025のSHA・source・閉ログ、馬ID61/DOB72/観測日3だけから作ったbirth-eventsを保存する。成績列は読まない。各horse×distinctDOBの最初の観測日・原ファイル/行/行SHAを保持する。

予測日Tに使えるDOBは、同じhorse_idのraw観測日が厳密にTより前のものだけ。初回出走当日のDOB、未来の行、nk:等の別IDの推測結合は使わない。過去有効DOBが1種類なら使用、0ならUNKNOWN、2種類以上ならその矛盾が観測された日より後からUNKNOWN。同日・未来に判明した矛盾で過去特徴を遡及変更しない。DOBは観測日より前、targetで0<age_days<30×365.2425を満たすものだけ。年齢不一致は診断し、結果に合わせた馬選別はしない。

原ファイルの収録は2025年までなので、それ以降の初出走馬などのDOBを補完しない。供給監査の全体/年度/年齢別coverageと矛盾を採点前に確認する。既知DOBが実データに存在し、原料・ID・時点の整合が通れば有限screenへ進む。捕捉時刻の証明ではなく後から保存された原料による保守的な事前情報再構築であり、当時取得済みと認証しない。

## 固定する2列

1. `birth_exact_age_months` = (T−DOB)の日数 /30.4375。
2. `birth_peer_age_advantage_months` = (同じレース・同じ出生年の他の既知DOBの平均日付−自馬DOB)の日数 /30.4375。自馬は除外、欠損・矛盾馬は寄与しない。比較相手0ならNaN。正値は相手より早生まれ。

全STARTED馬の元集合のまま計算する。レース結果・価格・騎手・速度は新特徴の計算に使わない。生年月日と観測日によるgraphを別保存し、使用した自馬/相手の最大観測日を`birth_last_observation_date`として診断保存するがXへ入れない。全頭/相手なしNaNを維持する。未来DOB行・矛盾・成績・価格の変更で過去特徴が変わらないことを合成テストと独立計算で確認する。

## 比較と予算

原track-variant-20261104のV84 prepared918187行/64701race、実2007-01-06..2026-06-21をそのまま保持し、上記2列と診断日だけ追加する。旧列の行順/dtype/float bitsを変えない。長期評価は同じ2019..2026の24855race/343883行/807日、判断時389race5254行15日、nearpost21race265行1日。

control=元143 weighted77、static=保存年次V84、variant=V84+2列V86。主比較variant−static、副variant−control（既存V7込み）。前年末までの2007開始expanding、同じ重み・辞書・binary300round・params・nativeLGB4.6.0 SHA50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92。seed1/2/3×2019..2026の新24booster、旧77/V84各24本体は再利用する。

smoke2026seed1×3roundとneutralAA2026seed1×300round各1、計26booster、calibrator0。AAは追加2列を除いて旧V84の本体bytesと全頭raw/pを再現する。モデル/spec/辞書/重みSHA/全頭raw/p/receiptを保存し、再読み込みbit一致を要求する。3seedのsigmoid raw pを先に平均してから全fieldで和1にする。

## 指標・会計・固定判定

直前の四半期実験と同じ指標・購入規則・判定を維持する。主精度winner NLL、win binaryLL/Brier/ECE、同winからHarvilleλ=(1,1)由来Top2/3 LL/Brierは診断。長期主budget1000（strictEV>1.2、最大10頭、EV順/馬番/ID、100円単位均等floor、残金現金）、副flat100。判断時主flat100、副budget1000。長期は確定側価格のproxy精算、判断時は保存判断時価格で選抜し公式払戻で精算、placeholder wonを使わない。

paired開催日bootstrap4000/seed20261106、NLL2比較97.5%CI、ROIと共通1race損益差は2比較×2方策98.75%CI。無購入日/raceも保持、比率を再計算、0投資反復があればROI CI null、単日CI UNKNOWN。全年度と全cohortの18購入条件・36race/day台帳を保存する。若齢≤3歳群・DOB既知/不明は事前固定の精度診断のみ、購入ゲートに使わない。馬単位の部分集合では全fieldの勝率を再正規化せず、binaryLL/Brier/ECEと頭数・勝数だけを表示し、部分集合のwinner NLLは定義しない。

精度支持: NLL差<0/CI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持: 主ROI差/共通1race損益差の両CI下端>0。次段階資格: 両比較で長期NLL負/品質guard/主ROI損益正、判断時NLL非正/主損益非負/購入あり、独立PASSのAND。統計的支持と点推定資格を分ける。有限24本screenのみ、6混合へ自動延長0。can_adopt=false/eligible_for_verdict=false/untouched_holdout=false。

## 実行証跡と独立検証

source scripts/roi_explore/birth_maturity_20261106/、QA source scripts/roi_explore/birth_maturity_independent_20261106/、OUT artifacts/birth-maturity-20261106/、QA artifacts/birth-maturity-independent-20261106/。準備前に原料/sourceをSHA固定、unit・smoke・AA・独立preflight PASS後に主学習前freeze。独立担当は生年月日graph、同日境界・将来矛盾・相手除外、全特徴、旧列不変、全72本体/保存raw48/18replay推論、18会計/36台帳/指標/CI/判定を再計算する。作者core7と対象testsを明示し、作成中のreport/complete補助sourceをunit対象globへ巻き込まない。

全agent合計max2heavy、各native/BLAS/NUMEXPR1thread、rootが実データを統括。失敗時source/log/outputを保存、独立診断後に限定retry1のみ。自己hash・開いたlogの自己束縛を避ける。prepare-sourceと最終frozen-sourceを分け、閉ログ/source copies/最終manifestを保存する。最終報告docs/research/birth-maturity-20261106.md。

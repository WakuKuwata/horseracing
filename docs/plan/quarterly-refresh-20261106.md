# 年次固定から四半期expanding再学習への変更

2026年11月6日。新しい研究source/docs/artifactsだけを追加し、本番・DB・旧source/成果物は変更しない。

## 既往と優先順位

直近のjoint条件集約・相手次走・actual3・騎手馬経験・距離応答・相手事前能力時計補正は、V84への追加による精度と回収率の同時改善を確認できなかった。前回の相手基準時計はNLL点改善でもCIが0を跨ぎ、長期主ROI117.55→105.15、判断時NLL悪化で不通過だった。これらの失敗候補を積み増さない。

次の優先1は学習更新頻度の変更。docs/accuracy-improvement-review-20260913 §12とaccuracy-doubt-and-proposals-20260914は月次expandingを未検証とし、独立検索でも実験結果が見当たらなかった。旧101の時間減衰/短期窓、直近校正だけの更新とは異なる。優先2の出生月/正確な年齢、優先3の過去ラップ形状は生年月日/ラップ原料の供給・捕捉時点の確認が必要で、今回は下げる。市場log(q)offsetは060で既に実施済みなので新案ではない。

AGENTS.mdに従い独立担当が時点/OOF/新規性/計算量をレビュー。rootは月次・直近18か月48fit案と、四半期・全2019〜2026H1の66fit案を比較し、独立担当も後者を推奨。長期24,855raceの同一母集団を保ち、既知の直近成績だけを選ばないことを優先する。今回を月次再学習の検証と呼ばず、年次→四半期という1固定介入とする。

## 同じ材料と異なる学習締切

原料は旧track-variant-20261104のV84 prepared-input.parquet918187行/64701race、実日付2007-01-06〜2026-06-21（設定上限6/26と実データ末日を区別）。判断時389race5254行/15日、nearpost21race265行/1日も丸copyし、全欄/行順/dtype/float bits/KEY/価格/教師を変えない。新特徴/追加列/新時計補正0、原84列のまま学ぶ。

YEARS2019〜2026、seed1/2/3。control=元143 weighted77、static=旧年次V84、variant=四半期V84。主比較variant−staticは学習更新手続きの差、副variant−controlは旧V7も含む全体差。旧77/V84各24本体を再利用する。

- Jan1締切/Q1は、その年の旧V84年次3本体をそのままreuseする。
- 2019〜2025のApr1/Jul1/Oct1と2026のApr1、計22締切×3seed=66本を主学習する。
- 各締切Cの学習は元preparedからdate<Cだけを元の行順で抽出し、2007開始の全履歴を保持する。予測はC<=date<次quarterだけ。後の締切で過去quarterの予測を上書きしない。
- 判断時確認用に2026-07-01締切3本を別学習し、実学習末6/21の同じモデルを8〜10月/10月31日に固定適用する。10月更新まで再現した四半期運用とは呼ばない。

旧read_rowsのrace_ok/非同着/1winnerの全field選別済みbinary学習母集団を保持。Top2/3教師availabilityによる新たな学習行選択はしない。BASE_PARAMS/300round/binary objective/seed/native LightGBM4.6.0 SHA50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92を固定する。

category mapsは各締切以前の学習行の観測値のみでpd.uniqueの既存順序を使い直す。未知/欠損target categoryはNaN。同じ84列でも辞書は更新されるので、booster+strict-prior辞書+同weight recipe更新bundleの評価であり、booster係数だけの純粋効果ではない。

## OOF重みの時点とJan再利用証明

固定143 weights.parquetは2019〜2025の321271行でteacherは各年の前年まで。学習行のexact KEYで先に限定し、各present p_oofのoof_train_through<その行のyearを要求する。2026の追加学習行はcoverageが無くneutral1。過去観測の価格を使う既存EV重みの計算式(center1.2,width.2,amplitude1)とinformative complete-race規則は変更しない。

各締切のtrain subsetでinformative meanを再計算するため、異なる学習集合へ旧vector bytes不変を要求しない。原重み入力/計算式・行順を保持し、cutoffごとの実vector SHA/coverage/normalizationを保存する。将来行のlabel/category/OOFを追加・変更しても、それより前のcutoffのtrain keys/design/maps/weightsは変わらない純関数テストを行う。入力bytes不変と保存モデル再推論を確認し、予算外の合成再学習を追加しない。

各8年のJan1についてdate<Jan1とyear<Yの行集合/順序一致、old77/V84仕様・全48receipt・train keySHA/maps/weight vectorbytes/params/nativeの一致を証明する。Q1を旧cached pからreuseしても、quarterly手続きをJanに実行した同一条件であることを数値前に確認する。

## 保存と監査単位

new main66、July固定replay3、smoke2026Apr1seed1×3roundとneutralAA2026Jan1seed1×300round各1、計71booster/calibrator0。AAは旧2026seed1 V84本体bytes/全頭raw/pを再現する。smoke/AAと主69は別計上。異なる月/頻度/seed/roundを結果で選ばない。

各モデルの本体/spec/receipt/train cutoff/actual end/KEY SHA/maps/weightvectorSHA/native/source/protocol/全対象raw/pを保存し、再読込の予測bit一致を要求する。Julyモデルはjudged/nearそれぞれのraw/pを別保存。control/static/variantのper-seed replay raw/pも保存する。3seedのraw sigmoid pを先に平均し、その後全STARTED field内で和1にする。

cutoff-schedule.jsonとmodel-routing-long/replay2parquetで各rowのmodel_cutoff/reuse_annual/schedule_roleを保存。長期は同24855race/343883頭/807日、比較用の既存all STARTED/教師/価格を維持する。学習単位が変わるため主long distinct native本体は77旧24+V旧24+新66=114、July3追加で117。主longの保存raw付きはV旧24+新66=90、元77旧24はraw未保存pのみ。replayは3arms×3seeds×2cohort=18回の推論でモデルを18本fitしたと数えない。

新学習行やfeatureは後から保存された再構築入力で、元Vのclock/教師/ID/metadata/class混合の留保を継承する。履歴・学習cutoffより前だけを使うことと当時の全入力の捕捉保証は別。保存判断時価格O_Jは維持し、静的条件の同時刻捕捉まで認証しない。既読開発期間で未使用holdoutではない。

## 精度・購入会計・固定判定

主精度は長期winner NLL、win binaryLL/Brier/equal-mass10 ECE、同winのHarville λ=(1,1)由来Top2/3 LL/Brierを診断表示。専用Top2/3 headや校正を学習したと呼ばない。complete教師と非勝者同着の旧留保を継承し、nearpostはTop2/3 UNKNOWN。全cohort・年度・両比較を報告する。

strict EV>1.2。長期主budget1000はEV順最大10頭、同点馬番/馬ID、100円単位均等floor、余り現金。副flat100は全該当100円。判断時主flat100/副budget1000。判断時・nearpostは公式payout_yen精算、placeholder wonを使わない。長期は100×確定側odds×y_winのproxy精算で発走前の実行利益ではない。3cohort×3arm×2policyの18条件・全頭/race/day台帳を保存する。

paired開催日bootstrap4000/seed20261106。NLL2比較97.5%CI、ROI/共通1race利益差は2比較×2policy98.75%CI。無購入日/raceを共通母数に残し、ROI比は各反復で再計算、0投資反復ならROI CI=null、単日は全CI UNKNOWN。保存3seed所与の標本変動で、再学習分散・全研究探索の多重性は解消しない。

精度支持はNLL差<0/CI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通1race利益差の両CI下端>0。次段階の点推定資格は両比較で長期NLL負/品質guard/主ROI利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。支持と点推定資格を分ける。今回有限66本主学習＋3本固定replay screenまで完遂し、結果で列/定数/期間/seed/買い方を選び直さず、自動96本/6混合への延長0。本番採用不可 can_adopt=false/eligible_for_verdict=false。

## 実行証跡

source scripts/roi_explore/quarterly_refresh_20261106/、QA source scripts/roi_explore/quarterly_refresh_independent_20261106/、OUT artifacts/quarterly-refresh-20261106/、QA artifacts/quarterly-refresh-independent-20261106/。準備前と主学習前にsource/計画/tests/入力/旧対照/runtimeをSHA固定。準備・unit・smoke・AA・独立preflight PASS後に69本へ進む。独立preflightは全frame/route/quarter範囲/strictpast/maps/重み/Janproofを別実装で検算。独立fullは117unique本体・全頭p/保存raw90long・全replay18推論・全18購入条件と36race/day台帳・全指標/年度/CI/固定判定を照合する。2026replay年度aggregate witnessはfit/score/bootstrap0。

全agent合計max2heavy・各native/BLAS/NUMEXPR1thread、rootが実行を統括。失敗source/log/outputを保存し、再試行前に独立診断、限定retry1まで。manifest自己参照禁止、開いた実行logを自身へhashしない。補助report/complete/review sourceは主数値coreと分けて最終保存へ含め、auxiliaryはsubdirへ。最終報告 docs/research/quarterly-refresh-20261106.md と全source/閉ログ/最終SHAを保存する。

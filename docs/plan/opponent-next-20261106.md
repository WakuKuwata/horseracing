# 相手馬の保存履歴内初回次走から過去走の相手水準を表す検証

2026年11月6日。ユーザー指定の1候補を検証する。本番・DB・旧source/成果物を変更せず、研究ファイルを追加する。

## 独立設計レビューと既往との差

前回の条件別速度4列はV84比で長期NLL/ROI・判断時損益の固定継続条件を満たさなかった。今回その列を引き継がず、元V84へ新4列だけを追加する。BTはR時点の順位、Vは当日の時計、今回の方法はR後かつ予測日前に判明した相手の初回次走Sから情報を得る。

AGENTS.mdに従い設計/特徴実装/学習実装/独立検算を分担する。独立提案を採り、Sの絶対補正速度を使って相手水準を表す。検討したS−R速度差は追加せず、複数候補から結果選択しない。Rの候補はz有観測に限定せず全STARTED flat履歴から取り、欠測した直近Rを飛ばさない。Sも全STARTED履歴から先に固定し、その後で条件判定する。地方/海外等の未収録出走は保証できないので「保存履歴内の初回次走」と呼ぶ。

## 固定した時点・特徴契約

保存speed-stateの全race68,498、entry970,647（started965,617/cancelled5,030）、result965,603を使う。結果なしstarted14件もfirst-next選択には含め、後の有効レースへ飛ばさない。旧Vの全747,430補正z観測を再推定・削除せず利用する。IDは保存文字列そのまま、別prefixの同一馬推測はしない。

対象馬h・予測日Tごとに、同じIDの全STARTED平地履歴からR日<Tの最新3走を取る。flatはNFKC/strip後のexact aliases芝/turf、ダ/ダート/dirtのみ。対象Tの結果/オッズ/同日結果は新特徴へ読まない。Rのsurfaceを使い、今走Tのsurfaceで履歴を絞らない。

各Rの全STARTED相手o≠hについて、oの全surfaceの全STARTED履歴の次の出走Sを一意に先に固定する。S日>R日、S−R≤60日、S日<T、SとRが同じcanonical flat surface、Sの補正済み速度zが有限の場合だけ適格。Sが中止/結果なし/時計欠測/違うsurface/範囲外ならそのlinkは不適格で、次々走へ進まない。取消entryは初回出走Sと数えない。同日も全て除外する。

Rごとの適格相手数n、相手水準L=ΣzS/(n+5)。n=0はL=NaN、観測された0と区別する。対象馬自身のlinkは必ず除く。

- oppnext_level_mean: 最新3Rのうちn>0のLをexp(−(T−R日)/365)で重み付けした平均。365日はe-fold。
- oppnext_level_last: 最新RそのもののL。最新Rのn=0ならNaNで、古い適格Rへ飛ばさない。
- oppnext_observation_count: 最新3RのΣn。独立した相手馬数でなく、同じ相手/Sの重複を許すlink数。
- oppnext_coverage: Σn/Σ(各Rの全STARTED数−1)。未出走相手や不適格Sも分母へ残す。

Rなしならmean/lastNaN、count0、coverageNaN。分母0もcoverageNaN。分母>0かつn=0ならcoverage0。LAST=oppnext_last_observation_dateは適格Sの最大日、なしならNaTで、Xへ入れない。全R<Tと全適格R<S<Tを検証する。最終日付の入口検査でもLAST<Tを要求する。

last3/60日/縮約5/e-fold365を成績確認前に固定し、HPO/感度選択/閾値探索しない。全started linksにR/o/Sキー・日付・surface・z・適格理由を保存する。全cohortの履歴/相手/適格件数・coverage・欠測を記録する。これは成長/状態/クラス差や同surface内条件差、再出走選択の影響を含む情報表現で、真のレース水準の因果的な補正ではない。

## 比較・学習・対象

control=元143 weighted77保存24本、static=旧track-variant-20261104のV84保存24本、variant=V84+今回4列の88特徴。主variant−static、副variant−control。前回joint_conditionの新88本体/新4列を使わない。市場特徴を含むbinary screenであり、現行joint/anchor6メンバーの増分は今回未検証。

新候補だけseed1/2/3×2019〜2026の24本、各300round。2007開始の前年末cutoff、元学習行順/カテゴリ辞書/OOF重みbytes/params/native LightGBM4.6.0（SHA50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92）を一致させる。元の馬単位baggingを保持。全体max2heavy各1thread。

全準備918,187行/64,701race、長期2019〜2026-06-21の343,883頭/24,855race/807開催日、判断時389race/5,254頭/15日、直前21race/265頭/1日を保持。3seed raw binary pを平均後、STARTED全頭で和1へ正規化した1ensembleを評価する。seed数をレース数へ足さない。

元入力の全列/順序/dtype/float bits/欠測を不変にし4列+LASTだけappend。学習本体/spec/receipt/全頭raw/pを保存し、保存後再読込はbit一致。smoke1本3roundとneutral A/A1本300roundを主24とは別に実行し計26booster、calibrator0。A/Aは追加4列なしの旧V84 2026seed1本体bytes/全頭raw/pを再現する。原V raw履歴・z/教師/対照の留保を継承する。

## 指標・購入・不確実性・固定判定

長期主精度winner NLL、補助はwin binary logloss/Brier/ECE equal-mass10、Harville λ=(1,1)由来Top2/3 logloss/Brier。専用Top2/3headをfitした結果ではない。complete結果集合と非勝者同着の留保を継承し、直前Top2/3はUNKNOWN。

strict EV>1.2固定。長期主budget1000=EV降順最大10頭、馬番/ID同点順、100円単位等配分・余り現金。副flat100=全該当100円。判断時主flat100、副budget1000。判断時と直前は保存当時オッズで選抜し公式payout_yen精算、placeholder won不使用。長期は保存確定側odds×勝者の参考決済で、発走前実行利益とはしない。3cohort×3arm×2policyの18購入/18race/18day台帳と全頭ensembleを保存する。

paired開催日bootstrap4000/seed20261106。NLL2比較の97.5%CI、ROI/共通1race利益差は2比較×2policyの98.75%CI。無購入日/レースを保持しROI比は反復ごと再計算、0投資反復があればROI CI=null、単日CI=UNKNOWN。固定モデル/保存seed条件付きの標本変動で、再学習分散や過去全研究の探索多重性を解消しない。

精度支持はNLL差<0かつ97.5%CI上端<0、winECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差と1race利益差の両98.75%CI下端>0。両比較別に支持/点資格を報告する。点資格は両比較それぞれで長期NLL負・品質guard・長期主ROI/利益正・判断時NLL非正/主利益非負/購入あり・独立PASSのAND。総合は両比較AND。

今回有限24本screenまで。結果で比率/列/定数/期間/seedを選び直さず、自動追加96本/6mix再学習0。本番採用不可/eligible_for_verdict=false/untouched_holdout=false。すべて参照済み開発期間の事後再構築で、当時の新特徴の捕捉・全外部出走/報告修正の有効時刻まで認証しない。

## 再現性・独立監査

source scripts/roi_explore/opponent_next_20261106、OUT artifacts/opponent-next-20261106、QA artifacts/opponent-next-independent-20261106。準備前と本学習前にplan/source/tests/原料/対照/nativeをSHA固定し後検証。独立担当は作者features/学習/scorerをimportせず、全linksと新4列を別式float64 abs1e-10・NaN/LAST一致で検算、原全列bit不変を確認する。float32cast差はcount/最大差/ULPを診断のみとし、nativeは固定作者入力で照合する。

syntheticでR<S<T境界、同日未来変更不変、自己除外、最初S中止/欠測/別surface/取消・次々走へ飛ばさない、60日境界、latest3/latestR欠測、同じ相手の重複link、nohistory/zero/NaN、pool不変を確認する。独立native新旧72本体の保存pとraw有48本体のraw、全54台帳、全指標/年別/CI/固定判定を照合する。監査fit0。

失敗source/log/出力を保全し再試行前に独立診断、2回目の再試行禁止。最終報告docs/research/opponent-next-20261106.md。閉じた全ログとsource copiesを最終SHAへ含める。本番/DB更新/外部取得/購入/自動化はしない。

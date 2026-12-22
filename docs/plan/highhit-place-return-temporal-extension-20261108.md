# 複勝直接収益回帰の固定時系列拡張（草案）

2026-11-08。設計レビュー前のdraft。追加のsource変更・ラベル読取・fit・ROI計算はまだ行わない。新2024Q4全頭精算ラベルの正式releaseは0件であり、画像金額QA、全頭・状態・identity結合、独立監査と最終sealがPASSした資料だけを後段で使う。元の6screen・90policyは同時条件不通過、採用0のままである。

目的は、既存の複勝直接平均回帰を同じ18条件で二つの過去→後年区間に適用し、収益・的中頻度・購入頻度が同時に支持されるか確認すること。2025/26の成績と先行研究は既読であり、2024PDFの復元も既存結果を受けた追加調査である。未参照holdout、前向き検証、購入時点の期待回収率の検証とは呼ばない。

## 入力と実行前の停止条件

source/footerだけの棚卸しは `artifacts/highhit-next-roi-readiness-20261108/inventory.json`、SHA256 `be483e8dd5c92c75157a42372805e24c508eefcd3acc3ce452b0135c43907d34`。各素材・旧source・係数・cache/receiptのSHA、schema、年度cutoffは同JSONを継承し、実行前protocolで再固定する。footerの年幅は個々の対象IDの存在証明ではない。

- 全年の研究特徴：`artifacts/highhit-place-subset-20261107/score/prepared.parquet`。2021〜2026、261,443行。2024素材はあるが、2024の較正済み予測は未保存。
- 2025/26の保存予測：同 `predictions.parquet`、77,310行。既存 `models/year_2025/{market,plus_ability}.json` と `models/year_2026/{market,plus_ability}.json` を同recipeで再利用する。2025の較正学習は2024-12-28まで、2026は2025-12-28まで。
- 旧直接回帰入力：`artifacts/highhit-place-return-20261107/score/prepared-forecast-inputs.parquet`。2025/26だけであり、現CLIは2025学習→2026適用をhardcodeしている。変更なしで新期間を実行できるとは扱わない。
- 2024Q4精算factpack：正式release後の固定manifest、画像QA、全頭join、独立監査、zero-label sealを必須入力とする。現821正数候補を821完備レースと数えず、学習件数・交差件数は未確認とする。2024Q4の収益学習教師は新正式qualified factpackだけを値源とし、旧pilotは回帰照合証拠に留める。新packでHELD/除外となったraceを旧pilotから再追加せず、値の補完・上書きもしない。重複race/horseの食い違いは両原本を保持してHELDにする。
- 2025/26精算factpack：既存公式資料・raw positive集合・全頭結合の保存証跡を固定する。旧 `y_place` 一致やpositive数が2/3という条件だけを、公式払戻の全件完備証明の代用にしない。既存監査の証明範囲、未確認・除外母集団を明記し、不明raceは未精算のままにする。 レース別coverage台帳へ、公式由来・race/券種identity・全positive行の完全取得/parse・一意な整数馬番/円/stake・全started対応/非出走/同着等の除外を、それぞれ何の既存receipt/sourceが証明するか記録する。保存rawに完全性証拠がないraceはHELDのままとする。全数PDF画像の再監査を一律条件にはしない。

release前の新ラベルread、欠損払戻の0化、将来教師を使った特徴作成、結果を見た入力補修・閾値変更は禁止。必要な年度・完全性・cutoffが欠ければ、その段階で候補未確認と記録して停止する。追加取得・DB変更・本番変更は本計画に含めない。

## 研究用Top-kと実際の精算対象を分離する

旧phase5は最終started頭数 `n` から `k_research=2 if n<=7 else 3` を作り、Top2/3の予測・教師をrouteしている。これは発売開始時頭数による払戻対象や、予測時点で可知だったkを証明しない。旧 `p_original`、`r0`、`p_plus_ability`、`a=log(q)`、`c=logit(p_original)-logit(r0)`、`b=log(n/k_research)` は、比較可能性のため同じ研究recipeのまま固定する。qは確定単勝逆数のレース正規化値であり、実複勝市場確率ではない。

新しい精算教師 `y_place_settled` は、正式に完備認証された公式複勝positive馬集合への所属から直接作る。正数馬のRは `place_return_yen/100`、同じ完備started全頭の残りだけR=0とする。旧 `y_place_research` は上書きせず、両教師の不一致をrace/horse単位の別flagで保存する。旧settleの「公式集合がfinal-n研究教師と同じ」というgateは新精算の資格条件にしない。観測したpaid2/3から発売開始時kや予測時kを逆算しない。

したがって `p_plus_ability>=閾値` は旧研究scoreによる共通選抜であり、実際に払戻を受ける事象の較正済み確率と主張しない。最終7頭・実払戻3頭などの有効精算事実も、完備認証されれば収益学習・精算に含める。不一致だけを成績改善目的で除外しない。as-ofの頭数・取消時点は未証明のまま記録し、購入可能性や新しい確率精度の改善判断へ昇格させない。不一致層は件数と固定の点診断だけとし、新selectorや有利な層の採用を追加しない。

## 時間順序と実fit上限

|段階|学習可能範囲|適用範囲|実fit|
|---|---|---|---:|
|不足する2024集合較正|旧研究教師・特徴の2021〜2023、最終日<=2023-12-31|2024全予測。収益学習にはQ4の正式精算交差だけ使用|market/plusの2|
|直接収益fold1|正式精算済み2024Q4のみ、最終日<=2024-12-31|2025の固定全予測|mean2arm|
|直接収益fold2|正式精算済み2024Q4+2025、最終日<=2025-12-31|2026-01-01〜2026-08-23の固定全予測|mean2arm|

追加fitは集合較正2＋収益回帰4の計6だけ。booster、6mix、Top2/3λの再学習は0。2024較正のL2=.01、bounds±5、train-only標準化ddof0、shared a、ゼロ初期値、集合NLL・DP・optimizer条件は旧phase5のまま。2024の6cache/receiptと過年λのcutoffを検査するが、当時のnative booster本体が保存されていない来歴限界を継承する。

2025/26較正器と保存予測は再fitしない。研究k、特徴、価格健全性filter、全頭集合が同recipeであることを検証する。2024較正には新公式精算教師を使わず、過年の旧研究教師だけを使う。2024の収益学習特徴は<=2023較正器の適用値、2025の収益学習特徴は<=2024較正器の保存適用値とする。fold2の収益学習に2026教師・統計・availabilityを混ぜない。Q4だけから通年への分布差と、2025/26公式coverageの偏りは制約として報告する。

収益回帰は旧phase6と同じ `mu=exp(intercept+X beta)`。市場特徴armは[a,b]、能力追加armは[a,b,c]、どちらも切片あり。Rを全馬で直接回帰し、muに着内scoreを再乗算しない。raceを等重みにしたhorse-mean `exp(eta)-R*eta` のrace平均＋非切片L2=.01/2、切片無罰則。各foldの学習全頭だけからmean/std(ddof0、std0は1)、共通a/b統計を両armで共有する。初期値0、bounds[-5,5]、L-BFGS-B/maxiter500/ftol1e-12/gtol1e-8を継承する。連続非負Rのmean quasi-likelihoodであり、Poisson分布・整数教師・等分散は仮定しない。非有限・非収束なら失敗原本を保存し停止、設定変更や自動再fitは行わない。

## 同じ18条件と精算順序

両mean armとも共通の旧 `p_plus_ability>=.5/.6/.7 × mu>=1/1.1/1.2` の9条件、計18。inclusive、各100円、全該当馬、購入頭数上限なし。新しい閾値・ratio・人気filter・k不一致filterを増やさない。市場mean armも能力scoreを共通gateに使うので、戦略全体が市場情報だけとは呼ばない。

各foldはpredictor-only入力で全予測、18選択キー、全頭・選択manifestを耐久保存しreadback receiptを確定した後で、適用年の公式availability・教師・払戻をjoinする。fitは別教師配列だけを受け取り、selectorに教師/払戻/availabilityを渡さない。この順序は既読データを未参照に変えないが、今回の実装から精算情報が選抜へ流れることを防ぐ。旧phase5/6出力は改変しない。

未精算をdropnaして全予測成績に見せない。全forecast母数で選択race/日/点数と頻度を保存し、そのうち精算できた部分の同指標と未精算数を併記する。ROI・的中率は公式精算完備部分だけのratioとし、未知払戻を0にも推定払戻にも置換しない。公式被覆の偏りが残るため、完備部分の収益を全開催の実行可能収益へ外挿しない。

## 固定評価と多重性

主集計は二つのout-of-training適用年を結合した2025〜2026-08-23、後期確認はその内の2026。2025単年と月別は点診断とする。主集計と後期は重なるので独立した二検証とは呼ばない。各arm/条件について点数、購入日、購入race、的中率、平均研究score、平均mu、実ROI、損益、日別会計、最大連敗/DD、上位5払戻0化を保存する。旧phase6と新結果の差は学習期間・精算資格変更を含むため、そのまま能力特徴の因果的増分と呼ばない。2armの比較は各fold共通の入力・精算母集団・共通gateで行う。

CIは固定予測を条件とする開催日cluster bootstrap。ある日の全race・全馬・全購入を一つにして再標本化し、馬単位iidやrace内独立は仮定しない。主集計は適用年ごとに開催日を再標本化して結合、後期は同じ2026のdrawを共有する。両arm・全policyでdrawを同期する。 各適用年の抽出日集合は、未選抜・未精算・0購入日を含む全forecast開催日に事前固定し、全18条件で同じpoolを使う。購入日のみやpolicyごとにpoolを選び直さない。ROI=ΣR/N、hit=Σy_settled/N、gross gap=(Σmu−ΣR)/Nを毎回ratioで計算する。0分母はnullとし回数を保存する。

旧方法の40,000回・seed20261107を継承し、今回の18×3指標×2集計期間=108の固定familyに両側alpha=.05/108を適用する。極端なtailのMonte Carlo限界と有効rep数を併記し、結果を見てrep数・seedを増やさない。旧90policyに同じ18を追加再適用した累計108policyであり、事後探索の履歴は消えない。このCIは今回の固定familyの補正であって、旧90・全ての先行仮説・fit不確実性を含む全研究FWER保証ではない。追加のarm差・層別・月別・単勝について新CIや有意差選抜は行わない。

mu帯 `[0,.5,.75,1,1.1,1.2,1.5,2,+inf]` 左閉右開の全頭金額較正を点診断する。`p_plus_ability` とsettlement targetのBCE改善は本計画の主張対象にしない。

## 暫定継続gateと未達時の扱い

複勝の研究継続候補には、同じ一条件が主集計と後期2026の双方で次を満たすことを要求する。300点以上、購入50日以上、実複勝的中率50%以上、公式完備母数の購入race率10%以上、全forecast母数での選択race率10%以上、ROI>1かつ上記補正ROI下限>1。主集計だけの通過、別条件の年ごとのつなぎ合わせ、未精算の有利な除外は通過にしない。2025単年は方向・件数診断として全条件を公開し、後期を支える独立検証とは数えない。

単勝の20%的中率は元の単複比較の暫定基準として保持するが、本計画に新単勝selectorは作らない。同じ馬の保存単勝proxy会計は点診断だけで、単勝20%を満たしても本複勝条件の救済・単勝採用には使わない。

閾値は結果に合わせて緩めない。全18不通過ならこの拡張による同時改善は支持されないと結論する。新factpack未完備、時系列違反、必要件数不足、監査未完なら候補未確認のままにする。研究gateを満たしてもclosing proxy・as-of k不明・既読探索・非一様coverageが残り、`can_adopt=false`を維持する。これは採用でなく、購入時点データによる次の前向き検証へ進める根拠の判定である。

## 実装前レビューと保存契約

本draftへのroot・独立second opinion後に計画を確定する。sourceは新しい研究wrapperとして別pathに作り、旧source・成果物は変更しない。実行前にplan/source/tests/runtime、旧素材と4較正器、新2024正式factpack、2025/26精算来歴、全cutoffと対象日をprotocolへ固定する。Arrow/pandas/NumPy/optimizerの実loaded origins・native dependenciesを含むtraining runtimeを使い、PDF専用591runtimeを機械的に流用しない。

必要な合成検証は年度境界、同recipe再利用、2024以降教師の較正fit排除、fold別train-only統計、混合年収益学習のcutoff、別教師配列、paid集合由来targetと研究k不一致の保持、未精算0化拒否、選抜前精算非access、ratio/daycluster会計。独立監査は追加fitをせず保存係数からmu・選択・会計・CIと判定を別式で照合する。合成optimizer・実較正2・実mean4を別計上し、初回失敗は原本保存、独立診断前の再試行と2回目の再試行は禁止する。

このdraft作成時点の新ラベルread=0、新fit=0、新ROI計算=0、source変更=0、DB/HTTP=0。画像初回読取が未封印の担当者に、教師・払戻・勝馬集合・詳細ledgerを開示しない既存のcoordinator-private契約を継承する。

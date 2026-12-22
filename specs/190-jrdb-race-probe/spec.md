# 190 JRDBレース単位学習・相対特徴の比較

2026-11-17。承認された3案を実学習し、現行187 B50と同じ全頭・年・seed・価格で比較する。旧179〜189と本番187/朝184の原本・モデル・コード・設定を変更しない。全書き込みは新190領域のみ。新たな提供元HTTP・DB接続/書き込み0。

## 固定する3案

- CL128: 元P128の128列、binaryに代えてレース単位のconditional-logit（勝者NLL）。
- REL: 元P128＋R18の146列、元のbinary目的。
- CLR: RELと同じ146列でconditional-logit。

予測候補は全て0.5×保存済み112＋0.5×各新規親。現行B50は0.5×保存済み112＋0.5×保存済みP128。混合比の再探索なし。全案300round、元FIXED_PARAMSのfeature_fraction=.8、63leaves、minleaf1000、L2=10、bagging=.8、各1thread、無加重を継承する。offset・学習回数探索・学習済み校正・LLM・テキスト追加は今回混ぜない。R追加に伴う特徴抽選変化も含む実用レシピの比較であり、純粋な因果的情報効果とは断定しない。

## 入力と相対特徴

185の元937,475行・172列と適格895,515行を、順序・型・全セルまで保存する。ただし、この元native母集団はSQLで最終startedに限定されているため、相手側の入力をこの集合から作ってはならない。

KYI原本の宣言全馬のキーと血統番号からpeerframeを先に構築する。CYB原本からworkout_indexとfinish_indexを直接取得する。過去走4指標は全宣言馬のhorseID/対象日をtargetとして、既存187正式SED factsから7暦日lag・最新3源走の同じ規則で再計算する。現レースの185 membership・ラベル・entry_statusを参照してpeer値を埋めたり欠測化したりしない。過去の実出走事実を用いることと現targetの最終starter選択を区別する。6指標の元172対象値との一致は検証だけに使い、差を上書きして合わせない。 CYBの歴史可用性は旧180と同じ土日だけのassumed_available_at規則を全宣言馬へ共通適用し、平日・祝日開催のraw既知値もこの比較では使用不可とする。これは既存入力の再現のためで、実際の平日配信がなかったと主張するものではない。weekday以外のstarted/membership由来maskは用いない。

6指標は調教指数・仕上げ指数・P16 mean3のearly_position_frac/last3f_rank_frac/position_gain_frac/pace_rank_balance。各指標について、自己値−他の宣言馬の有限値中央値、および(#他馬値<自己値＋.5×#同値)/他馬の有限値数を作り12列とする。raw方向を保持し、値が高いほど良いという意味付けをしない。自己値不明または既知peer0なら双方NA。

残る6列は、宣言頭数、他馬の調教2指標の既知セル率、過去走4指標の既知セル率、early指標の既知他馬率、early<=1/3の既知他馬比率、(1−自己early)×その比率。母数は原本の宣言頭数または明記した既知peer数を用い、最終出走頭数や結果で変えない。peer計測値不明を悪い値や0で代用しない。原本とrawpeerframeを固定したままtarget/baseの行・現レース結果を変更しても、共通targetのR値が変化しないことを確認する。

原本SHA・取得証跡との一致と7日lagだけで、過去09時原版や正式発行履歴が証明できるとは主張しない。historical_revised=true、historical_point_in_time_proven=false。KYI宣言原本とoutcome非依存peerframeの完全性をB/Cのfit前に監査する。

## レース単位目的と予測

全学習・予測行はrace_id/馬番順、各raceを連続した完全groupとし、勝者がちょうど1頭であることを検証する。conditional-logitはscoreのレース内softmax、損失−log(p_winner)、grad=p−y、対角Hessian=max(p(1−p),1e−6)。group外でsoftmaxしない。初期score0、市場offsetなし。新190のvectorized版を旧039のloop oracle・有限差分・極端score・group置換で検証する。学習に渡すmetric=Noneとboost_from_average=falseをレシピに明示する。

CL128/CLRの正式確率はnative raw_scoreを一回だけrace-softmaxした値。RELはnative binary sigmoid。保存後と独立再予測でも同じ変換を行う。混合後の追加正規化やisotonicは行わない。profile・groupサイズ/順序・カテゴリ辞書・コード・モデル・データSHAを成果物に束縛する。

## 有限な選択と検証

screen2021〜2023各3seed、3案27fit。全年度/pooledの母数・raw品質適合、pooledの対B50 NLL負、3年中2年以上負を必須とし、pooled差最小を1案だけ選ぶ。同値許容1e−12でCL128→REL→CLR。該当なしなら27fitで完了。

選ばれた1案だけconfirm2024〜2025各3seed（6fit）、final2026〜11/8各15seed（15fit）。2007年〜対象年前年末で学習。再選択なし、最大48実fit、予約6開始/120秒込み54開始。単owned worker、各1thread、16GiB、600秒/fit、worker36,000秒。全開始を事前永続化し、失敗・timeout・未確定開始は隠さず停止・独立診断する。完了済みのreuseは全receipt/4files/model native再現を照合後だけ。

主判定は既存同様paired race-day bootstrap20,000回、seed20261116、99%CI。非劣性余裕+.002、丸め許容1e−12。ECE<=max(1.5×reference,reference+.001)、logloss差<=.0002、Brier差<=.0001を、現B50・元112の両方へ固定する。confirm/finalの両改善支持と各年raw条件をANDで判定する。Top1・95%CI・締切後価格proxyで救済しない。

全期間は既研究で参照済み。これは未見holdoutや過去の全探索に対する多重比較補正ではなく、前向き精度・利益改善を証明しない。採用は自動化しない。3案の実学習・比較・独立監査を閉じて結果を報告する。

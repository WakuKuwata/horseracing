# 脚質統一定義を全学習履歴へ適用する精度・回収率検証

2026年11月3日。元killtestの固定corner規則を2007年以降の全履歴へ適用して再学習する。元ラベルの供給時期差を統一する仮説を検証する。前の限定期間・固定モデルreplayとは別実験。

## 固定した介入と履歴

`scripts/killtest_running_style.py::derived_style` と3constantsだけをAST抽出して実際に呼ぶ。first=(最初corner−1)/(全STARTED頭数−1)、lastも同様。first≤.25なら先行、そうでなくfirst−last>.14なら差し、それ以外中団。first=.25は先行、gain=.14は中団。1cornerも有効。空・欠測cornerまたは頭数2未満はNone、元ラベルへfallbackしない。値clipをせず、int変換不能や範囲違反は学習前にfailする。取消馬は分母に含めない。

元77のprev_running_styleは全STARTED・flat履歴の直前出走でありFINISHED限定ではない。`rows_2007.parquet` のqualityfilter前919434行を2007..6/26へ制限して元集合を保持し、143のrawからcorner/全STARTED頭数をexact-key joinする。直前走のstyle欠測をdropせず、前々走に後退しない。対象日と同日の別走・今走・未来走を含めない。元ラベルによるlagは全source/全eligible旧prevstyleと一致するA/Aを必須にする。corner供給元にない履歴キーはNoneとして残し、除外したり別IDへ推測結合したりしない。

pace履歴は元143raw3表の2007..6/26・取消/障害を含む元poolを維持し、元指定の異常2レースを全体除外する。prevstyle用flat poolと混ぜない。分類の行key、日付、corner、頭数、旧新ラベル、欠測理由、prev参照元key/dateを保存する。mutable Horses/新外部取得/DB書込みは使用しない。

## 2つの固定比較

1. 元143 weighted77統一版。prev_running_style 1列だけ変更し、他76列・metadata・重みbytesを保持する。
2. 元143 unweighted pace91統一版。prevstyleに加えて元pace14列中のstyle影響7列（front/closer率、他馬front/closer率、imbalance、front_pressure、closer_setup）だけを変更。残り7pace列と元77他76列は不変とする。既存paceのUnknown→0/0集約は今回変更せず、別介入を混ぜない。

各armは同seed1,2,3の元143同arm保存モデルを対照にする。両armの差を純style効果と呼ばない。全11カテゴリ辞書は各年度の元controlの学習専用辞書で固定する。元neutraltrainで辞書を再計算して一致、統一3ラベルが既存辞書に全て存在することを確認し、候補からカテゴリ番号を振り直さない。

元14pace neutralを全918187行でbit一致させ、元辞書/neutral行から全48保存対照本体を再予測して保存pとbit一致するA/Aをfit前に確認する。weighted77のOOF重みは143関数で同bytes/metadata SHA、unweighted91は重みなし。binary・BASE_PARAMS・300round・original installed LightGBM4.6.0行単位bagging、年次2007..前年末学習、評価2019..2026/6/26（実最終6/21）、各arm24本、合計48新fitのみ。年は2026から降順、最大2worker各1thread。全prepare完了まで2worker fitをholdし、global同時CPU2以下を維持する。

## 精度と回収率

各3本の未正規化binary確率を先に平均し、その後全started馬の和で正規化する。精度主指標は等レース重みwinner NLL、2arm差のfamily2各97.5%区間と95%区間を出す。Top1は最大p（同値は馬番/ID順）、multiclass BrierはレースごとのΣ(p−won)^2の平均、ECEは正規化pの0..1等幅10bin・全頭重み。これらは補助診断で多重な有意改善主張をしない。

長期主政策はstrict EV>1.2、1000円/race・最大10頭・EV降順/同値馬番ID・100円単位均等floor・残額現金。補助は全該当各100円。保存確定オッズproxyで、当時に実行可能だった収益とは呼ばない。各armの対照との差だけを固定比較し、2arm×2政策のfamily4各98.75%および95%のROI差・総利益差・共通レース当たり利益差を保存する。DD（開催日/race_id順）・上位5払戻を0にした利益・年別・投資・的中も全保存する。

全24855レース・807日を共通母集団とし、0購入日も含めた日単位paired bootstrap4000回、seed20261103。NLLは日loss合計/日レース数の同期ratio、ROIは払戻/投資の同期ratioで計算する。判断時価格R02/T3への移送と継続条件は親計画 `style-unification-replay-20261103.md` へ固定し、長期proxyと合算しない。

## 凍結

独立設計・source・入力preflight承認後、source/tests/両plan/旧raw/加工入力/分類来歴/OOF/48対照/stock native SHAを凍結してからfitする。48本のscreenで止め、拡大は親の事前条件と別protocolに従う。結果から閾値・定義・期間・列・seedを調整しない。過去期間は反復参照済みで未参照holdoutではない。`can_adopt=false / eligible_for_verdict=false`。既存source・成果物・本番・DBを変更しない。stdoutは/tmpへ保存する。

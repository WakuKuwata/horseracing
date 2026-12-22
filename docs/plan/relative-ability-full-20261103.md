# 元059相対能力13列のROI77直接移植検証

2026年11月3日。距離・馬場適性・速度を含む元059の固定13列（11偏差+2順位）を追加する。前6列の限定版とは別bundleであり、元77列だけの対照との差には新しいas-of情報と相対化の両方が含まれる。相対化だけの純粋な効果や、前6へ7列を足しただけの差とは解釈しない。

## 固定した軸

保存済み143の `data/{races,race_horses,race_results}.parquet` から既存builderを再利用する。2007年1月1日〜2026年6月26日で即時制限し、元から指定された履歴異常2レース `202504040406`, `202504040407` を全体除外する。mutable Horsesや外部取得、DBは使用しない。

| raw軸 | 元実装の定義 |
|---|---|
| win_rate | history：過去FINISHED出走の勝率 |
| recent_win_rate | extra：直近5 FINISHED出走の勝率 |
| place_rate / show_rate | lowcost：過去FINISHED出走のtop2 / top3率 |
| dist_band_win_rate | extra：対象と同じ距離帯の過去FINISHED勝率。境界は1400/1800/2200m、各上端を含む |
| surface_win_rate | extra：対象と同じtrack_typeの過去FINISHED勝率。芝・ダート等のsurfaceであり良・重等going別ではない |
| rel_time_avg / rel_last3f_avg | pace：各過去レースの全FINISHED平均との差（秒）の直近5 FINISHED平均 |
| finish_diff_best | pace：直近5 FINISHEDの着差秒の最小値 |
| jockey_win_rate / trainer_win_rate | human：各騎手/調教師の2007年以降の過去FINISHED全履歴勝率。365日窓ではない |

全て対象日より厳密に前の日の結果だけを使う。同日他レース、対象馬・相手馬の今走結果、未来結果の摂動に不変であることをテストする。FINISHEDの分母・欠損・最低件数は各元実装を変更しない。

各軸のself−他started馬の非欠損平均11列と、win_rate/rel_time_avgのstarted内平均同順位percentile2列を、元 `relative_ability_features` builderで計算する。欠損self・有効な他馬0件の偏差はNaN。両順位は元のascendingのままで、時計が低いほど速いrel_time_avgは低percentileになる。completefieldだけを使用する。

## 学習・比較

Xは元77列と新13列だけの90列。導出用raw11列は追加の説明変数にしない。元143 weighted_baselineと同じOOF重みbytes/hash、学習カテゴリ辞書、binary、BASE_PARAMS、300round、installed LightGBM4.6.0行baggingを使う。seed1,2,3×2019〜2026年=24新fitのscreen、2007年から評価前年末まで学習。2026の評価上限6月26日、実最終6月21日。年の実行順は2026から降順、最大2worker各1thread。入力作成と親のreplay入力作成も含め、同時CPU workerの合計は2以下に保つ。

主対照は保存済み同3seedの元77 weighted_baseline、補助参照は保存済み同3seedの前6列版。いずれも各未正規化binary確率を先に3本平均した後、全started馬で合計1へ正規化する。15seed版とは混同しない。

長期主政策はstrict EV>1.2、1000円/race、最大10頭、EV降順・同値は馬番/ID順、100円単位均等floor、残額現金。補助は全該当馬を各100円。保存確定オッズのproxy精算であり、当時に実行できた利益とは呼ばない。24,855レース/807開催日を共通母集団とし、無購入日も除外しない。利益、ROI、年別、NLL、DD（開催日/race_id順）、上位5払戻を0にした利益を全armで保存する。

共通日を同期再抽出するbootstrap4000回、seed20261103。2政策×2対照のfamily4として、各ROI差・利益差・共通レース当たり利益差に単純95%と各98.75%（family95%）区間を保存する。主contrastはfull13−元77、補助contrastはfull13−前6。

## 凍結と停止

学習前に独立reviewを受け、source/tests/本plan/親replay計画/入力/加工済みraw11と13列/OOF/全対照/installed native SHAを凍結する。真正な保存判断入力とは別に、親が当日以前の履歴からraw11を再構成するR02/T3検証を行う。この新13列を保存当時inputとは呼ばない。長期proxyと合算しない。24fitで停止し、拡大は親の事前固定条件と別protocolに従う。本protocolでは追加seed学習を実行しない。

過去期間は反復参照済みで未参照holdoutではない。`can_adopt=false / eligible_for_verdict=false`。結果を見て軸・seed・期間・閾値・重み・パラメータを変えない。既存source・成果物・本番・DBを変更しない。

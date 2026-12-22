# 学習行の騎手・調教師TEを過去日だけに揃える固定比較

2026年11月4日。ユーザー依頼に基づき、学習時の集計特徴を各レースより前のデータだけで計算する変更を実検証する。比較結果を読む前に以下の1候補を固定する。本番・DB・既存source/成果物は変更しない。

## 仮説と範囲

現行joint125はjockey_id/trainer_idを他のchronological foldのラベル平均で置き換える。その学習行より後日のmodel-fit行も使い、平滑化priorも全model-fit勝率である。outer/innerの検証日自体は学習範囲外なので、旧外側精度が未来の検証ラベルを直接見たという主張とは区別する。今回測るのは学習行と予測時の情報条件の不一致を減らす効果である。

weighted77にはこのtarget encodingがないため代替モデルとして使わない。元first3f再検証controlのjoint125・2020〜2026年×seed42/43/44の21outerを対照とし、元168本体を再利用する。候補も同21outer×（outer1＋inner7）＝168boosterを900roundで新規学習し、現行構成のjoint3本を差し替えた6メンバー混合を比較する。anchor138側3本は130保存cacheを固定利用し、その年次本体は再学習/再推論しない。

## 変更はTEの学習行だけ

jockey_id/trainer_idの学習TEは、各fitのmodel_df内で暦日が対象日より厳密に前の行だけから作る。smoothing=10。過去global win数W、STARTED行数Nならprior=W/N。まだ履歴がない初日のみ固定定数1/16を使い、これを推定値や最適値とは呼ばない。categoryの過去win数w、件数nについてTE=(w+10×prior)/(n+10)。NaN/未見カテゴリは当日の過去priorへfallbackし、NaN固有のcategory統計を蓄積しない。

対象日は全会場・全raceを一括して除外し、その日の全行をencodeした後に更新する。現在行/同日ラベルの変更や未来行の追加によって過去のencodeが変わらないことを要求する。元の行順/index/feature orderを保持し、fitごとにprefix count/win/prior/最後の参照日/キーを保存する。prior引数としてcallerから渡される全fit平均を候補の学習TEには使わない。

予測時encoderは元fit_target_encoderのまま、当該fitの全model-fit行で作り、すべての予測日がそのfit末日より後であることを確認する。保存preprocessorのmapping/prior、ロードしたモデルによる予測を照合する。変更はouterと校正用inner7本の全てに適用する。

元の125列・PL Top3目的・学習期間2007〜前年末・ラベル（STARTED、DNF=0、元の同着扱い）・行順・カテゴリ辞書・馬体重mask .5/seed20260810・colsample 1.0・900round・native LightGBM4.6.0・各1threadを固定する。colsampleは旧control保存metadataの実値を使い、別候補126の.7と混同しない。テン3Fは自然欠損のまま。追加欠損学習/速度/BT特徴は合成しない。

校正も元の日付単位8分割の過去OOF full rawによるisotonicを新モデルで再fitする（21器）。前回不採用だったpreweight専用校正は合成しない。full/preweight双方で新モデルと新校正器を使うためfullはA/Aではない。予測時のweight/weight_diff/carried_weight_ratioだけをpreweightでmaskし、prev_weightを保持する。

## 推論・保存・固定混合

native marginのみbatch推論を許し、softmaxは元の各race単位の演算で行う。元方式と観測wrapperの小規模A/A、旧perraceとのraw bit一致、候補の保存/再読込を本実験の前に確認する。小規模plain/neutral/candidate各2本の計6boosterと、実2026seed42のneutral outer900roundを旧保存本体へ照合する追加A/A1本は、主168本/21器とは分けて数える。

全新outer/innerのmodel.txt、preprocessor、calibrator、metadata、fit trace、TE監査表、全OOF raw margin/softmax/教師とキー、全outer全頭raw/校正/Win/Top2/Top3予測、入力/source/runtime/protocol SHAを保存する。既存対照は旧receipt/hashとouter native再現で確認する。max2worker、各1thread。主学習と独立監査の重い処理も合計2を超えない。

原のjoint補正β/γ、anchor3成分、各1/6、132同年/同regimeの過去年λ、131表示eps0を双方固定し、候補自身のcentered_logpで補正する。候補専用補正係数/λや市場混合係数をfitし直さない。従って今回の効果は固定係数を移送した差替え増分であり、TE変更の最適性能の上限ではない。

## 母集団・指標・購入・判定

精度は全2020〜2026-08-23の23,030race/316,426頭を保存し、主は2021以降（2020は表示λ初期化年）とする。主NLLは単独勝者・結果完備19,543race/606開催日、品質は元完備19,573race。win ECE（equal-mass10）、win/Top2/Top3 logloss/Brier、年別・regime別も全て報告する。Top2/3の非勝者同着とtie-free派生確率との不一致は元教師の参考診断であり今回変更しない。seed3倍を独立race数にしない。

主ROIは前回と同じ151/preweight/EV>1.0/各100円/EV順最大10頭/上限1000円。2022〜2026-06-21の14,893race/205,786頭/482日で、元unweighted MEV15・市場q・原過去年係数を固定し能力pだけ差替える。保存価格による払戻proxyであり発走前の実収益とは呼ばない。EV>1.2/fullは固定感度で、結果に応じて主へ昇格しない。

能力pから直接EV>1.2のflat100/budget1000も診断する。長期保存価格は2021〜2026-06-21の18,213race。判断時O_J＋公式払戻はsnapshotと共通の131race/1,761頭/4日（2026-08-15〜08-23）。同131raceへ元unweighted MEV15をO_J版77入力で適用した151購入も再現する。qのみ全頭正規化、p_mevはraw15平均のpostmean clipで全頭正規化しない。元current_ens15とのparityを要求する。389全raceや10/31を対象にしたとは呼ばない。125/138入力は事後snapshotで当時捕捉済み特徴ではない。

NLL/ROI差はpaired開催日bootstrap4000、seed20261104、98.75%CI。主/固定感度family4を局所的に扱い、過去全探索の多重性や再学習分散を解消したとはしない。片腕0投資の反復が1つでもあればROI CIはnull、利益CIは全反復を用いる。利益差は共通race当たりで報告する。全16購入条件と32race/day会計・的中・損益・DD・集中度を保存する。

精度の改善支持は主NLL差<0かつCI上端<0、Top2/Top3 LL差≤+.0005、win ECE差≤+.001。歴史ROIの改善支持は主ROI差CI下端>0かつ共通race利益差CI下端>0。

追加継続条件は主NLL点差<0、品質guard、主151ROI/利益点差>0、判断時直接flat100利益差≥0かつ候補買目あり、全入力/時点/本体/混合/会計の独立監査PASSのAND。fullの差0は要求しない。統計的支持と点推定の継続を分け、結果後にprior/smoothing/列/年/seed/閾値を変更しない。既往参照済み開発期間であり、全結果can_adopt=false/eligible_for_verdict=false。

## 独立意見と実行順

AGENTS.mdに従い実装担当と別担当が独立検証する。独立案を受け、初日の固定prior・以後の過去global prior・同日全race除外・全innerへの適用・予測時finalencoderの保持を採用した。全7年×3seedは元6メンバー/151全期間parityを維持でき、期間選択を避けるため、少数年screenの代わりに全21outerを実行する。

手計算/未来と同日不変/NaN/順序等の単体テスト→小規模A/Aと候補保存smoke→独立preflight→全source/input/runtime/recipe固定→168新fit→固定混合/精度/購入採点→全本体/TE prefix/会計/CI独立監査→固定判定と報告。例外時はログ/source/部分成果物を保全し、独立診断後だけ限定修正する。

### 本学習前の補助処理修正

初回smokeはplainの5round×2本とisotonic1器を完了後、frozen ServingModelのboosterフィールド直接代入で停止した。並走したneutral900 A/Aも1本の学習・保存・旧body byte一致・finalencoder一致を完了し、calibrator直接代入で停止した。いずれも同じ保存検査用コードの不備で、TE式/学習条件の変更ではない。元source/ログ/部分成果物を保持し、独立診断に従って2箇所だけdataclasses.replaceへ変更する。

成功smokeの6小booster/3校正器に、初回失敗の2小booster/1校正器を別実費として加える。neutral900は保存済み本体を別補助から再検算・予測QAし、追加学習0で完了させる。main168booster/21校正器はこの事前確認を完了してから開始し、主の比較条件は変更しない。

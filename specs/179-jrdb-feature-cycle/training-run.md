# 179 実データ学習の実行記録

**起動日**: 2026-11-11  
**状態**: 2026-11-15 12:02 JSTに歴史学習cycle完了。完成済み438モデルを再利用して残り90fitを完了し、全528保存モデルのnative再予測・3段階の独立検算・終端監査がPASS。初回中断記録は下記に保持する。  
**Batch**: `36a14046f9f6045f65ab9278`

**2026-11-15の別途補足**: 保存V5モデルを新規fitなしで全field再予測し、B179と予測配列が完全一致することを独立確認した。T2＋M1−V5の点推定差と朝入力のread-only運用準備監査は[supplemental-validation.md](supplemental-validation.md)を参照する。下記の元179 canonical判定・参照不足記録は保持している。

## 固定した入力と条件

- V5保存行937,475頭、2007-01-06〜2026-11-08。基準77列は元V5と全行完全一致を独立検算した。
- T1本追切、T2中間調教、M1入厩・休養、E1ブリンカーの4群・38追加列がhistorical_revisedのdata gateを通過。M2は輸送コードの意味未確認のため事前除外した。
- AはT1=2009、T2=2008、M1=2009、E1=2007。共通評価2019〜2026、各foldの学習は2007年から前年末。全頭を保持し、新特徴欠測で馬を削らない。
- 一次比較はB179＋4群×3seed×8年＝120fit。固定条件を通る最大2群のみ15seedへ進み、2群選抜時は和集合1候補を探索する。
- 1 training worker・各1thread。RSS上限16GiB。過去179 smokeを保守的5fit/600秒として予約し、本実行は559開始・42,600worker秒を上限にした。

## 実施した準備

配信indexを共有gate経由で2件確認し、掲載リンクに限って年度37＋2026日次190＝227ファイルを5秒間隔で取得した。既存KYI2,144日は再ダウンロードせず参照した。旧gateなしJRDB collector processは稼働しておらず、既存の別経路worker/APIには操作していない。

年度archive内の未知suffix `sv` 2件は通常名版とキー集合が一致することを確認したが、意味や版を推測せず不使用にした。原本を保持し、標準名版だけを使う。初期CHAの旧54byte本文もパディングせず隔離し、欠測と供給率の監査へ反映した。

レース年単位でdecode→KYI完全キー結合→特徴生成し、全937,475キーを保持した。T1/T2の40shard、KYIの20shard、全依存・原本・schema SHAを保存した。非土日の仮定利用時刻が不明な行では追加値をNAにし、CHA時計や未確認調教タイプも入力しない。

成績を計算する前にdata gate・dataset・registrationを凍結した。独立担当がsource/data/runtime/予算と8foldの完全field・学習境界を照合し、開始可と判定した。V5の保存期待純収益を確率へ逆変換した参照はnative再予測差最大1.67×10⁻¹⁶。元予測の不足585行／43レースは補完せず残している。

## 学習・検証の実績

最初のB179保存モデルは300round・77列・全45,777対象キーが一致し、独立native再予測差0.0を確認した。途中の成績値は読まず、各段階のcanonical reportとSCORED台帳が成立してから独立検算した。

screenは120fit完了し、同3seed対照でM1とT2が選抜された。T1も一次条件を通過したが最大2群の順位で進級しなかった。E1は一次条件未達、M2は事前DATA_NOT_READYのまま。confirmは72件の登録一致cacheを再利用し、288fitを追加してB179・M1・T2の各15seed×8年を完了した。両段階のNLL・raw確率指標・日bootstrap・選抜・経済proxyを、主runner/score/metricsを呼ばないNumPy別式で照合した。

15seedのT2はΔNLL=-0.00116885、固定5仮説に対する99%CIは[-0.00242184, +0.00006518]。M1はΔNLL=-0.00025853、CIは[-0.00099977, +0.00046882]。どちらも事前の単体支持基準を満たさなかった。詳細は[result-review.md](result-review.md)を参照する。

その後、事前登録された探索用`union-T2-M1`を開始した。中断時は30/120fit完了、合計438fit成功・記録済みFAILEDは0・未終了attemptは1件。内訳はB179/M1/T2各120、T1/E1各24、union30。完成済み438件のartifact SHA・登録・300round・年末学習境界・列数を照合し、学習時保存再予測差は全件0.0だった。この中断時点ではcycle終端のcore CLI verifyは未実行だった。

## 初回controller中断時の記録

2026-11-11 20:20:39 JSTの監督でcontroller PID11216が不在になり、exec session62153も`Unknown process id`となった。独立担当の再確認でも本cycleのcontroller/学習childは残存せず、attempt000439（union/2021/seed1）はstartのみでモデル出力・endがなかった。この中断時点では`reports/union.json`、`execution/cycle-complete.json`、controllerの`stopped-*.json`はいずれも存在しなかった。exit codeやOS終了理由が得られなかったため、OOM・signal・tool session終了等の原因は断定していない。

中断時点の記録済みworker時間は33,132.84秒で、未終了attemptの費用は不明だった。この値を全消費時間の確定値にせず、登録上限42,600秒に対する正常な予算停止とも扱わなかった。この時点では再起動・retry・候補交換・部分seed採点・source変更は行っていなかった。

中断証跡と完成済みモデルの照合結果をprivate artifact `operations/real-result-interruption.json`（SHA `e6e33fb750436e69411440ddccc30438576c4ac3545db0464837812ebcdfdaac`）に保存した。この中断時点ではT081のみ運用完了で、T082はunionと終端検証が残るため未完了だった。T083/T084も未完了だった。

## 2026-11-15の再開

ユーザーの再開指示に基づき、独立担当が完成済み438件に結ばれた2,190 artifactのSHAと全登録source/operational driverのSHAを再照合した。変更・不一致は0。元のデータ・特徴量・学習設定・選抜・登録・core runner・controllerは変更していない。screen/confirmは保存済みcanonical reportを検証して再利用し、unionの完成済み30件も同じjob identityとartifact SHAの一致を確認して再利用した。

未終了attempt000439は、2026-11-11 20:25:21 JSTの独立した学習child不在確認までを保守的な費用上限328.894326秒としてCRASHEDで閉じた。元startのSHAと中断証拠のSHAを新しいend receiptに結び、費用を0にしたり再開時点までの停止期間を学習費用に混ぜたりしていない。既存33,132.843929秒に加算したため、再開直前の残予算は9,138.261745秒だった。同じjobは新しいattempt000440で実行し、途中出力は再利用しなかった。

中断原因は引き続き未確定。対象時刻のOS終了理由・Python crash reportから原因を特定できる証拠は得られておらず、OOM・スリープ・アプリ終了等と断定しない。原因調査を`operations/resume-20261115/diagnosis.json`に保存した。再開ではterminal sessionから分離したsupervisor（PID14831）が凍結controller（PID14839）を1回だけ起動し、10秒間隔の進捗heartbeat・child終了コード・private logを保存した。実行中のidle sleepを抑止し、自動retryは行わなかった。

再開preflightと独立受入はprivate artifact `operations/resume-20261115/{preflight,independent-preflight}.json`、未終了費用の証拠はbatch配下の`fits/attempts/000439/end.json`に保存した。元の独立stage oracleは変更していない。

## 完了と終端監査

探索unionの残り90fitを完了し、全体は529開始・528成功・過去CRASHED1・新規FAILED0・未終了0となった。モデル内訳はB179/M1/T2/union各120、T1/E1各24。完成済み438モデルの再利用と新規90モデルを独立終端監査で照合した。

worker時間は中断費用の保守上限を含む41,662.925816秒（11.573035時間）で、登録上限42,600秒以内。過去smokeの予約600秒を合わせても42,262.925816秒で総12時間以内に収まる。再開後の追加worker時間は8,201.187561秒だった。

core CLI verifyは全528保存モデルの完全fieldキー順とnative再予測を照合し、許容差1e-12以内でPASS。2026-11-15 12:02:06 JSTに`execution/cycle-complete.json`を保存し、supervisorは12:02:07 JSTにexit code 0・COMPLETEを保存した。学習時保存再予測差は全モデル0.0で、最初のモデルの独立native再予測差も0.0だった。

unionのcanonical採点とSCORED台帳が成立してから凍結した別式NumPy oracleで独立検算しPASS。NLL=1.92293631、B179比ΔNLL=-0.00177087、M1比=-0.00151234、T2比=-0.00060201。raw logloss・Brier・ECEも両単体より良い点推定だった。ただしunionは選抜後の探索1候補で、主CIを作らず`support=false / EXPLORATORY_ONLY`を維持する。`SHADOW`の選抜結果は将来観測候補のルール通過に限られ、候補凍結や前向き開始は実施していない。

新しい終端監査`operations/final-independent-summary-20261115.py`は証拠に一致するCRASHED439だけを許容し、全528成功・未終了0・新規失敗0・予算内、全job identity/artifact SHA/登録/300round/学習境界/列数、438再利用、3段階の独立audit、全native verifyとsupervisor exit 0を確認してPASS。監査前に11件の合成拒否テストとruffを通過した。独立担当の追加fit・ネット取得・DB接続は0。

終端監査は`operations/real-result-independent-v2.json`（SHA `6c87a69568783894bf5143da42dff7ae6c5d74c70d79533596a50e5b8aef6b46`）、cycle完了は`batches/36a14046f9f6045f65ab9278/execution/cycle-complete.json`（SHA `fad48e300631aa80741e4193037d014829b17ea146e0aabbab269dc51a8df289`）に保存した。T081/T082は完了し、T083/T084は将来運用として未完了のまま維持した。

## 最新状態の確認

owner rootから次の読取専用コマンドで確認できる。ラベルや成績値を読まず、完了fit数・現在job・失敗・消費時間・採点stageを出す。

    live/.venv/bin/python artifacts/jrdb-feature-cycle179/operations/check-training-20261111.py

登録は `artifacts/jrdb-feature-cycle179/operations/registration.json`、進捗・失敗・モデル・採点は `artifacts/jrdb-feature-cycle179/batches/36a14046f9f6045f65ab9278/` に保存する。このコマンドの`failed_attempts`は中断を閉じたCRASHED1件も含むため、新たな学習失敗数と混同しない。今回は`historical_cycle_complete=true`、現在jobなし、3段階採点済みとなり、supervisor exit 0・独立終端監査PASSも成立した。

## 残る判定

単体の統計的支持は得られず、unionは点推定が改善した探索候補にとどまる。歴史修正版・既読の開発期間による比較であり、当時版の再現・将来成績の証明ではない。公式払戻は未結合で、経済proxyと公式精算の不足を分ける。V5元予測の不足585行／43レースによって全対象の実用差はINCOMPARABLEとなった。不足を補完したり、比較母集団を後から変更したりしていない。

本実行は歴史学習まで。将来12開催日の観測、174/B179互換audit、正式175接続、表示・現行モデル切替は未実施。業務DBへは書き込んでいない。

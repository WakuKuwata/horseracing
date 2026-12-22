# 登録15レースの品質確認と未完了処理の診断

**条件は未達。補正予測の精度・回収率改善は確認していない。** 13:35:04 JSTに結果参照前に固定した15レース211頭について、14:06:22 JSTの第三DB snapshotで確認した。発走guardを通過したのは8Rの3レースだが結果行はいずれも0、残る12レースはその時刻では未到達。固定15レースは全pending、採点できるレースは0。勝馬NLL、win logloss/Brier/ECE20、Top2/3 logloss/Brierの8指標と差分は、独立診断ではすべてnullとなる。これは14:06の保存snapshotについての記述で、現在も外部で結果が公開されていないとは主張しない。

比較対象は同じ朝の入力から得た元/型復元の確率で、登録15/211と封印13:20:22・登録完了13:35:04を維持した。最新postが新予測/登録より後であること、保存3post/最新postをsnapshotの全時計が過ぎていること、日付/statusと照会可能な全頭のID・馬番・出走状態を確認する。結果が不十分・未到達ならpending、所定の変更・同着等は除外し、yをnullに保つ。元の朝の購入93選択、29admission、価格を新armの収益資格へ移送せず、新armROIは未評価。既読12レースの診断へ合算していない。

新しい採点producerは未完了。最初はrootが登録protocolの参照先を取り違えてprotocol作成前に停止し、その後続のscore呼出もprotocol不存在のためラベル読取前に停止した。誤パスと初回failureを保存し、独立診断後に参照を修正した。metadata freezeは新しい品質式sourceの依存漏れをガードで捕捉し、元builder/failureを保存、root独立診断後の1回の限定修正で1135入力を固定した。

唯一のscorer再試行では品質計算を通り、Parquetを保存した直後の厳密な往復型検査で停止した。result_stateがメモリ上object、読み戻しstrとなったためで、producerのsummary/race-ledger/manifestは作成されていない。元failureとretry failureを保存し、2回目の再試行は行っていない。source864ff57は無変更。データ更新・学習・native予測・購入はこの品質処理では0。

独立担当が別sourceから全15guard/211の値とnull、元/復元全497から登録211への確率を再構成し、途中Parquetと一致を確認した。初回27,184検査、型差はresult_state/result_reasonの2列だけ。dtypeを無視した比較はこの診断に限り、全列の差とnull maskを明示した。厳密roundtrip成功・producer完了・品質改善はfalseのまま。1146入力、runtime7163、source、途中ファイルの前後SHA一致。producerの欠けた出力を補完せず、独立diagnosisだけを保存した。

登録時のNULL statusを明示した影の品質比較であり、公的な実発走確認や最新の気象/騎手/馬体重まで揃えた運用成績ではない。単日CIなし、採用・正式判定・目標達成false。歴史検証は独立完了9方式144件の条件評価（共通対照の反復を含む）・採用可能0から増えていない。

コード上の結果取込workerは手動起動構成であり、待機だけで新しいDB結果が入るとは確認できない。現在の実ジョブ状態は未照会で、誰も更新していないと断定しない。次は既存の更新ジョブを対象限定・読み取り専用で確認し、新結果を取得できた場合に登録15を維持して照合する。朝の93選択の第三DB会計は独立検算済みだが、この新armの採点producerとは別の完了状態である。

[第三DB会計](highhit-forward-db-third-20261108.md)・[既読12レースの診断](highhit-corner-container-replay-20261108.md)・[独立部分診断](../../artifacts/highhit-corner-container-independent-20261108/forward-quality-partial-first/diagnosis.json)・[producer未完了記録](../../artifacts/highhit-corner-container-replay-20261108/forward-quality-retry01-failure.json)。

# 公式ページ原表示による2レースの別補足精算

元10:02:25 JSTのDB証拠・全36pending判定は不変に保つ。DBsnapshotで現在/保存postを全時計が過ぎた福島1R（202603030201）・東京1R（202605050201）だけを固定対象にし、原表示による別の補足精算を行う。対象は損益を見て選んだ2件ではない。元09:29登録18条件、09:32耐久保存の全497予測/93条件別選抜は変更しない。

## 原表示と二次読取

公式JRAの通常UIで、ホーム→結果→当日開催→対象1Rを辿った。GETによる直接openで取得できなかった経路とは区別する。表示DOMをCUAのread-only APIで取得し、DOM直列化HTML・AX・fullpage JPG・host/path/cnameSHA/acquisition metadataをlocal artifactへ保存した。これは元HTTP応答bytesの保存ではなく、ブラウザ原表示の保存である。手動compact projectionも原物のまま保持する。

別担当が保存原表示から全27頭の参照ID/馬番/順位、全単複positive8件の円/100円、レース固有の取消/中止/除外/同着/返還等を独立に確認する。同じアーカイブからの独立二次readerであり、独立したHTTP再取得やblind読取とは呼ばない。日付/会場/回次/開催日/1R/保存post、予測全頭集合と参照ID・馬番のliteral一致、順位の重複なし/全頭完備、券種ラベル・正の配当・単位と全winner集合を確認する。IDを馬名・着順から推測変換しない。

別readerの正規化factsと原表示全ファイル/source/code/SHAをfreezeする。必要列はidentity/rank/payoutで、後から追記されるcorner/上り等の全列同一性は主張しない。画像・DOMのどちらかが読めない、positive全件や原表示の意味が不明、注意事項が会計と矛盾する場合はpendingとして0円にしない。

## 原DB証拠との関係

元DBpacketは変更せず、copyした別evidenceの当該2raceだけresults/win/placeを原表示の完全セットで置き換える。appendして元6結果/5配当と重複させない。元件数/新件数/元SHA/原表示SHA/根拠tier/置換範囲を台帳へ残す。元current metadata/entries/全時計/postguardは維持し、残34件を現在時計で勝手に後postへ昇格させない。

元DBの既知identity/順位/単複positiveと原表示の共通keyが矛盾する場合はconflictを保存し、当該raceをこの初回補足ではpendingにする。黙って誤値を補修したり、利益を見て原本採用/除外規則を変えない。

## 固定会計

既存11月8日予備sourceのverified_capture/select_bets/既封印照合/同値のresult_state/outcome_frame/evaluateをfile-only libraryとして使用する。fetch_evidence/mainは呼ばず、資格情報・ENV・DB/HTTPへ触れない。2race以外の原時点pendingを維持する。係数/特徴/予測/閾値の再学習/再選択は0、新nativeも0。

原表示の必要factが独立確認された場合だけ、そのraceの明示された全positive集合に対し残馬を非的中と精算できる。未知の払戻を0円に置換する処理ではない。原表示補足tierをDB内部整合tierと分け、1日/少数レースの記述的な会計に限定する。全18条件を並列で報告し、条件間重複買目を独立賭数や新しいpolicy探索と数えない。CIなし/正式adopt・goal常false。300点/50購入日/被覆等を緩めない。

新adapter・正規化fact・全原物・元DB/選抜/監査・runtimeを実行前freezeし、境界とsourceを独立reviewする。初回結果/失敗を保持、再試行は独立診断後の有限1回のみ。これは新たなモデル検証screenではなく、既登録18条件へ同じ原時点対象の観測結果を接続する会計snapshotである。

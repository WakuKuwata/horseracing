# 2026-11-08 固定単複18条件の発走後DB予備照合

この処理は既存29対象の発走前登録を精算へ接続する予備照合である。元09:29:12登録、09:32:30選択、09:27:55予測ready、全36/497予測と29/395の価格適格集合は変更しない。現在の固定runtimeでの全216 native再構成およびmetadata確認はPASS済み。条件達成・公式公開払戻の完備認証・本番採用は別である。

## 固定条件と対象

元11月7日評価器の18条件、各100円、inclusive、順位/頭数上限なし、勝率/複勝scoreと価格の固定演算をそのまま使う。単勝p>=.2/.3/.4×保存EV>=1/1.1/1.2、複勝p>=.5/.6/.7×保存下限EV>=1/1.1/1.2。結果を見て閾値・対象・価格を更新しない。全93条件別選択は条件間重複を含む。

新sourceは旧retry01の数学・選択・postguard・payout整合・unknown/null・会計を保持する別wrapper。変更するのは今日のfull audit ecda036...とprotocol ab770...への参照、監査結果schemaの明示接続、ENV必須の接続、発走前既封印選抜への照合、DB予備根拠の表示である。旧source、登録、capture、失敗履歴は変更しない。

DB接続前に、全497予測と登録18式を再構成し、元selection-firstの93キー・ticket・馬番・p・保存価格・EV・100円stakeと完全一致することを要求する。元selection receipt/registration/capture manifestとbody SHA、元耐久保存完了が29対象post前であることを確認する。新しいParquetやreceiptは既封印の現在の再現出力であり、元の時刻・選抜証拠を置き換えない。

## 発走後だけの読み取り

READ ONLY/REPEATABLE READ、接続timeout5秒、statement timeout15秒、DB/host時計差5秒以内。各raceの現在postと保存postの遅い方よりsnapshot開始/DB壁時計/host前後時計がすべて後である場合だけ、当該raceの全entries/resultsを読む。配当値は元admission対象に限る。未発走は現在race metadataだけで保留し、結果/配当queryを出さない。原材料・SQL・時計と、各race/券種で到達した保留・除外理由を保存する。early-return後のpredicateは未到達として扱い、すべての理由を網羅したとは呼ばない。rollback/close、DB書込/HTTP0。

接続値は既に読取用途で使用した資格情報を親メモリだけで取得する。既存安全providerの固定SHA/AST選択/明示5field検査/URI往復の処理を再利用し、旧producerはimport/executeしない。子へ一時ENVで渡し、ENV未指定のfallbackは禁止する。親の接続0、子だけ接続。接続値・argvへのDSN・生ドライバerror/traceback/stdout/stderrを記録/表示しない。診断はclass/固定codeだけ。新sourceに旧設定リテラルを複製しない。

## 予備精算と未知

全頭identity、started集合、race_date、最終result_status、順位、同着、取消、馬番・単位・配当winner集合を元式で照合する。未知/未取込/不整合はpending/null、後変化は元定義のexcludedとし、未知を負けや0円へ置換しない。race resultがsettledでも、券種別払戻が不足ならその券種はpendingのまま。研究n/kと実払戻集合の不一致も理由として保持する。

DBの保存値による内部整合と公式公開positive全件の認証は区別する。全行とsummaryへ `evidence_tier=db_internal_consistency_only_not_authenticated_public_settlement` と常falseのformal/adopt/goal判定を付ける。旧内部列名official_*や今日の価格source=jra_officialを、今日の払戻source/完備認証へ転写しない。今日実際の払戻sourceはraw証拠に保存し、後の公式原本との確認を別記録にする。

全18の点数・的中・回収率・収支・未精算数・被覆と品質指標を予備結果として出す。1日ではCIを出さず、旧40,000/seed20261107/54familyの契約を維持する。暫定300点/50購入日/被覆10%等を緩めない。少数の利益や予備内部整合だけで目標達成とはしない。

## 実行条件

新source・限定AST差分・新境界検査・親provider・全保存素材・新runtimeをfreezeし、独立レビュー後に1回実行する。新fit/native推論0、当処理1worker/1thread。初回失敗は保持し、独立診断後の有限1retryだけを許可する。必要な検査は新監査schema接続、既封印93キー改変拒否、ENV/fallback拒否、unknown/tierの保持。旧同値数学の合格済み検査を無目的に繰り返さない。

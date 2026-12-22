# 14:06時点の前向きDB経過値

**目標は未達。** 2026-11-08 14:06:22.657930 JSTの読み取り専用snapshotでは、36レースのうち全頭結果が揃った12、保留22、同着による除外2。12:44から精算増分は0だった。発走guardを通過した24レースのうち10件は結果行0で、対象15レース中では8Rの3件が発走guard通過・結果行0、残り12件は未到達。NULLのrace_statusを終了証明へ変換していない。

朝に固定した36レース497頭・登録29レース・18条件93選択は不変。現在と保存の両post、時刻、全頭・結果・払戻整合性の旧規則を維持し、127 SQL（SET1/時計2/レース36/出走24/結果24/単勝払戻20/複勝払戻20）だけ実行した。新native推論・学習・DBwrite・HTTP・購入は0。このsnapshotは単独のDB内整合性診断で、公表結果の認証ではなく、以前のsnapshotや一次資料2レース補完と合算しない。

全18条件の会計項目は前回と同値。広い条件は単勝18選択中9精算・3的中、回収率108.89%・利益80円・未精算9。複勝11選択中4精算・2的中、回収率70.00%・利益−120円・未精算7。条件間の重複を独立購入機会へ加算しない。6条件で、発走未到達だった保留1件ずつが結果不完備へ変わった。未精算の払戻を0や外れにしていない。単日CIはnull、正式判定・採用・達成はfalse。

独立監査は定数5箇所以外を第二監査から変更せず、逆置換で全文と全AST一致を確認。初回PASS、17,251検査、最大絶対誤差4.44e−16。497頭・93選択・36状態・18会計・SQLledger・全779入力の前後SHAが一致した。外部runtime7163ファイル/loaded Python originの監査は開始時、bound repositoryファイルは前後。DB監査についてnative imageの独立検査を行ったとは主張しない。

metadata作成時の「policy全objectが前回とexact一致」というassertは、保留理由まで含むため失敗した。元failureを保存し、独立差分診断後の1回の修正で、会計全field一致と保留理由差分を分けて記録した。DB取得と独立監査はともに初回PASSで、再取得はしていない。既存監査のRuff110件は新旧の静的AAで同一と確認し、今回の数学sourceを変更していない。

13:35に固定した別arm15レース211頭は品質比較専用。朝の価格と29admissionを新armへ移送せず、補正予測の回収率は未評価。新forecast-ready/登録完了に対する最新postguardと全頭状態を別の品質出力に保存する。既読12レースの精度診断へ合算せず、現時点で新しい精度値を作らない。

[第三snapshot](../../artifacts/highhit-forward-db-refresh-20261108/coordinator-private/run-third/summary.json)・[独立監査](../../artifacts/highhit-forward-db-refresh-independent-20261108/run-third/audit.json)・[会計監査完了](../../artifacts/highhit-forward-db-refresh-independent-20261108/completion-third.json)。

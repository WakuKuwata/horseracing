# 固定36レースの結果更新ジョブの確認

前goal turnはprogress。第三snapshotの独立会計と登録15/211の部分ファイル診断が完了したが、14:06の登録15は全pending、採点producerは型往復検査で未完了。失敗producerの追加実行・元予測/条件の調整はしない。目標未達を維持する。

次は当該36 race scopeおよび2026-11-08のday/date scopeの既存ingestion_jobsだけを、一度の読み取り専用接続で確認する。enqueue.pyの実表現と一致する文字列だけをbindする。range refreshは予測・推奨backfillのためこの結果更新確認の対象外で、全システムの仕事を網羅したとは言わない。

時計2・job metadata1の合計3 SELECTとSET TRANSACTION1のみ。結果COUNTを含め、結果・払戻・オッズ・ラベル・特徴・モデルのSELECTは0。ID/source/job_type/scope/scope_value/status/created/started/completedと定義済み数値count列だけを照会し、summary/error_message/checkpoint/trace等の自由文は取らない。新しいジョブの起動・DB更新・HTTP・学習・推論・失敗producer再実行0。

既存observer73c634の副作用のないhelperだけをimportしmainは呼ばない。memory-only safe providerで接続値を渡し、argv/files/log/例外文字列へ出さない。connect5秒・statement5000ms、READ ONLY/REPEATABLE READ、host/DB時計5秒誤差・snapshot同一性、rollback/closeを個別に確認する。

最大200行、COUNT(*) OVERのscope総数とoverflow/0件を記録する。返却列・対象scope・一意ID・時刻・statusを保存packetから独立確認する。overflowや未検出を全体停止と解釈しない。running/queuedというDB行も実プロセスの生存証明ではなくverified waitにしない。取込完了行があっても全頭結果や回収率の認証へ昇格させない。

source/計画/独立review/対象manifest/runtimeを固定してから一度取得。失敗は原本保存・独立診断前に再試行しない。既存PASSモデル数学/保存予測/失敗producerの反復なし。独立担当は設計/sourceと保存packetの3SELECT/SET・全scope/caps/時計/cleanupと結論の範囲を確認する。単日精度・収益の改善はこのmetadataだけでは判定しない。

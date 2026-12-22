# 同じ前向き選択の次の時刻での精算

前goal turnはprogress。競馬場別残差の3fit・18条件・独立検算まで完了し、既往を含む9方式144件の条件評価で採用可能候補0、目標active・未達となった。新たな調整を同じ歴史へ加えるのではなく、12:40 JST以降に一回だけ、発走済みレースが増えた分の前向きDB精算を進める。

予測は朝に封印した36レース497頭、事前登録29レース、18条件の93選択を変更しない。11:49 snapshotから約51分が経過し、5Rなどが新たに発走を過ぎている。新しいレースの追加予測・価格による再選抜・閾値調整は0。過去snapshotや一次資料2レース補完との合算・上書きもしない。

既存の独立確認済みDB refresh実装を変更せず呼ぶ新caller一枚を使う。呼び出し前にcaller自身・旧source・protocolの全入力SHAとUTC03:40以降を検査し、変更する変数は出力先base.OUTPUTだけ、新namespaceのrun-secondに限定する。CLI/protocolの5keys、recipe、bootstrap、既存の事前登録/選択・runtime・結果状態/払戻/会計/判定を維持する。呼び出しは1回、エラー時に反復・別対象代用をしない。

DBはSET TRANSACTION READ ONLY/REPEATABLE READ、現在/保存の両postとhost/DB時刻guardを維持。固定36レースだけ、出走・結果は発走guardを通ったレースだけ、券種払戻は登録29レースの該当分だけ照会。上限169 SQLコマンド（SET1/時計2/レース36/出走結果各36/単複払戻各29）。接続・statementの有限timeoutとrollback/closeは既存動作のまま。接続例外時のcleanup完了は未知として扱う既存制約を保つ。

接続値は既存safe providerによりSHA確認済みproducerのliteralをメモリ内で選び、process内の一時DATABASE_URLだけへ渡して元の有無・値を復元する。接続値をargv/files/logs/例外文字列へ出さず、providerやcredential-containing旧sourceはprint/importしない。本番/DBwrite・HTTP・fit・native予測0。

全件結果が揃うまでUnknownを維持し、未精算を払戻0へ変えない。DB整合性の経過値で、公表値の完全性認証へ昇格させない。1日の少標本にCIは出さず、採用・正式判定・目標達成はfalse。旧rawを保持し、新raw・全頭/選択/日別/全18会計を別出力へ保存する。

独立監査は前回の別式監査の定数だけを新snapshotへ向け、保存JSONから全497予測・93選択・36状態・18条件・日別・全gateとnullを再構成する。旧83 SQL/12 postguard/9settledを新時刻の固定期待値にはせず、実際の保存ledgerと各clockから再算出する。既存PASS数学テスト・native再予測・学習は反復しない。新caller・出力再指向の静的確認と独立監査を行い、旧snapshotのSHA不変を確認する。

本計画の保存時点で今回の新DB読取0。独立設計/source確認・新caller/全入力/runtime SHAのfreeze後、唯一の新asof読取へ進む。

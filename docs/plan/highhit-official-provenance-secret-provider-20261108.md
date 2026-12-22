# read-only来歴確認の既存接続設定provider補足案

基礎計画は `highhit-official-provenance-readonly-20261108.md`。本補足は独立レビュー前の案であり、資格情報の取得・driver呼出し・接続はまだ行わない。対象2995race・2SELECT・read-only/RR/5秒・rollback/close・秘密非echo・presenceのみという範囲は変えない。

親の値なし確認ではDATABASE_URL key、PG接頭辞key、workspace/db直下.envがなかった。接続を失敗させる目的の試行は行わない。既存の承認済みread-only inventoryで使った設定を、専用parent launcher内だけで使用する案とする。

- `scripts/roi_explore/highhit_inventory_20261107.py` は、保存済みraw-producer-source-reviewのsource SHAと完全一致を要求する。元moduleをimport/実行/再exportしない。ASTで固定line131の単一`psycopg.connect`のpositional Constantだけを選択する。定数値・DSN・password・AST dump・接続先を新ファイルや画面へ出さない。
- source/parent/child/runtime・AST選択位置の独立レビューとfreeze後だけ、driverの純粋なconninfo parserでメモリ内解析する。host/port/user/dbname/passwordの明示値が揃わなければ停止する。欠損値補完・接続先探索・別設定fallbackは禁止。sslmode以外の未対応optionも停止する。
- 各成分を正しくencodeした一時URLを、このchildだけのDATABASE_URLへ渡す。子は既存の凍結get_database_url経路と固定read-only/timeout/明示BEGIN/PG環境拒否を維持する。parent自体はconnectを呼ばない。workspace設定・環境file・DBへ資格情報を書き戻さない。
- parentにも例外のstringify/traceback/SQL/引数/環境echoを禁止する。stdout/stderrはprivateにcaptureし、公開は固定status/class/件数のみ。元DSNや分解dictを記録せず、来歴は元source全体SHAとAST位置で示す。
- connection kwargsは既存と同じ明示targetに限定し、RO・timeout等だけを固定契約で強制する。sourceの存在や過去の接続成功を、歴史行・全positive一覧の完全性認証に使わない。

副作用のないfake DSNによるencode/parse roundtrip、必須項目欠損の停止、秘密が出力/例外へ入らないguardだけを小さく確認する。実接続はparent/childの独立sourceレビューと実runtime/全入力freeze後に1回だけとし、初回失敗保持と独立診断前retry禁止を継承する。現在のsource-only調査では、対象の2 connect callはConstant positional1個＋options keyword1個という形だけを確認済みで、定数の値は出力していない。

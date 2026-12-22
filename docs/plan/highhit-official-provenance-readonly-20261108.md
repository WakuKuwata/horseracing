# 既存公式精算packのDB来歴を確認するread-only診断（draft）

2026-11-08。ORM/sourceのみで作成した設計草案。独立レビュー・rootによるsource/input/runtime凍結前は接続もクエリも実行しない。資格情報・環境・接続値の読取/表示/保存、教師・払戻・予測の取得、ML実行は0のまま。

保存済み2,995レースについて、過去の取得job・source・原文hash・complete-block証拠への手掛かりがDBに残っているかだけを有限確認する。現在の取得routeの存在を歴史行の真正性・完全性の証明にはしない。結果が見つかっても、新2024ラベルrelease、旧精算の全面認証、ROI改善や採用には昇格させない。

## 固定対象と既存証拠

`artifacts/highhit-next-roi-readiness-20261108/archive-target-lookup.json`（SHA `e9687393eda586fad8bd0910c40acd0460988aa6e5a0e8fc895f51547e11ee9b`）が固定対象の出所。phase6保存training official797とevaluation official2,198のID unionが旧OFFICIALの2,995 IDと等しいことをID列だけで検査済み。同private target-ID JSONとSHAを次protocolにbindingする。全IDは一意12桁、年別797/2,198を再確認し、先頭切出し・対象拡張・結果による絞込みを行わない。

前段 `official-proof-inventory.json` と `receipt-search.json` は改変しない。ファイル側では公開原文→全positive→DB行の完全block bindingが未証明であり、netkeiba mirror候補は2025=0/797、2026=140/2,198。今回はarchive本文やURL markerを読まない。

## 実ORMで確認できた列

ASTでclass/table/列名だけを確認した。以下はDB実schema照合を行ったという主張ではない。実DBとの差・権限不足はエラーとして停止し、探索用の追加queryで補修しない。

|ORM / table|今回必要な実在列|
|---|---|
|`RaceFieldProvenance` / `race_field_provenance`|`race_id, field_group, source, official_at, observed_at, ingestion_job_id`|
|`IngestionJob` / `ingestion_jobs`|`ingestion_job_id, source, job_type, status, started_at, completed_at, processed_rows, skipped_rows, error_count, summary`|
|両classの`TimestampMixin`|`created_at, updated_at`|

`RaceFieldProvenance`には`html_sha256`、source revision、complete-blockの専用列はない。`IngestionJob.summary`は任意JSONBなので、存在しても正しい原本・完全blockとのbindingを自動的に意味しない。`scope_value, trace_id, checkpoint, error_message`とsummary全文は取得しない。horse来歴・結果表・払戻表・価格表は取得対象外とする。

現sourceは払戻来歴を単一のfield group `exotic_payouts`へ書く。これはbet-type別の完全性を表す列ではない。今回この1groupだけに固定し、別groupや古い命名の探索はしない。全started/identity/rank/statusに関する既存保存監査の証明範囲は別に継承し、このgroupから再証明したとは呼ばない。

## 最大2本のデータSELECT

SQLは実装時に固定文字列としてレビュー・SHA bindingし、公開ログにはSQL原文もbind値も出さない。ID配列・group・key集合はすべてパラメータ化する。自由なSQL入力・動的table/column・SELECT *を禁止する。

1. **対象raceの払戻来歴**：一意の固定ID配列を起点に、`race_field_provenance`を`race_id`と固定`field_group=exotic_payouts`でLEFT JOINする。上表のrace来歴列とcreated/updatedだけを射影する。欠落も1 ID=1行として残す。期待最大2,995行。同じSELECTの固定metadata式でtransaction_read_only=true、transaction_isolation=repeatable readを必須検証し、statement_timeout=5秒も固定分類で検証する。snapshot時刻も同式に含める。いずれか不一致・不明ならquery2は禁止し停止する。別確認SELECTは増やさない。レースごとのjob IDと欠落flagはcoordinator-privateに保存する。
2. **参照されたjobの最小来歴**：query1で得た非null job IDだけを一意化してbindingし、`ingestion_jobs`へLEFT JOINする。jobの固定列と、summaryの固定keyについて存在/型/限定値の分類だけを取得する。期待最大2,995行。job欠落を残し、全jobや全scopeを走査しない。job IDが0ならquery2は省略する。

query2のJSONB検査keyは `html_sha256, raw_sha256, page_sha256, source_revision, parser_revision, complete_block, complete_blocks, payout_block, payout_blocks, block_state` に先固定する。任意key名・nested payload・summary全文を返さない。hash/revisionはstring型かつ全体がASCII16進64桁の場合だけ値を返し、それ以外は存在/型/非該当flagだけ。complete関連は存在/JSON型と、値がbooleanまたは既定literal `complete`である場合の分類だけとし、object/arrayの中身は読まない。非object summaryは型flagに留める。通常hash形式以外のrevisionや深い構造は本診断では未確認として残し、key欠落を「DBに証拠が一切ない」と一般化しない。

source/status/job_typeは既知の固定語彙への分類を優先し、未知の自由文字列をログへ出さない。語彙とJSON式は実装前reviewで固定する。SQL例外はclass・phase・固定error codeだけを記録し、driver例外全文、query、引数、接続値をechoしない。

## 接続・上限・終了

- 1 connection / 1 thread、connection timeout 5秒、各statement timeout 5秒。transactionはREPEATABLE READ / READ ONLY。接続時からdefault read-onlyとtimeoutを指定し、BEGINもREAD ONLYで固定する。setup用の固定transaction制御は2本のデータSELECTと別計上し、一覧をprotocolに固定する。
- 2本合計のreturned rowsは最大10,000。今回1groupの設計上は最大5,990なので、2995×複数fieldの拡張をしない。各queryの一意性・期待上限を検査し、超過・重複・欠損形式異常は停止する。上限到達後に続きページや追加queryを発行しない。各SELECTは期待最大+1のsentinelをSQL LIMITとbounded fetchの双方に設定する（query1は2,996、query2は参照一意job数+1）。正常時の期待最大は5,990、sentinel込みの最悪返却も5,992で総cap10,000以内。sentinelを得たら切落さず停止し、正常扱いしない。query1は全target ID setと1対1closure、query2は全参照job ID setと1対1closureを検査する。LEFT JOINの欠落placeholderと重複/余剰を区別し、件数だけの一致を採用しない。切断/上限到達/欠落IDを完了と扱わない。
- JSONBの大きなpayload全文や任意recursive探索をしない。DB内部の対象外page読取はあり得るため「2995行しか物理読取しない」とは主張しない。時刻/上限/終了理由を保存する。
- DML、DDL、取得slot/queue更新、advisory lock、job作成、本番worker起動、HTTPは0。成功/失敗ともfinallyでrollbackしcloseする。commitは呼ばない。read-only設定確認失敗は次queryへ進めない。
- 初回失敗の原本を保存して停止。自動retry・timeout延長・cap増加・接続先変更をしない。独立診断と限定再freezeを経ない再試行は禁止、2回目の再試行は禁止。

## 接続方法の候補と秘密の境界

候補は既存 `db/src/horseracing_db/session.py` の `get_database_url`（file SHA `0195c40a17ee6e4c320c95ecb2d9499c88f924d500247e7141fae5e242e78285`）。今回は名前/行番号/ファイルSHAだけを確認し、呼出し・設定・環境の読取は行っていない。追加のsafe AST reviewでは、bodyは固定環境key1個へのos.getenv、未設定時の固定例外、取得値のreturnのみ。環境key・例外文の文字列定数値は表示しない。fallback接続値、設定ファイル読取、動的return加工、print/log/filewrite/DB接続はbodyに無い。今回は関数を呼んでいない。この局所レビューだけでadapter全体を認証しない。実装前に、値をメモリ内からdriverへ渡すだけでstdout/ファイル/例外へ出ないことをrootがstatic reviewし凍結する。研究CLIのsource/planへDSNを埋め込まない。

`create_db_engine`など既存factoryがwrite可能な接続を作る場合、そのまま実行してread-onlyだとは扱わない。pool/自動初期化/SQLログの副作用を排し、上記接続optionsとtransaction契約を満たす最小経路だけを凍結する。最小adapter案は、SHA固定のget_database_urlを使用し、必要な場合だけURLのdriver記法を純粋なURL parserで分解してPostgreSQL接続引数へ渡す。engine/session factory・pool・SQL echo/loggerは作らない。driverへ渡すhost/user/password等はメモリ内限定、任意のURL query optionsは継承せず必要な接続/TLS項目だけを実装前に固定し、read-only/timeout/transaction契約はadapter側の固定値で上書きする。専用connectionで明示READ ONLY/RR transaction→最大2SELECT→finally rollback/closeの順を守り、例外全文を出さない。元環境値の書換え・別接続先へのfallback・接続失敗時の再試行は0。安全な経路が確定しなければ接続前に停止する。資格情報の表示やユーザーへの再送依頼は行わない。

## 保存・判断とfreeze条件

新出力はexclusiveな研究artifactへ保存する。per-race ID/job/hash対応はcoordinator-private、公開は対象数、来歴あり/なし、jobあり/なし、source分類、hash/key/complete分類の件数だけ。SQL、接続値、自由summary、教師、払戻、勝馬は公開/保存しない。既存ファイルは不変。source/input/runtime SHA前後一致、返却行数、SELECT実費、rollback/closeの完了を記録する。

見つかったhashは「形式が正しい保存hash」まで。原本bytesとの一致、race identity、全positiveの完備、job成功時点、取得時source版の対応は別の証拠が必要である。`job.status=success`や`complete`keyだけで正式資格にしない。最新来歴が後日更新された可能性も残し、現在の単一来歴rowを歴代全履歴と呼ばない。見つからなければ本固定field/key内で未証明として有限stopし、全PDF再QA・取得・新fitを自動開始しない。

実行前に本draftの独立second opinion、ORM/source/接続adapter・SQL2本・合成guard・target-ID SHA・training runtimeのroot freezeを必要とする。今回の作業はplanのみで、接続/query/教師/配当/ラベルread/fit/ROI/DB mutation/HTTPはすべて0。

AST確認元SHA：`models/provenance.py`=`6b0c371fd70d490f86ddd1419336b5ef556256bd2a4960bc1e23029fd39a79db`、`models/ingestion.py`=`3555040bdf52786e46c95258644c5d43f6b3bb743dcc058dedf42541d9a85786`、`models/_mixins.py`=`c4e0121eb6a579eab5ecdce38101d84409ffc4154084420825eb610eae6f7815`（いずれも`db/src/horseracing_db/`配下）。

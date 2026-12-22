# Quickstart: 179実装後の検証・実行ガイド

2026-11-11に研究用CLIと合成試験を実装した。会員追加取得・本番DB参照・歴史学習・将来12開催日の運用は未実行。詳細は [CLI](contracts/cli.md)、[特徴](contracts/features.md)、[評価](contracts/evaluation.md)。受入状況は [implementation-report.md](implementation-report.md)。

## 1. 前提

- owner checkoutでlive/.venvを使い、登録したPython/native版を確認する。
- 新package/テストと共有gateの実装を完了する。fetch共通変更は開催終了後に全既存JRDB collectorを停止して反映し、全clientを再起動する。
- 会員認証は既存のgitignore設定から読む。ログ・引数へ値を出さない。canonical policy/owner/control dirを一致させる。
- artifactは永続ownerのartifacts/jrdb-feature-cycle179/。参照DBはread-only role。既存jrdb_files/DecisionQuote/表示へ書かない。

## 2. ネットワークなしの試験

各packageを作業ディレクトリにして実行する。`tests` package名が重なるため複数packageのテストを1回のpytestへ混ぜない。Testcontainersは隔離DBだけを使う。実booster roundtripは1回1fitで、繰返しを含むsmoke累計上限12を守る。

scrape/ から:

    ../live/.venv/bin/python -m pytest tests/unit/test_jrdb_request_gate.py tests/unit/test_jrdb_research179_decode.py tests/unit/test_jrdb_leak_guard.py tests/integration/test_jrdb_research179_offline.py

training/ から:

    ../live/.venv/bin/python -m pytest tests/unit/test_jrdb_cycle179_features.py tests/unit/test_jrdb_cycle179_metrics.py tests/integration/test_jrdb_cycle179_cli_offline.py tests/integration/test_jrdb_cycle179_ingest_cli.py

live/ から:

    .venv/bin/python -m pytest tests/unit/test_jrdb_shadow179_unit.py tests/integration/test_jrdb_shadow179_readonly.py tests/integration/test_jrdb_shadow179_offline.py

期待: 原本時点・遅着・未来/同日不変・全頭結合・空欄/00・train-only辞書・保存再予測・会計が一致し、fake clientの2process競合でも最小間隔を守る。本番controlはテストから触らない。

## 3. Inventoryと取得計画

まずinventory（既存rawのみ）、capture --dry-run（要求0）で取得kind/年度/要求数を確認する。PATHは契約に従い絶対パスを使う。以下の <ABS_...> は実装時に実在するpathへ置き換える。

    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py inventory --files-root <ABS_EXISTING_JRDB> --through 2026-11-08 --out <ABS_INVENTORY_JSON>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py capture --kinds KYI CYB CHA SKB --from 2007-01-01 --to 2026-11-08 --dry-run --json

期待: 既存原本を再取得せず、未取得は未測定、配信時刻は予定/実証拠を分ける。実在未確認の種別/年は空の要求計画になる。確認済み取得計画は `capture --plan <ABS_CAPTURE_PLAN>` で渡す。実取得はT077後、`operations/rollout.json` のVERIFIED・owner・旧gateなしprocess=0・fetch/gate SHA一致と、認証/policy/blackout検査を要求する。見つからない年や種別を無制限に日次要求へ展開しない。LZHの実復号には既存任意依存lhafileが必要で、今回の環境では未導入のためその回帰1件をskipした。

## 4. データ監査・登録

captureのreceipt manifestをdecodeする。基準rowsはread-only exportのsnapshot manifest、または由来とSHAが固定された保存済みParquetを使ってprepareする。modeはhistorical_revisedまたはpoint_in_timeを1つ選び混ぜない。次のexport例は実DBの参照権限と実装が整った後の手順である。

    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py decode --receipt-manifest <ABS_RECEIPTS> --catalog <ABS_CATALOG> --out <ABS_OBSERVATIONS>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py export --database-url-env HORSERACING_RESEARCH_READONLY_URL --from 2007-01-01 --through 2026-11-08 --out <ABS_BASE_ROWS_MANIFEST>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py prepare --observations <ABS_OBSERVATIONS> --base-rows <ABS_BASE_ROWS_MANIFEST> --readiness <ABS_ANNUAL_AUDIT> --mode historical_revised --out <ABS_DATASET>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py register --dataset <ABS_DATASET> --definition <ABS_DEFINITION> --out <ABS_REGISTRATION>

exportは2007以降の全started行を保持し、77基準列とlabels/公式払戻を別Parquetへ保存する。prepareはmanifestから隔離ラベルを読み、再び分離する。`--catalog`のcodebooksは公開定義を検証して明示する。コード未確認値は欠測のまま扱う。`--readiness`は成績を含めないgroup/year監査で、合成試験のfixtureを実監査へ転用しない。全row key、READY/A/共通期間/fold/証拠区分を凍結し、CHA時計は初回不許可。共通期間不足はINCOMPARABLE、registration未完了はrun拒否。

## 5. 学習・採点・再開

    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py run --registration <ABS_REGISTRATION> --stage screen
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py score --registration <ABS_REGISTRATION> --stage screen --out <ABS_SCREEN_REPORT>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py run --registration <ABS_REGISTRATION> --stage confirm --resume
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py score --registration <ABS_REGISTRATION> --stage confirm --out <ABS_CONFIRM_REPORT>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py verify --registration <ABS_REGISTRATION> --out <ABS_VERIFY_REPORT>

期待: 最大2群だけconfirm、1..3seed cacheをhash一致時に再利用。条件に応じてunion1候補までを同じrun/score --stage unionで実行し、探索専用と表示する。552成功fit/564開始試行/12worker時間を超えて継続しない。全群不成立も完了結果。B179への純増分とV5への実用差を別表にする。V5保存参照はdefinitionの `metadata.v5_reference` にpredictions/base_rowsの絶対path・ファイルSHA、ensemble_dir、model_hashesを固定する。未提供・再現不一致は不足/REFUSED_REPLAYと報告し、比較結果を作らない。

## 6. 朝freezeと前向き並走

**2026-11-15追記**: 今回の実行には、T2証跡・ID bridge・専用observer・別版runtimeを統合した[前向き入力の運用手順](forward-readiness.md)を使う。下記は初期契約の説明であり、元source gateを緩めて新runtimeを旧register-shadowへ直接渡さない。新入口は `python -m scripts.jrdb179_forward`。

`register-shadow`で候補最大1と12予定日をcanonical pathへcreate-once登録する。definitionには horizon_dates / v5_dir / morning_base_rows / observations_path / compatibility_audit を指定する。日別入力pathでは `{date}` を置換できる。既存174とB179の77列・欠測規則・同一入力の出力一致を独立に検算した互換auditが必須で、実監査未取得や改変を拒否し、意味互換の不成立はINCOMPATIBLE_BASE_FEATURESとする。audit/evidence・全モデル・code/runtimeをhash固定する。将来年モデルを追加学習してhorizonを埋めない。

    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py register-shadow --registration <ABS_REGISTRATION> --definition <ABS_SHADOW_DEFINITION> --out <ABS_CANDIDATE>

登録後、朝09:00までに新情報の取得・decodeを終える。late startは当時版を捏造せず記録する。既存174捕捉は従来どおり別に手動開始する。

    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py freeze-morning --candidate <ABS_CANDIDATE> --date <DATE> --cutoff 09:00 --out <ABS_MORNING_FREEZE>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py shadow-watch --candidate <ABS_CANDIDATE> --date <DATE> --morning-freeze <ABS_MORNING_FREEZE> --database-url-env HORSERACING_RESEARCH_READONLY_URL

期待: network0、同じ単一quote/朝基準入力、v5再現gate、B179/候補の同条件推論。朝入力なし・field不一致・計算遅延は理由を記録し、既存captureを止めない。

12開催日の固定horizon終了後、公式払戻とsettleしhandoffする。shadow内の経済判定は診断であり、既存175の正式対応と表示切替は未成立のまま。

    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py settle --candidate <ABS_CANDIDATE> --from <DATE_FROM> --to <DATE_TO> --database-url-env HORSERACING_RESEARCH_READONLY_URL --out <ABS_SETTLEMENT>
    live/.venv/bin/python scripts/jrdb_feature_cycle_179.py handoff --candidate <ABS_CANDIDATE> --settlement <ABS_SETTLEMENT> --out <ABS_HANDOFF>

freeze-morningの`--out`は凍結manifestを指すmetadata wrapperで、shadow-watchはそのwrapperとmanifestの両方を受ける。observerは当日19:00 JSTで終了し、途中手動停止後も保存済quoteを再推論しない。朝入力欠落・遅起動・遅着・モデル欠落・再現拒否はsidecarへ残す。精算未公表や欠測日を消さず、12予定日の終端前はPENDING_HORIZON、終端で不足はINSUFFICIENT。停止/追加日程の交換で成績を選び直さない。

## 7. 完了確認

- inventoryの全項目と未測定を追跡できる。
- データ不足・停止・失敗も含め全候補に理由がある。
- 入力/予測/指標/会計と独立検算が一致する。
- 歴史proxy・精度支持・経済性・前向き不足・175互換差分を区別する。
- 旧artifact、既存判断記録、表示、主勝率モデルが変更されていない。

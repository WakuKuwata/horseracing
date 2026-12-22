# Contract: 179研究CLI

入口: live/.venv/bin/python scripts/jrdb_feature_cycle_179.py <command>。2026-11-11に実装。全pathは絶対パスへ解決し、owner artifact root外への書込みを拒否する。標準出力JSONはmetadata・件数・hash・reasonのみ。

## 共通

- --artifact-root（既定canonical ownerのartifacts/jrdb-feature-cycle179）、--policy（canonical config/source-operations.json）、--json。
- networkはcaptureだけ、業務DBはsource export/quote参照のread-onlyだけ。学習は保存データで実行する。既存jrdb_files・DecisionQuoteへ書かない。
- --dry-runはネット要求0、DB書込み0、原本/既存出力不変。必要なら明示した新しいdry-run報告pathだけを作る。
- exit0=完了または登録済みの停止判定、1=部分/不足/比較不能/予算停止、2=契約・hash・policy・起動エラー。判定のSTOPと実行失敗をreasonで区別する。

| command | 主な引数 | 入出力・副作用 |
|---|---|---|
| inventory | --files-root ABS --through 2026-11-08 --out ABS | 既存rawと公開schemaを読む。年別供給/意味/時点/未測定を報告。成績を計算しない |
| capture | --kinds KYI CYB CHA SKB --from DATE --to DATE --dry-run可 | URL/種別/年度の取得計画を先に表示、共有gate経由のserial取得、CAS+receiptのみ。既存原本があればhash参照で再取得を減らす |
| decode | --receipt-manifest ABS --catalog ABS --out ABS | 研究許可列→正規化観測と失敗funnel。業務registryは使わない |
| export | --database-url-env ENVNAME --from 2007-01-01 --through 2026-11-08 --out ABS | 日付/列限定read-only snapshotから基準rows・隔離ラベルのParquetと参照manifestをcreate-once保存。成績は計算しない |
| prepare | --observations ABS --base-rows ABS --mode historical_revised/point_in_time --out ABS | 時点/完全キー/共通期間/既読を監査し、dataset manifestを生成。ラベルは隔離し、成績を報告しない |
| register | --dataset ABS --definition ABS --out ABS | 入力・コード・runtime・列・params・予算・選抜規則をcreate-onceで凍結。曖昧な定義や必須情報不足なら拒否 |
| register-shadow | --registration ABS --definition ABS --out ABS | 完了済screen/confirm/unionの固定規則で候補最大1を選び、互換audit・モデル・code/runtime・将来12予定日をcanonical candidateへcreate-once登録。別outでも交換/延長不可 |
| run | --registration ABS --stage screen/confirm/union --resume | 台帳に従い未完了jobを実行。stageの飛越しや選抜上限超過を拒否 |
| score | --registration ABS --stage screen/confirm/union --out ABS | 保存予測のみ採点し、gateと選抜を保存。未完了をPASSで埋めない |
| verify | --registration ABS --out ABS | 登録/source/runtime/全頭key/保存モデル再予測を検査し別artifactへ。時点選択・数式・会計の独立検算はT071の別script/artifactで実施 |
| freeze-morning | --candidate ABS --date DATE --cutoff 09:00 --out ABS | 当時観測から追加5群を凍結。後日歴史値で補わない |
| shadow-watch | --candidate ABS --date DATE --morning-freeze ABS --database-url-env ENVNAME | 既存単一quoteと朝入力をread-only監視し、候補を期限内に推論。network0、別sidecar記録 |
| settle | --candidate ABS --from DATE --to DATE --database-url-env ENVNAME --out ABS | 保存shadowと公式払戻をread-onlyで結び、別精算・funnelを作る |
| handoff | --candidate ABS --settlement ABS --out ABS | 175との互換差分・証拠一覧を出す。既存候補登録や表示変更はしない。精算未指定は不足を明示 |

--database-url-envは環境変数名だけを受け、接続文字列をログ・registrationへ保存しない。参照roleでSET TRANSACTION READ ONLY、対象日/raceを明示。既存全tableの無制限読取はしない。

exportの--outはsnapshot manifestの絶対pathとし、同じartifact領域の基準/隔離ラベルParquet、読取範囲・query/schema/source SHA・snapshot時刻を参照する。prepare --base-rowsはこのmanifest、または由来・SHAが固定された既存Parquetを受ける。既存Parquetのラベルもprepare時に別評価領域へ隔離し、原ファイルを変更しない。

## 共有request gate

既存JrdbFetcherの全HEAD/GETも共有gateを通るようにする。ownerはGit common dirで統一し、controlのowner identityを比較。既存gateなしprocess停止/反映/再起動前はnetwork captureを開始しない。

lock30秒timeout、最小間隔=max(policy, env, fetcher floor)、送信前policy再読、blackout対象年の再検査、HTTP例外時の終了時刻記録を要求。破損・時刻逆行・unknown request classは無送信で終了2。fixture clientでも本番gateを黙って無効にせずtemp gateを注入する。

captureは `operations/rollout.json` のVERIFIED/owner/旧gateなしprocess=0/fetch・gate SHAを資格情報取得より前に確認する。policyはstartupと共有gateで同一のcanonical pathへ固定する。request途中クラッシュのin_flightが残る場合、自動TTL解除せず拒否する。

## 候補の互換audit

register-shadowのdefinitionはhorizon_dates/v5_dir/morning_base_rows/observations_path/compatibility_auditを明示する。朝の日別pathで `{date}` を使用できる。auditはbaseline_feature_contract_sha、順序つき77columns、market_ev_source_sha、dataset_source_sha、input_stage=`174_morning_77_before_market_replacement`、missing_rule=`unknown_is_na`、verified=true、same_input_parity_evidence_path/SHAを持つ。parity evidenceは共通input SHA、174/179出力SHA一致、比較rows>0、カテゴリ/欠測mask一致、数値最大差≤1e−12を保存する。auditを作っただけで実データの互換性が証明されるわけではなく、実比較の証跡が必要。欠落/改変を拒否し、意味互換の不成立はINCOMPATIBLE_BASE_FEATURES。候補はモデルhash、特徴builder、code/runtimeを固定し、朝freezeとshadow開始時に再検証する。

## 再開とデータ不足

同じregistration/入力/runtimeなら成功jobのhashを検証して再利用。失敗jobだけ新attemptにし、旧eventを保持。定義や入力差は新batch。DATA_NOT_READY群は欠測のまま別群で補充しない。共通期間がなければprepareでINCOMPARABLEとし、run拒否。品質不合格・候補なしを正常な研究結論として保存する。

# Data Model: 179研究artifact

新しい業務DB表・migrationは作らない。形式はParquet（表）とUTF-8 JSON/JSONL（manifest/event）、時刻はtimezone-aware UTC、表示はJST。原本・レコード実値はgitignoreのowner artifact下だけに置く。原本0600、directory0700を基本とする。

## 1. Artifact namespace

    artifacts/jrdb-feature-cycle179/
      blobs/sha256/<sha256>                 # 取得/参照原本、immutable
      receipts/<receipt_id>.json            # network/read-only参照の観測
      observations/<kind>/<year>/<sha>.parquet
      catalog/<catalog_sha>.json
      batches/<batch_id>/registration.json
      batches/<batch_id>/datasets/<dataset_sha>/
      batches/<batch_id>/models/<recipe>/year=<Y>/seed=<S>/
      batches/<batch_id>/predictions/<recipe>/<Y>.parquet
      batches/<batch_id>/events/<sequence>-<event_id>.json
      batches/<batch_id>/reports/
      morning/<date>/<freeze_sha>/
      shadow/<candidate_id>/<date>/<race_id>.json

blobとreceiptは別entity。同じSHAを後日取得してもreceiptは増えるが、元の観測時刻は変更しない。batch_idは登録正準JSONのSHAを含む。出力はtemp→fsync→atomic create、既存pathは同内容ならno-op・異内容なら拒否。create-once lockで並列の競合を防ぐ。

## 2. FieldCatalog

主キー: source_kind / public_spec_version / field_name。

名称、byte位置、単位、codebook_sha、意味、group、必須/補助、first_supported_year、unit_status（VERIFIED/UNVERIFIED/NOT_APPLICABLE）、現行保存/使用状態、validity rules、missing policy、evidence rule、年別の分母と各状態数、許可用途、根拠を持つ。公開仕様と集計metadataだけをrepoへ保存できる。配信値・施設名はartifactのみ。

## 3. ReceiptとObservation

ArchiveReceipt: receipt_id、archive_sha256（圧縮ファイルのCAS）、source_url_sha256、requested_at、fetched_at、processing_completed_at、HTTP Last-Modified（参考）、status、policy_sha。source URLは保存しない。

MemberReceipt: member_receipt_id、parent_archive_receipt_id、archive_sha256、member_sha256（展開テキストのCAS）、archive内member名、kind、filename_date、edition、layout_sha。単体zipも同じ経路とする。既存テキストの読取参照はparent_archive=null、imported_atと出所refを持ち、fetched_atを捏造しない。

DecodedRowの一意キー: decoded_row_id=hash(member_sha256, record_number, layout_sha)。race_id12桁、horse_number、raw_field_codes、validated_values、field_missing_reasons、unit_status、event_at、layout_sha、codebook_sha、validation_errorsを保持する。年度packの別日でrecord番号が重なってもmember_shaで衝突しない。

ObservationBindingの一意キー: observation_id=hash(member_receipt_id, decoded_row_id, selected_kyi_member_sha, publication_evidence_id)。DecodedRow、KYIによる正規horse_id、一意結合の根拠、published_proven_at、observed_at、ready_at、evidence_class、assumed_available_atを保持する。同じ原本の再取得や別KYI版への結合はDecodedRowを再利用するが別Bindingとなり、過去の時刻・証拠を上書きしない。

evidence_class: ORIGINAL_OBSERVED / ORIGINAL_PUBLICATION_PROVEN / HISTORICAL_REVISED / UNKNOWN。publication provenでも自システムの読取時刻を別に保持する。operational_available_at=max(立証公表時刻があればそれ、observed_at、ready_at)。これがnullならpoint-in-time選択不可。将来の訂正は過去observationを変更せず別SHAで保存する。

missing理由はNOT_INTRODUCED / KNOWN_ABSENCE / NOT_APPLICABLE / UNKNOWN / NOT_FETCHED / DELAYED / INVALID / JOIN_UNRESOLVEDを識別。値0とnullは別。空欄の意味が未確認ならUNKNOWN。

## 4. MorningFreeze

主キー: date / freeze_sha。cutoff_at=当日09:00 JST、実行started/completed_at、mode、観測manifest SHA、feature_schema_sha、builder_sha、全race/horseのキー、追加feature Parquet、選択版の根拠、欠測funnel、semantic_shaを持つ。

09:00までに処理完了したreceiptだけを選択する。freezeのsealは09:00以後に行えても、後刻読んだ値を09:00へ戻せない。遅起動・当時入力なしはLATE_START/NO_OBSERVATIONとして保存。朝からquoteまでの取消等は既存174のfield guardを継承し、新しい馬を過去freezeへ足さない。

## 5. DatasetManifest

mode、as_of_contract_sha、catalog/schema/builder SHA、raw-reference SHA、canonical base rows SHA、v5 manifest SHA、history_from=2007-01-01、through=2026-11-08、A_by_group、ready_groups、common evaluation years、fold train/eval row-key hashes、証拠階級別件数、既読区分、除外funnel、ラベル定義、price_source、settlement_sourceを持つ。

ラベルは特徴表と別の評価領域で保持。registration前に読むのはcoverage等のmetadataのみ。スコアを読む前にデータと全foldキーを凍結する。欠測馬はleft joinで保持し、完全キー結合できない場合もその馬を黙って落とさない。

## 6. Registration・ModelManifest・Event

Registration: schema_version179-v1、created_at、code/data/runtime hashes、B179の定義、五群の許可列、active/excluded groupsと理由、train/eval、seed、固定params、比較/統計/経済規則、実行上限、read-exposure log、shadow horizonを持つ。全decision入力が揃うまではDRAFTで学習拒否。

ModelManifest: recipe、year、seed、feature_order、train-only cat_maps、train_row_keys_sha、training_cutoff、params、runtime、model_sha、schema_sha、receipt_sha、eligible_mode。正規化は推論出力への操作でありbooster自体へ混ぜない。候補loaderは年のfallbackを許さず、その年用artifactがなければNO_MODELとする。

Event: seq、previous_event_sha、time、actor、from/to state、reason、attempt_id、resources、artifact hashes。REGISTERED→RUNNING→CONFIRM→SHADOW、または不足/失敗/停止/比較不能/棄却へ遷移。FAILEDからは同じ登録のRESUMEイベントだけで未完了jobを再開でき、失敗履歴を消さない。

## 7. Prediction・Ledger・ShadowRecord

Prediction: race/horse/year/seedまたはensemble、p_raw、p_normalized、source/model/schema SHA、evidence mode、price source。個別seedと平均後を別ファイルにし、seed数をサンプル数へ足さない。

Ledger: race/horse、policy、price_used、p_raw、stake100yen、official_payout_yenまたはproxy、settlement status、sort_key、profit。0購入は別のrace/day会計へも0として保持。

ShadowRecord: candidate_id、V5/B179/追加候補それぞれのmodel/schema SHAとp_raw/p_norm/EV、DecisionQuoteのID/metadata/hash、既存朝features_sha、MorningFreeze SHA、baseline_feature_contract_sha、computed_at、post_time、field hash、baseline_replay_max_abs_diff、replay_ok、eligibility/reason。候補−B179の純増分と候補−V5の実用差を別指標にする。予測記録に結果・払戻を後から上書きせず、精算artifactを別に結ぶ。unique=(candidate,date,race)で追加quoteや再捕捉を行わない。

## 8. Invariants

1. 原本/版/観測/仮定公表/当時利用を同一視しない。証拠区分の格上げは独立の根拠receiptなしでは禁止。
2. 全artifact参照のSHAとroot containmentを検証し、欠損・破損でfail closed。
3. (race,horse_number)→horse_idは選択KYI版で一意。重複・異版の競合は隔離。
4. 操作的な実験状態と、精度支持・経済性・表示互換の判定を別フィールドにする。
5. 業務DB・DecisionQuote・旧artifactは不変。収集のrequest gateのみ既存取得controlを共有する。

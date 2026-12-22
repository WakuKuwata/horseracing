# Tasks: JRDB特徴量追加と学習・検証サイクル

**Created**: 2026-11-11
**Input**: [spec.md](spec.md)、[plan.md](plan.md)、[research.md](research.md)、[data-model.md](data-model.md)、[contracts/](contracts/cli.md)、[quickstart.md](quickstart.md)
**Prerequisites**: spec179とplanの独立レビュー完了。基準はmev-ens15-jrdb-v5。主勝率・表示・既存判断記録の変更は対象外。
**Tests**: spec FR-008/013/015/020、SC-003/005とplanが不変試験・再予測・独立検算を要求するため、対応する試験を実装前に作り、失敗を確認してから実装する。
**Organization**: Setup→Foundational→US1/US2/US3/US4→横断受入と条件つき研究運用。2026-11-11 の speckit-implement により実装中。完了は合成検証・受入証跡に基づく。T077以降の実運用は未実行。

## 読み方・実行境界

- 各チェック項目は「- [ ] Tnnn [P任意] [US任意] 説明＋正確なpath」。pathはrepo相対、artifactはcanonical owner root基準。
- [P]は同じ段階の前提完了後に別ファイルで並走できる作業だけ。testsを先に作るグループと、その後の実装グループを跨いで同時実行しない。依存する同一ファイルの追記は直列。
- コードの完了はT001〜T076。ネット・DB実データ参照・実学習・将来開催を必要とする運用はT077〜T084に分離する。運用の未完了をコード完了と混同せず、実装受入を終えても運用は未完了のまま報告する。
- 公開仕様/合成fixtureでUS1〜4を受入可能にする。会員データ不足、共通期間不成立、候補なしは理由つきの状態であり、残りのコード開発を止める依存にしない。
- 既存共通のscrape/src/horseracing_scrape/jrdb/fetch.pyは隔離作業領域で準備し、稼働ownerへの反映はT077の開催終了後・全旧collector停止下で行う。既存registry/models/skipは変更しない。
- 各taskの完了時は変更path・検証・artifact SHA・残る制約を記録する。会員実値・URL・認証はrepo/ログへ載せない。最大2 heavy worker×各1thread、ネット同時1を全担当合計で守る。

## Phase 1: Setup

**Goal**: 研究専用の配置とruntime/fixtureを用意し、既存import経路へ結線しない。

- [X] T001 scrape/src/horseracing_scrape/jrdb/research179/__init__.py と training/src/horseracing_training/jrdb_feature_cycle179/__init__.py を作り、新packageが既存registry/API/workerから自動importされない配置を確認する。
- [X] T002 live/.venv のPython/native/依存とowner rootを確認し、artifacts/jrdb-feature-cycle179/implementation/runtime.json に版・lock/source SHAと予算設定を保存する。planと異なるruntimeなら黙って流用せず差分を登録する。
- [X] T003 [P] scrape/tests/_jrdb_research179_synth.py、training/tests/_jrdb_cycle179_synth.py、live/tests/_jrdb_shadow179_synth.py に架空の固定長行・receipt・ラベル・quote fixtureを作り、会員配信値を使わず全4storyを試せるようにする。
- [X] T004 scripts/jrdb_feature_cycle_179.py と training/src/horseracing_training/jrdb_feature_cycle179/cli.py に薄い入口と遅延importのコマンド骨格を置き、--help時に通信・DB・本番controlへ触らないことを確認する。

## Phase 2: Foundational

**Goal**: 版/取得/保存/登録と、学習より先に品質・会計ハーネスを用意する。
**Blocking**: このphaseの契約確定後にuser storyへ進む。まだ実データや実学習は不要。

- [X] T005 [P] training/tests/unit/test_jrdb_cycle179_records.py にArchiveReceipt/MemberReceipt/DecodedRow/ObservationBinding、時刻必須、4証拠階級、missing理由、同一blob別観測の識別試験を作る。
- [X] T006 training/src/horseracing_training/jrdb_feature_cycle179/records.py にT005の型・検証・正準識別情報を実装し、DecodedRowとreceipt/KYI/証拠を含むBindingのIDを分離する（depends: T005）。
- [X] T007 [P] training/tests/unit/test_jrdb_cycle179_store.py にCAS改変拒否、同内容no-op、異内容path競合、atomic create/fsync、root containment、権限、crash後再開の試験を作る。
- [X] T008 training/src/horseracing_training/jrdb_feature_cycle179/store.py にowner共通root、CAS/Parquet/manifestのcreate-once保存、SHA検証、append-only event保存を実装する（depends: T006, T007）。
- [X] T009 [P] training/tests/unit/test_jrdb_cycle179_registration.py に登録前run拒否、未知設定拒否、前event SHA、状態遷移、失敗履歴の保持と異定義resume拒否の試験を作る。
- [X] T010 training/src/horseracing_training/jrdb_feature_cycle179/registration.py に登録schema・状態台帳・code/data/runtime参照検証の基盤を実装し、DRAFT/未完了を学習可能と扱わない（depends: T008, T009）。
- [X] T011 [P] training/tests/unit/test_jrdb_cycle179_metrics.py にseed平均後NLL正規化、raw LogLoss/Brier/ECE、tie-safe等質量10bin、empty/null、範囲外確率拒否、完全結果・取消除外・中止失格・1着同着の合成検算を作る。
- [X] T012 training/src/horseracing_training/jrdb_feature_cycle179/metrics.py にT011の基礎指標と母集団funnelを実装し、rawとNLL用正規化を混同しない（depends: T006, T011）。
- [X] T013 [P] training/tests/unit/test_jrdb_cycle179_ledger.py にraw EV>1.2・各100円、無購入日、0投資/null、公式同着払戻、確定オッズproxy別表、DD順序、最大連敗・上位5払戻感度の合成会計試験を作る。
- [X] T014 training/src/horseracing_training/jrdb_feature_cycle179/ledger.py に共通race/day会計と上記経済指標を実装し、価格による選択と公式精算を分離する（depends: T006, T013）。

**Checkpoint**: データ構造、immutable保存、登録台帳、数式/会計をネット・実DB・学習なしで検算できる。

## Phase 3: US1 — 使える新情報と証拠の限界を把握する（P1、MVP）

**Goal**: 項目台帳、研究取込、原本来歴と供給/意味/時点の別状態を報告できる。
**Independent Test**: 架空の年度zipと既存KYI参照でinventory→capture(fake)→decodeを通し、時刻や値を捏造せず未取得・訂正・結合不能を説明できる。

### Tests

- [X] T015 [P] [US1] scrape/tests/unit/test_jrdb_research179_catalog.py に既存154宣言とCYB/CHA/SKB・DB保存済み未使用項目の台帳網羅性、予約/指数/実測、公開予定と実証拠、未測定と0の区別の試験を作る。
- [X] T016 [P] [US1] scrape/tests/unit/test_jrdb_request_gate.py に2 subprocessのlegacy/research HEAD/GET競合、owner/worktree同一性、lock保持、待機後policy再読、blackout、間隔短縮拒否、HTTP例外時終了記録、逆行/破損/timeout/未知URLの無送信試験を作る。
- [X] T017 [P] [US1] scrape/tests/unit/test_jrdb_research179_decode.py にKYI1024/CYB96/CHA64/SKB304、CRLF/LF、部分/全行拒否、許可列、CYB左詰め、00/空欄、CHA時計単位未確認、同原本再取得・別KYI版・年度member別行番号の試験を作る。

### Implementation

- [X] T018 [US1] scrape/src/horseracing_scrape/jrdb/research179/catalog.py と scrape/src/horseracing_scrape/jrdb/research179/layouts.py に公開版・位置・単位/コード・必須/補助・既存使用・採否の台帳と独立許可列を実装し、業務CURRENT_VERSION/all_layouts/modelsを変更しない（depends: T015）。
- [X] T019 [US1] scrape/src/horseracing_scrape/jrdb/request_gate.py にcanonical ownerの共通flock、last_finished、30秒timeout、全要求のpolicy/年分類/間隔/blackout再検査とfail-closedを実装する。テストはtemp gateを明示注入する（depends: T016）。
- [X] T020 [US1] scrape/src/horseracing_scrape/jrdb/fetch.py の全HEAD/GETをT019へ後方互換で結線し、before_send未指定のlegacy経路でも制約が効くようにする。scrape/tests/unit/test_jrdb_fetch.py 等の全既存fake client生成点にもtemp gateを明示注入し、本番controlへの接触やfake client自動bypassを禁止する。稼働ownerへの反映はT077まで行わない（depends: T019）。
- [X] T021 [US1] scrape/src/horseracing_scrape/jrdb/research179/receipts.py にArchiveReceipt→MemberReceipt→DecodedRow→ObservationBindingの作成・SHA対応を実装し、既存raw参照はimported_atとし古いfetched_atを捏造しない（depends: T006, T008, T017）。
- [X] T022 [US1] scrape/src/horseracing_scrape/jrdb/research179/decode.py に既存純処理を再利用した研究decoderと不正行funnelを実装し、時計原整数の保存と学習許可を分離する（depends: T018, T021）。
- [X] T023 [US1] scrape/src/horseracing_scrape/jrdb/research179/collector.py に既存URL生成/Fetcher/extractによるserial取得・既存blob参照・取得計画と上限・404/未提供・redaction・dry-run要求0を実装する。既存ingest_archive_bytesを呼ばない（depends: T020, T021, T022）。
- [X] T024 [US1] scrape/src/horseracing_scrape/jrdb/research179/catalog.py に年代別の全行/非空欄/意味的有効/対象外/時点/結合/遅延funnelを実装し、種類の未取得を未測定で報告する（depends: T022）。
- [X] T025 [US1] training/src/horseracing_training/jrdb_feature_cycle179/cli.py にinventory/capture/decodeを結線し、絶対path・owner・exit0/1/2・metadata-only JSON・--dry-runの契約を実装する（depends: T023, T024）。
- [X] T026 [US1] scrape/tests/unit/test_jrdb_research179_regression.py に既存registry/値オブジェクト/skip・features非import・原本不変・業務DB非書込みの回帰試験を追加し、scrape/tests/unit/test_jrdb_leak_guard.py を変更せず通す（depends: T025）。
- [X] T027 [US1] scrape/tests/integration/test_jrdb_research179_offline.py にfake archive→CAS/receipt→decode→inventoryの受入を作り、全行拒否/再取得/訂正/非通常開催・年度member来歴を検算する（depends: T025, T026）。
- [X] T028 [US1] artifacts/jrdb-feature-cycle179/acceptance/us1.json にT015〜T027の合成受入と、既存rawがあれば任意の読取inventory結果、なければ未測定理由を保存し、specs/179-jrdb-feature-cycle/inventory.md の到達状態を更新する。原本なしでもコード受入でき、未取得群の実充足を完了扱いしない（depends: T027）。

**Checkpoint**: US1のコードはここで受入可能。会員追加取得・旧process停止/本番反映はT077〜T079の別作業。

## Phase 4: US2 — 調教・管理状態・馬具を時点つきの特徴量にする（P1）

**Goal**: 追加5群を同じ原情報・同じ時点から再現し、朝freezeと全頭入力を作る。
**Independent Test**: 合成履歴で09:00前後・未来/同日/訂正・履歴切詰めを変え、当時使用不能な値が過去特徴へ入らず、欠測馬が母集団に残る。

### Tests

- [X] T029 [P] [US2] training/tests/unit/test_jrdb_cycle179_availability.py に4証拠階級、観測/公表/処理完了、仮定配信のproxy表記、09:00遅着、再取得時刻の格上げ禁止、翌木正式情報の先読み拒否を試験化する。
- [X] T030 [P] [US2] training/tests/unit/test_jrdb_cycle179_binding.py に選択KYI完全キー、正規馬ID、重複/異版/名前/馬番単独拒否、全頭left join、code/unit semantic gateと欠測理由の試験を作る。
- [X] T031 [P] [US2] training/tests/unit/test_jrdb_cycle179_training_features.py にT1構造化列・時計初回不許可とT2原指数/一週前未導入/00の式・単位・自己比較の未来不変を試験化する。
- [X] T032 [P] [US2] training/tests/unit/test_jrdb_cycle179_management_features.py にM1日数/休養、M2施設/輸送/過去365日、E1明示初装着/再装着・空欄UNKNOWNの式とtrain-only施設辞書の試験を作る。

### Implementation

- [X] T033 [US2] training/src/horseracing_training/jrdb_feature_cycle179/availability.py にモード別の版選択・全依存利用時刻・strict-before日付・仮定配信/UNKNOWN規則を実装する（depends: T029, T006, T018）。
- [X] T034 [US2] training/src/horseracing_training/jrdb_feature_cycle179/datasets.py にKYI経由正規IDの一意結合とsemantic gateを実装し、不明単位/コードをNaN＋reasonにして欠測馬を残す（depends: T030, T033）。
- [X] T035 [US2] training/src/horseracing_training/jrdb_feature_cycle179/features.py にT1の12列を実装し、調教日・回数・F・相手年齢/コードを扱い、秒化・区間差・加速・時計自己差・CHA指数は初回入力から拒否する（depends: T031, T034）。
- [X] T036 [US2] training/src/horseracing_training/jrdb_feature_cycle179/features.py にT2の原指数4列・コース使用7列・カテゴリ6列を追加し、供給者評価と実測、未導入と0を分ける（depends: T035）。
- [X] T037 [US2] training/src/horseracing_training/jrdb_feature_cycle179/features.py にM1の5数値・休養理由、stable_days範囲とprovided_stable_daysの別定義、rest56交互作用を追加する（depends: T032, T036）。
- [X] T038 [US2] training/src/horseracing_training/jrdb_feature_cycle179/features.py にM2の2カテゴリ・3変更列、NFKC/空白のみの施設正規化とfold train頻度50の辞書を追加し、ランク・施設勝率を入れない（depends: T037）。
- [X] T039 [US2] training/src/horseracing_training/jrdb_feature_cycle179/features.py にE1のKYI限定3列を追加し、空欄を非装着/健康と推測せず、SKB詳細を後から同レシピへ足さない（depends: T038）。
- [X] T040 [US2] training/src/horseracing_training/jrdb_feature_cycle179/availability.py と training/src/horseracing_training/jrdb_feature_cycle179/features.py に追加群だけのMorningFreeze生成/読込・semantic SHA・遅起動/遅着理由を実装し、当時09:00までに読取処理済みの観測だけを保存する（depends: T039, T008）。
- [X] T041 [US2] training/tests/unit/test_jrdb_cycle179_features.py に5群のfuture/same-day invariance・history-truncate parity・前走SKB遅着拒否・学習/推論同一定義・後日補完なしを統合検証する（depends: T040）。
- [X] T042 [US2] artifacts/jrdb-feature-cycle179/acceptance/us2.json にUS2の合成受入と固定feature order/schema SHAを保存し、全頭キーと既存非市場特徴を朝固定し直していないことを確認する（depends: T041）。

**Checkpoint**: 実CYB/CHA未取得でもコード受入できる。実データの単位・code・coverage・DATA_READY判定はT079〜T080で別に行う。

## Phase 5: US3 — 同条件で追加効果を測り次の仮説へつなぐ（P2）

**Goal**: 登録→screen→最大2群confirm→探索union→独立検算を、同条件・予算内で再現する。
**Independent Test**: 小規模fixtureとfake trainerで進級/停止/予算/再開を検証し、少数の実booster smokeで保存再予測が一致する。実データの改善は完了条件にしない。

### Tests

- [X] T043 [P] [US3] training/tests/integration/test_jrdb_cycle179_export_readonly.py に日付/列/race限定のread-only repeatable snapshot、既存データ不変、ラベル隔離、欠測全頭保持、完全結果/1着同着のfunnel試験を作る。
- [X] T044 [P] [US3] training/tests/unit/test_jrdb_cycle179_runner.py にtrain-onlyカテゴリ、前年末境界、同じ3/15seed、cache完全一致/差分拒否、552fit/564試行/12worker時間/16GiB、途中失敗/resumeの試験を作る。
- [X] T045 [P] [US3] training/tests/unit/test_jrdb_cycle179_selection.py にREADY/A/共通年・最低年数/150日/5万学習頭、E1の99%/年200件、5群選抜/同点順・99%CI/20,000同期反復・union探索専用・0投資区間の試験を作る。

### Implementation

- [X] T046 [US3] training/src/horseracing_training/jrdb_feature_cycle179/datasets.py に保存v5 rowsまたは限定read-only snapshotから基準77列・履歴・隔離ラベル・公式払戻参照を作るexportを実装する。contracts/cli.md のexportコマンド用にsnapshot manifestとParquetを出力し、mutable値と歴史版を当時再現と称さない（depends: T043, T034）。
- [X] T047 [US3] training/src/horseracing_training/jrdb_feature_cycle179/datasets.py に成績前のDATA_READY/NOT_READY、導入前NA、train2007維持、共通評価max(2019,A+2)〜2026-11-08、既読台帳とfold row SHAを固定する処理を実装する。共通期間不足はINCOMPARABLEとする（depends: T045, T046）。
- [X] T048 [US3] training/src/horseracing_training/jrdb_feature_cycle179/model.py にV5保存予測の参照再現、B179のtrain-only設計行列、exact-year候補manifest/loader、固定binary300roundを実装し、legacy CLI全df factorizeを流用しない（depends: T044, T047）。
- [X] T049 [US3] training/src/horseracing_training/jrdb_feature_cycle179/registration.py に5群/列/seed/params/証拠モード/統計/経済/共通fold/既読/予算のfreezeとstage進行条件を実装し、登録前のscore読取と学習を拒否する（depends: T010, T047, T048）。
- [X] T050 [US3] training/src/horseracing_training/jrdb_feature_cycle179/runner.py に共通F年・seed1〜3のB179＋READY群screenと、通過最大2群のseed1〜15confirmのjob計画・予測保存を実装する（depends: T049）。
- [X] T051 [US3] training/src/horseracing_training/jrdb_feature_cycle179/metrics.py に単体5仮説固定のBonferroni99%CI・開催日paired ratio bootstrap20,000/seed20261110・年別/固定部分群・市場基準を追加する。raw/NLL/seed母数を混同しない（depends: T012, T045, T050）。
- [X] T052 [US3] training/src/horseracing_training/jrdb_feature_cycle179/runner.py にscreenの点条件と固定同点順、confirmの支持条件、選抜2群のunion最大1・単体除去比較を実装し、unionをEXPLORATORY_ONLYで報告する（depends: T051）。
- [X] T053 [US3] training/src/horseracing_training/jrdb_feature_cycle179/runner.py に完全一致cache/seed1〜3再利用、append-only失敗/attempt、resource計上、crash再開とBUDGET_EXHAUSTED部分停止を実装する（depends: T052, T008）。
- [X] T054 [US3] training/src/horseracing_training/jrdb_feature_cycle179/cli.py にexport/prepare/register/run/score/verifyを結線し、export→snapshot manifest→prepare --base-rowsを再現可能にする。実用V5差とB179への純増分、証拠別品質/公式精算/proxy/不足を別結果として出力する（depends: T025, T047, T053, T014）。
- [X] T055 [US3] training/tests/unit/test_jrdb_cycle179_cli.py にstage飛越し拒否、登録改変・欠落・曖昧設定・reuse差分拒否、全群停止/候補なし/INCOMPARABLEのexitとreasonを検証する（depends: T054）。
- [X] T056 [US3] training/tests/integration/test_jrdb_cycle179_roundtrip.py で合成資料のscreen→confirm→union/STOPを通し、実booster smoke最大12fit以内で予測/モデルroundtrip・再開同値・会計再現を検証する（depends: T055）。
- [X] T057 [US3] artifacts/jrdb-feature-cycle179/acceptance/us3.json にUS3コードの受入・fit式69Fと全費用/未測定を保存し、研究実行と区別する（depends: T056）。

**Checkpoint**: 実成績が良いことを条件にせず、正常継続/停止/不足/失敗を検算できる。実学習はT081〜T082のみ。

## Phase 6: US4 — 精度改善と実開催の有効性を別々に確かめる（P2）

**Goal**: 朝追加freezeと既存単一quoteでV5/B179/候補の3予測を保存し、正式表示変更をせず精算とhandoffを作る。
**Independent Test**: 架空の12開催日とquoteを使い、朝freeze・再現・期限・field・収益・不足を待機なしで検証する。実候補の通過に依存しない。

### Tests

- [X] T058 [P] [US4] live/tests/unit/test_jrdb_shadow179_morning.py に09:00 cutoff、遅着/遅起動、seal時刻と当時処理完了の分離、後日歴史補完拒否、既存朝features契約不一致の試験を作る。
- [X] T059 [P] [US4] live/tests/unit/test_jrdb_shadow179_unit.py に単一quote、V5再現差≤1e−12、B179基準契約、3予測、quote後30秒以内かつ発走前、field変更/NO_MODEL、候補なし・12予定開催日の固定/欠測日の計上を試験化する。
- [X] T060 [P] [US4] live/tests/integration/test_jrdb_shadow179_readonly.py に隔離DBのread-only role、既存DecisionQuote不変、network0、poll重複・欠落、朝入力保存失敗、公式払戻未発表/同着を検証する。

### Implementation

- [X] T061 [US4] live/src/horseracing_live/jrdb_feature_shadow179.py にMorningFreezeと既存174 DayFeaturesを読込むadapterを実装し、baseline_feature_contract SHA/全頭キーを検査する（depends: T040, T048, T058）。
- [X] T062 [US4] live/src/horseracing_live/jrdb_feature_shadow179.py に対象日/race限定read-only quote observerを実装し、既存captureへ計算/追加要求を入れず、環境変数名だけでDB接続を参照する（depends: T060, T061）。
- [X] T063 [US4] live/src/horseracing_live/jrdb_feature_shadow179.py に既存V5保存予測再現gateと同じquoteでのB179/候補推論を実装し、候補−B179の純増分と候補−V5の実用差を分離する（depends: T048, T059, T062）。
- [X] T064 [US4] live/src/horseracing_live/jrdb_feature_shadow179.py にcomputed_at/発走時刻/30秒期限、field一致、追加欠測NA、unique(candidate,date,race)のsidecar保存と拒否reasonを実装する（depends: T063, T008）。
- [X] T065 [US4] training/src/horseracing_training/jrdb_feature_cycle179/registration.py の台帳基盤と同packageのcli.py、live/src/horseracing_live/jrdb_feature_shadow179.py で単体の全支持条件→NLL最小、単体なし時のunion点ガード、候補最大1/NO_SHADOW_CANDIDATE、開始前に予定12開催日を固定するhorizonを実装する。途中成績による交換・延長を拒否する（depends: T049, T052, T059）。
- [X] T066 [US4] live/src/horseracing_live/jrdb_feature_shadow179.py と training/src/horseracing_training/jrdb_feature_cycle179/ledger.py に別精算artifactを作るsettleを実装し、当時選択・公式払戻・0購入日・INSUFFICIENTを保存する（depends: T064, T065, T014）。
- [X] T067 [US4] live/src/horseracing_live/jrdb_feature_shadow179.py にhandoffを実装し、候補/朝入力/quote/モデル/検算/会計/175非互換を列挙する。formal_display_eligibility=falseを固定し既存候補登録・閾値・表示へ書かない（depends: T066）。
- [X] T068 [US4] training/src/horseracing_training/jrdb_feature_cycle179/cli.py にfreeze-morning/shadow-watch/settle/handoffを遅延importで結線し、手動起動・停止・exit/reasonを揃える（depends: T054, T067）。
- [X] T069 [US4] live/tests/integration/test_jrdb_shadow179_offline.py で架空候補と12日分の圧縮時刻を使い、freeze→observer→3予測→精算→handoffを検算する。実日数待機や実US3候補を前提にしない（depends: T068）。
- [X] T070 [US4] artifacts/jrdb-feature-cycle179/acceptance/us4.json と specs/179-jrdb-feature-cycle/quickstart.md にUS4の合成受入・当日起動/遅着/停止/不足手順を記録する（depends: T069）。

## Phase 7: Polish & Cross-Cutting Concerns

### 7A. コード全体の受入（実データ運用を待たず完了できる）

- [X] T071 独立担当が新runner/scoreの主実装を呼ばず時点選択・全頭キー・特徴式・選抜・bootstrap・会計・保存再予測を別計算で検算し、artifacts/jrdb-feature-cycle179/acceptance/independent.json に差分とSHAを残す（depends: T028, T042, T057, T070）。
- [X] T072 scrape/tests/unit/test_jrdb_leak_guard.py、scrape/tests/unit/test_jrdb_fetch.py、training/tests/unit/test_market_ev.py、live/tests/unit/test_near_post_unit.py、live/tests/unit/test_near_post_score_unit.py と179の試験を実行し、全fake clientがtemp gateを使用して本番controlへ接触しないことと、共通gate変更以外の業務経路が不変であることを記録する（depends: T071）。
- [X] T073 合成の約100万行でinventory120秒/dataset10分の目標とRSS16GiB制約を測り、artifacts/jrdb-feature-cycle179/acceptance/performance.json に実測を保存する。超過はstream/partition改善で直し、母集団削除で満たさない（depends: T072）。
- [X] T074 specs/179-jrdb-feature-cycle/quickstart.md と specs/179-jrdb-feature-cycle/traceability.md を実在CLI/試験pathへ合わせ、全FR/SCの実装/検証/運用タスク対応と残るdata gateを記載する（depends: T073）。
- [X] T075 specs/179-jrdb-feature-cycle/implementation-report.md にT001〜T074の受入と独立レビュー採否、旧artifact/業務DB/表示不変を記録し、コード完了とT077以降の運用未完了を別状態にする（depends: T074）。
- [X] T076 specs/179-jrdb-feature-cycle/checklists/implementation.md に変更範囲、import境界、secret/raw非公開、path/SHA、diff/format、rollback手順を確認し、コード完了の最終チェックを残す（depends: T075）。

### 7B. 条件つき実データ・研究運用（コード受入後、後日に残せる）

ここは生成時点では未実行。各実行前に記載条件を満たす。外部条件待ちのtaskは未完了のままとし、独立してできるコード作業を停止させない。条件不成立を単にチェック済みとせず、以下で明示した正常分岐だけを理由・証拠つきで完了とする。

- [X] T077 開催終了後に既存JRDB取得processを全停止し、scrape/src/horseracing_scrape/jrdb/fetch.py と scrape/src/horseracing_scrape/jrdb/request_gate.py をownerへ反映・全client再起動する。共通control identityと旧gateなしprocess不在を確認し、artifacts/jrdb-feature-cycle179/operations/rollout.json に検証・rollback情報を保存する（depends: T076）。
- [X] T078 取得種別/年度/要求上限をartifacts/jrdb-feature-cycle179/operations/capture-plan.json に凍結しdry-run要求0を確認してから、policy/blackout/共有gate下で必要原本だけcaptureする。既存KYIは再取得せず参照し、未提供/404は支持のないURL試行に置換しない（depends: T077）。
- [X] T079 原本をdecodeして意味・code・単位・時点・完全キーと年別coverageを監査し、artifacts/jrdb-feature-cycle179/operations/data-readiness.json と specs/179-jrdb-feature-cycle/inventory.md に5群のREADY/不足理由を残す。未取得を充足・時点証明済みと扱わない（depends: T078）。
- [X] T080 exportコマンドのread-only snapshot manifest、または由来とSHAが固定された既存rowsをprepare --base-rowsへ渡して共通dataset/既読台帳を作り、artifacts/jrdb-feature-cycle179/batches/<batch_id>/registration.json に2026-11-08上限・fold・schema・予算を成績前に固定する。READY0/共通期間不足ならDATA_NOT_READY/INCOMPARABLEの停止証拠を保存し、実学習を行わない（depends: T079）。
- [X] T081 登録成立時だけscreenを実行・採点し、artifacts/jrdb-feature-cycle179/batches/<batch_id>/reports/screen.json に全5群の状態、同3seed対照、進級最大2群、費用/停止を保存する。T080の正当な停止時はその証拠に結ぶNOT_RUN分岐とし、実学習完了と称さない（depends: T080）。
- [X] T082 通過群のみconfirmと必要なunion1候補を実行し、artifacts/jrdb-feature-cycle179/batches/<batch_id>/reports/confirm.json に99%CI/探索限定/全費用と独立検算を保存する。候補0・予算停止・上流不足は各理由を保持し、登録のない追加fitをしない（depends: T081）。
- [ ] T083 有効な候補がある場合だけ将来の予定12開催日を開始前登録し、朝09:00追加freeze・当時の単一quote・3予測・精算を収集してartifacts/jrdb-feature-cycle179/shadow/<candidate_id>/horizon.json に全予定日と欠測を残す。12日終端までは未完了。候補なしなら検算済みNO_SHADOW_CANDIDATE/NOT_RUNの分岐を記録し、存在しない前向き成績を作らない（depends: T082）。
- [ ] T084 specs/179-jrdb-feature-cycle/result-review.md と artifacts/jrdb-feature-cycle179/operations/handoff.json に精度・校正・経済・proxy限界・前向き不足・175非互換を別々に報告する。未完了の12日運用を完了扱いせず、改善0/不足の正常終端も明示し、表示/既存判断記録を変更しない（depends: T083）。

## Dependencies & Execution Order

### 2026-11-15 前向き入力の準備追加

利用者の残入力・接続問題の解消指示に基づく。詳細は[forward-readiness-plan.md](forward-readiness-plan.md)。元T081/T082の学習結果は不変。下記の準備をT083の実観測開始前に完了させる。

- [x] T085 公式定義CAS・review・当日daily receipt・選択KYI対応と09:00処理/封印を検証するT2 proof resolverと拒否試験を追加する。過去archiveはPITへ格上げしない。
- [x] T086 既存公式aliasの全条件を満たす研究用ID bridgeと実データ検証receiptを作る。DB rekey・prefix推測置換・field縮小なし。
- [x] T087 学習source/modelとforward source/runtimeを別に固定するoperational registrationを作り、77基準入力と保存モデルの互換証拠を保存する。元登録やsource gateを緩めない。
- [x] T088 新observerの必要列限定SELECT・read-only profileを作成し、既存role/ACL/業務データ不変とowner fallbackなしを実接続で検証する。
- [x] T089 当日原版・morning・元DecisionQuoteを結ぶ手動qualification harnessを作り、全field・V5 parity・同一価格・実時刻gateを検証する。まだない実入力は待機理由として保存する。
- [x] T090 独立review・適切な試験・実データ照合を完了し、解消済み事項と真正の将来観測待ちを区別して運用手順を更新する。

2026-11-15受入: [forward-readiness.md](forward-readiness.md)。有効runtime-v2 `6200bdb4ed327f3df36408e0ad2dad349ad7c7f6e9af109fad0d2898696752f5`、121 tests/ruff/独立監査PASS。準備と手動登録・観測入口まで完了。T083の実12日運用とT084の最終評価は未完了のまま。

### 本番採用の追加指示（2026-11-15）

利用者の「本番採用したい」に基づく別の例外採用。[計画](../../docs/plan/jrdb179-production-adoption-20261115.md)・[結果](../../docs/research/jrdb179-production-adoption-20261115.md)。元の支持なし・12日/300点/175互換不足を保持し、T083/T084は未完了のまま。

- [x] T091 利用者判断の例外採用・未達条件・実版V5 fallbackを別activationへ記録し、元研究登録・モデル・判定を保存する。
- [x] T092 研究用11/8上限が将来推論も拒否する問題を、元sourceを変更せずnative adapterと明示的な2026将来推論契約で解消し、実保存モデルで検証する。
- [x] T093 V5通常更新の同じframeと真正sealを使う別version publisher、全頭/価格/run/ID/時刻の拒否、現在V5 bindingに結ぶreceiptを追加する。
- [x] T094 API race/dayと画面へ優先対象・実効モデル・V5継続を表示し、179へV5用mix/head/過去統計を流用しない。
- [x] T095 独立監査・実環境smoke・適切な試験後にactivationと実プロセスへ反映し、実34レースのV5継続、966保存行の不変、無効化→V5完全一致→再有効化を確認する。

受入: runtime-v3 `6aff2b7fe93c420e061da66f71fe19ea385112772689fc24efef4864277657b1`、activation `3556de21292fd5604d51755a65dec252c1e837ad91113a1692fa2a295336df85`。本日の真正sealなし、179実適用0・V5継続34。新fit/実JRDB要求0。

### コードと運用の依存

    Setup T001..004
      → Foundation T005..014
      → US1-code T015..028 → US2-code T029..042 → US3-code T043..057
                                                    ↓
                                      US4-code T058..070（合成候補で受入）
      → Cross-cutting code acceptance T071..076
      → Runtime T077 → T078 → T079 → T080 → T081 → T082 → T083 → T084

この図は統合の順序。テスト作成等は下の前提に従って先行できる。依存は上流のコード契約であり、実データのREADYや実US3候補通過ではない。

| 作業 | 必要な契約/前提 | 待たないもの |
|---|---|---|
| US1-code | Foundation、公開仕様、fake client | 本番反映・会員追加取得 |
| US2-code | Foundation、US1の観測schemaとdecoder | 実CYB/CHA/SKB、実READY判定 |
| US3-code | Foundationの指標/会計、US2の基準/追加feature契約 | 実学習での改善 |
| US4-code | freeze/schema/loader契約、fake候補/quote | 実screen通過、将来の開催 |
| Runtime | 全コード受入、policy/時刻/登録/データ/候補の条件 | 条件を捏造して進まない |

タスク内のdependsは追加の局所依存。T035〜T039、T050〜T053、T061〜T068は同じ実装ファイルを共有するので直列。実装後の修正で新たな共有境界が生じた場合は、その時点で同一ファイルの並走を止める。

### Parallel opportunities / story別の例

- **Foundation**: T005/T007/T009/T011/T013はfixture完成後、別の試験ファイルで並走できる。対応する実装は試験作成後に行う。
- **US1**: T015のcatalog試験、T016のgate試験、T017のdecode試験を並走できる。gateとdecoderの実装を別担当へ分けても、同じfetch.pyの編集やネット実行を重ねない。
- **US2**: T029の時点試験、T030の結合試験、T031の調教試験、T032の管理/馬具試験を並走できる。features.pyへの5群追加は順に行う。
- **US3**: T043のread-only試験、T044のrunner試験、T045の選抜/統計試験を並走できる。実fitは全担当合計max2、独立検算は保存予測を使い不要な再学習をしない。
- **US4**: T058の朝freeze試験、T059の期限/再現試験、T060のread-only試験を並走できる。既存captureのdeadlineへ候補計算を差し込まない。
- **Code/Runtime**: T077以降は取得・登録・採点の状態に依存するため、順序を固定する。将来12開催日を待つ間は運用taskだけを未完了とし、コード完了と混同しない。

## Implementation Strategy

### MVP

T001〜T028（Setup+Foundation+US1）で、項目台帳・版つき原本・未取得/修正/時点の区別をネットなしでデモできる。これが最小の独立価値。必要原本の実取得はT077以降で行う。

### Incremental delivery

1. US1を合成資料と既存raw参照で受入し、何が不足かを可視化。
2. US2で5群の純関数とfreezeを受入し、未来/欠測/誤結合を防ぐ。
3. US3で固定予算内の反復・進級・棄却・再現を受入。
4. US4で既存記録を変えず並走・精算・handoffを受入。
5. 全コード検証後に実取得とmetadata監査を行い、同条件の歴史研究へ進む。
6. 候補固定後の前向き確認は独立した運用成果として残す。候補0、共通期間不足、前向き証拠不足も理由を保存し、改善や本採用を約束しない。

## 要件の主要対応

| 要件 | タスク |
|---|---|
| FR-001〜004 / SC-001〜002 | T015、T018、T024〜T028、T047、T079 |
| FR-005〜007 | T005〜T010、T017、T021〜T023、T029、T033 |
| FR-008〜010 / SC-003 | T029〜T034、T040〜T042、T058〜T064 |
| FR-011〜013 | T018、T022、T026、T031〜T041 |
| FR-014〜015 / SC-005 | T043〜T049、T054〜T057、T063、T080 |
| FR-016〜018 / SC-004 | T044〜T045、T047、T050〜T056、T081〜T082 |
| FR-019〜020 | T007〜T010、T044、T049、T053、T056、T071 |
| FR-021〜024 | T011〜T012、T045、T051〜T052、T057、T082 |
| FR-025 | T013〜T014、T051、T054、T066、T082〜T084 |
| FR-026〜028 / SC-006〜007 | T047、T059〜T070、T075〜T076、T080〜T084 |

独立レビューの採否・件数・format検証は [tasks-review.md](tasks-review.md) を参照。speckit-tasks前後の必須hookは未登録。タスク生成は実装・取得・学習・前向き運用の実行ではない。

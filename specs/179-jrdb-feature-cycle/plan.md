# Implementation Plan: JRDB特徴量追加と学習・検証サイクル

**2026-11-15の追加指示**: 利用者の「本番採用したい」に基づく[別の本番採用計画](../../docs/plan/jrdb179-production-adoption-20261115.md)と[反映結果](../../docs/research/jrdb179-production-adoption-20261115.md)を追加した。以下の元研究契約・統計判定は保持する。真正入力が成立したレースだけ179を優先し、不足時は実version V5を継続する例外採用で、12日検証を合格扱いにはしない。

**Branch**: main（ブランチ切替なし） | **Date**: 2026-11-10 | **Spec**: [spec.md](spec.md)

**Input**: specs/179-jrdb-feature-cycle/spec.md。今回は計画と契約までを作成し、取込・学習・収集起動・表示切替は実行しない。

## Summary

既存のJRDB業務取込を広げず、研究専用のcollector/decoder、版つきartifact、5群の特徴builder、登録型学習runner、shadow observerを追加する。初回は市場連動v5に対する研究対照B179を作り、T1本追切・T2中間調教・M1入厩休養・M2放牧輸送・E1ブリンカーの増分を比較する。

学習は共通3seedの一次比較→最大2群を15seed→和集合最大1候補（探索のみ）。単体5仮説を固定して99%CIで確認する。既存DecisionQuoteの単一価格と朝の既存特徴を使い、追加群だけ朝09:00に固定して候補を並走させる。業務DB・既存判断記録・表示を変更しない。全JRDB clientの要求間隔は小さな共有gate変更で保証する。

## Technical Context

**Language/Version**: Python3.12.13、既存live/.venv（scrape/training/liveの依存を共有）。

**Primary Dependencies**: 既存pandas3.0.3、numpy2.5.0、LightGBM4.6.0、pyarrow24.0.0、httpx0.28.1、SQLAlchemy2.0.51、pytest、stdlibのdataclasses/hashlib/zoneinfo/fcntl。runtime/native/lock SHAを実験登録に保存する。新規サービス・主要依存追加なし。

**Storage**: artifacts/jrdb-feature-cycle179/のCAS原本・Parquet・immutable JSON manifest・追記event。既存原本は読取参照。DBはsnapshot export、既存quote、公式払戻の限定read-only SELECTだけ。新表/migrationなし。共有HTTP controlはcanonical ownerのartifacts/jrdb/control/。

**Testing**: pytest（合成固定長行、fake HTTP、tmp gate、Testcontainersでread-only検査）。未来/同日改変不変、遅着/訂正版拒否、全頭キー、train-only辞書、保存モデル再予測、bootstrap/会計独立検算、既存leak-guard回帰。

**Target Platform**: ローカルmacOS、24GiB級、max2 heavy worker各1thread、network同時1。所有rootはGit common dirから特定しworktree単位でcontrol/artifactを分裂させない。

**Project Type**: 既存monorepoの研究CLIと純関数パッケージ。UI/API/OpenAPI変更なし。手動開始バッチのみ。

**Performance Goals**: 約100万KYI行のinventoryを120秒、dataset整備を10分を目標にし、メモリ16GiB以下。実機smokeで測定し超過時はpartition/streamingを改善する。学習成功を速度や改善率で約束せず、上限超過は安全に部分停止する。

**Constraints**: 2007年以降、現行77列と新5群のみ。総合指数/市場予想/新主勝率head/新校正を追加しない。会員実値・認証・URLはrepo/標準ログへ出さない。CHA時計は単位未立証のため初回入力から除外。共通コードの反映は開催終了後、古い取得process停止/再起動の下で行う。

**Scale/Scope**: 約97万KYI行、評価2019〜2026の最大8年（実範囲は成績前のdata gateで確定）。最大5単体＋和集合1、69F≤552fit＋smoke最大12、全開始試行≤564、総worker時間12h。次年モデル作成・表示昇格・定期運用は別登録/別作業。

## Constitution Check

初期確認と設計後確認はいずれも以下の条件でPASS。研究結果の改善を先取りした判定ではない。

- [x] **I. データ契約 — PASS**: raceId12桁、2007年以降。JRDB馬IDは既存決定論、人物は承認済み写像を継承。race/馬番→選択KYI→horse_idで結合し推測しない。
- [x] **II. リーク防止 — PASS**: 原列のsource/時点/欠損をcatalogに固定。当時版と修正版を分離、全依存のavailable_atを検査。同日/未来不変を試験。市場は既存市場連動モデル経路だけ、主勝率へ逆流しない。
- [x] **III. 評価先行 — PASS**: 合成資料で評価ハーネスを先に実装し、同条件対照・年次walk-forward・市場基準・raw校正を確認。歴史proxyから採用判定しない。
- [x] **IV. 確率整合性 — PASS**: 研究対象は別経路のraw市場連動確率。既存3確率経路を変更しない。rawは0..1、NLL用正規化sum1誤差≤1e−12、取消除外、Unknownと0を区別する。raw診断を製品の主1着率へ代入しない。
- [x] **V. 再現性・監査 — PASS**: code/data/runtime/schema/model/quote SHA、費用と全失敗を保存。既存オッズ履歴を新設せず判断の単一価格を参照。研究用朝特徴/候補記録は既存recordを書き換えない。
- [x] **VI. feature分割 — PASS**: DB契約は研究artifactとread-only参照、API/UIなし。物理schema変更なし。実装前にCLI/特徴/評価契約を作る。
- [x] **独立意見 — PASS**: 2担当が取込・統計・shadowを独立調査。代案・不採用理由は [research.md](research.md)、レビュー採否は [plan-review.md](plan-review.md) に保存する。

## Project Structure

### Documentation

    specs/179-jrdb-feature-cycle/
      spec.md / inventory.md / inventory-evidence.json
      unused-layout-fields.md / review.md / checklists/requirements.md
      plan.md / research.md / data-model.md / quickstart.md
      contracts/cli.md / contracts/features.md / contracts/evaluation.md
      plan-review.md / traceability.md
      tasks.md / tasks-review.md  # 2026-11-11のspeckit-tasksで作成

### Source Code（以下は実装予定）

    scrape/src/horseracing_scrape/jrdb/
      request_gate.py                         # 共有HTTP gate（新規）
      fetch.py                                # 全HEAD/GETへのgate結線（既存変更）
      research179/
        catalog.py / layouts.py / decode.py
        collector.py / receipts.py

    training/src/horseracing_training/jrdb_feature_cycle179/
      records.py / store.py / availability.py
      features.py / datasets.py / registration.py
      model.py / runner.py / metrics.py / ledger.py
      cli.py

    live/src/horseracing_live/jrdb_feature_shadow179.py
    scripts/jrdb_feature_cycle_179.py             # lazy importする薄い入口

    scrape/tests/unit/test_jrdb_request_gate.py
    scrape/tests/unit/test_jrdb_research179_*.py
    training/tests/unit/test_jrdb_cycle179_*.py
    live/tests/unit/test_jrdb_shadow179_*.py
    live/tests/integration/test_jrdb_shadow179_readonly.py

**Structure Decision**: 取得はscrape、データ/純特徴/学習はtraining、既存判断記録との接続はliveに分担する。新packageは明示CLIからだけimportし、既存registry/models/API/workerへ登録しない。features packageからscrapeをimportしない。試験の具体filenameはtasksで確定する。

## Design

### 1. 原本→版つき観測

collectorは既存JrdbFetcher/URL生成/archive展開を使うが、既存ingest_archive_bytesを呼ばない。後者は未登録3種の研究取込に対応できないため。CASにarchiveとmemberを保存し、要求receiptとmember対応を保持する。研究decoderは許可列と公開仕様の行長・型・コード・missingを検証する。CYB96/CHA64/SKB304、KYI1024は改行込み。業務skipと漏洩防止はそのまま。

収集は事前にmetadata-onlyの取得計画を凍結する。既存原本を優先し、年間packの存在を確認できる種別はpackを使い、未対応を推測URL連打で補わない。404/未提供も記録し、無制限retryしない。認証/間隔/blackoutを全要求で検査する。

### 2. 時点・特徴・基準の再現

追加群は朝09:00までに処理済みの選択版だけをfreeze。訂正が後に来ても過去freezeを変更しない。historical_revisedでは仮定公表時刻による探索に限定し、point_in_timeやshadowと混ぜない。

v5の保存row/modelで再現を先に確認する。B179は同じ77列の意味と学習設定を保ち、train-only辞書と179時点契約を使う。古年の未提供追加値はNAで、基準履歴は2007年から保持する。基準を変更した差と新群の差を別表にする。

CHA時計の秒・加速・自己時計差は初回なし。T1は検証できる構造化列、T2は供給者指数を区別し、M1/M2は既存日数等への増分、E1はKYIブリンカーのみ。全列・式・欠損・readinessは [features契約](contracts/features.md)。

### 3. データ監査→登録→評価

1. catalogue/coverage/版/意味/当時性を監査する。scoreを見ずDATA_READYと共通期間を固定。
2. source/code/runtime/row keys/schema/費用/選抜をregistrationへ凍結。新ラベルは特徴と分離し、freeze前に成績を計算しない。
3. synthetic score/会計を先に検算し、screen実行・採点・最大2群選抜。
4. seed4..15を追加してfull。cache条件が一致する場合だけ1..3を再利用。
5. 選抜2群のunion1つまで探索し、単体除去との増分を報告。単体5仮説99%CIをunionへ流用しない。
6. 独立監査を通したcandidateを最大1つfreezeし、12開催日の前向きhorizonへ。全群不成立も有効な完了。

詳細なラベル・raw/NLL・ECE・予算・経済・判定は [evaluation契約](contracts/evaluation.md)。

### 4. Shadowと175への受渡し

既存174の朝featuresとDecisionQuoteを読取監視し、同じ価格・fieldへ追加freezeを結ぶ。既存captureに候補計算を追加せず、quoteの再取得も行わない。v5の保存予測再現gateを通し、B179と追加候補を同じbaseline feature contractで推論する。computed_atはquote後30秒以内かつ発走前。

179独自manifest/sidecarが必要で、既存175のensemble_dir登録だけでは追加列を読めない。handoffに互換差分と証拠を含めるがformal_display_eligibility=false。正式採点対応と表示切替は本計画に含めない。既存の最低300点+ROI差区間条件を緩めない。

## Implementation Sequence

| 段階 | 実装するもの | 完了条件 |
|---|---|---|
| P0 | synthetic評価ハーネス、登録/schema validator、artifact store | 数式・会計・拒否条件とcreate-once/resumeが固定資料で一致 |
| P1 | 共有gateとcollector、研究decoder/catalog | 全legacy/research要求が同じgate、許可列/版/原本対応を再現、業務guard緑 |
| P2 | availability、完全キー、5群builder、朝freeze | future/same-day/truncate/遅着不変、missing/全頭保持、学習/推論parity |
| P3 | snapshot export、coverage/data readiness、registration | 対照再現、DATA_READY/共通年/既読/予算をscore前に固定 |
| P4 | screen/full/union runner、score、独立監査 | 上限内の全予測/判定/失敗/費用を再計算可能 |
| P5 | read-only shadow、精算、handoff | 当時追加入力と同一quoteの記録、12開催日horizon、正式表示非互換を明示 |

依存はP0→P1/P2→P3→P4→P5。decoderのfixture作業はcollectorと独立に進められる。大量取得/学習はテストと登録完了後に手動開始する。

## Validation and Rollout

- unit: 固定長・許可列・単位・コード・時点・結合・辞書・cache・予算・統計・会計。
- integration: subprocess競合するfake clientのgate、owner/worktree同一性、read-only role、quote/朝snapshotのparity、保存モデル再予測。
- regression: 178 leak-guard/版とfetch policy、既存174/175、market_evの基準parity。既存の成功済み大規模研究を理由なく再学習しない。
- rollout: 新package追加は既存import経路に載せない。fetch.py共通変更だけは開催終了後、既存JRDB取得processをすべて止め、gate state/ownerを確認して反映・再起動する。旧processが残ればnetwork phaseは開始不可。
- rollback: 研究CLI停止でshadow/学習への影響を閉じる。共有gateは安全機能として残す。戻す必要があるときも全collector停止後に反映し、新旧clientを混在させない。原本・receipt・失敗・旧モデルは削除しない。
- 今回の成果物検証は文書間整合・リンク・要件追跡・独立レビュー。予定コマンド・テスト・実学習はこのplanning turnでは実行しない。

## Risks and Resolved Boundaries

- 過去版の当時性を証明できない: historical proxyと明記し、採用の根拠へ格上げしない。
- 調教未取得/単位不明: 取得・semantic gateと固定縮小schemaで扱い、値を推測しない。
- data gateによる不足: 新群を追加せず停止理由を出す。共通期間不成立はINCOMPARABLE。
- v5との差に辞書/時点修正が混ざる: B179とv5を別比較し、shadowも純増分と実用差を分離する。
- 選択後のunion: 探索のみ。新たな独立確認まで改善確定としない。
- 175の追加列非対応: sidecarを正式互換と扱わず、handoffの契約差分として残す。

## Complexity Tracking

憲法違反なし。新DB・サービス・API・本番学習loaderの拡張を避ける。唯一の既存共通変更は全要求の直列化に必要なJrdbFetcher gate。プロセス内の制御だけでは成立しないため、独立レビューで共有file gateを採用した。

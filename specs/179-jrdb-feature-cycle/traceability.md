# 179 要件と計画・検証の対応

| spec要件 | 設計 | 検証/成果物 |
|---|---|---|
| FR-001〜004 | catalog、inventory、保存/使用/時点の別状態 | 全154既存宣言+追加公開項目、年代/証拠別funnel |
| FR-005〜007 | CAS/receipt/member/版つき観測 | 同SHA再観測、訂正のimmutability、階級格上げ拒否 |
| FR-008〜010 | availability、朝追加freeze、KYI完全キー | future/same-day/truncate/遅着、重複/ID隔離 |
| FR-011〜013 | features契約のT1/T2/M1/M2/E1、許可列 | 固定長/コード/単位/空欄、train-only、既存guard |
| FR-014〜015 | dataset/registration、v5参照とB179 | source/schema/runtime SHA、保存再予測と供給率 |
| FR-016〜018 | 共通年screen/full/探索union | 最大2群、同seed比較、552fit式、選択後解釈 |
| FR-019〜020 | append-only台帳、予算、独立監査 | crash/resume、既存path競合、attempt計上 |
| FR-021〜024 | metrics/evaluation契約 | seed平均→NLL正規化、raw ECE、固定5仮説99%CI |
| FR-025 | ledger、公式精算とproxy別表 | 同着/0購入/無購入日/順序/高額払戻感度 |
| FR-026〜028 | exposure log、shadow、handoff | 12開催日固定、v5/B179再現、正式175互換false |
| SC-001〜002 | catalog/coverage gate | 未測定・対象外・有効・利用時刻を混同しない |
| SC-003 | 時点と結合の不変条件 | 全不変試験と独立検算 |
| SC-004〜005 | 登録/runner/完全field | 探索上限、同条件、deterministic replay |
| SC-006〜007 | 分離した報告・shadow境界 | 候補0でも完了、既存表示と記録は不変 |

物理データは [data-model.md](data-model.md)、実行は [contracts/cli.md](contracts/cli.md)、式は [contracts/features.md](contracts/features.md)、判定は [contracts/evaluation.md](contracts/evaluation.md) が正本。この表から [tasks.md](tasks.md) を生成し、同ファイル末尾に各要件のtask対応を記載した。

## 実装・受入への接続（2026-11-11）

全FR/SCのコード対応は以下のtask群で検証し、実データ条件はT077〜T084へ分離した。詳細・検証範囲と限界は [implementation-report.md](implementation-report.md)。

| 要件 | 実装と実在する試験 | コードtask / 運用task |
|---|---|---|
| FR-001〜004、SC-001〜002 | `scrape/src/horseracing_scrape/jrdb/research179/catalog.py,layouts.py`、`test_jrdb_research179_catalog.py`、`test_jrdb_cycle179_selection.py` | T015/018/024/028/047 / T079 |
| FR-005〜007 | `records.py,store.py`、scrape `receipts.py,collector.py`、`test_jrdb_cycle179_records.py,test_jrdb_cycle179_store.py,test_jrdb_research179_offline.py` | T005〜010/017/021〜023 / T078〜079 |
| FR-008〜010、SC-003 | `availability.py,binding.py,features.py`、`test_jrdb_cycle179_{availability,binding,features}.py`、`test_jrdb_shadow179_morning.py`、独立20条件truth table | T029〜034/040〜042/058〜064/071 / T079/083 |
| FR-011〜013 | `features.py`、`test_jrdb_cycle179_{training_features,management_features}.py`、scrape leak guard | T018/022/026/031〜041 / T079 |
| FR-014〜015、SC-005 | `datasets.py,model.py`、`test_jrdb_cycle179_export_readonly.py,test_jrdb_cycle179_roundtrip.py,test_jrdb_cycle179_ingest_cli.py` | T043〜049/054〜057 / T080〜082 |
| FR-016〜018、SC-004 | `runner.py,registration.py,cli.py`、`test_jrdb_cycle179_{runner,selection}.py,test_jrdb_cycle179_cli_offline.py` | T044〜045/047/050〜056 / T081〜082 |
| FR-019〜020 | append-only experiment/attempt、isolated fit watchdog、lossless Parquet codec、`test_jrdb_cycle179_{registration,runner,store}.py` | T007〜010/044/049/053/056/071 / T080〜082 |
| FR-021〜024 | `metrics.py`、年別/固定部分群/市場診断、`test_jrdb_cycle179_metrics.py`、独立NumPy20,000反復検算 | T011〜012/045/051〜052/057/071 / T082 |
| FR-025 | `ledger.py,shadow_io.py`、`test_jrdb_cycle179_{ledger,settlement}.py`、`test_jrdb_shadow179_offline.py` | T013〜014/051/054/066/071 / T082〜084 |
| FR-026〜028、SC-006〜007 | `jrdb_feature_shadow179.py`、CLI register-shadow、`test_jrdb_cycle179_candidate.py`、`test_jrdb_shadow179_{unit,readonly,offline,pipeline}.py` | T047/059〜070/075〜076 / T080〜084 |

試験pathの`test_jrdb_cycle179_*`はtraining/tests、`test_jrdb_research179_*`はscrape/tests、`test_jrdb_shadow179_*`はlive/tests。unit/integrationの区別と実行cwdはquickstartに記載した。CLIのverifyはSHA/全頭キー/保存再予測の検査で、独立数式・時点検算は別artifact/scriptへ保存する。

受入証跡はownerの `artifacts/jrdb-feature-cycle179/acceptance/{us1,us2,us3,us4,independent-v2,regression-v2,performance-v2}.json`。原本・合成資料・モデルはgitignore領域に留める。実際の5群READY、174/B179互換audit、本研究の精度・経済支持、将来12日分の証拠はコード試験から導かない。

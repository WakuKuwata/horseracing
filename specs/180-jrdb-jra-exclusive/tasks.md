# Tasks: JRDB・JRA公式限定への移行

## Phase 1: 契約と保全
- [x] T001 spec/plan/research/契約を specs/180-jrdb-jra-exclusive/ に作り独立調査と判断を保存する。
- [x] T002 artifacts/source-exclusive180/legacy/ に現active source/hash/activationを保存し、依存一覧を specs/180-jrdb-jra-exclusive/inventory.md に記録する。
- [x] T003 training/src/horseracing_training/source_exclusive180/contract.py に正のsource allowlist/native語彙/原本と時点の契約を作る。

## Phase 2: US1 棚卸し
- [x] T004 [US1] config/source-exclusive180.json と scripts/source_exclusive180/ のdry inventoryで禁止先・旧写像・旧fallbackの経路を分類する。
- [x] T005 [US1] source-onlyへの不正policy・設定欠落・旧モデル再利用の拒否を対応testsで検証する。

## Phase 3: US2 native学習
- [x] T006 [P] [US2] training/src/horseracing_training/source_exclusive180/dataset.py とtestsにcanonical read-only/来歴検査・正式SED/KYI raw人物code overlayを実装する。
- [x] T007 [US2] scripts/source_exclusive180/export.py から実native export/原本SHA/937千前後のfullfield・source検査を保存する。
- [x] T008 [US2] training/src/horseracing_training/source_exclusive180/evaluate.py とtestsで固定NLL/raw/ECE/日bootstrap/基準比較を学習前に検算する。
- [x] T009 [US2] training/src/horseracing_training/source_exclusive180/runner.py とtestsで別登録・予算・cache・year/seed/head別fit・保存再予測を実装する。
- [x] T010 [US2] artifacts/source-exclusive180/registration.json にDATA_READY後のsource/schema/data/code/費用/閾値を固定し、学習を開始する。
- [x] T011 [US2] 保存済み旧V5予測との共通field・pure77/pure100・独立着内の品質と全fit/失敗/予算を artifacts/source-exclusive180/quality/ に独立検証する。

## Phase 4: US3 source-only運用
- [x] T012 [P] [US3] scripts/source_exclusive180/manual.py と scripts/source_exclusive_ops.sh に新しいJRDB/JRA限定入口とfake送信/拒否試験を作る。
- [x] T013 [US3] live/src/horseracing_live/source_exclusive180.py にnative履歴/当日原本/JRA公式header・価格と旧ID非依存対応を接続する。
- [x] T014 [US3] training/src/horseracing_training/source_exclusive180/production.py とeval側activationへpure77/pure100/新headsを接続し旧モデルへのfallbackを拒否する。
- [x] T015 [US3] ops/APIのsource-only経路・実series・未提供理由を接続し、旧予測/旧語彙再利用0の結合試験を通す。
- [x] T016 [US3] 通常取得・manual・当日履歴/ID/馬場/取消・price/結果を禁止先遮断下で再生し、新source contractの実入力だけを許可する。

## Phase 5: 切替と受入
- [x] T017 品質/原本gate成立後、job0・worker停止・snapshot保全の下でpolicy/model/sourceを切替し実プロセスを確認する。
- [x] T018 新モデル/source/version・全頭・旧記録不変・復旧と全依存の未解消0を独立監査し specs/180-jrdb-jra-exclusive/result-review.md に完了又は具体的不足を保存する。

## Dependencies
T001→T002/T003→US1。T006→T007→T008→T009→T010→T011。T012はnative dataset開発と並走可。T011＋T012/T013→T014→T015→T016→T017→T018。

## Parallel examples
- data担当: canonical/原本人物overlayとtests。
- routes担当: source-only manual入口とfake sender。
- root: source contract/評価/runner/運用接続、独立担当に各設計と実artifactを照合依頼。

## Implementation Strategy
sourceを監査してからnative入力を凍結する。最初に2026本番36fitの形を検証し、歴史診断と品質gateを満たした後だけ切替する。途中段階・欠測・外部条件待ちを完了と呼ばない。学習/実観測の必要部分は未完了のまま追跡し、sourceだけ偽装して旧モデルを使わない。

## Final acceptance（2026-11-16）

全T001〜T018を完了。120fitの独立品質監査、最終native3プロセス、旧構成への実復旧、旧34レース・日次と8業務tableの不変、5CLI実OS2拒否、44本番pin/21学習pinの照合を実施。最終独立配備監査43項目PASS/不備0（`artifacts/source-exclusive180/deployment/independent-final-review.json`）。将来開催のgenuine09前原版と公式quote、前向きROIの観測は未実施であり、通常の入力ゲート/将来検証としてresult-review.mdに明記。

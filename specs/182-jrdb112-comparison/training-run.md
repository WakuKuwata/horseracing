# 182: 112列学習・比較の実行記録

## 固定条件

- 登録: artifacts/jrdb-feature-probe182/training/registration.json
- registration_sha: 02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9
- 元データ937475行、既存144列の全値/型/順序不変、eligible895515行。
- 現100列82num/18cat＋T1 4num/8cat＝86num/26cat＝112列。未確認3カテゴリallNA、追加有値9列。
- 元Tデータを再利用、取得/DB0。SHA5243bfac4c1ead68e136e2a647352e66e4f453925f6d50407fbecc733175d0d6。
- 2007年開始〜前年末、現100と同params/300round/LightGBM4.6.0、train-only辞書、1thread。
- 2019〜2025各3seed=21、2026各15seed=15、合計36fit。対照は旧100の同36本、補助77の2026同15本。
- 99%paired day bootstrap20000回/seed20261116、95%は診断。2021〜2025 pooledと2026のAND＋各2021〜2026のraw品質。
- source31本固定、本番44pin/config/policy・180/181登録/data/modelを保全。自動採用0。

## 実行前検証

- runner/evaluate/cycle合成52テスト通過（実fit0）。ruff通過。
- DATA_READYと登録作成、baseline51 receiptと全artifact SHA照合。
- 独立pre-fitと完了後terminalは reviews/に保存。

## コマンド

```sh
live/.venv/bin/python -m pytest -q scripts/tests/test_jrdb_feature_probe182_runner.py scripts/tests/test_jrdb_feature_probe182_evaluate.py scripts/tests/test_jrdb_feature_probe182_cycle.py
api/.venv/bin/ruff check scripts/jrdb_feature_probe182 scripts/tests/test_jrdb_feature_probe182_*.py
live/.venv/bin/python -m scripts.jrdb_feature_probe182.register --baseline-registration artifacts/source-exclusive180/registration.json --out /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-probe182/training
live/.venv/bin/python -m scripts.jrdb_feature_probe182.cycle --registration artifacts/jrdb-feature-probe182/training/registration.json --review artifacts/jrdb-feature-probe182/reviews/pre-fit.json
```

## 完了

- 開始: 2026-11-16T10:32:56.002065+00:00（JST19:32:56）
- cycle終了: 2026-11-16T10:56:22.130933+00:00
- 全36fit成功、失敗0、自動再試行0。既存180全120モデル/181全48モデルの4成果物の現物SHAも再検査し不変。
- 実worker1285.643秒＋smoke予約120秒＝1405.643秒、36実開始＋予約6＝42、最大RSS6.33GiB。
- 新36＋参照51＝87モデルの独立native再予測最大差0。独立terminal152978checks PASS、top1検算PASS。
- 主2021〜2025差−0.000830640465、99%区間[−0.002144752492,+0.000488898989]。
- 主2026差−0.001349588338、99%区間[−0.003080162094,+0.000372083099]。
- 全2021〜2026年度raw品質通過。総合RETROSPECTIVE_NONINFERIOR。99%基準改善支持false。
- 本番/180/181のsource・登録・data・model不変、HTTP/DB接続/書込0、自動採用0。
- 結果詳細: result-review.md。保存原本: training/evaluation/historical/report.json と final/report.json。


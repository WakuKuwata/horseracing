# 185 実行と証跡

本番設定と自動化184から分離した、改訂過去原本による研究。利用者要求に基づき実行する。通常の朝自動実行には追加しない。

リポジトリrootで実行する。登録済みsource・入力・選択を変更すると検証が拒否する。

```sh
live/.venv/bin/python -m scripts.jrdb_feature_probe185.cycle \
  --registration /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-probe185/training/registration.json \
  --review /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-probe185/reviews/pre-fit.json
```

同時controllerは1つまで。全開始・失敗を記帳し、failureを削除して再試行しない。完了済みfitは全bytes・native再予測を確認して再利用する。cycle-complete.jsonがある場合は再実行しない。未完了時は停止理由を独立診断し、登録・予算を維持して残りだけを進める。

- データ: `artifacts/jrdb-feature-probe185/dataset/manifest.json` と `featuresPT.parquet`
- 学習前固定: `training/registration.json`
- 全開始・完了: `training/{attempts,completed,stages}/`
- 開発・確認・最終診断: `training/evaluation/{screen,confirm,final}/report.json`
- 選抜: `training/selection.json`
- 終了: `training/cycle-complete.json`
- 独立監査: `reviews/{pre-fit,terminal}.json`

開発で候補が残らなければ確認・最終診断のディレクトリは作らず、NO_SELECTIONで研究終了する。

検査コマンド:

```sh
live/.venv/bin/python -m pytest -q scripts/tests/test_jrdb_feature_probe185_*.py
api/.venv/bin/ruff check scripts/jrdb_feature_probe185 scripts/tests/test_jrdb_feature_probe185_*.py
```

P128対112の差にはfeature_fraction=.8による既存列の抽選・分岐変化も含まれる。特徴重要度は改善や因果効果の判定に使わない。PW128対P128で学習重みの変更を別途診断する。

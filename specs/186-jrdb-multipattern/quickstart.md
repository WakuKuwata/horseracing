# 186 実行・結果確認

原本と学習済み成果物を再利用する有限の研究。新原本取得・業務DB接続/書込み・本番切替・定期学習を行わない。

独立pre-fit PASSを用いてrootから実行する。

```sh
live/.venv/bin/python -u -m scripts.jrdb_feature_probe186.cycle \
  --registration /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-probe186/training/registration.json \
  --review /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-probe186/reviews/pre-fit.json
```

8候補を開発で比較して1候補だけを選ぶ。全候補不通過なら終了する。54開発fit、学習候補が選ばれた場合だけ後続21fit。混合候補はvirtual receiptへ親予測と固定比率を結び、学習を追加しない。

- 入力・原本対応: `artifacts/jrdb-feature-probe186/dataset/`
- 固定条件: `training/registration.json`
- 実開始・成功・失敗: `training/attempts/` と `training/completed/`
- 混合の親参照と出力: `training/virtual/`
- 段階/選択: `training/stages/` と `training/selection.json`
- 全8候補の年別・pooled評価: `training/evaluation/screen/report.json`
- 確認/最終診断: `training/evaluation/{confirm,final}/report.json`
- 終了/費用: `training/cycle-complete.json`
- 独立監査: `reviews/`

停止した場合はfailure・全attemptを残し、独立診断後に閉包を検証して完成済みを再利用する。ソース・登録・日付・値を後付け変更しない。`cycle-complete.json` がある場合は再実行しない。

検査:

```sh
live/.venv/bin/python -m pytest -q scripts/tests/test_jrdb_feature_probe186_*.py
api/.venv/bin/ruff check scripts/jrdb_feature_probe186 scripts/tests/test_jrdb_feature_probe186_*.py
```

NLL・raw確率品質・Top1と参考価格proxyは別指標。既読期間の追試であり、確定価格proxyを実現収益と呼ばない。本番112・朝取得184は今回の研究結果だけでは切り替わらない。

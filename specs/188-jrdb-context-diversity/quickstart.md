# 188 実行・進捗・結果の確認

リポジトリroot `/Users/kuwatawaku/workspace/horseracing` で実行する。有限の研究であり、外部原本取得・業務DB接続・本番切替・定期学習を行わない。

現在状態の読取専用確認:

```sh
live/.venv/bin/python artifacts/jrdb-feature-probe188/status.py
```

登録・独立pre-fitが揃った場合のcycle入口:

```sh
live/.venv/bin/python -u -m scripts.jrdb_feature_probe188.cycle \
  --registration /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-probe188/training/registration.json \
  --review /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-probe188/reviews/pre-fit.json
```

完了済みcycleの再実行・並列controllerの起動はしない。中断時はstart/end/result/completedを保全し、独立診断後に完了モデルの全SHAとnative予測を照合して再開する。登録済みソース・登録・データを後付け修正して再開しない。失敗を帳消しにした自動再試行は行わない。

- 入力/全列不変・出所/追加30列：`artifacts/jrdb-feature-probe188/dataset/`
- 固定8仮説・親receipt・費用：`training/registration.json`
- 実開始/成功/失敗：`training/attempts/` と `training/completed/`
- 固定率混合と実parent：`training/virtual/`
- 段階/開発選抜：`training/stages/` と `training/selection.json`
- 全8案の年別/pooled：`training/evaluation/screen/report.json`
- 選抜1案の確認/最終：`training/evaluation/{confirm,final}/report.json`
- 全終了・総費用：`training/cycle-complete.json`
- 独立raw再decode・特徴再構成・指標/選択/終端：`reviews/`

全8案を2026まで比較した結果とは扱わない。主対照は現B50、raw品質はB50と元112両基準で確認する。未見holdout・累積多重比較調整・当時取得PIT・実現収益は証明しない。仮説・固定パラメータ・対象期間の詳細はspec.mdを参照する。

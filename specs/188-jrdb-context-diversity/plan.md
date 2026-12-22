# 188 実装・実行計画

同じPython3.12/live/.venv、pandas3、NumPy、LightGBM4.6と既存ArtifactStoreを使う。現行mainの未コミット作業を保持し、既存モジュールは一切編集しない。

1. 独立担当と8仮説・期間・母数・raw品質・選抜・費用を固定する。
2. 新 `scripts/jrdb_feature_probe188/features.py` で185の172列と187の正式SED factsからV14/C16を生成する。既存P16を再生成して全セル照合し、元172列/eligible全頭不変を強制する。独立側も181 decoderから2,144正式SEDを再検証する。
3. 新 `runner.py` に6P親と、後続だけ学習し得る112列L31/FF1を登録する。旧runnerの予算・開始前journal・単child・native再現・時系列/train-only辞書を継承する。
4. 新 `evaluate.py` で本番と同じB50対照・各固定混合のvirtual receipt、B50/112両raw基準、主差と全指標を保存する。旧研究へ書込み得るreport再生成経路は呼ばない。
5. 新 `register.py` で入力・原本・親モデルreceipt・コード・本番/自動化snapshotを封印する。新 `cycle.py` は登録へ紐付く独立pre-fit PASSを必須とする。
6. 合成・実Parquet・キー/NA/lag境界・距離200m境界・改竄/全予算/段階/混合/dualrawのテストとRuffを通し、独立pre-fit後に実cycleを開始する。
7. 単workerで開発54fit→1案選抜→確認6fit→最終15fitを完了する。M31/MF1の開発は保存モデルを再利用する。途中停止時は原因を独立診断し、完了分を残して再開する。
8. 独立担当が新モデルの保存再現・全指標・区間・選択・AND結論・全費用と原配置不変を照合する。rootが結果文書と最終受入を保存する。

成果物は `artifacts/jrdb-feature-probe188/{dataset,training,reviews}/`。業務DB/外部ネットワーク/本番サービスの変更は不要。学習の開始・成功・費用はtraining/attempts、段階終了はstages、選択はselection、全終了はcycle-completeで確認する。詳細な科学的固定条件はspec.mdを正とする。

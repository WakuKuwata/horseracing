# 実行と再開

すべてrepository rootで `live/.venv/bin/python` を使う。HTTP/DB/本番更新なしの研究。実行結果はresult-review.mdへ保存する。

1. featuresの `--component P`、`--component T`、`--component assemble` を順に実行してDATA_READYを作る。共通引数は `--base artifacts/source-exclusive180/dataset/features100.parquet --sed-selected artifacts/source-exclusive180/dataset-base/selected-files.json --original-root artifacts/jrdb-feature-cycle179 --base-provenance artifacts/source-exclusive180/dataset-base/provenance.json --out artifacts/jrdb-feature-probe181/dataset`。既存checkpointは出所/定義/元file/キーを照合し、推測した形式変換はしない。
2. 独立pre-fit監査を確認後に登録する。

```bash
live/.venv/bin/python -m scripts.jrdb_feature_probe181.register \
  --dataset-root artifacts/jrdb-feature-probe181/dataset \
  --baseline-registration artifacts/source-exclusive180/registration.json \
  --out artifacts/jrdb-feature-probe181/training

live/.venv/bin/python -m scripts.jrdb_feature_probe181.cycle \
  --registration artifacts/jrdb-feature-probe181/training/registration.json
```

cycleはscreen27→選抜0又は1→confirm6/0→final15/0を固定順で実行する。screenで全候補不通過なら追加候補を作らず選抜なしで完了する。最後はcycle-complete.json、evaluation/final/report.json、selection.json、全attempt/completed証跡を保存する。実controllerはsessionから分離したプロセスで起動し、ログとPIDを保存しながら現在のchatで完了まで確認する。新しい自動スケジュールは作らない。

中断やfailureを検出したら、再試行の前に独立diagnosisとownedworker/台帳/完成artifactを監査する。失敗の自動retry0。cycle-start.jsonはcreate-onceなのでcycleコマンドを単純に再実行しない。再開が認められた場合は、同じ登録と凍結sourceの `runner run --registration ... --stage screen|confirm|final [--selection .../selection.json]` と `evaluate --registration ... --stage ... [--selection ...]` を順に実行し、全一致したcompletedのみ再利用する。未終了startや改変artifactを削除して予算を戻すことは禁止。

研究で改善支持されても自動採用しない。P/PRには正式SED履歴のlive列接続と実到着時刻の証明、Tには09前CHA原版sealが必要。過去改訂版の支持と前向き収益を区別する。

## 今回の評価日付補正

初回screen27fitは全て保存済みだが、元evaluate側の比較コピーだけ日付dtypeを揃えていないため採点前に停止した。原コードと登録を凍結したまま、独立監査済みの `scoring_bridge` で比較用expected.race_dateを同じdatetimeへ変換する1行だけを補正して再開している。学習と全値・判定条件は変更しない。

```bash
live/.venv/bin/python -m scripts.jrdb_feature_probe181.scoring_bridge \
  --registration artifacts/jrdb-feature-probe181/training/registration.json \
  --review artifacts/jrdb-feature-probe181/reviews/scoring-bridge-review.json
```

この再開入口は未採点のscreen27完全閉包＋review物理SHA＋元登録を要求し、既に選抜/完了したcycleへ重ねて起動できない。旧evaluate単独ではこの日付補正を通らないため、そのまま採点再開に使用しない。以後の再開も全台帳・ownedworker・元sourceとbridgeの独立監査を先に行う。将来の別登録では日付型を最初から揃えた評価版を固定し、この実験の登録済みsourceを遡って編集しない。

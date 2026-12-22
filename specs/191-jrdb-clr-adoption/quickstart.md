# 191 運用確認

リポジトリrootで実行する。既存の朝LaunchAgentを使い、07:30/08:00/08:30/08:45の取得、08:55の送信締切、09:00前の封印、発走15分前/5分前の予測を継続する。PCが稼働している必要がある。

```sh
live/.venv/bin/python -m scripts.jrdb_morning184.install status \
  --settings /Users/kuwatawaku/workspace/horseracing/config/jrdb-morning184.json

live/.venv/bin/python -m scripts.jrdb_morning184.scheduler \
  --settings /Users/kuwatawaku/workspace/horseracing/config/jrdb-morning184.json
```

上のscheduler確認は送信しない。通常運用の既存LaunchAgentは`--send`を使う。非開催日の`WAITING_NEXT_MEETING`は正常。次回の公式開催日は2026-11-21である。

全宣言馬のR18証明とT2/M1・CHA・7日ラグ正式SEDが揃えば`READY_CLR`、R18だけ不足なら`READY_B50`、P16が不足なら`READY_112`、それ以下は既存100/77を使う。不明な測定値自体はNAとして使い、原本や監査の不足と区別する。09:00後に新しい朝封印を作らない。

開催日の`artifacts/jrdb-morning184/runs/latest.json`にある`actual_liveCLR_prediction_observed`は、CLRの実予測がDBに確定登録されたことを確認した場合だけtrueになる。非開催日の`WAITING_NEXT_MEETING`ではこのキーが未生成の場合があり、未観測として扱う。入力準備完了と実予測済みを区別する。

191の配備証跡は`artifacts/source-adoption191/release-20261117-v1/`、実切替・復旧・再適用の証跡は`artifacts/source-adoption191/deployment-20261117/`、全宣言馬の当日R18封印は`artifacts/source-adoption191/relative/`へ保存する。原本・送信状態を削除して再送しない。

`deploy_local.py`は今回の初回切替・復旧試験用である。次回予測が保存された後にB50へ戻す場合は、当日receipt・現在の所有プロセス・共有ロックを含む新しい配備計画を作る。研究190の登録やモデル、業務の購入・印・判断履歴を上書きしない。

# 187 運用確認

リポジトリroot `/Users/kuwatawaku/workspace/horseracing` で実行する。既存LaunchAgent `jp.horseracing.jrdb-morning184` が同じスケジュールを継続し、朝07:30から対象原本を取得する。ログインしたPCが稼働している必要がある。スリープ・電源OFF中の入力を後付け時刻で補わない。

## 設定・ジョブの確認

```sh
live/.venv/bin/python -m scripts.jrdb_morning184.install status \
  --settings /Users/kuwatawaku/workspace/horseracing/config/jrdb-morning184.json

live/.venv/bin/python -m scripts.jrdb_morning184.scheduler \
  --settings /Users/kuwatawaku/workspace/horseracing/config/jrdb-morning184.json
```

`status` は `INSTALLED`・`configuration_matches=true`・`old_loaded=false`・直近終了コード0を確認する。後者は送信しない計画確認で、通常の自動運用は既存LaunchAgentが `--send` 付きで実行する。非開催日は `WAITING_NEXT_MEETING` で取得しない。

## 将来日の正式SED入力確認（送信0）

```sh
live/.venv/bin/python - <<'PY'
import datetime as dt
import json
from scripts.jrdb_morning184.common import load_settings
from scripts.jrdb_production187.past import preflight
s, _, _ = load_settings('config/jrdb-morning184.json')
print(json.dumps(preflight(s, dt.date(2026, 11, 21)), ensure_ascii=False))
PY
```

対象日から7日前までに必要な正式SEDの日付を確認する。2026-11-17時点では21日用に11/14、22・23日用に11/14・15が不足する。現在時計で確認するため将来時刻を注入しない。09時前のT2/M1・CHA・P16原本sealが揃えば `READY_B50`、P16だけ不足なら `READY_112`、ほかの不足は100/77となる。

`artifacts/jrdb-morning184/runs/latest.json` の `actual_liveB50_prediction_observed` は実際のB50予測のDB commit確認後だけtrueになる。`READY_B50` は入力準備完了であり、実予測済みや収益検証済みを意味しない。112の実予測フラグとは別に管理する。

## 証跡と停止時の扱い

- 配備・独立監査：`artifacts/source-adoption187/release-20261117-v3/`
- 原本の現在観測・181全セル照合：`artifacts/source-adoption187/past-base-20261117-v4/`
- 不足正式SED原本と原本単位の送信状態：`artifacts/source-adoption187/formal-sources/<日付>/`
- 朝の処理・停止理由：`artifacts/jrdb-morning184/runs/<開催日>/morning/`
- 予測とcommit：`artifacts/source-exclusive180/service/<開催日>/automatic184/`
- 本番切替・実復旧・最終再適用：`artifacts/source-adoption187/deployment-20261117/`

404・詳細未提供だけ同一原本を全開催日通算4回まで再試行する。403・429・送信成否不明・未完了STARTEDは原本単位で自動再送を停止し、112入力を維持する。状態・時刻・SHAを削除・上書きして再試行しない。モデル・品質・原本の不一致は理由を確認して新たな検証済み配置を作成する。

旧183＋184の原bytes/modeは配備ディレクトリの `before/` と `before-manifest.json` に保存する。今回の `deploy_local.py` は初回切替・復旧試験用であり、将来の予測書込後の汎用復旧コマンドではない。将来戻す場合は3サービス・共有lock・原設定と当日receiptを含めた新しい配備計画で扱う。購入・印・判断履歴は変更せず、発走後や真正入力不足ならUnavailableを維持する。引退済み旧forecastジョブは復活させない。

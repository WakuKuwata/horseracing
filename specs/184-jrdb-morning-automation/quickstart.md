# 184 自動運用の確認と復旧

利用者LaunchAgent `jp.horseracing.jrdb-morning184` を登録済み。次回開催は2026-11-21。朝07:30から処理するため、利用者がログインした状態でPCを起動・稼働させておく。スリープ・電源OFF中の取得を後付け時刻で補うことはできない。電源設定は変更していない。

以下はリポジトリroot `/Users/kuwatawaku/workspace/horseracing` で実行する。

## 登録と最新状態の確認

```sh
live/.venv/bin/python -m scripts.jrdb_morning184.install status \
  --settings /Users/kuwatawaku/workspace/horseracing/config/jrdb-morning184.json

cat /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-morning184/runs/latest.json
```

登録の正常値は `status=INSTALLED`、`new_loaded=true`、`old_loaded=false`、`configuration_matches=true`、直近終了コード0。最新状態が `WAITING_NEXT_MEETING` の日は取得を行わない。開催日は `registered_input_status` と `committed_prediction_races_by_head` を確認する。`actual_live112_prediction_observed` は実112予測のcommit確認後にtrueとなる。

通信を行わない計画確認:

```sh
live/.venv/bin/python -m scripts.jrdb_morning184.scheduler \
  --settings /Users/kuwatawaku/workspace/horseracing/config/jrdb-morning184.json
```

`--send` を付けるとその実時刻に該当する処理を実行する。通常はLaunchAgentが自動実行するので手動の重複起動は不要。状態ファイル・原本・設定の時刻やSHAを手動で書き換えない。

## 証跡

- 朝の取得・登録: `artifacts/jrdb-morning184/runs/<日付>/morning/`
- 自動イベント・停止理由: `artifacts/jrdb-morning184/runs/<日付>/events/` と `scheduler-state.json`
- 予測・DB commit: `artifacts/source-exclusive180/service/<日付>/automatic184/`
- 起動ログ: `artifacts/jrdb-morning184/launchd/`（private）
- 配備と旧plistバックアップ: `artifacts/jrdb-morning184/deployment/install-20261116/`
- 独立監査・最終受入: `artifacts/jrdb-morning184/reviews/` と `acceptance-final.json`

原本不足による100/77使用もreceiptへ記録する。HTTP403・認証拒否・取得制御・SHA不一致は、原因の確認後に新たな承認済み配置を作成して解消する。停止理由を削除して無制限再試行しない。commit成否不明の `STARTED_REQUIRES_RECONCILIATION` は、既存start/result/compute/commitとDBを照合してから対応する。

## 旧ジョブへの復旧

復旧の内容を確認する。これは通信・launchd変更を行わない。

```sh
live/.venv/bin/python -m scripts.jrdb_morning184.install rollback \
  --settings /Users/kuwatawaku/workspace/horseracing/config/jrdb-morning184.json \
  --audit /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-morning184/deployment/install-20261116/install.json \
  --out /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-morning184/deployment/rollback-plan
```

実際に戻す場合は新しいoutを指定し `--apply` を付ける。新184が停止し、保存した旧plist bytes/mode/load状態を復元する。旧ジョブは朝の112入力取得を実装していないため、復旧後は184の朝自動化が停止する。モデル183の採用設定はこの復旧では変更されない。

## 開発時の検証

```sh
live/.venv/bin/python -m pytest -q scripts/tests/test_jrdb_morning184_*.py
api/.venv/bin/ruff check scripts/jrdb_morning184 scripts/tests/test_jrdb_morning184_*.py
```

新規コード・pin対象の依存コードを編集すると、配備済み設定の検証が拒否する。変更後はテスト・独立レビュー・設定の再封印・配備監査を行う。現配置を無検証で書き換えない。

# Contract: 状態ファイル

置き場所は `artifacts/autopilot/`(gitignore)。書き込みは一時ファイル → rename の原子的な置き換えにする。`ticks.jsonl` だけは追記。

## 出してはいけない値(FR-017)

次の 3 つは、`state.json`・`ticks.jsonl`・通知・launchd のログのどれにも出さない。

- JRDB の会員 URL(`jrdb.com/member` を含む文字列)
- 認証情報(env の値)
- 配信ファイルの中身(行・馬名などの値)

既存 CLI の JSON から写してよい鍵は、次の許可リストに限る。

| 鍵 | 写し方 |
|---|---|
| `exit_code` | そのまま |
| `error` | `:` より前のコード部分だけ |
| `written` / `skipped` / `errors` / `held` / `awaiting_official_results` | 件数 |
| ファイルの basename | 例 `HJC261115.txt` |

unit テストは、記録・通知の文字列に `member` / `http` / env の値が含まれないことを確かめる(`test_autopilot_redaction.py`)。

## `state.json`

```json
{
  "schema": "180-v1",
  "last_tick_at": "2026-11-21T10:10:03+09:00",
  "calendar": {
    "2026-11-22": {"fetched_at": "…", "listed": true, "covered_from": "2026-11-21", "covered_to": "2026-11-23", "venues": {"05": [1,2,…,12], "08": [1,…,12]}}
  },
  "calendar_cache_until": {"2026-11-22": null},
  "attempts": {
    "2026-11-22/entries": {"last_at": "…", "exit_code": 0, "reason_code": "fetched",
                           "consecutive_failures": 0, "config_fingerprint": null}
  },
  "enqueued": {"202605050401": [{"job_id": "…", "reused": false, "at": "…"}]},
  "stage_runs": {"2026-11-21/masters": {"persons_dry_run_at": "…", "unreviewed": 0}},
  "notified": {
    "2026-11-22/entries/persons_unreviewed": {"first_at": "…", "reminded_at": null, "cleared_at": null}
  },
  "outages": [{"from": "…", "to": "…", "race_day": "2026-11-22", "races_missed": ["202605050401"]}]
}
```

- `config_fingerprint` は `config/.env.jrdb` と `config/source-operations.json` の mtime の組だけを持つ。中身は持たない。
- `enqueued` は `race_refresh` の投入回数(R6〜R8)と、再利用された job を追うためのもの。
- 壊れている・無い場合は空として扱う。その結果、通知が 1 回重複し得るのは許容する。DB の証跡は失われない。
- 30 日より古い `calendar` / `attempts` / `notified`(cleared 済み)/ `outages` は、tick の時に捨てる。

## `ticks.jsonl`

1 tick につき 1 行。

```json
{"tick_id": "20261122T101003", "mode": "live", "enabled": true,
 "days": {"2026-11-22": {"kind": "open", "expected": 24}},
 "verdicts": [{"date": "2026-11-22", "stage": "race_refresh", "race_id": "202605050401",
               "state": "waiting", "reason": "not_yet", "action": "none"}],
 "actions": [{"date": "2026-11-22", "stage": "payouts", "cmd": "jrdb_ops.sh fetch --kinds HJC",
              "exit_code": 0, "elapsed_s": 6.1, "counts": {"written": 0}}],
 "notifications": [{"key": "2026-11-22/payouts/partial_version", "kind": "stop"}],
 "duration_s": 8.4}
```

- `cmd` は wrapper 名とサブコマンド・`--kinds` までを書く。日付以外の引数・パスは書かない。
- ファイルは月ごとに `ticks-YYYYMM.jsonl` へ切り替える。90 日より古いものは手で消す(自動では消さない)。

# 192 実行状況と再利用

root `/Users/kuwatawaku/workspace/horseracing`で実行する。

```sh
live/.venv/bin/python artifacts/jrdb-clr-probe192/progress.py
```

開始数、完了数、現在のchild PID、年別の選択回数、閉じたstageと失敗receiptを読取専用で表示する。進行中のstartにまだendがない状態は通常あり、閉じた台帳専用の`runner.budget()`を進行状況表示に使わない。`live_or_unconfirmed`の`alive`だけで完了や精度改善を判断しない。

登録は`artifacts/jrdb-clr-probe192/training/registration.json`、controllerは`controller-launch.json`、ログは`training-controller.log`。初回controller PIDは48741、登録semantic SHAは`3dc076f369f8ed30637a957bdce1380d5d5e3bccb24e232efcde7d7662401db2`。終了後はPIDの存在を実行継続の根拠にしない。

- 実モデル：`training/attempts/<番号>/fit/`と`training/completed/`。
- 内側の選択：`training/round-choices/year=<年>.json`。
- 各期間の比較：`training/evaluation/{screen,confirm,final}/report.json`。
- 独立監査：`reviews/`。
- 全体完了：`training/cycle-complete.json`。存在しない間は全学習・検証完了と扱わない。

中断時は、所有PID・start/end・worker結果・完了receiptとファイルSHAを確認する。同一登録の正しい完了成果物だけ再利用する。失敗・成否不明を削除して同じ処理を再送しない。コードや登録を変更して既存開始を無かったことにせず、独立診断と必要な別証跡を残す。

実JRDBの108fit（内側18＋外側90）と、生成データの600round smoke1fitは別記する。smoke1件は予約6開始・120秒の内数であり、保守課金上限は108＋6＝114開始。108＋1＋6とは数えない。

本研究は本番191の設定・予測・購入記録を更新しない。年度対照は現CLRと同じレシピの前年末学習モデルで、2026だけ実本番の保存15seed親を使う。過去比較と次回開催以降の実績を区別する。

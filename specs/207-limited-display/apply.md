# 207 本番適用の手順(非開催日・利用者の承認後)

前提: 開催日でない平日に行う。次の時間帯は避ける。
- 07:20〜08:10(朝の取得)
- 09:40〜10:45(10 時の判断ジョブ)

承認が要る操作は、①app.py の編集と固定の張り替え、②API の再起動、③launchd の登録。

## 0. 事前
- `training/.venv/bin/python -m pytest scripts/roi_loop/limited/test_limited.py -q`
- `api/.venv/bin/python -m pytest api/tests/unit/test_limited.py -q`
- `pnpm -C front exec vitest run src/pages/LimitedPage.test.tsx`
- 再生照合: `training/.venv/bin/python scripts/roi_loop/limited/live.py replay 2025-03-02 2025-06-01 2025-09-28 2025-12-28`
  - 全列一致・raw 差 0 であること。

## 1. 凍結と台帳
- `freeze.py manifest`(モデルの sha は変わらないこと)
- `freeze.py lock`
- 台帳に次を 1 行で push する(ledger.append):
  - limited-v1.json の sha
  - lock.json の sha
  - spec.md の sha
  - 停止規則 = 整合だけ(前向きの結果では止めない)
  - 記録の開始日 2026-12-19

## 2. API の結線(固定された app.py)
- 206 の封印つき release を流用する(scripts/limited207/release.py)。
  - 2 つのロックの下で、パッチ(specs/207-limited-display/api.patch)→ 前後の sha 照合 → model180・morning184 の張り替え → verify を一体で行う。
  - 失敗したら全部戻す。limited.py 自体は固定に入れない(推論のコードではない)。
- 実行:
  ```bash
  live/.venv/bin/python -m scripts.limited207.release apply --out artifacts/limited207/<id> [--allow-meeting-day]
  ```
  - 開催日に行うのは、その日の発走がすべて終わった後だけ。
- 確認:
  - `live/.venv/bin/python -m scripts.native_refresh206.release check --allow-meeting-day` で stale_pins が空。
  - `verify --day <今日>` が VERIFIED。
- API を再起動する: `scripts/stack.sh restart api`。
- 確認: `curl -s localhost:8000/api/v1/limited/decisions` が 200 を返す。
- 戻し方: `live/.venv/bin/python -m scripts.limited207.release rollback --out artifacts/limited207/<id> [--allow-meeting-day]` → API を再起動する。

## 3. 画面(vite dev の HMR で即時に反映される)
- `front/src/router.tsx` に `{ path: "limited", element: <LimitedPage /> }` を足す。
- `App.tsx` のナビに「参考候補(限定運用)」を足す。
- openapi.json(SPA が使う読み取り API の厳選リスト)と schema の更新は、後日コミットするときにまとめて行う。それまで limited.ts は fetch と手書きの型で読む。

## 4. 実行ジョブ
- `launchctl bootstrap gui/$UID scripts/roi_loop/limited/launchd/jp.horseracing.limited-v1.plist`(承認)。
- 確認:
  - `artifacts/roi_loop/limited/state.json` の heartbeat が 1 分ごとに進むこと。
  - display=true になること。
  - run.jsonl にエラーがないこと。

## 5. 最初の開催日(2026-12-19)
- 07:20 以降、朝の特徴(morning.json)ができること。golden が一致していること。
- 判断が発走前に公開されること(published_before_post)。画面に出ること。
- 21 時以降に精算され、record が更新されること。

## 戻し方
- `launchctl bootout gui/$UID/jp.horseracing.limited-v1`
- app.py の 2 行を消し、固定を張り替え直す → API を再起動する。
- 画面のルートを外す。

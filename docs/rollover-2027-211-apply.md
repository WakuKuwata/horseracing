# 211 の年替わりのパッチを本番に当てる手順と確認の点(2026-12-18 作成・承認用の 1 枚)

年末年始の切り替え([rollover-2027-yearend.md](rollover-2027-yearend.md))の最初の段。中身の正本は [specs/211-timed-reference-display/rollover-2027.md](../specs/211-timed-reference-display/rollover-2027.md) §5.1・§5.2。ここは承認のための要約。

## 1. 何のためか

- 前日・10 時の参考の買い(timed-v1)は、今のコードだと 2026 年の設定しか読めない。2027 年の登録(1-02 の合同の登録)を受けられるように、先にコードを入れ替える。
- **この段では 2027 年はまだ登録しない。** 当てた後も、動くのは 2026 年だけ。画面の 2026 年の判断と精算の表示は、前と同じになるように道具が比べる。

## 2. 何が変わるか(11 ファイル・パッチの sha256 `e040dd92…`)

| 種類 | ファイル | 変わること |
|---|---|---|
| 監視の本体 | `scripts/roi_loop/timed_v1/run.py` | 年ごとの登録を lock の `years` で持つ。判断の行に年・規則・manifest の sha と、選んだ馬の並び(picks)を入れる。精算を「判断 × 馬」の単位にする |
| 合同の登録の道具(新規) | `scripts/roi_loop/timed_v1/register_year.py` | 1-02 に limited と timed を一緒に 2027 年へ登録する道具。この段では使わない |
| API | `api/src/horseracing_api/timed.py` | 登録の年・規則・manifest の sha と照合して出す。応答に `predict_year`・`rule`・`picks` が増える |
| 画面 | `front/src/api/timed.ts`・`front/src/pages/TimedPage.tsx` | picks を並べる。「買わない年」「設定が変わった」の文言 |
| テスト | `test_run.py`・`test_register_year.py`(新規)・`test_limited.py`・`test_timed.py`・`timed_rule_vectors.json`(新規)・`TimedPage.test.tsx` | — |

あわせて、`scripts/roi_loop/timed_v1/lock.json` を新しい形(`years` に 2026 年だけ)で作り直す。

API は 1 回再起動する(`scripts/stack.sh restart api`)。数十秒、ほかの画面の API も止まる。画面は開発サーバーなので自動で新しくなる。

## 3. いつ

- **12-21(月)〜12-24(木)のどれか。始めてよいのは 11:00〜17:30**(道具がこの外を拒否する)。終わりは 18:30 までに収まる見込み。
- 前提:12-19・20 の開催日に、timed の前日の判断と表示が普通に出ていること。開催日の朝・10 時・前日の時間帯(19:00〜24:00)は避ける。
- おすすめは **12-21(月)か 12-22(火)の 13:00 ごろ**。失敗して戻しても、12-24 までにやり直せる。

## 4. 今日(12-18)確かめたこと(何も書き換えていない)

| 項目 | 結果 |
|---|---|
| パッチの sha | `e040dd92…`。道具の予定と一致 |
| 今の作業ツリーに当たるか(`git apply --check`) | 当たる |
| パッチの対象の 11 ファイル | どれも作業ツリーの変更なし(main と同じ) |
| lock の形 | まだ古い形(`years` なし)= 未適用 |
| 今の配備の整合(`run.integrity()`) | 空(問題なし) |
| ほかの機能の固定の一覧(model180・morning184・206・219・221・stable_base2007) | 11 ファイルとも入っていない |
| 画面の型検査(道具が適用の中で流すもの) | 今の画面のコードで通る(ほかのセッションの画面の変更が入っていても通る) |
| API | `/timed/decisions` が応答する |
| 12-21〜24 の開催 | DB に開催なし |

**当日の朝にもう一度確かめること**:パッチの対象の 11 ファイルを誰も変えていないこと(`git status`)、12-19・20 の /timed の表示が出ていること。

## 5. 当日の手順

`check` は控えの置き場を書くだけで、本番は変えない。`apply` が下の 1〜7 を全部自動で行い、どこかで駄目なら原本のバイトに戻す。

```bash
training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py check
```

```bash
training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py apply
```

`apply` の中で起きること:
1. 条件:日付・時刻・開催日でない・パッチの sha・当たること・今の整合が空。
2. 控え:/timed の表示(live にある日と今日・明日)と、11 ファイル・lock・state の原本。
3. timed の run.lock を握って、パッチを当てる → 各ファイルの sha が予定どおり → lock を 2026 年だけで作り直す → 整合と golden(2026 年)。
4. 単体テスト(監視の本体・登録・limited・API・画面・型検査)。
5. 監視を 1 回回す → state に新しい lock の世代が入り、整合が空。
6. API を再起動 → 表示を控えと比べる。前にあった項目はすべて同じ値で、増えてよいのは年・規則・picks・馬ごとの精算だけ。
7. 台帳に `timed_v1_relock` を 1 行書く。**台帳の枝(`forward-v1-ledger`)へ push する**。push に失敗しても配備は戻さず、`apply_patch_2027.py ledger` で後から送る。

## 6. 合格の条件

- `apply` が成功を返す(戻した場合は `applied: false` と理由を返す)。
- /timed の 12-19・20 の判断と精算の表示が前と同じ。
- 次の監視の回で state の lock の世代が新しい lock と同じ・整合が空。

## 7. 戻し方

```bash
training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py revert artifacts/roi_loop/timed-v1/patch-apply/<回>
```

- いつでも戻せる。11 ファイルと lock を当てる前のバイトに戻し、台帳に取り消しの行を書く。API の再起動も要る。
- **1-02 に 2027 年を登録した後は、この revert は何も書かずに止まる**(`REVERT_UNKNOWN_STATE`)。戻すときは当てた逆の順で、先に登録を戻す(211 §11 段 6 の戻り先の表)。

## 8. 当てた後に残ること

- 11 ファイルが main と違う状態になる。コミットは別に頼まれたときに行う。
- 12-28〜30 の 219 第 1 段・223 はこの段と別のファイルなので、順番の縛りはない(年末年始の表の順で進める)。
- 2027 年の部品作りと合同の登録は 12-31〜1-02(211 §11 段 2〜6)。

## 9. 承認してほしいこと

「12-2X の 13:00 ごろに `apply` を流す(台帳の枝への push を含む)」の 1 点。日付は 12-21〜24 から選ぶ。

**2026-12-18 利用者決定:12-21(月)13:00 に適用する。** 前提(12-19・20 の /timed の表示が出ていること・11 ファイルが変わっていないこと)を当日の朝に確かめてから `check` → `apply` を流す。前提が崩れていたら流さずに相談する。

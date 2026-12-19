# 第 9 回の採点の手順(前日・馬単の 1 案・2026-12-21 以降)

利用者の決定(2026-12-19): 「12-21 以降に採点する」。
決まりは `exotic-r9-prereg.json`(sha `0922ff068fe9b8e5ba50755d1563831989840b848b2ee52eaaac4f6eea6fb872`)に書いてある。
道具は `scripts/roi_loop/exotic/score.py`。

## 12-19 に済ませたこと(2019 年以降の回収率は 1 つも計算していない)
- 予行: 開発の 2010〜2018 年を採点の年に見立てると、最終の 1 案は開発の結果と 1 円まで一致(150.5%・5,150 点)。
- 帰無の合成: 真の回収率 100%・90% で各 2,000 回。採用・参考とも誤って通った回は 0 回。
- 3 年に縮めた写しで、確認の順を予行した。
  - 台帳の順が逆なら拒否する。
  - 採点の後、2 回目は拒否する。
  - 診断の後、2 回目は拒否する。
- 第 7 回の前日の予測(2019〜2026)がそろっていることを確認した。2003〜2018 年は開発の土台と 1 行ずつ一致している。

## 当日の順(1 つでも止まったら先へ進まない)
開催日(土日)と、211 の適用(12-21 13:00)の前後は避ける。重い段は `nice -n 19` で走らせる。

1. 台帳に事前登録を送る。
   ```bash
   training/.venv/bin/python scripts/roi_loop/forward/ledger.py append ledger.jsonl '{"date":"2026-12-21","kind":"exotic_r9_prereg","prereg_sha256":"0922ff068fe9b8e5ba50755d1563831989840b848b2ee52eaaac4f6eea6fb872"}' --push
   ```
2. データを作る(払戻 1999〜2026-11-08・前日の土台・馬単の候補 2003〜2026)。回収率は出さない。
   ```bash
   nice -n 19 training/.venv/bin/python scripts/roi_loop/exotic/score.py data
   ```
3. 採点前の確認(回収率は出さない)。2003〜18 年の開発とのビット一致・リーク検査・8 年とも買い目があるかを見る。
   ```bash
   nice -n 19 training/.venv/bin/python scripts/roi_loop/exotic/score.py pre
   ```
4. 封印する。
   ```bash
   training/.venv/bin/python scripts/roi_loop/exotic/score.py seal
   ```
5. 台帳に封印を送る。`<seal>` は手順 4 が出す seal_sha256。
   ```bash
   training/.venv/bin/python scripts/roi_loop/forward/ledger.py append ledger.jsonl '{"date":"2026-12-21","kind":"exotic_r9_seal","prereg_sha256":"0922ff068fe9b8e5ba50755d1563831989840b848b2ee52eaaac4f6eea6fb872","seal_sha256":"<seal>"}' --push
   ```
6. 採点する(1 回だけ)。結果は `exotic-r9.json`。
   ```bash
   training/.venv/bin/python scripts/roi_loop/exotic/score.py score
   ```
7. 台帳に結果の sha と判定を送る(kind = exotic_r9_result)。
8. 診断を出す。合否には使わない。
   ```bash
   training/.venv/bin/python scripts/roi_loop/exotic/score.py diagnose
   ```

## 判定(丸め前の値・下限は z = 3.197)
| 判定 | 条件 |
|---|---|
| 限定つきの採用 | 次をすべて満たす。<br>・下限 > 100%<br>・有効な購入 300 点以上<br>・的中 30 以上<br>・8 年のうち 5 年以上で 100% 超<br>・2024〜26 年の合計 > 100%<br>・上位 10 レースを 0 にしても > 100% |
| 限定つきの参考の買い | 採用に届かず、次をすべて満たす。<br>・下限 ≥ 90%<br>・有効な購入 300 点以上<br>・的中 30 以上 |
| 不採用 | 上のどちらでもない。組合せの券種を推定の値段で買う筋は打ち止め |

採用には約 137.7%、参考の買いには約 127.7% の回収率が要る。
本当の回収率ごとの見込みは次のとおり。

| 本当の回収率 | 採用 | 参考の買い |
|---|---|---|
| 120% | 約 7% | 約 26% |
| 130% | 約 26% | 約 58% |
| 150% | 約 85% | 約 97% |

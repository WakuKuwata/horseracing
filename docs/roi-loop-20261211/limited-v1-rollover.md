# limited-v1 の年替わり(2026 → 2027)の手順書(2026-12-14 作成)

limited-v1 は予測年ごとにモデルを作る。2026 年のモデルのままだと、2027 年最初の開催日に止まる。
2027 年の束がまだ登録されていなければ、本番は `NO_MODEL_FOR_YEAR:2027` で表示を止める(前の年のモデルで代わりに出さない)。
2026 年分の精算は続く。
作り直しは第 3 回の型の規則どおりで、採否のやり直しではない。

- 学習: 1999 年〜2025 年末
- 早期停止: 2026 年
- 予測: 2027 年

12/14 に済ませたこと(空回しの記録は [limited-v1-rollover-dryrun.json](limited-v1-rollover-dryrun.json))。
- 年を引数にした(`years.py`・`table.py`・`freeze.py`・`live.py`・`run.py`)。
  - 本番に入れる前に、2026 年の成果物を作り直してバイト一致を確かめた。対象は表・血統表・5 モデル・golden と、12/13 の朝の特徴。
  - 入れ替えは run.lock を握ったまま行い、lock を作り直した。台帳の `limited_v1_relock` は lock 14a403f9。
- 空回し 2: 12/06 までのデータで、2027 年用の束を本番と同じ手順で作った。
  - 2025 年までの行は、2026 年の表と全列で一致した。
  - 2026 年の 5 日で、推論の経路とビット一致した。研究の保存庫の後の 11/15・11/30・12/06 を含む。
  - 所要は約 10 分。
- 12-13 の開催日の丸ごと再現(入れ替え後の本番のコード・作業用の場所)。
  - 朝の特徴は本番と一致した。
  - 36 レースの判断も本番の記録とすべて一致した(OK 33・取得が遅すぎた 3・候補 24 頭)。比べたのは状態・選んだ TYB の版・発走時刻・馬番・オッズ・確率・期待値・候補・体重の欠け。

## 生データの出どころ(raw_union.py)
研究の保存庫は SED が 2026-11-08、KYI・UKC が 11-15 で終わる。その後の日は、推論の経路と同じ順で 1 日 1 ファイルを選ぶ。
- SED: 正式 SED(開催日の 7 日後に取得)。
  - 無ければ、archive200 の版のうち開催日から 4 日以上後に取ったものを使う。11-14〜12-06 の 10 日すべてで、正式 SED とバイト一致した。
  - 開催日当日に取った版は、正式 SED と違うので使わない。
- KYI・UKC: 朝のジョブの保存。無ければ archive200 の、取得のいちばん早い版。
- 欠けがあれば manifest の `missing` に出る。登録の条件は `missing` が空であること。
- それでも無い日は、利用者の承認で JRDB から取り直した版(`artifacts/roi_loop/limited/refetch/<種>/<日>/`・受領記録つき)。
  - **12-12 の KYI** は朝の取得が全滅し、archive200 にも無かった。12/14 に利用者の承認(「取り直してよい」)で 1 件だけ取得した。
  - 取得した版は 482 頭・36 レース。最終更新は 12/11 18:12(日本時間)で、開催前日に公開された版。

## 年末の手順(年内最後の開催日を F とする)
非開催日に、開催日の朝の取得(07:20〜08:10)と 10 時のジョブ(09:40〜10:45)を避けて行う。
ジョブ自体は止めない。登録だけ run.lock の下で行う。

1. F の SED がそろうのを待つ。正式 SED は F+7、archive200 の 4 日後の版は F+4 以降に届く。
2. 合成保存庫を作る。
   ```bash
   training/.venv/bin/python scripts/roi_loop/limited/raw_union.py build 2026-12-31 --out artifacts/roi_loop/limited/raw-2026
   ```
   - `missing` が空であることを確かめる。
3. 表と血統表を作り、前年の表と照合する。
   ```bash
   nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/table.py build 2027 --raw $PWD/artifacts/roi_loop/limited/raw-2026
   ```
   ```bash
   nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/table.py pedigree 2027 --raw $PWD/artifacts/roi_loop/limited/raw-2026
   ```
   ```bash
   nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/table.py parity_prev 2027
   ```
4. 5 seed を学習して manifest を書く(1 本 1 分弱)。
   ```bash
   for s in 1 2 3 4 5; do nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/freeze.py train $s 2027; done
   ```
   ```bash
   training/.venv/bin/python scripts/roi_loop/limited/freeze.py manifest 2027
   ```
5. 2026 年の日を再生して照合し、記録を `replay-2027.json` にする。
   - 再生できるのは、推論の経路の当日ファイル(朝のジョブか研究の保存庫)と、研究の保存庫の TYB の両方がある日だけ(TYB は体重の照合に使う)。12/14 時点では 12-06 まで。
   ```bash
   training/.venv/bin/python scripts/roi_loop/limited/live.py replay 2026-02-01 2026-06-07 2026-11-15 2026-11-30 2026-12-06 --year 2027
   ```
   ```bash
   cp artifacts/roi_loop/limited/replay.json artifacts/roi_loop/limited/replay-2027.json
   ```
6. 条件を確かめてから登録する。
   ```bash
   training/.venv/bin/python scripts/roi_loop/limited/register_year.py check 2027
   ```
   ```bash
   training/.venv/bin/python scripts/roi_loop/limited/register_year.py apply 2027
   ```
   - `apply` は run.lock の下で次を行う: `ACTIVE` に 2027 を足す → テスト → lock → 差分の確認(years.py と 2027 年の成果物だけ)→ 整合 → 台帳(`limited_v1_register_year`)。失敗したら元に戻す。
   - 登録しても 2026 年の判断は変わらない。日付の年が 2027 になった時点で 2027 年の束に切り替わる。

## 未決(利用者の判断)
- **年始の最初の開催に間に合わなかった場合**: 表示は `NO_MODEL_FOR_YEAR` で止まる。登録した後の開催日から再開する。

## 限界
- 推論の経路で当日ファイルが無い日は、学習表の行と推論の経路を照合できない。11-21〜29 がそうで、KYI・UKC を archive200 から取った日にあたる。これらの行は早期停止にだけ使う。
- 画面の文言は、止まった理由(整合違反・入力不備・年の束なし)を区別しない。

## 2026-12-22 追記: 今のコードのままでは 2027 年の登録が止まる
12-12・13 のデータを入れて予行すると、父の名前の直し(1 頭)と、後から埋まる母の生年(5 頭)で、前の年の表との照合・11-30 の再生・211 の検査 T1 が不合格になる。直し方と、手順の変わる 2 か所は [specs/233-flow-correction/spec.md](../../specs/233-flow-correction/spec.md) §4・§6(未適用・12-28〜30 の適用は 12-22 に承認済み)。

調教分析と過去走の文章を足す変更([specs/234-bundle-correction/spec.md](../../specs/234-bundle-correction/spec.md))は準備済みで、12-28〜30 の適用は 12-23 に承認済み。233 の後に当て、束の作り方がさらに 2 か所変わる(234 §5)。

出走条件と実績の 45 列を足す変更([specs/239-entry-correction/spec.md](../../specs/239-entry-correction/spec.md))は準備済みで、12-28〜30 の適用は 12-23 に承認済み。234 の後に当て、束の作り方がさらに 3 か所変わる(239 §5)。

過去走 8 走を 1 走ずつ読む点数を足す変更([specs/240-run-reading-correction/spec.md](../../specs/240-run-reading-correction/spec.md))は準備済みで、12-28〜30 の適用は 12-23 に承認済み。239 の後に当て、束の作り方に 2 つ足す(240 §5)。

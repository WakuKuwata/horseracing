# 211 timed-v1 の年替わり(2026 → 2027)の設計(2026-12-15 v2・Codex 10 点を反映・U1〜U3 決定)

spec.md §2「年替わり(2027)」の詳細。作り直しは第 6 回の手順の規則どおりで、採否のやり直しではない。
前向きの成績や版の違いを理由に、手順・採否を変えない。

## 1. 目的と期限
- 今の束は 2026 年だけ。2027 年最初の開催日 2027-01-04(月)の判断(1/3 23:30)から `NO_MODEL_FOR_YEAR:2027` で止まる。
- 材料がそろうのは、年内最後の開催日 F(12-26・12-27 の見込み)の確定版 SED が出る 12-31(木)16〜17 時。
- 作業の窓は 12-31 夕方〜1-03 22:00。この窓では「データがそろったら回すだけ」にしておく。道具・テスト・予行は 12 月中に済ませる。
- 間に合わなければ 2027 年は `NO_MODEL_FOR_YEAR` のまま止める。前の年のモデルで代わりに出さない。

## 2. 決まっていること(spec §2 から)
- 研究の終端(2026-11-08)と年の上限(2026)は使わない。2026 年の通年の結果がそろってから作る。
- 予測年 Y = 2027 の部品:
  - f: 馬体重なしの 5 seed。race_date < 2026-01-01 で学習し、2026 年(通年)で早期停止する。母集団は `past_r3.load` のもの。
  - a・b・a0・r̂・r̂0: 2027 より前の全年の行(`frames("prev")` の母集団)で作る。r̂ の入力 p は、2027 年の a・b で前の年の行を計算し直した値(r6.oos_year と同じ)。
  - 規則: 2027 より前の年の**学外の** p・r̂ による購入だけで、36 候補から入れ子の選び方(r6.select)で選ぶ。2026 年と違う規則も、「この年は買わない」(null)もありうる。

## 3. 作り方
### 3.1 学習表 — limited の 2027 年の表を共有する
- 推論の経路は `L.main_features(day, cut_history=date(day.year,1,1), b=Y.staged(day.year))`。2027 年の日は limited の `staged(2027).table`(`artifacts/roi_loop/limited/table-2026`・1999〜2026-12-31)を読む。
- f の学習も同じ表を使う(`O.OUT = staged(2027).table`・`R.LAST = 2026`・`R.W = []`)。
- 表を作るのは limited の年末の手順書の 2〜3 段(raw_union → table → pedigree → parity_prev)。timed はその後に動く。
- 「同じ原本」が保証するのは、学習表と、同じ版の入力を与えた推論の経路の一致まで。本番の前日の束の版(§3.5)は別。

### 3.2 表の検査(登録の条件・不一致なら登録しない・差を見てから許容を広げない)
- T1 旧期間: 1999-01-01〜2026-11-08 の行について、学習に使う表(horses・S_1999・B_1999・base_1999)のキー・値・欠損の位置・行の順を、第 6 回の研究の表(`artifacts/roi_loop/timed/root/.../table-2026`)と厳密に照合する。血統窓を 12-31 まで延ばしたことで旧期間の B が変わったら止める(Codex 3)。
  - 12/14 の limited の空回し(窓 12-06)では、2025 年までの 4 表がすべて一致した。
  - 不一致が出たら、旧期間の血統の対応を保存する方式などを別に設計する。継ぎ合わせはしない。
- T2 符号表: `R.load` の後の実際の sex・track_type の対応(値 → 番号・欠損 = −1・型)と 103 列の並びを、2026 年の束を作ったときの表から復元した対応と比べる(manifest の記述ではなく実物)。
- T3 2026 年の完全性(Codex 2): 2026-11-09〜12-31 について、DB の出走馬(`race_horses`・entry_status)・BAC・KYI・確定版 SED を、レース×馬番で突き合わせる。取消・除外の正当な欠けと、データの欠けを分ける。
  - 段階ごと(表・`past_r3.load`・`frames("prev")`)の全キー・行数・除外の理由を記録して固定する。
  - 11-08 までは T1 で研究と同じことを確かめる。
- T4: 2027 年以降の行が無い。

### 3.3 2026 年の後半(11-09〜12-31)の学外の行を足す
- 専用のプロセスで、研究のモジュールの定数を差し替えて呼ぶ(研究のコードは編集しない)。
  1. 延長版 f: 2026 年の凍結済みの 5 seed を、新しい表の `past_r3.load` 母集団の 2026 年の行に当てる。研究の f_nw(〜11-08)とつないで別の場所に置く(seed ごと・sha を記録)。
  2. `F.TABLE = 新しい表`・`F.OUT_NW = 延長版 f`・`r6.END = "2026-12-31"` にして、`r6.frames(("prev",))["prev"]` を作る。`frames` は prev だけでも価格の 2 ファイル(prices_tyb・prices_t10)を読むので、その sha も固定する。
  3. `r6.oos_year(d, 2026)` で 2026 年の学外の p・p0・r・r0 を作る。
- 照合:
  - E1: 新しい表の 2026-01-01〜11-08 の行に 2026 年の f を当てた値が、研究の f_nw と全行ビット一致。
  - E2: `oos_year(d, 2026)` の 11-08 までの行(f・O・log_q・p・p0・r・r0・a・b・a0)が、研究の oos_prev の 2026 年の行と全行ビット一致。
  - E3: 学外の行の 2002〜2025 年(f は 2001 年から・学外の行は 2002 年から)は、研究の oos_prev をそのまま使う(sha を固定)。延長版の frames から作り直した値とも全キー・全列で一致すること。
  - E4 延長部分の結果の列: 11-09〜12-31 の win・pay・odds を、DB の公式払戻(同着を含む)と突き合わせる。
  - E5: 延長部分の結果の列を入れ替えても、その年の学外の p・r̂・購入のマスクは変わらない(リークの検査)。

### 3.4 部品を作る
- f(2027): `freeze.py` と同じ式(`N.fit_win`)で、train = race_date < 2026-01-01、valid = 2026 年(通年)。5 seed。保存して読み直す。
  - F1: 同じ入口を Y = 2026 で新しい表に当てると、2026 年の凍結済みのモデルとバイト一致(T1 が通れば一致するはず)。
  - F2: 2 回回してモデルのバイトが同じ。
- 係数(2027): `fit_coef` と同じ計算を、延長版の 2027 年より前の全行で行う。保存して読み直す。
  - C1: 同じ入口を Y = 2026 で回すと、2026 年の凍結済みの coef・rhat・rhat0 とバイト一致。
- 規則(2027): 入力 = 「研究の oos_prev の 2026 年より前の全行+延長版の 2026 年の通年の学外の行」。`r6.prep → _cand_stats → select(…, 2027)`。
  - R1: 2026 年より前の入力の全キー・結果の列、36 候補の日ごとの統計量(購入数・払戻・的中数)が、研究の入力から作ったものと一致。
  - R2: `select(…, 2026)` が第 6 回の chosen_by_year["2026"] と同じ。
  - R3: 2026 年の通年の候補ごとのマスク・日ごとの購入数・払戻・的中数を保存する。選ぶ入力の sha を manifest に入れる。
  - 選ばれなければ `rule = null`(この年は買わない)。
- manifest(2027): 2026 年と同じ形。加えて、表・延長版 f・価格ファイル・選ぶ入力の sha と、T1〜T4・E1〜E5・F1〜F2・C1・R1〜R3 の結果を持つ。

### 3.5 KYI の版(Codex 5)
- raw_union は研究の保存庫にある日を先に使う(KYI・UKC は 11-15 まで)。その後は朝のジョブの保存 → archive200 → 承認の取り直しの順。日・種類ごとに、選んだ出どころ・版・受領時刻・sha を記録する(raw_union の manifest)。
- 2 つを分けて扱う:
  - 経路の照合: 表と同じ版を与えた推論の経路が、表の行とビット一致する(§3.6)。
  - 版の違いの監視: 本番の前日の束の版(23:30 までに受け取った KYI・BAC・UKC)と、表の版を比べる。比べるのは出走の集合・全特徴・各 seed の f・p・r̂・選んだ馬。結果を見て版を選び直さない。
- 判断時点の再生で測った 0.70% の差率は、延長期間や 2027 年にもそのまま当てはまるとは扱わない。

### 3.6 golden と経路の照合(Codex 7)
- (1) 凍結の golden: 新しい表の 2026 年最後の開催日 F の先頭 3 レースで、2027 年の各 seed の raw score・p・r̂・期待値を固定する。保存の前後で一致すること。
- (2) 原入力からの golden: 2026-11-08 の特徴を `b = staged(2027)` の推論の経路で作り、凍結時に保存する。毎回これとビット照合する。2026 年の束の golden の日のファイルとの違いは記録だけ(血統窓が違う)。
- (3) 年の境の経路の照合: 実際の 1 月を待たずに、2026 年の開催日 D で `cut_history` を年の途中(例 2026-12-01)に置いた特徴が、`cut_history = 2026-01-01` の特徴とビット一致することを確かめる。表の行と SED から作る行の継ぎ目が、年の境と同じ処理を通る。
- (4) 前日の束の経路: 合成の束で `history_inputs → adapter → main_features → decide` を通す(`b = staged(2027)`)。
- (5) 固定のベクトル(単体テスト): 同点・r̂ の切り捨ての両端・補正なし・閾値ちょうど・上限なし・複数頭・規則 null。

## 4. 年末の確定版 SED を本番にも届ける(Codex 6)
- 本番の過去走は、HISTORY_END(2026-11-08)の後のすべての開催日に正式の受領(`formal-sources/<日>/source.json`)を要求する(history_check)。自前の取得が補えるのは 7 日前の 1 日だけ。
- 187 のジョブは開催日の朝に 7 日前を取る。**F(12-26・12-27)は 7 日後に開催が無いので、今の仕組みでは誰も正式に取り込まない。** このままだと 2027 年は毎日 `HISTORY_SED_MISSING` で止まる(limited の 2027 年の推論も F の過去走が欠ける)。
- 対処: 12-31 16 時以降に、187 と同じ受領の形式(正式版の時刻・項目の検査・`receipt_sha`)で F の確定版 SED を `formal-sources/<日>/` に取り込む。raw_union は正式 SED を先に読むので、学習側と本番側の両方に同じ原本が届く。
  - 新しい取得なので利用者の承認が要る(U1)。`refetch/` の置き方は SED に使えない(raw_union が SED の refetch を読まない)。
- 登録の条件に、1-04 を判断日とした `history_inputs` と `history_check` の検査(DB との馬単位の照合)を入れる。`cut_history` より前の SED の検査を省いて解決しない。

- 12-16 朝の準備の確認(読むだけ): timed の launchd は 5 分ごと・267 回・終了コード 0・整合は空・表示あり・取得の承認あり(config.json)・資格情報のファイルは 600。HISTORY_END の後の開催日のうち、12-06 までは確定版の受領がそろっている。12-12 は 12-18 夜に timed が自分で取る(7 日前)、12-13 は 12-19 夜に取る。

### 4.1 取り込みの道具 `formal_f.py`(2026-12-16 作成・予行済み・未実行)
- `scripts/roi_loop/timed_v1/formal_f.py`(新しいファイル・run.py は読み込まない・束縛なし)。テストは `test_formal_f.py` の 10 件(live/.venv)。
  ```bash
  live/.venv/bin/python scripts/roi_loop/timed_v1/formal_f.py check 2026-12-26,2026-12-27
  ```
  ```bash
  live/.venv/bin/python scripts/roi_loop/timed_v1/formal_f.py capture 2026-12-26,2026-12-27 --approved U1
  ```
- 調べて分かったこと:
  - 187 の朝の処理は「その日の 7 日前以前で欠けている日」を全部取りにいく(7 日前の 1 日だけではない)。ただし送れるのは開催日の 08:55 まで。F の確定版は 12-31(木)16:00 からなので、187 が F を取れる最初は 1-04 の朝。
  - 219 第 2 段 a(crossing)を当てると、187 は 1-04 の朝に 2026 年の受領を読む。ここで書いた受領は 187 がそのまま読む(同じ置き場・同じロック・source.json があれば取らない)。どちらが先でも同じ日の GET は 1 回。
  - 公式の暦(model180 の official_calendar)で 2026 年最後の開催は 12-26・12-27(12-28 は無い)。
- 道具の中身: 187 の _capture_one・_capture_locked と同じ control の遷移(STARTED を送る前に同期して書く・4 回まで・404 と詳細なしは再試行可・拒否と送った後の例外は TERMINAL)と、同じ項目・同じ書き方の source.json。
  - 送る前と送る直前(間隔の待ちの後)に、F の日だけ・`--approved U1`・確定版の時刻の後・今日は開催日でない(公式の暦か DB)・取得が止められていない、を確かめる。
  - 取った原本は、まず attempts/ の外(`artifacts/roi_loop/timed-v1/formal-f/hold/`)に置く。limited の raw_union と daily は attempts/ の最後の回の SED を確定版として読むので、検査に落ちたものを attempts/ に置かない。
  - 封をする前の検査: 詳細(前半・後半 3F)・DB の出走馬 ⊆ SED・SED のレースと馬番 ⊆ DB(DB が一部しか無いのに通るのを防ぐ)・DB の開催場 = 公式の暦の開催場・その日の行を持つ 184 の履歴があれば 187 の facts_from_sed。落ちたら封をせず NOT_PUBLISHED_DETAIL(理由つき・TERMINAL にしない: DB の取り込みが遅れているだけなら DB を待って取り直せる)。
  - 書いた後の確認: timed の formal_receipt・limited と daily が読む SED が受領の member_sha と同じ・187 の _source_replay を crossing と同じ置き換え(年の一致 → `BASE_THROUGH < day`・past.py の sha を crossing の前提に固定)をした写しで 1-04 を対象に通す。
- 予行(取得なし・12-06 の保存済みのバイトを返す偽の取得器・写しの置き場): 受領は 187 が実際に書いた 12-06 の受領と項目が全部同じで、違うのは時刻・パス・封の sha だけ。187 の _source_replay(そのまま・対象 12-16)・crossing の写し(対象 2027-01-04)・timed・limited/daily がすべて通った。未公開→成功・DB と合わない→封をしない→成功・拒否→以後送らない・送った後の例外→TERMINAL・4 回で打ち止め、も設計どおり。12-16 0 時に本番で check を動かすと、確定版の前・DB に行が無いで正しく止まった(送っていない)。
- 残るリスク: 12-27 の行を持つ 184 の履歴は 1-04 の朝まで無い(184 の履歴は JRDB の出馬と JRA 公式の結果から作られ、開催日の朝に前日までが入る)。12-27 は DB との両向きの照合で代える。1-04 の朝に 187 の照合で合わなかった場合、187 が自分で同じバイトを取っても同じく合わないので、結果(その日の過去走の入力が無い)は変わらない。

## 5. コードの変更(本番のジョブ・API・画面)
- run.py:
  - 年の登録 `timed_v1/timed_years.py`(`ACTIVE = (2026,)`)。名前を `years.py` にしない(replay.py と limited の live.py が `import years` で limited の years を名前で探すので、run.py の置き場に同名があると取り違える)。束の場所は `models/<年>/`。
  - 部品の読み込みを年ごとにする。`replay.py` は編集しない(`YEAR = 2026` が固定)。検査(manifest の `predict_year == 年`・各 sha)は run.py に移し、予測は `RP.predict_f` を使う。
  - 特徴は `b = Y.staged(day.year)`。golden・lock の対象は ACTIVE の年ごと。`model_year(day)` は ACTIVE で判定する。
  - 判断の行と日のメタに `predict_year`・`rule`・`manifest_sha256` を入れる。
  - `ev` は「選ぶのに実際に使った値」と定義する(補正ありは p·O·r̂、補正なしは p·O)。`r` は記録として残す。
  - 規則 null の年は、行を `status = "NO_BET_YEAR"` にする(`NO_MODEL_FOR_YEAR` とは別)。
  - 複数頭の規則(U2): 行に `picks`(馬番の並び)。精算と記録の単位を「判断 ID × 馬番」にする(払戻・返還・未精算・購入数を馬ごと)。`pick` は 1 頭の規則のときだけ埋め、複数頭のときは null。2026 年の行は今の読み方のまま。
  - state.json に今の lock の sha を入れる(世代)。
- API timed.py(Codex 9):
  - 規則の定数(THR・CAP・1 頭・r̂ あり)をやめ、表示の条件を次にする。どれかが欠ければ出さない。
    - 要求日・判断日・`predict_year`・manifest の年が一致する。
    - 行と日のメタの manifest の sha が、lock に登録された、その年の manifest の sha と一致する。
    - `rule` は 36 候補のどれかと型・値まで一致するか null。行の rule と manifest の rule が一致する。
    - lock の必須の項目の欠け・未登録の年・未知の規則は拒否する。
    - state.json の lock の sha が今の lock と一致する(古い世代の「正常」を持ち越さない)。
  - lock は「承認済みの配備の設定」として信頼する。lock の sha は台帳の登録の行と結び付ける。2026 年の行の読み方は、既存の日のメタにある manifest の sha のときだけ使う。
  - 説明文の規則の部分は rule から作る。状態 NO_MODEL_FOR_YEAR・NO_BET_YEAR を区別して出す。
- 画面: picks を並べる。状態の文言を足す。
- テスト: §3.6 (5)、36 候補すべての規則で run.py の判断と API の選び直しが `r6.bet_mask` と一致、複数頭の一部返還・未精算・同着・再実行、年・manifest・rule の取り違え、古い heartbeat、2026 年の既存の判断と精算が変わらないこと。

### 5.1 パッチ(2026-12-15 作成・未適用)
- 置き場: ブランチ `timed-v1-rollover-2027`(worktree `../horseracing-timed2027`)。本番と共有の作業ツリーと lock の対象のファイルは触っていない。適用は 12-21〜24(U3)。
- 設計からの変更 2 点:
  - **年の登録は lock.json の `years`**(年 → `manifest_sha256`・`rule`)。`timed_years.py` は作らない。API も同じ lock を読むので登録が 1 か所になり、`import years` の取り違えも起きない。`run.py lock 2026,2027` で書く(年の指定は必須・run.lock を取る)。パッチ前の形の lock(years が無い)では整合が `LOCK_YEARS_INVALID` で止まるので、適用は「コードの差し替え → lock の作り直し」を続けて行う。
  - **NO_BET_YEAR は日単位**。規則 null の年は、整合と golden を通した後、day.json だけを `status = NO_BET_YEAR` で書き、束も判断の行も作らない(行単位にしても中身が無い)。
- run.py: `parts(year, ent)`(replay.parts と同じ中身を年ごとに読む・登録の sha と規則を照合)・`rule_ok`(36 候補と型まで一致か null)・`score`/`ev_used`(規則 null の年の golden は仮の規則で p・r̂ だけ)・`golden(P, lock)`(年ごとの golden_x と golden の日のファイル)・`make_golden_day(year)`(2027 年からは `models/<年>/golden_day.parquet` を凍結のときに 1 回だけ作る・2 回通して同じことを確かめてから保存)・`integrity_of`(違反と照合した lock の sha・登録の sha と files の sha の一致)・`state(..., lock_sha)`・cycle の途中で lock が変わったら `LOCK_CHANGED_DURING_CYCLE`・判断の行と日のメタに `predict_year`・`rule`・`manifest_sha256`(日のメタには `lock_sha256` も)・`picks`・`row_picks`(パッチ前の行は pick の 1 頭)・精算と記録は (判断 ID × 馬番)。決定 ID の式は変えていない。
- API: lock の years を読み、要求の日の年の登録で照合する。state の `lock_sha256` が今の lock と違えば `lock_changed`。登録外の年は `no_model_for_year`。行と日のメタの年・規則・manifest の sha が登録と違えば `invalid_file`(3 つの欄が一部だけある行も)。規則で選び直した馬と行の picks・pick を照合。期待値の式は規則の補正の有無で切り替え。注記の規則の文は rule から作る(2026 年の文はパッチ前と 1 字も違わない・テストで固定)。応答に `predict_year`・`rule`・`races[].picks`(馬ごとの精算つき)を足し、`pick`・`settlement` は 1 頭の規則のときだけ残す。
- 画面: picks を並べ、複数頭は結果を馬ごとに出す。NO_BET_YEAR と lock_changed の文言。picks の無い応答(パッチ前の API)は pick の 1 頭として読む。
- 規則の固定のベクトル `api/tests/unit/timed_rule_vectors.json`(40 レース × 36 候補・同点・上限ちょうど・候補なし・複数頭 393 例): run 側のテストが今の `r6.bet_mask` から作り直して一致を確かめ、API のテストが選び直しの一致を確かめる。
- 確かめたこと:
  - 単体: run 側 55(worktree では本体側にしかない研究コードの 1 件を除く)・API 55・画面 10・型検査。
  - **2026 年が変わらない**: 12/13 の試しの入力で、パッチ前とパッチ後の run.py を別々の置き場(`artifacts/roi_loop/timed-v1/patchcheck/`)で判断させ、36 行の判断(追加の欄を除く)・束(置き場のパスを除く)・過去走の照合・精算 30 行(9 的中・3,280 円)が完全一致。12/13 の試し(trial3)の馬と期待値とも一致。
  - **2027 年の経路(§3.6 (2)・(4))**: 予行の部品(dry2027)で golden の日のファイルを作り、2026・2027 年を登録した lock で整合が通り、golden(凍結 44 行・原入力の 2026-11-08)がビット一致。12/13 の入力を 2027 年の部品と `b = staged(2027)` で判断(36 レース・30 頭)。規則を全頭(0.9・20・補正あり・all)に差し替えた模擬で 60 頭・複数頭 16 レース・馬ごとの精算 60 行。
  - **API で実データを読む**: 上の 4 つの出力をパッチ後の API で読み、選び直しと picks・馬ごとの精算が全件一致。パッチ前の行とパッチ後の行の表示が同じ。
- Codex レビュー(2026-12-15・パッチ・読み取り専用)の 6 点と提案 1 点はすべて採用:
  1. 監視が登録の規則と manifest の規則の食い違いを見逃す → 整合で manifest の年・時点・規則(型まで)を登録と照合(`LOCK_YEAR_RULE`)。判断の無い回でも止まる。
  2. 公開の印と判断の行を判断 ID だけで結ぶ(既存から残る穴)→ API で印と行のレース・日・版・時点を照合し、同じレースの重複を拒否し、判断 ID を式(版・時点・日・レース・束の sha・登録の manifest の sha)から作り直して照合。
  3. 最初の版の読み方が 2027 年以降にも効く・型が緩い → 年・規則の欄の無い行と日のメタは 2026 年だけ。パッチ後の行は picks 必須、年・馬番は厳密な整数。
  4. manifest の rule の欠けを「買わない年」に読み替える → rule の欄は manifest と coef の両方に必須(`RULE_MISSING`)、比較は型まで。
  5. 重複した馬番・精算で二重に数える → run.py の `row_picks`(1 以上の整数・重複なし・昇順)と `settled_map`(同じキーの 2 行・型・負や非有限の払戻・返還なのに払戻あり、を拒否)、API も同じ検査。
  6. 買わない年の表示が入力の到着に左右される → 代替案を採用: 監視は買わない年に取得も判断もしない。API が登録から `NO_BET_YEAR` を出す(日のファイルが無くても)。
  - 提案: `lock 2027` で 2026 年の登録が消える → 登録済みの年を外すのは `--drop` のときだけ(`LOCK_WOULD_DROP_YEARS`)。
  - 足したテスト: 規則だけを書き換えた lock で cycle が止まる・rule の欄の欠け・年を外す lock の拒否・壊れた picks・重複や不正な精算で精算と記録が止まる・買わない年の cycle(締切の前・窓の中・窓の後)・12/31 の夜に未登録の翌年は何も書かない・印と行のレースや日の食い違い・最初の版の行は 2026 年だけ・厳密な型・API の精算の行の検査・登録からの NO_BET_YEAR。
  - 直した後に実データの照合(2026 年のパッチ前後の一致・2027 年の経路・API の読み取りと判断 ID の作り直し)をやり直して全部一致。パッチの lock の対象モジュールは本番と同じ 68。
- 単体の最終: run 側 67(+1 は worktree だけで落ちる既知のもの)・API 73・画面 10・型検査。
- パッチのファイル: [rollover-2027-code.patch](rollover-2027-code.patch)(12-15 夕方に書き出し直し・11 ファイル・sha256 e040dd92…。§6.1 の合同の登録・run.py の lock-to・check・history-check・limited のテストの直しを含む)。本体の作業ツリーに `git apply --check` で当たることを確かめた(未適用)。
- 適用(12-21〜24・非開催日・19:00〜24:00 と朝の窓を避ける)の順: run.lock を取る → パッチを当てる → `run.py lock 2026` で lock を作り直す → 次の cycle で state に新しい lock の世代が入る → API を再起動(app.py は触らない) → /timed の 2026 年の判断・精算の表示が今と同じことを確かめる。パッチを当ててから lock を作り直すまでは、整合が `LOCK_YEARS_INVALID` で止まる(安全側)。
- 残り: 合同の登録 `register_year.py`(§6)とその予行、1/3 の登録の時刻(未登録の年は取得もしないので、1/4 開催なら 1/3 19:00 より前に登録するのが望ましい)。

## 6. 登録の手順(Codex 10)
- limited の `years.py` は timed の lock に入っている。limited だけ 2027 を登録すると timed の整合が外れて表示が止まる。逆に timed だけ戻すと、limited が新しいままなので止まりが残る。
- 合同の登録 `timed_v1/register_year.py`:
  1. 事前: limited と timed の両方の新しい lock と差分を、作業用の写しで先に作って検査する。あわせて「limited 2027 + timed 2026」の組み合わせの lock も作って検査しておく(timed だけ失敗したときの戻り先)。
  2. 固定の順(limited → timed)で両方の run.lock を握る。今の配備の世代(両方の lock の sha)が事前のものと同じか確かめる。
  3. limited の登録の本体 → timed の timed_years.py と lock → 整合の合格。
  4. 失敗したら両方を元に戻すか、検査済みの「limited 2027 + timed 2026」へ戻す。
  5. 台帳に追記する(`timed_v1_register_year`。戻したときは復旧の行)。台帳の push が失敗・不明でも配備は戻さず、再実行で追記する。既存の判断の行は書き換えない。
  - API は run.lock を取らない。中間の状態は state.json の世代の照合(§5)で弾く。
  - 前日の判断の窓(23:00〜24:00)と取得の窓(19:00〜23:25)を避ける。12-31〜1-03 の昼。
- コードの変更(§5)は 12 月中に入れる。入れるときは、2026 年の表示が今と同じ(12/19 以降の判断と精算の行が同じ)ことを確かめてから lock を作り直す。API は再起動する(app.py は触らない)。

### 5.2 パッチの適用の道具(2026-12-15 作成・予行済み・未適用)
- `scripts/roi_loop/timed_v1/apply_patch_2027.py`(本体に新しいファイルとして置いた。どの束縛にも入っていない)。テストは `test_apply_patch_2027.py` の 4 件。
  ```bash
  training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py check
  ```
  ```bash
  training/.venv/bin/python scripts/roi_loop/timed_v1/apply_patch_2027.py apply
  ```
  - 戻すとき: `apply_patch_2027.py revert artifacts/roi_loop/timed-v1/patch-apply/<回>`。
- 束縛の確認: パッチの 11 ファイルのうち、束縛されているのは run.py だけ(timed 自身の lock)。model180 の code_hashes(API は app.py と source_exclusive180.py だけ)・morning184・206・219 の一覧には入っていない。
- 本番の API は自動の読み直しなし(uvicorn)なので再起動が要る(`scripts/stack.sh restart api`)。画面は vite の開発サーバーで、ファイルが変わると新しくなる。前の API は state の新しい項目を読み飛ばすので、lock を作り直してから API を再起動するまでの間も表示は続く。
- 順: 条件(窓・非開催日・パッチの sha・当たること・今の整合) → 表示の控えと 11 ファイル+lock+state の原本 → run.lock を握ってパッチ → sha が予定どおり → `run.py lock-to` で候補を作り置き換え → 整合と golden → 放す → 単体テスト(run・登録・limited・API・画面・型) → 監視の回(state の世代) → API 再起動 → 表示の比較(前の項目はすべて同じ値・増えてよいのは年・規則・picks・馬ごとの精算だけ) → 台帳 `timed_v1_relock`。どこで駄目でも原本のバイトに戻す。
- 予行(本番の複製の置き場・本物のコード。API の再起動だけ「読むたびに新しいプロセス」に置き換え・12-13 の古いコードの判断と精算を置いた):
  - テストを落とす → 自動で戻り、11 ファイルと lock が元のバイト・表示は控えと同じ・整合は空。
  - 表示を 1 項目変える → 比較で止まり、同じく戻った。
  - 成功 → 12-13 の 36 レース・選んだ 30 頭・精算 30 件と注記が前後で同じ。増えたのは年 2026 と規則だけ。台帳に relock の 1 行。
  - 成功の後に revert → 本体の今のファイルとバイトで同じ・パッチで増えた 2 ファイルは消えた・整合は空。
  - 予行で見つかったこと: `run.py lock` は自分で run.lock を取りにいく(待たない)ので、run.lock を握ったままでは失敗する。`lock-to` で候補を作って置き換える形に直した(失敗した回も、自動で元のバイトに戻っていた)。

- 2026-12-16 Codex の指摘(7 点)をすべて入れた: 日付(12-21〜24)と開始の締切 17:30 を run.lock を待った後にもう一度・適用と戻しの全体を deploy.lock で 1 つずつ・テストの時間切れなど例外でも戻す・表示は新しい項目の値まで決める(年 2026・規則は lock の値・picks は前の pick と精算から組み立てた形。空の picks は通らない)・新しい API が応答していること(predict_year がある)・戻すのは今のファイルがこの操作の原本か当てた後のときだけ(2027 年の登録など後の変更があれば何も書かずに止まる)・計画と控えは親ディレクトリまで同期・台帳は送る前に pending を書き op_id で重複しない・成功の後に戻したら取り消しの行。テストは 7 件。
- 直した道具の予行(2026-12-16・本番の写し・12-13 の判断と精算を置いた): テストの時間切れの例外 → 自動で戻った/表示の 1 項目の差 → 戻った/成功 → 年 2026・規則・picks が前の pick と精算から組み立てた形と一致・台帳に relock/成功の後に lock を別の変更で変えて戻す → REVERT_UNKNOWN_STATE で何も書かずに止まった/そのまま戻す → 本体と同じバイト・台帳に同じ op_id を指す取り消しの行。

### 6.1 合同の登録の道具(2026-12-15 作成・未適用)
- 場所: worktree のブランチ `timed-v1-rollover-2027` の `scripts/roi_loop/timed_v1/register_year.py`。テストは `test_register_year.py` の 35 件。パッチのファイルに含める。
- 使い方(年末の手順の最後・12-31〜1-03 の昼・非開催日):
  ```bash
  training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py check 2027 --first-day 2027-01-04
  ```
  ```bash
  training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py apply 2027 --first-day 2027-01-04
  ```
  - 台帳が送れなかったら `register_year.py ledger 2027`。途中で止まったら(電源断など)`register_year.py restore <作業の置き場>`。
- §6 からの変更:
  - ロックの順は **timed → limited**。limited の登録は limited 自身の register_year.py を子プロセスで呼ぶ。子が limited の run.lock を自分で取るので、親は子の実行中に limited の lock を持たない。limited を戻すときだけ親が limited の run.lock を取る。limited の回は timed の lock を取らないので、循環待ちは無い。
  - 戻し先は事前に作った「登録の後の形」の lock 2 つ(after_new・after_same)。limited が書く years.py の中身を同じ式で予測し、その sha に置き換えておく。実際の years.py が予測と違えば戻す。
  - run.py に `lock-to`(候補の lock を作業の置き場へ)・`check`(整合と golden を読むだけ)・`history-check`(過去走の検査)を足した。
- 予行で見つかった本番の穴: limited のテスト 3 件が 2027 年を「未登録の年」と書いていた。limited の登録は年を足した後にテストを回すので、**このままだと 12-31 の limited の登録は必ず失敗していた**(安全側に戻る)。テストを「登録済みの最後の年の次の年」に直した(`test_limited.py` は lock に入っていない。パッチに含める)。
- Codex レビュー(2026-12-15・読み取り専用)9 点。8 点を採用し、1 点は不採用:
  1. 採用: limited が years.py だけ書いて止まった状態を「limited は登録済み」と取り違えて再開する。→ 再開は limited の整合の合格と、limited の lock に新しい年の成果物が入っていることを条件にした。満たさなければ `LIMITED_PARTIAL` で止め、restore を求める。
  2. 採用: 電源断の後に戻す原本がメモリにしかない。→ 変更の前に 3 ファイルの原本と段階(stage.jsonl)を作業の置き場へ同期して書く。書き換えは一時ファイル → 置き換え → ファイルと置き場の同期にした。`restore` で原本に戻す(timed → limited の順でロックを取る)。
  3. 採用: limited の lock を持たずに limited を戻す。時間切れのとき孫のプロセスが後から lock を書き戻しうる。→ 戻すときは limited の run.lock を取る。子は別のプロセス群で走らせ、時間切れは群ごと止める(孫が後から書かないことをテストで確かめた)。
  4. 不採用: limited の years.py を書いた直後から timed の lock を書くまでの間、API は前の世代のまま表示を続ける。理由: その間は timed の run.lock を握っているので、監視の回は新しい判断を作らない。表示しているのは前の形で作った判断と精算で、記録として正しい。途中で止まっても、次の監視の回で整合の外れが見つかり表示は止まる。
  5. 採用: 戻し先の検査が例外で落ちると rollback に進まない。→ 新しい年の検査・戻し先の検査のどちらの例外も次の段へ進むようにした。戻した後の検査が通らなければ `ROLLBACK_NOT_CLEAN` で止め、人が見る。
  6. 採用: 時間の窓が始めの時刻だけ。→ ロックを取った後、変更に入る直前にもう一度窓と開催日を確かめる。子プロセスの時間切れは 18:50 まで。
  7. 採用: 配備が終わった後に監視の回や台帳で止まると、再送できない。→ 台帳の行を先に作業の置き場へ書き(pending)、それから監視の回と台帳。監視の回の失敗と、state の lock の世代が今の lock と同じかを result に残す。
  8. 採用(一部): 台帳の再送が重複しうる。rollback の後に limited の登録の行だけが残る。→ 行に操作 ID(計画の sha と結果)を付け、手元の台帳の枝に同じ ID があれば push だけにした。rollback の行には打ち消す limited の lock の世代を入れる。limited の登録が失敗した回も `timed_v1_register_year_refused` の行で「配備は前のまま」を残す。limited の台帳の書き方(自分の追記と push)は limited の道具のままで変えない。
  9. 採用: 新しい年の最初の判断日の過去走の検査(§4)が抜けていた。→ `--first-day` を必須にし、`run.py history-check`(history_inputs と history_check・DB との馬単位の照合)の合格を登録の条件にした。12-26・27 の確定版 SED の正式の受領(U1)が無ければ登録できない。
- 予行(本番の複製の置き場・本物のコード): 下の §7.1。

## 7. 予行(12 月中・非開催日)

### 7.1 合同の登録の予行(2026-12-15・済み)
- 置き場: 本体の作業ツリーの写し(git の外)に、artifacts を APFS の複製(書き換えても本体は変わらない)で置いた。venv だけ本体へのリンク。本番の lock・台帳・state には触れていない。終わった後に消した(作り直しは scratchpad の setup.sh)。
- 予行だけの差し替え: 取得は止める(config の fetch を false)・台帳は手元のファイルへ・limited の事前条件(年末のデータが要る)だけ飛ばす。
  - limited の 2027 年のモデル・golden・manifest は 2026 年の複製(本物は年末にしか作れない)。timed の 2027 年の束と limited の 2027 年用の表は、12/14〜15 の予行で作った本物。
  - 過去走の検査は、置き場の受領証跡が本体の絶対パスを指し封印されているので、本番のデータで本物の検査を回した(読むだけ)。12-13 を判断日にすると合格(11-14〜12-06 の 10 日)。12-19 を判断日にすると `HISTORY_SED_MISSING:2026-12-12` で不合格(12-12 の確定版はまだ取り込まれていないので正しい)。
- パッチの適用の模擬(`run.py lock 2026`): lock の差分は run.py の sha だけ。モジュールは本番と同じ 68 本。2026 年の整合と golden に合格。
- 場合ごとの結果(すべて本物のコードで、ファイルの書き換え・本物の整合と golden の検査・本物の limited の登録):

| 場合 | 結果 | 確かめたこと |
|---|---|---|
| 成功 | registered | timed の整合と golden が 2026・2027 とも合格・limited の整合合格・台帳 2 行(limited と timed)・監視の回の後の state の世代が今の lock と一致・パッチ後の API で 2026 と 2027-01-04 が available |
| 新しい年の検査を落とす | fallback | limited は 2027・timed は 2026 年だけの lock で整合と golden に合格・台帳に fallback |
| 戻し先の検査も落とす | rollback | 3 ファイルが登録の前とバイトで同じ・整合合格・台帳に rollback(打ち消す limited の lock の世代つき) |
| timed の lock を書いた直後に強制終了 | (止まったまま) | state の世代と lock が食い違い、API は lock_changed で止まる。`restore` で 3 ファイルがバイトで戻り、整合合格・台帳に restored(limited の登録の行を打ち消す)。その後の apply で登録できた |
| 台帳が失敗 | registered・台帳は未送 | 配備は登録済み・pending に行が残る・`ledger` で送れて、2 回目は何もしない |

- 予行で見つかったこと:
  - limited のテスト 3 件が 2027 年を未登録と固定していて、limited の登録が必ず失敗していた(§6.1・直した)。
  - limited の台帳の行には合成保存庫(raw-2026/manifest.json)の sha が入るので、年末の手順の raw_union build が先に要る(手順どおり)。
  - restore が台帳に何も残さず、limited の登録の行が打ち消されないまま残った(直した)。
- 所要: 成功の場合で約 5 分(候補の lock 2 つと検査 4 回・limited のテストと lock)。timed の run.lock を握るのはそのうち約 2 分。
- 別の場所に、12-13 までのデータで 2027 年用の束を本番と同じ手順で作る(limited の空回し 2 と同じ考え)。T1〜T4・E1〜E5・F1〜F2・C1・R1〜R3・§3.6 が通ること。所要時間を測る。
- その時点の規則の見込みを記録する。採否には使わない。本番の候補にはしない(研究の 11-08 までで作る案も、道具の予行にだけ使う)。
- 登録の予行: 作業用の写しで register を回し、差分の検査・両方の戻し・強制終了の後の再実行が働くことを確かめる。
- 予行にも、研究・replay・daily・limited live の編集禁止、束縛ファイルの release 手順、非開催日の学習、取得の承認と開催日 08〜19 時の取得禁止を当てはめる。

### 予行 1 の結果(2026-12-15・[rollover-2027-dryrun.json](rollover-2027-dryrun.json))
- 道具 `scripts/roi_loop/timed_v1/rollover.py`(check・ext・f・coef・rule・manifest)・テスト `test_rollover.py`(6 件)。
- 12-06 までのデータで、T1〜T4・E1〜E5・F1・F2・C1・R1・R2 がすべて合格した。
  - 旧期間の 4 表は研究の表と行の順・値・欠損まで一致。11-09〜12-06 の 3,828 頭は DB の出走馬とレース×馬番で過不足なし。
  - 2026 年の凍結部品(f の 5 seed・a・b・a0・r̂・r̂0)は、新しい表から作り直してバイト一致。
- §3.6 (3) 年の境: 継ぎ目を 11-21・11-09(12-06)、11-01(11-15)に置いても、1/1 のときと 115 列すべて一致。
- 規則の見込み(採否に使わない): 2026 年と同じ(期待値 > 0.9・20 倍以下・補正あり・1 頭)。
- 所要: 表 約 10 分・f 5 seed 約 7 分・ほかは各 1 分以内。
- 残り: §3.6 (2)(4)(run.py のパッチの後)・登録の予行。→ どちらも 12-15 に済み(§5.1 の「2027 年の経路」・§7.1)。

## 8. 利用者の判断(2026-12-15「3 点とも推奨どおり」で決定)
- U1 承認: F の確定版 SED を 12-31 16 時以降に 187 と同じ形式で 1 回取り込む。
- U2 対応する: 複数頭の規則に精算まで対応する(§5)。
- U3: コードの変更(run.py・API・画面)は写しで作ってパッチにし、12-21〜12-24 に入れる。それまで本番の run.py・timed.py は編集しない(lock に入っている)。凍結の道具は run.py が読み込まない新しいファイルなので、先に作ってよい。

### 決定前の記録
- U1: F(12-26・12-27)の確定版 SED を、12-31 16 時以降に 187 と同じ形式で 1 回取り込むこと(新しい取得・limited と共通)。
- U2: 1 レース複数頭の規則に対応するか、選ばれたら止めるか。推奨は対応(spec §2 で「選ばれうる」とした)。2003 年以降の第 6 回では、前日の規則は毎年 1 頭だった。
- U3: コードの変更(§5)を入れる日。推奨は 12-21〜12-24(開催の間の平日)。

## 9. 残るリスク
- 2027 年の部品は 2027 年の行では照合できない(手順の照合だけ)。
- 11-09 以降の O は、版の違う KYI でありうる(監視はするが、選び直さない)。
- 1-04 の前日に初めて、`cut_history = 2027-01-01` と 2027 年の束の組み合わせが本番で通る(§3.6 (3)(4) で継ぎ目は先に確かめる)。

## 10. Codex レビュー(2026-12-15)の扱い
1 回目は標準入力待ちで止まった(`< /dev/null` を付け忘れた)。2 回目の 10 点はすべて採用した。
| # | 指摘(重大度) | 扱い |
|---|---|---|
| 1 | base と frames の取り違え(高) | 採用。§3.3 を `frames(("prev",))` に直し、価格の 2 ファイルの sha を固定 |
| 2 | 開催日がそろうだけでは母集団を保証しない(高) | 採用。T3 をレース×馬番の突き合わせと段階ごとの記録に |
| 3 | 血統窓の延長で旧期間が変わりうる(高) | 採用。T1 を旧期間の厳密な照合の門に。空回し(窓 12-06)では一致していたが、12-31 で再確認する |
| 4 | 規則の入力の開始年と延長部分の検査(中) | 採用。E3 を 2002 年からに、R1〜R3・E4・E5 を追加 |
| 5 | KYI の版の説明の誤りと保証範囲(中) | 採用。§3.5 で経路の照合と版の監視を分けた |
| 6 | 年末の確定版 SED が本番に届かない(高) | 採用。§4 を新設。U1 を取り込みの手順まで広げた |
| 7 | golden は回帰の検査にとどまる(中) | 採用。§3.6 (3)〜(5) を追加。年の境は cut_history を年の途中に置いて先に確かめる |
| 8 | 複数頭・補正なしが精算と期待値まで届いていない(高) | 採用。精算の単位・ev の定義・pick の互換を §5 に |
| 9 | API の manifest 照合の条件と信頼の範囲(高) | 採用。表示の条件 5 つと世代の照合を §5 に |
| 10 | 登録の失敗後の整合(高) | 採用。§6 を合同の登録・事前の lock・戻し先の組み合わせ・台帳の追記に |

## 11. 12-31〜1-03 の通しの手順(2026-12-16 作成・Codex 9 点を反映・日付つき)
limited の手順書(`docs/roi-loop-20261211/limited-v1-rollover.md`「年末の手順」)・本書 §3〜§6・3 つの道具を、実行の順に並べたもの。
各段は前の段の合格が条件。合格は終了コードだけで決めず、各段の出力(検査の JSON の `ok` など)を見る。止まったら先へ進まず原因を見る(許容を広げない)。
前提: 12-21〜24 にパッチを当て終えていること(`run.py golden-day`・`register_year.py` はパッチ後の run.py にしかない)。

| 段 | いつ | 何を | 目安 |
|---|---|---|---|
| 0 | 12-28〜30 | DB に 12-26・27 の出走と結果・払戻が入っていること | — |
| 1 | 12-31 16:00 以降 | F の確定版 SED を取り込む(U1・このセッションが担当) | 1 分 |
| 2 | 1 の後 | limited の合成保存庫 → 表 → 血統表 → 前年の表との照合 | 約 15 分 |
| 3 | 2 の後 | limited の 5 seed と manifest → 2026 年の日の再生 → limited の登録の事前検査 | 約 10 分 |
| 4 | 3 の後 | timed の 2027 年の部品 | 約 25 分 |
| 5 | 4 の後 | 原入力からの golden の日(1 回だけ) | 数分 |
| 6 | **1-02 11:00 以降(本番)**・1-03 午前は再試行の枠 | 合同の登録 → 登録後の稼働の確認 | 約 5 分+確認 |
| 7 | 1-03 19:00〜24:00 | 1-04 の前日の取得と判断を見守る | — |

### 段 1
```bash
live/.venv/bin/python scripts/roi_loop/timed_v1/formal_f.py check 2026-12-26,2026-12-27
```
```bash
live/.venv/bin/python scripts/roi_loop/timed_v1/formal_f.py capture 2026-12-26,2026-12-27 --approved U1
```
- 合格: 両日の `source.json` があり、出力の `verify` で両日とも timed・limited_daily が true(p187 は 12-27 が `no_native_yet` でよい)。片方だけ取れた後の再実行では、取れた日は送らずに検査だけになる。
- 待つ・やり直す(各日 4 回まで。残りは check の `control.attempts` で見る):
  - `NOT_PUBLISHED`(404): 公開待ち。時間を置いて同じ命令。
  - `NOT_SEALED` の理由が `PAST_FORMAL_DETAIL_UNAVAILABLE`: 確定版の詳細が未公開。時間を置いて同じ命令。
  - `NOT_SEALED` の理由が `DB_*`・`SED_NOT_IN_DB`: DB の取り込み待ち(SED を取り直しても直らない)。DB を確かめてから同じ命令。
  - `TERMINAL`: 止める(供給元の拒否・送った後の不明)。自動では送らない。

### 段 2・3(limited。登録はまだしない)
```bash
training/.venv/bin/python scripts/roi_loop/limited/raw_union.py build 2026-12-31 --out artifacts/roi_loop/limited/raw-2026
```
- 合格: manifest の `missing` が空。12-26・27 の SED の出どころが formal-sources(段 1 の受領と同じ sha)。
```bash
nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/table.py build 2027 --raw $PWD/artifacts/roi_loop/limited/raw-2026
```
```bash
nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/table.py pedigree 2027 --raw $PWD/artifacts/roi_loop/limited/raw-2026
```
```bash
nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/table.py parity_prev 2027
```
- 合格(足す確認・Codex 5): 表の最後の日が 2026-12-27 で、12-26・27 が表にある。11-09〜12-27 の全開催日(公式の暦)が表にあり、各日の出走馬が DB の出走馬と一致(段 4 の T3 もこれを見るが、T3 は表の最後の日までしか見ないので、最後の日が 12-27 であることを先にここで確かめる)。
```bash
set -e; for s in 1 2 3 4 5; do nice -n 10 training/.venv/bin/python scripts/roi_loop/limited/freeze.py train "$s" 2027; done
```
```bash
training/.venv/bin/python scripts/roi_loop/limited/freeze.py manifest 2027
```
```bash
training/.venv/bin/python scripts/roi_loop/limited/live.py replay 2026-02-01 2026-06-07 2026-11-15 2026-11-30 2026-12-06 --year 2027
```
```bash
cp artifacts/roi_loop/limited/replay.json artifacts/roi_loop/limited/replay-2027.json
```
```bash
training/.venv/bin/python scripts/roi_loop/limited/register_year.py check 2027
```
- 表を作り直したときは、段 3 以降の前の成果物・検査を使わず、5 seed すべてを今回作り直す。

### 段 4(timed の部品。出力は `artifacts/roi_loop/timed-v1/models/2027/`・どの lock にもまだ入らない)
```bash
nice -n 10 training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py check 2027 --db
```
```bash
nice -n 10 training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py ext 2027 --db
```
```bash
set -e; for s in 1 2 3 4 5; do nice -n 10 training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py f "$s" 2027 --twice; done
```
```bash
nice -n 10 training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py coef 2027
```
```bash
nice -n 10 training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py rule 2027
```
```bash
training/.venv/bin/python scripts/roi_loop/timed_v1/rollover.py manifest 2027
```
- 合格: manifest が書けること。manifest は次をすべて求める(12-16 に道具へ足した): check・ext・coef・rule・f_1〜5 の `ok`、全 seed で F2(`--twice`)が合格、rule の R1・R2・R3(R3 = 2026 年の行ごとの 36 候補のマスク `rule_masks_prev.parquet` と候補×日の購入数・払戻・的中数 `rule_daily_prev.parquet` を保存し、合計が統計と一致)、すべての検査が今の表で作られたこと(`table_id`)、各 seed のモデルのファイルが報告の sha と同じこと。
- 規則は採否に使わない。`rule = null` なら 2027 年は買わない年として登録する(段 7 の見方が変わる)。

### 段 5
```bash
training/.venv/bin/python scripts/roi_loop/timed_v1/run.py golden-day 2027
```
- 2 回目は `GOLDEN_DAY_EXISTS` で止まる(正しい)。入力(表・部品)を変えたら、golden の日のファイルを消すのではなく、作り直す範囲(段 4 から)を決めてからにする。

### 段 6(利用者の承認を取ってから・非開催日)
- 窓: 変更を始めるのは 11:00 以降・18:30 より前(18:30 ちょうどは拒否)。apply は事前検査をやり直し、ロックを最大 15 分待ち、待った後にも時刻を確かめる。**本番は 1-02 の昼**。1-03 の午前は再試行の枠で、夕方に始めることを通常の予備にしない。稼働の確認まで 19:00 より前に終える。
```bash
training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py check 2027 --first-day 2027-01-04
```
```bash
training/.venv/bin/python scripts/roi_loop/timed_v1/register_year.py apply 2027 --first-day 2027-01-04
```
- 合格(`registered` だけでは足りない・Codex 3): 結果の `state_refreshed` が true・今の timed の lock の sha と state の `lock_sha256` が同じ・state の heartbeat が新しい(5 分以内)・timed と limited の両方で整合が空・台帳の行が送れている(`ledger_done.json`)。
- 失敗したときの戻り先:

| 状態 | 戻り先 |
|---|---|
| `registered` だが台帳だけ送れていない | `register_year.py ledger 2027`(配備はやり直さない。apply をもう一度呼ぶと `ALREADY_REGISTERED`) |
| `registered` だが state が新しくならない | 監視の回(5 分ごと)を待って確かめる。整合が空でなければ理由を見る |
| 途中で止まった・`LIMITED_PARTIAL` | その回の作業の置き場(`artifacts/roi_loop/timed-v1/register/2027/<回>/`)の stage.jsonl を見て `register_year.py restore <置き場>` |
| `fallback`(limited 2027 + timed 2026) | limited は登録済みのまま。timed の原因を直して段 6 をもう一度(limited の表は固定の対象なので、段 2 から無条件にやり直さない) |
| `rollback`・`refused_limited` | 「その回の前」に戻る(fallback の後の再試行なら limited は 2027 のまま)。実際の戻り先を check で確かめてから原因の段へ |
| `ROLLBACK_NOT_CLEAN` | 先へ進まない。`restore` と整合の確認 |

- 1-03 19:00 までに登録できないと、未登録の年は取得もしないので 1-04 の前日の判断は出ない(登録した後の開催日から再開)。

### 段 7(1-03 19:00〜24:00・見守る)
- 前提の順(Codex 4): 219 第 1 段(2027 年の延長)が当たっていること → 209 の前日の自動実行が 1-04 分の出馬を取り込み、DB と一致(READY)→ timed は保存済みの入力か DB のレースがあって初めて取得を始める。
- 見ること: 19:00 以降に timed の取得が始まる → 23:25 より前に KYI・BAC・UKC・7 日前の SED(1-04 の 7 日前は 12-28 で開催なし)がそろう → 23:30 以降に判断と公開 → 表示。
- `rule = null` の年は、取得・判断のファイルが無くても正常(表示は NO_BET_YEAR)。

### ほかの作業との順
- 219 第 2 段 a(model180・187 の年またぎ・1-02〜03 予定)は別のセッション。固定のファイルは重ならず、ロックの順で待ち合いもしない(Codex 確認)。重い処理を同時に走らせないよう、段 2〜5 は 12-31 夕方〜1-01 に済ませる。
- timed の 5 分ごとの監視と limited の 1 分ごとの監視は止めない。登録の後の heartbeat の確認は省かない。
- 12-28〜1-03 は開催が無いので、開催日の朝・10 時のジョブの時間帯の制限には当たらない。

### Codex レビュー(2026-12-16・手順書)の扱い
- 9 点すべて採用: (1) F2 は `--twice` で全 seed・manifest が求める (2) `set -e` で途中の seed の失敗で止める・manifest が今の表と報告のモデルの sha を求める (3) 段 6 の合格に state・heartbeat・整合・台帳 (4) 段 7 に 219 第 1 段と 209 の前提 (5) 表の最後の日と F 両日の確認 (6) R3 の保存物を道具に足した(前は候補ごとの通年合計だけで、R3 の合格を名乗れなかった) (7) 段 1 の合格と理由ごとの待ち (8) 窓の書き方と本番日・再試行枠 (9) 戻り先の表。
- 時間の見積もり(段 4 の 25 分)は、予行の記録(F1・F2 込み 7.2 分)から不足なしと Codex も確認。
- 段 4 の予行(2026-12-16・dry2027 の部品・12-06 までのデータ・手順書の命令どおり `set -e` と `--twice`): 21 分で全段合格。check・ext・coef・rule・f_1〜5 がすべて ok、全 seed で F1(凍結の 2026 年とバイト一致)と F2(2 回でバイト一致)、R3(マスク 44,846 行・候補×日 3,780 行・105 日・合計が統計と一致)、全検査の table_id が同じ。manifest は 12-15 の予行と同じ規則(0.9・20・補正あり・1 頭)・golden 44 行。わざと崩した 2 例(coef の報告だけ別の表の世代・seed 3 の F2 なし)で manifest が `CHECKS_FROM_ANOTHER_TABLE`・`F2_NOT_RUN_OR_FAILED` で止まり、戻すと同じ sha(3c8882fa…)の manifest が再び書けた。

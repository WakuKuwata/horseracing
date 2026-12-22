# horseracing-training

単一 win **LightGBM** を Feature 003 の Predictor 契約として学習・校正・評価・採用・保存する
パッケージ。`db` / `features` / `eval` にパス依存。

## JRDB本番候補の半年再学習

芝・ダート共通の平地モデルと障害モデルの学習基準日は、日本時間の1月1日と7月1日。
平地は同じ特徴量が揃う2016年以降、障害は2007年以降の履歴を蓄積して学ぶ。
各半期の直前12か月は確率調整に使い、結果の採用は基準日の8日前まで。
当日のJRA単複オッズは予測入力に含めない。
平地の標準レシピは1本あたり15葉まで、1葉あたり最低180出走、82本の木を使う。
2023〜2026年と保存朝の検証に基づき採用し、根拠のハッシュは各学習の登録に記録する。

リポジトリのルートから本番候補を生成する。

```bash
live/.venv/bin/python -m scripts.jrdb_archive200.stable_production_training plan
live/.venv/bin/python -m scripts.jrdb_archive200.stable_production_training train
```

標準の保存先は `artifacts/source-exclusive180/stable-forecast/training/<半期の基準日>/small-leaves-v1/`。
学習済みの木、入力仕様、学習・確率調整の日付と元データのハッシュを保存する。
配信への採用は候補生成と別の工程。平地は共通モデルの再学習で、v16の専門モデルの組み直しは別途行う。

2026年後半の初回学習には検証済みのローカル投影を使う。後続半期はその期のJRDB投影を更新し、
`train --inputs <manifest.json>` で渡す。入力マニフェストは `projection_sha` で封印する。
スキーマは `stable-production-training-inputs-v1`、`source` は `JRDB`、
`same_day_jra_odds_in_predictors` は `false`。 `families.flat` と `families.obstacle` は
それぞれ `path`、`sha256`、`covered_through`、入力列を定義した `contract` を持つ。
入力の照合には `contract.numeric` と `contract.categorical` を使う。
`upstream` に原本・投影の来歴ファイル、`official_calendar` に検証済み公式開催日証跡を
`path` と `sha256` で記録する。開催日証跡は最新データの点検に使う。

芝向けの本番候補 `rival-context-blend-v2` は、対戦情報と脚質を使うモデル75%と、
対戦情報を使うモデル25%を組み合わせる。各モデルで確率調整を済ませ、全出走馬の確率を
芝レース単位で混合する。2本とも同じ半年周期で全平地レースから学習する。
2026年後半の候補については、検証済みの学習成果物を照合して登録する。

```bash
live/.venv/bin/python -m scripts.jrdb_archive200.stable_turf_blend_production_training plan
live/.venv/bin/python -m scripts.jrdb_archive200.stable_turf_blend_production_training train
```

次の半期からは `train --inputs <manifest.json>` で、共通の入力に加えて
`turf_projection` を渡す。JRDB由来の追加列を、平地の出走馬キーと同じ集合で保存し、
`path`、`sha256`、登録済みの順序の `columns`、`source: JRDB`、`history_lag_days: 7` を記録する。
保存先は `artifacts/source-exclusive180/stable-forecast/training/<半期の基準日>/rival-context-blend-v2/`。

芝の `rival-context-course-transport-v3` は `rival-context-blend-v2` の予測に、予測時点の
コース・距離別の過去走を使って学習した着順確率の調整を加える。各レースの勝率・連対率・
3着内率の合計を保ち、当日のJRA単複オッズは期待回収率の計算に使う。

```bash
live/.venv/bin/python -m scripts.jrdb_archive200.stable_turf_transport_production_training train
```

次の半期は先に同じ半期の `rival-context-blend-v2` を学習し、`--history-inputs <manifest.json>` を
指定する。過去の前向き予測、JRDBの出走時特徴量、確定着順と複勝のラベルを照合したParquetを
`stable-turf-transport-history-v1` のマニフェストで参照する。マニフェストには前身レシピ、
履歴範囲、同時点オッズを予測入力に含めていないこと、入力のハッシュを記録する。
2026年後半の検証済み成果物は `artifacts/source-exclusive180/stable-forecast/training/2026-07-01/rival-context-course-transport-v3/`。
学習レシピへの採用を記録し、配信は補正を含めた比較で判断する。

芝の `rival-context-three-year-v4` は、3年分の全芝レースで確認した11層をv3に順番に重ねる。
各層の半期推定には基準日の8日前までに確定した着順を使う。当日の単複オッズは予測入力に含めない。

```bash
live/.venv/bin/python -m scripts.jrdb_archive200.stable_turf_three_year_production_training plan
live/.venv/bin/python -m scripts.jrdb_archive200.stable_turf_three_year_production_training train
```

2026年後半の成果物は `artifacts/source-exclusive180/stable-forecast/training/2026-07-01/rival-context-three-year-v4/`。
次期の学習は、同じ半期の `rival-context-course-transport-v3` 成果物を用意し、
`train --history-inputs <manifest.json>` を指定して実行する。
`stable-turf-v4-forward-history-v1` マニフェストは `history_sha` を持ち、`source: JRDB`、`foundation`、
`covered_through`、`forward_predicted: true`、`same_day_jra_odds_used: false` と、`table` および `upstream` に
相対パスとSHA-256を記録する。Parquetには出走馬キー・各半期の時系列分割で計算したv3予測・
`prediction_anchor`・当時のJRDBカード特徴・確定着順と公式複勝ラベルを格納する。
照合済みの確率・学習投影とレポートが揃ったディレクトリから、
`live/.venv/bin/python -m scripts.jrdb_archive200.stable_turf_v4_history_packet --source <dir> --output <dir>` で
このマニフェストを生成できる。
1月と7月の学習は上のCLIで実行する。

芝の100周検証の最終案は `stable_turf_campaign_shadow` で非公開の比較候補に登録する。
`rehearse --date YYYY-MM-DD` は保存朝の原本から予測を再現する。`capture --date YYYY-MM-DD` は
登録後の開催日の09:00までに取得したJRDB原本で、配信中のv16、採用済みv3、候補を同じ補正経路に通す。
`score` は発走前に保存した予測を公式確定結果と照合する。

ダート用の `dirt-finish-margin-blend-v1` は、平地の標準モデルと、上位馬の着差がはっきりした
レースを学習時にやや重く扱うモデルを、確率調整後に50%ずつ混ぜる。両モデルとも半年ごとに
全平地レースで再学習し、混合はダートの全出走馬が揃ったレースに適用する。
着差の計算に使う確定走破時計と異常区分は学習専用で、予測列には含めない。

```bash
live/.venv/bin/python -m scripts.jrdb_archive200.stable_dirt_production_training plan
live/.venv/bin/python -m scripts.jrdb_archive200.stable_dirt_production_training train
```

保存先は `artifacts/source-exclusive180/stable-forecast/training/<半期の基準日>/dirt-finish-margin-blend-v1/`。
2026年後半の学習には検証済みのJRDB投影を使う。次の半期からは `train --inputs <manifest.json>` で
平地と障害の共通投影を指定し、同じマニフェストの `flat_result_teacher` に `source: JRDB`、
`path`、`sha256`、`fields: [finish_time, abnormal_code]` を記録する。Parquetには学習対象の
各出走馬のキーと2列を格納し、取得できない値は欠損で表す。当日のJRA単複オッズは期待回収率の計算で使う。
この学習レシピの採用記録に `serving_activation: false` を保存する。配信の切替には本番補正を含めた検証が必要。

ダートの配信候補は `stable_dirt_margin_shadow` で登録する。`prepare` は候補の学習成果物と
現行v16の配信設定を固定する。`rehearse --date YYYY-MM-DD` は既評価の保存朝を再生し、
`capture --date YYYY-MM-DD` は登録後の開催日の09:00時点のJRDB原本から両モデルを同じ補正経路で計算する。
`capture` は発走前に完了した組だけを記録する。`score` は `capture` で保存した予測を公式確定結果・払戻で採点する。
出力は `artifacts/source-exclusive180/stable-dirt-margin-shadow-20261203-v1/` に保存する。

## 設計の要点

- **母集団 / ラベル**: started 全頭。`win = 1` iff `result_status='finished'` かつ `finish_order==1`、
  それ以外は 0（DNF=stopped/disqualified 含む）。評価採点用の `labels.derive_labels`（finished-only）
  とは別物で、学習はこれを再利用しない（`dataset.py`）。
- **特徴量**: Feature 004 の `model_input_features()` のみ。as-of（race_date < R）で leak-safe。
  全レースを一度だけ matrix 化してキャッシュ（履歴は行ごとに as-of なので将来レースに依存しない）。
  結果確定 odds/popularity・`ResultMarket` はモデルが一切参照しない（リーク検査 `test_leak.py`）。
- **校正（最重要）**: 校正器（既定 **Platt** / isotonic 可）は **train 内の時系列 held-out** だけで fit。
  race 単位で時系列分割し、同一レースが model-fit と calibration-fit に跨らない。valid/test は一切
  参照しない（INV-T3、035/036 の再発防止）。退化スライス（単一クラス等）は identity+clip に fallback。
- **推論順序（INV-T1）**: `raw win → 校正 → clip([eps,1-eps]) → レース内正規化(Σwin=1) → Harville top2/top3`。
  Harville は `horseracing_eval.baselines.harville_topk` を再利用し market baseline と同一導出。
  これで `0<=win<=top2<=top3<=1`・Σ 許容内を機構保証。
- **採用ゲート**: 従来のLogLoss/ECE比較だけではACTIVEにしない。通常昇格には、確認評価のADOPT、
  完全な部分群保証、候補・比較基準それぞれについて評価時と登録時の実学習契約一致、
  登録時の本体SHA一致を要求する。
  探索結果・必要な証拠がないモデルはcandidateとして保存する。統計閾値は変更していない。
- **保存（スキーマ変更なし）**: `model_versions` に upsert（`metrics_summary` + `weights_uri` +
  `calibrator_uri`）し、`artifacts/model_versions/{model_version}/` に `model.txt` /
  `calibrator.pkl` / `metadata.json`（seed/params/fold 境界/校正方式/feature_version/feature hash/
  git sha）を書く。保存する成果物は **全履歴で学習した serving モデル**、報告指標は walk-forward。

## CLI

```bash
cd training
uv sync
export DATABASE_URL=postgresql+psycopg://...   # 取込済み + baseline 保存済み DB
uv run python -m horseracing_training train-evaluate \
    --first-valid-year 2008 --calibration platt --ece-threshold 0.05 \
    --baseline uniform --model-version lightgbm-win-v1 --artifacts-dir artifacts
```

walk-forward で fold ごとに LightGBM 学習 + train-only 校正 → harness 評価 → baseline と比較 →
採用判定 → `model_versions` + artifacts に保存。label 別指標と採用結果を表示。

### 通常昇格の証拠

新しい `paired-eval --confirmatory --gate-config ... --gate-config-hash ... --from ... --to ...`
出力には `promotion_evidence_v1` が入る。標準評価と体重情報別評価の両経路で、探索・動作確認の
出力は `eligible_for_verdict=false` / `can_adopt=false` とする。既存のrecipe hash、凍結設定、
過去の評価結果は書き換えない。

登録時には、実fitの特徴列・版、seed、params、TE、校正方式・分割・OOF数、体重mask等を
`fitted_training_contract_v1` として保存する。walk-forwardと最終fitは学習期間が異なるため
booster自体のSHAは一致させず、この学習契約を比較する。HPOではデータごとのbest paramsの差を
許し、同じ順序の解決済み探索候補・seed・分割数を比較する。HPO以外のparamsは実値で一致を要求する。
model・calibrator・preprocessor・metadataのSHAは登録時に別途固定し、通常昇格の計画時と実行時に
実ファイルを確認する。昇格記録にも候補・旧ACTIVEのbindingとgate config hashを残す。

対象は標準 `LightGBMPredictor` とisotonicの標準 `OofCalibratedPredictor`。
派生builder、market/EV/教師変調等の未対応手順、必要なfit情報がない旧artifactを同じ手順と推測しない。
来歴を持たない旧モデル／旧reportも、理由を明示する `promote-model --override-reason ...` による
例外昇格・rollbackは引き続き利用できる。

既存ACTIVEがいる場合、`train-evaluate` の通常登録はcandidateに止め、切替は
`promote-model --model-version ... --verdict ... --apply` で行う。比較基準はその時点のACTIVEと照合する。
ACTIVEと同じmodel-versionへの再登録はファイル書込み前に拒否する。登録と昇格のDB遷移は同じ
テーブルロックで直列化し、計画後にACTIVEや登録本体が変わった場合は再計画を要求する。

### US4: ハイパラ探索 + OOF target encoding（opt-in）

```bash
uv run python -m horseracing_training train-evaluate \
    --first-valid-year 2008 --hpo --target-encode \
    --baseline baseline-uniform-v1 --model-version lightgbm-win-us4
```

- `--hpo`: model-fit 行だけで expanding・race-level CV を回しハイパラ選択（valid/test 不使用）。
- `--target-encode [COLS]`: 指定列（既定 `jockey_id,trainer_id,venue_code`）を **leak-safe** に
  target-encode。学習行は OOF（自分のラベルで自分を encode しない）、校正/推論行は model-fit のみで
  fit した最終エンコーダを apply。prior（model-fit の win 率）を OOF/最終/推論で共有。**HPO の CV では
  各 fold の train 側だけで TE を再 fit**（fold 漏れ防止）。学習ラベルは started-all/DNF=0（評価採点の
  finished-only TE は流用しない）。
- 既定は両方 OFF（検証済み MVP 経路を bit 単位で維持）。実データ 2007→2008 では HPO+OOF が MVP に対し
  win LogLoss 0.2388→0.2281、top2/top3 も改善（2 回実行で指標完全一致＝決定論）。

## テスト

```bash
cd training
uv run pytest tests/unit       # 整合性・校正 fold 漏れ・ECE 改善・採用ゲート・HPO/OOF（Docker 不要）
uv run pytest -m integration   # 実 DB（testcontainers）で学習→評価→保存・決定論・リーク検査
```

最重要テスト: `tests/unit/test_calibration_foldleak.py`（校正 fold 漏れ）、
`tests/unit/test_consistency.py`（確率整合性）、`tests/integration/test_train_eval.py`
（baseline 超え + 校正が valid 不変）。

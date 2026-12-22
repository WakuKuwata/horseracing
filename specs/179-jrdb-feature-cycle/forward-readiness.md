# 179 前向き入力・接続の準備結果と手順

**同日追記・現在の入口**: 利用者の本番採用指示を受け、[本番採用計画](../../docs/plan/jrdb179-production-adoption-20261115.md)を追加した。研究用predictの11/8上限が将来推論にも掛かる問題を独立監査で検出し、元研究sourceを変えずnative adapterへ分離した。現在は `runtime-v3/registration.json`、identity `6aff2b7fe93c420e061da66f71fe19ea385112772689fc24efef4864277657b1` を使う。以下のv2準備結果は当時の証跡として保持し、v2を現在有効な将来推論経路とは扱わない。12日検証は引き続き未実施であり、今回の例外採用と分ける。

2026-11-15。元の学習・保存モデル・歴史採点は変更しない。新規fit、本番表示切替、自動起動、実horizon登録は行っていない。

## 解消した事項

| 項目 | 実装・確認 |
|---|---|
| T2指数の根拠 | 公式定義・訂正告知の保存資料、独立review、当日CYB/KYIのZIPとmember、選択版、decode値、取得・処理時刻を照合するresolverを追加。監査フラグだけでは解禁しない |
| 09:00封印 | 実入力とmanifestのfsync完了後にも時刻を確認。09:00を越えた入力はcompletion witnessを作らず、推論側も拒否 |
| 馬ID | KYIの公式ID・馬番・馬名と、既存master/mappingの全alias条件を一貫した読取snapshotで照合。業務IDを書き換えず研究用bridgeで接続 |
| 実ID確認 | 10/31の朝23レース295頭、判断記録21レース265頭で全件接続。うちalias対象はそれぞれ190頭・181頭。これはID照合の確認であり、当時原版の証明ではない |
| 接続権限 | 専用observerを作成。7表38列だけSELECT、DML不可、read-only/RR、10秒statement・1秒lock timeout。通常処理にowner fallbackなし |
| source/model | 元26 sourceの登録版とモデルを保存し、新しいforward runtimeで現在の実行sourceを別に固定。未使用の永続化関数だけが異なるmarket_evは元登録版を凍結して推論に使用 |
| 基準77列 | 既存174の同じ凍結入力を両armへ渡す。実295頭の同一入力確認で数値差0、カテゴリ・欠損一致。元の歴史学習SQL全体の同一性を証明したという意味ではない |
| quote接続 | V5の年・15seed・manifest SHA・全field・保存予測差≤1e-12・同一価格・quote後30秒以内/発走前を検査。候補とB179を同じ入力で推論 |
| 開始入口 | 実資格確認→将来12日を手動登録→当日の観測、を接続。準備や資格確認から自動でhorizonを開始しない |

T2の公開根拠は[調教指数](https://jrdb.com/manual/training-analysis/workout-index)、[仕上指数](https://jrdb.com/manual/training-analysis/condition-index)、[訂正告知](https://jrdb.com/notices)。保存した公開本文とreviewの範囲は将来の日次原版に限る。供給者の非公開計算式を独自再現したという主張はしない。過去の訂正済みarchiveをpoint-in-timeへ格上げしない。

## 現在の状態

`PREPARED / WAITING_ORIGINAL_INPUT`。これから公開される当日の真正な日次原版と、当日に保存されるV5 DecisionQuoteが必要。過去入力を今日の原版として扱わない。

有効な実行登録v2のidentityは `6200bdb4ed327f3df36408e0ad2dad349ad7c7f6e9af109fad0d2898696752f5`。元学習26 sourceと現在のforward80 sourceを区別し、45モデルに関する107ファイルを確認した。45モデルのwarm loadは実機0.23秒。121テスト（新CLI系68、live系53）とruff、既存wrapperのbash構文検査がPASS。既存wrapperの実効間隔10秒も確認した。異なるtests packageのconftest名が衝突するため、scripts/live試験は別processで実行する。

v1準備登録と監査は保存した。v2ではstatusレポートを `forward-reports/` に分離し、旧settle/handoffの観測record検索へ混入しないことを追加検証して再固定した。実観測開始後のhorizon変更ではない。

11/15の実DB資格確認は `eligible_records=0`、理由は `NO_ORIGINAL_0900_INPUT_SEAL` と `NO_SAVED_V5_DECISION_QUOTE`。11/21取得dry-runは0要求。実horizonファイルはまだ作成していない。実HTTP認証/公開前の日次データの存在はこのdry-runでは確認できない。

主要証跡は `artifacts/jrdb-feature-cycle179/operations/forward-preparation-20261115/` に保存する。

- `index-evidence/approval-anchor.json`：承認reviewのraw SHAを固定した入口。
- `provision/provision-receipt.json`：専用role/profileと既存権限不変の確認。
- `runtime-v2/registration.json`：現在有効な実行登録。学習登録と区別し、source、runtime、45保存モデル、監査資料を固定。
- `same-input-parity.json`：295頭の同じ朝入力での基準列確認。
- `capture-static-preflight.json`：credential形式・共有gate版・5秒間隔を確認。会員認証の実HTTP成功を意味しない。
- `validation-v2.json`：試験・実接続・source/model検証と未開始状態。
- `independent-final-review-v2.json`：登録と準備結果の独立監査。
- `artifacts/jrdb-feature-cycle179/operations/identity-bridge-20261115/replay-v2/`：実ID照合と独立検算。

会員原本・実値・生quote・認証情報はprivate artifactに保持する。研究追加特徴量の保存先はParquet/JSON/CASであり、業務DBに新しい特徴列やID変更は加えない。

## 最初の資格確認

すべてリポジトリrootで手動実行する。以降の例は既存policyが承認している11/21を対象とする。日付承認はJRAの当日開催・出馬表が既にDBにあることの代用にはならない。レース・馬番・発走時刻は既存の出馬表取込で事前に用意する。

```bash
live/.venv/bin/python -m scripts.jrdb179_forward verify-runtime

# dry-run。原本取得なし、共有HTTP gateにも触れない。
live/.venv/bin/python -m scripts.jrdb179_forward capture \
  --date 2026-11-21 \
  --output /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-cycle179/operations/forward-preparation-20261115/dry-20261121
```

実取得は11/20 19:00〜11/21 09:00 JSTだけ。既存private JRDB profile、共有5秒gate、起動検査を使い、KYI/CYBの既知日次endpointを各1回要求する。掲載一覧で存在を確認したという虚偽の証拠は付けない。404/認証拒否でも要求枠を消費し、自動再試行しない。

```bash
live/.venv/bin/python -m scripts.jrdb179_forward capture \
  --date 2026-11-21 \
  --output /Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-feature-cycle179/forward-capture/2026-11-21 \
  --send
```

当日朝、09:00より十分前に既存174 captureを起動する。174は起動時に朝featuresを保存し、その後各レースのquoteを待つ。**V5を明示**する。これは174が保存する判断記録のモデル指定であり、製品表示モデルの変更ではない。既存wrapperにcapture引数の転送を追加した。情報源の共有間隔をpolicyから継承し、既存writer接続を使う。179の専用observerに書込み権限を足さない。現在のpolicyの取得元を勝手に切り替えない。既存morning手順でrobots鮮度も確認する。

```bash
scripts/near_post_ops.sh check 2026-11-21
scripts/near_post_ops.sh capture 2026-11-21 \
  --ensemble-dir /Users/kuwatawaku/workspace/horseracing/artifacts/market_ev/mev-ens15-jrdb-v5
```

174が出力した**そのprocessの** `features-<SHA12>.parquet` を指定して、09:00までに追加特徴を封印する。別processで朝特徴を再生成して入れ替えない。下の `SHA12` は実ファイル名で置換する。

```bash
live/.venv/bin/python -m scripts.jrdb179_forward freeze \
  --date 2026-11-21 \
  --morning artifacts/near_post/2026-11-21/features-SHA12.parquet \
  --capture artifacts/jrdb-feature-cycle179/forward-capture/2026-11-21/capture.json \
  --decode artifacts/jrdb-feature-cycle179/forward-capture/2026-11-21/decode.json
```

`freeze` が返す `input_manifest` を使い、最初のquoteより前から資格確認observerを手動起動する。45モデルを先にloadし、実quoteを読んで推論する。最初の有効確認で終了し、horizonは開始しない。再開時は完了receiptを再利用し、同じquoteを再推論しない。

```bash
live/.venv/bin/python -m scripts.jrdb179_forward qualify \
  --date 2026-11-21 --input /実際の/qualified-input.json --watch
```

成功した資格確認のJSONは `forward-qualification-watch/<operational_SHA>/<日付>/result-<quote_ID>.json`。この中の `status=READY_FOR_FORWARD_REGISTRATION` と実recordを確認する。監査フラグだけの入力、遅着、ID不整合、別V5版、再現差、期限超過は合格しない。

## 将来12日を登録して観測する

資格確認に使った日は前向き成績へ含めない。11/21に実READYを得られれば、既存承認範囲内・2026年モデルで翌日以降の12日を固定できる。下の `QUALIFICATION.json` は実READY結果のパスで置換する。

```bash
live/.venv/bin/python -m scripts.jrdb179_forward register-forward \
  --qualification /実際の/QUALIFICATION.json \
  --dates 2026-11-22 2026-11-23 2026-11-28 2026-11-29 \
          2026-12-05 2026-12-06 2026-12-12 2026-12-13 \
          2026-12-19 2026-12-20 2026-12-26 2026-12-27
```

11/22以降に初めてREADYとなった場合、現承認日・2026年モデルだけでは将来12日が不足する。過去日・資格確認日を埋め足さず拒否する。追加日/年モデルは別登録が必要。

登録済み各日にも、前節と同じ日次取得・既存174朝入力・09:00封印を行う。その日の最初のquoteより前に、次を手動起動する。`horizon.json` は登録コマンドが返す候補パス、入力はその日のsealを指定する。

```bash
live/.venv/bin/python -m scripts.jrdb179_forward observe-forward \
  --candidate /実際の/horizon.json --date 2026-11-22 \
  --input /その日の/qualified-input.json

live/.venv/bin/python -m scripts.jrdb179_forward forward-status \
  --candidate /実際の/horizon.json
```

観測は19:00 JSTまで、同じ実quoteを各1回処理し、有効・拒否の両方を `shadow/<candidate_id>/<日付>/<race_id>.json` に保存する。元quote・DB・表示は書き換えない。朝sealの無い日は起動を拒否し、12日statusでは0 observedの不足日として残る。再開は既存receiptを読み、過去quoteを再採点しない。

`forward-status` は日数/有効件数と欠測の確認だけで、NLL/校正/ROIの採点ではない。12日終端、別ラベル精算、最低300点と元の採用基準、175互換確認はT083/T084として引き続き必要。探索unionに単体の有意性を流用しない。

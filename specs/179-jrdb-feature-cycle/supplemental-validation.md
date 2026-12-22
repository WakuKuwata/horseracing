# 179 V5補足比較と朝入力の運用準備監査

**確認日**: 2026-11-15  
**元batch**: `36a14046f9f6045f65ab9278`  
**範囲**: 保存モデルによる補足比較とread-onlyの接続確認。新規学習0、本番設定・業務DB・元179登録/採点artifactの変更0。T083の前向き観測は開始していない。

## 結論

V5の保存120モデルで全対象を再予測し、V5・B179・T2＋M1を同一fieldで比較できた。今回の全361,944頭ではV5とB179の予測配列が完全一致した。T2＋M1はV5比でもNLL・raw logloss・Brier・ECEの点推定が改善している。選抜後の組合せであるため探索結果とし、統計的支持や正式採用へ格上げしない。

朝入力の77列と、同じ保存quoteの価格で3モデルを計算する構造は確認できた。一方、旧朝入力とcanonical IDの差、当日09:00の追加freeze・T2指数監査・V5版保存quote・observer権限・登録source版の整合が不足している。**運用準備は `INSUFFICIENT_FOR_FORWARD_START`** で、候補の互換確認済みフラグはfalseのままとした。

## 補足比較の固定条件

- 元の2019〜2026年8fold、各年のexact-year保存15seedを使用。新規fit・seed追加・再校正・候補変更なし。
- 完全fieldは361,944頭・26,198レース。主winner NLLは一着同着43レースを除く26,155レース。raw指標は同着も保持する。
- 保存された77基準列が179基準行と全対象で一致することを確認。ラベルは再予測の完了後に読み、元のsemantic SHAを照合した。
- V5は不足分だけを継ぎ足すのでなく全対象をnative再予測した。既存保存値のある361,359頭との最大差は1.67×10⁻¹⁶、各seedの最大差は1.11×10⁻¹⁶。
- 不足していた585頭・43レースはすべてラベル上一着同着で、主NLL対象は0頭だった。新たに計算した予測を「当時保存された予測」とは呼ばない。
- 元179の `V5_REFERENCE_FIELD_MISSING / INCOMPARABLE` は書き換えていない。この補足比較を別protocol/artifactとして保存した。
- 新しい主CI・支持判定・候補選抜は作らず、既読の修正版履歴による記述的比較とする。

## 同一対象での結果

| 指標 | V5 native再予測 | B179 | T2＋M1 |
|---|---:|---:|---:|
| winner NLL | 1.92470718 | 1.92470718 | 1.92293631 |
| raw logloss | 0.20356777 | 0.20356777 | 0.20344989 |
| Brier | 0.05746122 | 0.05746122 | 0.05744134 |
| ECE | 0.00111785 | 0.00111785 | 0.00100455 |
| 平均Σraw p | 1.00644914 | 1.00644914 | 1.01000210 |

| 差（候補−対照） | ΔNLL | Δraw logloss | ΔBrier | ΔECE |
|---|---:|---:|---:|---:|
| B179−V5 | 0 | 0 | 0 | 0 |
| T2＋M1−V5 | -0.00177087 | -0.00011788 | -0.00001988 | -0.00011330 |
| T2＋M1−B179 | -0.00177087 | -0.00011788 | -0.00001988 | -0.00011330 |

別実装のfloat32行列と保存Booster直読により120モデルを再予測し、主実装との最大差0.0を確認した。V5とB179の全対象予測は`array_equal=true`、最大差0.0。3モデルの主指標・年別・固定部分群・市場診断・3対比・closing-price proxyは、主採点を呼ばないNumPy別式でも一致した。

経済proxyは既定のraw p×確定オッズ>1.2・各100円。V5/B179は4,892点・回収率106.44%、T2＋M1は6,175点・110.29%。公式払戻は結合しておらず、当時のquoteで選んだ実績や実現収益の証明ではない。

## 朝入力・同一quoteの監査

対象は既存174の2026-10-31朝artifact（295頭・23レース、built_at 08:57:18 JST）と、同日の旧`mev-ens15-v1`保存DecisionQuote21件・265頭。DBは既存接続先のread-only transaction・timeout・限定SELECTで参照し、原値はprivate artifactにのみ保存した。

| 確認項目 | 結果 | 意味 |
|---|---|---|
| 朝データの77列・行列生成・native推論 | PASS | 既存朝行を3モデルが数値入力として受容する。値・時点の完全同等性を意味しない |
| 同一quoteの全頭・features SHA・価格 | 21/21 PASS | 同じ265頭と価格で3予測を計算できる |
| 旧v1の保存予測再現 | 21/21 PASS、最大差0.0 | 現行V5の保存予測再現とは別の証拠 |
| 3モデルwarm推論時間 | 最大0.354秒 | cold loadは0.481秒。実際のquote後30秒・発走前完了の過去証明ではない |
| V5版DecisionQuoteの保存予測一致 | INSUFFICIENT | 実V5 quoteが0件 |
| 77列の値・定義の全field同等性 | INSUFFICIENT | 下記ID差と同時点のV5入力証拠不足 |
| JRDB当日09:00追加freeze | INSUFFICIENT | 実point_in_timeのseal済みmorning manifestが0件 |
| T2指数の当時版・成分監査 | INSUFFICIENT | 必須の監査証跡がない |
| observer専用profile | INCOMPATIBLE | 接続先identityは一致するがDecisionQuoteのSELECT権限がない |
| 元登録と現在sourceのSHA | INCOMPATIBLE | 共有market_ev.pyの変更。関連8関数のAST一致は登録SHA gateの代替にしない |

組合せの追加列をすべて登録済みNAにした計算は構造probeだけに使用した。実JRDB特徴を利用した有効な前向き観測は0件で、`compatibility_audit.verified` はfalseのままである。

独立照合では元quoteの`created_at`が全21件で`captured_at`より約0.16〜0.33秒前だった。`created_at`はtransaction-defaultの時刻であり、推論や保存の完了時刻には使わない。private report内の`original_capture_saved_within_30s`カウンタは期限達成の証拠から除外した。これは元quoteを不正と判定したものではなく、実際の候補`computed_at`による確認は未成立のままである。

### ID・値の同等性

旧朝データは`nk:`付きsurrogate190頭と数字ID105頭。V5保存行との厳密なrace_id＋horse_id一致は104/295頭で、191頭が未一致だった。quote対象でも84/265頭一致・181頭未一致。race_id＋馬番による診断では294頭が対応し、そのうち190頭はID表現が異なる。残る1頭は現在DBの同ID・馬番で取消と確認でき、started限定の履歴recipeと整合するが、過去生成時の理由まで証明したとはしない。

190件は`nk:`のpayloadが数字IDと文字列上一致するが、既存の公式alias処理は同race・master/mapping/名前等の条件を持つ。引用した181 surrogateの現DB IdMappingもすべてunmappedであり、prefixの除去や推測写像は実行していない。全295朝IDは現在DBでも同じなので、朝データを読み直すだけでは解消しない。馬番crosswalkを主比較や予測入力へ使っていない。

厳密共通104頭だけの補助診断でも、非市場列に`prev_running_style`59頭等の差があった。朝と確定価格の市場列差は想定されるが、他の差は版・取得時点・供給範囲のどれによるか分離できない。元V5行の生成時SQL/source SHAも残っておらず、この部分集合の診断を全入力同等性へ格上げしない。

### T2指数のpoint_in_time gate

凍結builderは、`component_audited=true`、`revision_verified=true`、`index_component_audit_sha`、`index_revision_audit_sha`を要求する。証拠がないpoint_in_time入力では次の4列がNAになる。

- `jrdb179_workout_index`
- `jrdb179_finish_index`
- `jrdb179_week_before_index`
- `jrdb179_workout_minus_week_before`

2026年の実CYB結合39,816行で当該証跡が成立した行は0だった。historical_revised学習で使えた指数と、証拠のない前向き入力では情報量が異なる。単に09:00収集を起動すれば学習時のT2入力を再現できる、とは扱わない。

## 共有source更新への対応

最初の補足native再予測中、別作業が共有`market_ev.py`へ表示用publish処理を追加し、登録SHAとの差を検知して採点前に安全停止した。元source・protocol・8年分出力を保持した。

再実行は別のv2 protocolとし、登録SHAに完全一致するgit HEADの旧`market_ev.py`をprivate snapshotへ保存した。native loaderはこのsnapshotを明示importし、他25登録source/runtimeを厳密照合した。現在の共有sourceを戻したり、元登録を変更したりしていない。独立検算はproduction loaderを使わず別のencoderで実行した。

## 前向き開始前に残る作業

1. 既存公式alias規則に従う承認済みのID橋渡し、または明示登録した共通入力契約を整え、全field・77列の同等性を確認する。朝データの再読込やprefix除去だけで済ませない。
2. V5版DecisionQuoteと朝featuresを結び、保存予測との差≤1e−12を実例で確認する。専用observerの最小SELECT権限も整える。
3. T2指数の成分・改訂監査を成立させ、09:00までの取得・処理・freeze証跡を集める。成立しない場合は条件を緩めず、候補/特徴量を別実験として再検討する。
4. 使用sourceの版を隔離・固定し、互換性audit成立後に候補と12開催日を事前登録する。T083/T084は未完了のまま。

この報告では上記の収集開始・権限変更・候補登録・表示切替は行っていない。

## 証拠

private artifactは `artifacts/jrdb-feature-cycle179/operations/` 以下に保持する。

| artifact | SHA-256 |
|---|---|
| `supplement-v5-20261115-v2/independent-audit.json` | `63b5a8f59a591c157295c98de8ebbb46ee89795513a9350f1fb0102d0eb9509c` |
| `live-readiness-20261115/run-v3/readiness.json` | `bfe05b459a4872b919ac6321519fd175e65726fe74f0a7eb9bc130c1f2a75f88` |
| `live-readiness-20261115/run-v3/identity-diagnosis.json` | `9d197836c1c928a13181586c975fcf91b0e63df84378891e7e6502c362205bab` |
| `live-readiness-20261115/run-v3/independent-review.json` | `08e3426bc1db19668ec936916146cd4cebde08e3c58e0f4ee9d5d8965489aaa2` |

補足比較のprotocol/replay/reportと元protocolの停止証跡、readonly DB参照、source前後binding、各検査script・合成テストも同じprivate rootに保存する。元結果は[result-review.md](result-review.md)、学習経緯は[training-run.md](training-run.md)を参照。

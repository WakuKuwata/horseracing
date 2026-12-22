# 180 独立設計レビュー

2026-11-16。担当 `production179_design_review`。spec/plan/research/source契約/tasksをread-onlyで確認した。本文書以外の編集、DB変更、HTTP、fitは行っていない。

## 結論

**主案を採用。以下を実学習・切替前の契約と受入条件へ具体化する。** native人物namespace、native脚質/系統、新pure77を正常fallbackとする方針は依頼に一致する。旧V5/179へ戻ることをsource-onlyの成功と扱わない点も妥当。

fit数は2026年の単勝2系列×15seed＋着内2系列×3seed＝36、2019〜2025年の4系列×3seed×7年＝84、登録対象120件で整合している。取得・fitの実行許可をレビュー単独で追加するものではない。

## 契約へ反映する事項

### 1. 行のsourceだけで列を認可しない

正本DBの来歴が`jrdb`でも、人物ID・脚質変換・血統語彙等が旧表由来ならFR-003を満たさない。`raw column → file kind/edition → decoder/semantic rule → source filter → derived lag/aggregation → output feature → content hash`を列ごとに固定し、raw人物codeで上書きする前の旧IDを履歴統計へ使わない。旧表を読めない接続/spy下で、全入力・キー・ラベルが再生成できることをDATA_READY条件にする。

JRDB/JRAの仕様に基づく決定論的な単位・日付・カテゴリ正規化と、既存DBから学習した対応表は区別する。前者は仕様と実装の出典を固定して利用できる。JRDBの未知/予約人物codeは既知人物へまとめずNAとし、5桁の先頭ゼロと人物種別namespaceを保持する。

既存179で再利用してよいのは、JRDB原本CASと検証済み仕様/時刻資料。`rows_v5`や旧基準行に依存して作った派生dataset/shardを、それだけでsource-exclusiveと認可しない。追加特徴も新native母集団と履歴から再生成する。

### 2. 既存公式ルートの内部依存も遮断する

`official_refresh`/`near_post`の再利用は通信経路だけの保証ではない。`alias.resolve_horses`、旧`id_mappings`、`bloodline_for`、旧語彙木等に潜在的に到達しない新分岐が必要。新JRDB正規field、公式原本、根拠を持つ新crosswalkだけで結ぶ。名前だけ・`nk:`除去だけの結合は使わない。

通常更新・手動捕捉・価格・変更/取消・結果の各入口で、禁止先clientと旧対応表の読取をspyで拒否する。未知IDで禁止表へfallbackせず、typed refusalになることを含める。

### 3. モード不整合で旧V5へ戻らない

source-only有効時、activation不正/欠落・policy不正・model欠落は、同じsource contractのpure77又はunavailableへ閉じる。旧179の「activationが読めなければV5」という選択関数をそのままsource-onlyの正常経路に再利用しない。

policyとactivationのsource contract/versionを突き合わせ、途中更新・不一致も拒否する。旧モードへの復旧は明示的な設定変更と記録であり、source-onlyの自動fallbackとは別操作にする。切替時はworkerだけでなく、旧policyを保持した取得client/手動processも残っていないことを確認する。

### 4. 時間の境界を3種類に分離する

各モデルの学習境界（対象年の前年末）、品質比較の評価上限、当日推論に必要なnative履歴水位を別に固定する。正本が11/8まででも、そのまま11/21の履歴が完備したとは扱わない。11/14・15など直前開催分を原本で補い、全予定raceの結果/未確定を説明できる水位receiptをactivation gateへ含める。原本未取得なら`ACTIVATION_NOT_READY`。

歴史の人物codeは正式SEDを優先し、KYIの予定人物へ巻き戻さない。公式結果で補う場合、JRDB native分類を得られない項目はNAであり旧語彙へ戻さない。source purityとoriginal PITの2属性を保持し、旧179の「歴史評価上限を将来推論へ誤適用する」不具合を新モデルへ持ち込まない。

### 5. V5へnative新語彙を直接入れて比較しない

旧V5は自身の保存予測、又は自身の保存77列入力と保存モデルから再現する。新native脚質/系統を旧V5へ直接入力するとunknown化で基準を人工的に悪化させる。

評価専用の旧予測/元入力読取は許可し、学習生成・本番入力へ戻らないよう分離する。共通race/全頭/ラベル/価格の一致条件と除外理由、必要coverageを採点前登録に含める。比較不足は`INSUFFICIENT`とし、異なるfieldを縮めて合格させない。新原本だけのデータ生成が完了してから旧評価を読む順序を維持する。

### 6. 品質・head・モデル選択を事前固定する

pure100の優先、原版欠落時のpure77、両者の品質不成立時のunavailableという階層を固定し、結果を見て勝率/年/モデルを混ぜない。top2/top3がどのfeature setを使うかを登録へ明記し、採用winnerとのrun・field・価格・source contractをbindする。順序不整合は既存どおり非表示とし補正しない。

NLL/完全結果/同着のfunnel、raw logloss/Brier/ECE/Σp、開催日bootstrapの回数・seed・区間の向き、ECE算式・基準coverageをfit前に固定する。2026の15seed比較と2019〜2025の3seed診断を区別する。95%非劣化ゲートはsource移行の品質確認であり、既読履歴による新しい独立な精度支持や前向きROI証明にはしない。

### 7. 予算と復旧可能性を実行単位で固定する

120件の登録対象成功と、smoke/再試行を含む全開始144件を別カウンタで記録する。2worker合計のworker秒に中断試行も保守的に計上し、原因不明時にcache/登録を変えて再開しない。data/source/schema/runtime/seed/headが一致する完成分だけを再利用する。

配備前に実opsのvenv/cwd、APIのstdlib-only読取、モデル/原本の実pathと権限、同一source入力の全頭再生、price/result境界を確認する。旧稼働経路の成功を新経路の成功と数えない。

## 受入の意味

source-only入力・新モデル・通常/手動の通信とID経路・正常fallbackをそれぞれ照合する。原本が足りない、品質を満たさない、実運用の接続が未完成なら、その具体的不足を残す。旧入力を使って完了扱いにしない。

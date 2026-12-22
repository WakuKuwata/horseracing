# 183: 小幅改善を根拠とする112列の明示採用

2026-11-16の利用者指示「まずは少しでも良くなるなら採用したい」に基づく本番採用。182の事前99%改善未確認・非劣化成立という結果は変更しない。採用理由は、主2021–25/2026の両点推定改善・99%非劣化・各年度raw品質通過・利用者の明示判断。統計的改善/前向き効果の証明とは分ける。

## 変更範囲

既存180/181/182の31研究source・登録・data・モデルは変更しない。研究manifestのproduction_activation_allowed:falseも保持し、183promotionで2026の15モデル/原4成果物/独立87再予測/登録・指標と採用判断を結ぶ。

本番のみ5ファイル（production.py/service.py/eval source contract/API/ops source dispatcher）を拡張する。新183model/morning/release/stdlib evalの4ファイルを追加。現44runtime source/config/policyの原bytes/modeを保存し、新48pinへ更新する。APIへMLをimportしない。

- 元の77/100/top2/top3の登録/4head品質を維持し、112は別adopted_heads品質と専用loaderで読む。
- T2/M1の厳密原本・09時前sealとCHAの真正09時前原本・同KYI血統ID対応が成立したレースだけ112を優先する。
- CHAが未証明なら100、T2/M1も未証明なら77。欠損を理由に馬を削らず、真正CHA内の個別馬欠測は12NA。
- 未来の調教日は観測全体を除外、未確認3カテゴリはNA維持。CHAのarchive/member/URL/日付/全bytesを毎回再decode照合する。
- raw確率を再正規化しない。新112勝率に対する独立着内の順序不整合は非表示。
- 旧予測snapshotは自身のhash固定品質で検証する。新112の認定を旧snapshotへ流用しない。
- 朝の登録は180と同じlockで直列化し、設定の競合上書きを拒否する。

## 実施・検証

stagingで設計/合成テスト/独立レビュー→新旧51本実load/2026全38248頭112平均の保存予測一致→業務8表read-only snapshot・active jobs0→worker/API停止→対象9ファイルと新configを反映→起動/HTTPsmoke/旧記録と8表不変→実旧runtime復旧→再適用/最終起動/独立監査。

学習/新外部取得/業務書込は不要。新しいスケジュールは作らない。11/16は入力未登録なので112の実当日使用は未発生。採用済みreleaseと実使用を区別し、真正朝入力が届いた開催日から条件付きで利用する。

## 復旧

旧44source/config/policyの原bytesを戻し、元の環境で3サービスを再起動する。今回の切替検証は業務予測を生成せず、DB復元を必要としない。将来112で当日予測を書いた後のrollbackでは、codeだけで表示復旧と扱わず、発走前なら旧経路で当日再計算し、発走後/原本不足ならUnavailableを保持する。購入/印/判断履歴は変更しない。

## 独立設計レビュー

独立担当はdeployment限定拡張、別promotion、元研究結果維持、真正朝原本と血統ID、未来全観測除外、77/100fallback、着内整合性、旧品質のsnapshot閉包を確認した。共有lockとsnapshot自身のhead品質で判定する修正を本番反映前に実施。詳細はartifacts/source-adoption183/reviewsの独立記録。

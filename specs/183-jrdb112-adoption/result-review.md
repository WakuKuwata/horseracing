# 183 112列の本番採用結果

**112列を優先する本番releaseへ切替済み。独立最終監査PASS（最終配置の確認はindependent-final-complete-review.json）。**

利用者の2026-11-16「まずは少しでも良くなるなら採用したい」を根拠に、182の研究結果と別の183採用authorizationを作成した。元研究の99%改善支持false・非劣化true、学習36モデル、元研究31source/登録/data/modelは変更していない。

## 採用根拠と選択

- 2021–2025のNLL差112−100は−0.000830640465、2026は−0.001349588338。両99%区間は0を含むが、事前許容差+0.002の非劣化と全各年度raw品質を通過。
- 2026の1位的中は100列969/2783、112列968/2783。的中率向上・統計的優越・前向き改善を採用理由とはしない。
- 2026の15seedを別promotionで利用。研究manifestのproduction_activation_allowed:falseを書き換えない。
- 真正09時前T2/M1＋CHA・同KYI血統IDと対象日の全原本sealが成立したレースでは112、CHAが未成立なら100、T2/M1も未成立なら77を使う。
- 未確認3カテゴリは全NA、CHA内個別馬欠測もNAで全頭保持。未来調教日の観測は全体除外。raw再正規化なし、独立着内の順序不整合は非表示。

## 本番反映と保全

- global config: config/source-exclusive-model180.json、deployment_release=source-adoption183。
- 新model_version: mev-ens15-native183-t2m1t1-v1。
- rootの既存runtime5ファイルを変更、新183モジュール4ファイルを追加。研究source31不変、新runtime48pin全一致。
- 合成/回帰246テストとruff通過。実15/全51モデルload、2026の38248頭・2783レースの112平均予測は182保存値との差0。
- initial切替→実旧構成復旧→最終再適用を実行。旧44sourceとconfigの物理SHA e83c060…まで復元し、旧36モデルload/API/既存記録の応答一致を確認した。
- 最終API/ops API/worker稼働、PID5568/5569/5570の実UID・開始時刻を独立照合。API health・ops openapi・11/8 archived日次はHTTP200、返却JSONは切替前と完全一致。
- 業務8表はbefore=rollback=finalで全行hash一致。active jobs0。購入・判断・印・旧予測を保全。新外部取得/再学習/この切替による業務予測書込0。

## 現時点の入力状態

朝のT2/M1登録0・本追切原版登録0であり、**本日の実112予測は未発生**。採用済みreleaseと実使用を区別する。入力条件が揃う開催日のレースから112を使用する。手順はquickstart.md。後付け時刻で過去/未取得の原本を朝入力としない。

## 証跡

- artifacts/source-adoption183/release-20261116-v4/{promotion,quality,release,composed-evidence}.json
- artifacts/source-adoption183/reviews/independent-preinstall-v4.json
- artifacts/source-adoption183/reviews/independent-final-complete-review.json
- artifacts/source-adoption183/deployment/{initial-install,initial-smoke,rollback-restored,rollback-smoke,final-install,final-smoke}.json
- artifacts/source-adoption183/deployment/{before-database,rollback-database,final-database}.json
- artifacts/source-adoption183/acceptance-final.json

composed-evidenceは既存180独立評価と182独立評価の素材を束ねる資料で、新たな独立監査済みという表示に変更していない。採用release/実配置を対象とした独立最終監査は別のindependent-final-review.jsonとして保存し、acceptanceから双方を物理SHAで束ねる。

## 最終検査の補記

最終package別Ruffの行長/import順序指摘を解消し、全9runtime sourceが実package設定で通過した。整形amendment1〜3は元v4資料を更新せず別保存し、AST同一（隣接import順序のみ正規化）を独立照合した。変更後のAPI25/推論25/ops58回帰も通過。学習/品質/原本/15モデルへの変更は0。最終config SHAは3eac24694dc79f38976867321be37d7ad895299b361a42394f26e9f1114e5070、activation SHAはa569862e8fbfb840b79b0308a2bf192eeca65ade46114a845b85be7f993eff77。

最新の配備状態はdeployment/formatting-final-applied.json、final-complete-smoke.json、final-complete-database.jsonと独立completeレビューを正とする。先行するacceptance.json/独立final-review.jsonは整形前の時点記録として保全している。復旧utilityは原v4と各整形版の承認済みhash集合だけを受け入れ、原44bytes/configの復旧を維持する。

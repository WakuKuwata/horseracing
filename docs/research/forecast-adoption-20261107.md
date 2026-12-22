# 未参照期間のF6対U12採用試験：登録と稼働確認

2026-11-07。**現時点の採用判断は保留**。採用用に未参照と認定できる既存の完備期間が無かったため、未来レースを使う新試験を事前登録し、自動記録を起動した。未来期間の精度・本番採用可否の最終判断まで完了したという意味ではない。

## 完了した作業

- 新しい固定比較窓を **2026-11-08〜2027-02-07 JST** として凍結した。最終採点は早くても **2027-02-08**、結果の取込完備後に一度だけ実施する。
- 現行 `mix-129-nj6` と候補 `mix-136-u12-20261107` の本体・補正・λ・推論コード・主要依存版を固定した。追加学習・比率/seed探索は0。本番ACTIVEは変更していない。
- 共通small-gains-v1台帳へ **2026年のslot 1/8** を予約した。試験が2027年に跨いでも枠やαは更新しない。全seed混合を記録し、単体のselected_seedを捏造しない。
- コードと6依存packageを専用runtimeへコピーし、実行中のSOURCE_ROOT・import先・SHA・主要依存版・Python本体SHAを検証する。通常のworkspace改修を試験へ混ぜない。
- 専用read-only接続を実確認した。対象DBの明日分36レースと現行ACTIVEの一致を確認したが、未来の特徴値・結果値は読んでいない。
- macOS LaunchAgentを登録し、初回起動・終了コード0・`WAITING_FOR_WINDOW`を確認した。

登録SHA256は `970b11ca21ffdb962199d6348af0003efea6bbe70b657864bd4139e5893aa89a`。

## なぜ過去期間を拡張してすぐ採用しないか

学習末日2026-08-23以前は開発と選択に使用済み。8/29〜9/6は前回までに採点済み。9/13〜10/25の保存入力、10/31、11/7の材料も別研究で結果を参照しており、未開封の封印保持を証明できない。「U12では未採点」と「採用用の未参照データ」は同じではない。

133はF6対旧094の別試験であり、その記録やFINALをU12へ転用しない。最新依頼と独立レビューに基づき、新登録だけについて136の未登録計画にあった開始制約を明示的に置き換え、**今後の未来期間だけ**を別試験として並走させた。133の原登録・記録・look履歴・FINALは変更していない。

2027年も両モデルの2026補正係数と共通λを固定し、既存servingの1年grace内で比較する。2027年に更新した係数を検証したとは称さない。固定値は学習末日・補正2025年末以前・λ2025-12-28以前の制約を持つ。

## 記録・採点・採用条件

| 項目 | 固定内容 |
|---|---|
| 主条件 | preweight、両モデルへ同じ全頭・同じ時点・同じ特徴/履歴/λ |
| 発走前封印 | 実時計、READ ONLY/RR、結果存在COUNT=0、fresh field/静的属性/ACTIVE再確認、各耐久保存を発走5分前までに完了 |
| 主指標 | 勝馬NLL差（U−F）、開催日paired bootstrap 4,000回、seed20261108、98.75%CI上限<0 |
| 最低材料 | 24実評価開催日、DBに予定登録された窓内レースの80%以上を有効ペアで捕捉 |
| 品質 | Top2/3 LogLoss、mean ECE・絶対ECE、canonical/nk/2027年部分集団の非劣性 |
| 不足・変更 | 不足は保留/不通過。結果による窓延長・途中採否・事後再正規化なし。ACTIVE/凍結runtime変更時は停止 |
| 最終境界 | NLL改善だけで採用しない。歴史3/5年guard、全予定の完全性、実提供λ、通常promotionの保証は別途必要 |

連対率・複勝率は混合勝率から共通の固定λで導出する。動的なlegacy-runtime λの精度まで確認したとは扱わない。単体モデルのseedノイズは12本モデルへ移送せず、CIは固定本体に条件付けた不確実性とする。

全条件が揃っても自動的にACTIVEを切り替える処理はない。追加保証が未完なら、統計上改善しても `can_adopt=false` / `PROMOTION_REVIEW_REQUIRED` を維持する。これは採用ゲートの迂回を防ぐための区別である。

## 稼働条件とスケジュール

LaunchAgentのlabelは `jp.horseracing.forecast-adoption-20261107`。15分おきに状態を確認し、JSTで次の固定時間帯に一度ずつ処理する。

- **7:00**：既存localhost ops APIへ当日・前日の通常更新を依頼。force=false、取得ワーカーの共有制限・取得間隔・停止設定は維持する。
- **8:00 / 8:30 / 9:00 / 9:30 / 12:00**：発走前のペア記録。最初の適格な耐久completionを採点に使う。
- **窓終了後**：結果取込を確認して固定FINAL。途中では結果値・採点値を読み出さない。終了後7日間は最終日の更新依頼を補助する。

初回入力のため、窓開始前日11/7の履歴更新も既存APIへ一度依頼した。研究はその結果値を参照せず、通常の取込ワーカーが履歴を整備する。

Mac・DB・API・workerが稼働している必要がある。スリープや取込停止を成功扱いにしない。capture自身はread-onlyで、対象価格・ROI・対象結果値を読まない。D-1までの履歴結果と既存の市場特徴は、固定138特徴の生成に使用する。

新しい専用roleはraw4表SELECTとモデル版/状態2列SELECTに限定した。今回の設定作業では新role作成と権限付与の管理DDLを実行し、通常の更新ジョブも依頼しているため、全作業を「DB書込0」とは表現しない。既存roleのACL、本番ACTIVEは維持され、通常captureにOWNER資格へのfallbackはない。秘密profileは0600・gitignore対象で、値やそのhashは公開receiptへ記録していない。

## 実環境で確認したこと

合成テスト **100件** とRuff標準チェックが成功。固定runtimeの別プロセスで18メンバー本体・両λ・import境界を正常読込した後にだけ予約した。

最終独立監査は **555/555項目PASS**。291の凍結binding、214の元source/copy一致、payload→manifest→共通台帳の結合、旧133原本の不変、実runtimeとLaunchAgentを別担当が確認した。追加のDB・HTTP・秘密file内容・対象ラベル/予測/特徴値は読まず、実ACTIVEの確認は既存readiness proofの範囲に限定した。

実時計で次を確認した。

- 窓外capture：`OUTSIDE_WINDOW`、DB接続0、有効ペア0。
- 終了前評価：`WAITING_FOR_WINDOW`、結果DB接続0、記録/ラベル読込0。
- scheduler：`WAITING_FOR_WINDOW`、自動昇格false。
- launchd：初回run 1、last exit code 0。`not running`は周期実行の待機状態であり、未登録という意味ではない。

接続整備の初回失敗は証跡を残し、NULL列ACLの診断後、旧receiptと同じprivate stagingを使う明示recoverを一度実行した。成功receiptは新roleのnative read-only/RRと実効権限を確認している。秘密や例外本文を出さず、既存記録は上書きしていない。

## 参照先

- [凍結前の計画](../plan/forecast-adoption-20261107.md)
- [事前登録](../../artifacts/forecast-adoption-20261107/registration.json)
- [実環境の拒否条件テスト](../../artifacts/forecast-adoption-20261107/preflight-runtime.json)
- [専用接続の設定・実確認](../../artifacts/forecast-adoption-20261107/provision-recovery01/provision-receipt.json)
- [起動確認](../../artifacts/forecast-adoption-20261107/launch-agent-startup.json)
- [最新の稼働状態](../../artifacts/forecast-adoption-20261107/scheduler-status.json)
- [初回履歴更新の受付](../../artifacts/forecast-adoption-20261107/initial-history-refresh.json)
- [最終独立監査](../../artifacts/forecast-adoption-20261107/independent-final-review.json)

研究原本は `artifacts/forecast-adoption-20261107/records/`、最終判定の正統receiptは `artifacts/forecast-adoption-20261107/final/decision.json`。後者は現時点では存在せず、未来の採点完了を装う空の判定は作成していない。

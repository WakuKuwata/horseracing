# 追加631レース・8,971頭の教師：独立全件検算完了

2024年Q4の追加教師は、631レース・8,971出走頭について、別実装による全件検算を通過した。回収率・的中頻度・購入機会の同時条件を満たす候補は、既存90条件では引き続き0件で、新たな学習・ROI採点はまだ行っていない。

検算は教師生成moduleの科学関数を呼ばず、固定済みの原画像金額比較・別実装の全頭facts・元positive払戻集合・rawのstarted全頭から期待値を作った。期待する全行と840枠の資格区分を先に耐久保存・封印し、その後で初めて出力済みParquetを読んだ。8,971キーと全22列の型・値が完全一致し、631枠の資格通過/209枠の保留・除外も一致した。非出走を出力せず、未走査19枠と読込範囲の非出走56頭を区別した。

Parquetに保存した公式単複targetは各8,971値。発売開始頭数・予測時kはnull/未確認、モデル学習入力の時点適格性は別監査のまま。精算事実の確認は、購入時点価格・予測確率・未参照/前向き成績・将来収益を保証しない。過去読済み研究データという扱いを維持する。

検算の初回実行は、OSへのadvisory RSS limit設定がValueErrorとなり、期待値作成・教師読取前に停止した。独立診断後、科学関数のASTを変えず、その設定を除いて外側に固定psによるRSS1GiB・60秒の監視を付けた。別出力で限定1回だけ再実行してPASS。旧source・protocol・失敗ログ、静的証明helperの失敗も保持した。監視はサンプリングでありOS hard limitとは呼ばない。

合成4件は初回PASS。科学関数不変の証明後は無目的に合成を繰り返さず、修正版のRuffを確認した。検算child約2.21秒、外監視約2.33秒、監視peak RSS約280MiB。2,648入力/sourceと2,197 runtimeの前後SHAが一致し、原教師・原出力を変更していない。

次の比較は固定18条件の時系列拡張。2024年Q4だけを新しい正式教師源とし、旧pilotから保留レースを戻さない。2025/26既存2,995レースの公式払戻一覧の保存来歴は別途確認中である。read-only診断本体は独立sourceレビューとmock7件/Ruffを初回通過したが、接続設定providerと実runtimeの固定は準備中で、この記録時点の実DB接続・queryは0。

- [独立全件検算の公開集計](../../artifacts/highhit-pdf-qualified-labels-independent-20261108/public/audit-retry01.json) — SHA `b189d70aaf1796c6490dfecde61e2dc6b020dd090fc8fee2370013145caea7f1`
- [独立検算protocol](../../artifacts/highhit-pdf-qualified-labels-independent-20261108/protocol-retry01.json) — SHA `8df7e6a76301d52d2931cf7acaaf3c7de2d369fbf3fe93c885f7bb02ce6381be`
- [限定再実行完了記録](../../artifacts/highhit-pdf-qualified-labels-independent-20261108/limited-retry-completion.json) — SHA `af0df4053e815b906ba1c524b127b9633f934ca065defaab385053839e8f3051`
- [教師生成の記録](highhit-pdf-settlement-label-release-20261108.md)
- [時系列拡張計画](../plan/highhit-place-return-temporal-extension-20261108.md)

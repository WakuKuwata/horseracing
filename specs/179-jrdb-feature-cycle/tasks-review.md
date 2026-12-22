# 179 Tasks生成レビュー

作成日: 2026-11-11。対象: [tasks.md](tasks.md)。
基準: [spec.md](spec.md)、[plan.md](plan.md)、[data-model.md](data-model.md)、[CLI](contracts/cli.md)、[特徴](contracts/features.md)、[評価](contracts/evaluation.md)。

## 構成と件数

| 区分 | 範囲 | 件数 |
|---|---|---:|
| Setup | T001〜T004 | 4 |
| Foundational | T005〜T014 | 10 |
| US1 棚卸し・研究取込 | T015〜T028 | 14 |
| US2 時点つき特徴 | T029〜T042 | 14 |
| US3 学習・検証サイクル | T043〜T057 | 15 |
| US4 前向き確認 | T058〜T070 | 13 |
| 横断コード受入 | T071〜T076 | 6 |
| 条件つき研究運用 | T077〜T084 | 8 |
| **合計** | T001〜T084 | **84** |

コード側76件と条件つき運用8件を分けた。19件に[P]を付け、別ファイルの試験作成などの並走機会を示した。モデル学習を19並列で実行する意味ではない。heavy workerは全担当合計2、各1thread、network1を維持する。

## Storyごとの独立した受入

- US1: fake年度archive→原本/receipt→decode→inventoryを通し、未取得・版・訂正・時点を説明できる。原本なしも未測定として扱い、会員追加取得をコード完了の条件にしない。
- US2: 合成履歴の未来/同日/遅着/訂正・履歴切詰めで不変性を検証し、欠測馬を全頭入力に残す。5群の式と朝freezeは実CYB/CHAがなくても受入可能。
- US3: fake trainerと固定資料で選抜・停止・cache/resume・予算を確認し、最大12fitの実booster smokeで保存再予測を検算する。実歴史成績の改善はコード受入条件にしない。
- US4: 架空候補と圧縮した12予定開催日のquoteで3予測・期限・精算・handoffを検証する。実候補通過や実日数待機は不要。

MVPはT001〜T028。項目台帳と版つき研究取込を最初に独立検証する。

## 独立レビュー

取込/特徴担当と学習/評価担当が別々に、要件漏れ・依存・[P]・研究と運用の境界を確認した。主担当は同じ資料からタスクを作成し、指摘と照合した。

### 事前意見の採用

- shared gateの試験・実装・反映を分離し、全legacy HEAD/GET、owner/worktree、送信直前policy、HTTP例外、fail-closedを列挙。
- ArchiveReceipt→MemberReceipt→DecodedRow→ObservationBindingの来歴を、型・変換・不変試験へ分解。
- read-only snapshot/ラベル隔離、意味と単位のgate、CHA時計初回不許可、E1希少コード規則を個別タスクにした。
- 基準V5とB179の差、同seedのscreen/full、探索union、固定5仮説、資源・失敗・cache再利用を受入条件へ反映。
- 朝freeze/単一quote/3予測/期限/候補なし/12日horizon/正式175非互換を合成受入可能にした。
- T077以降を別運用とし、データ不足がコード開発を止める依存を置かなかった。実12開催日が未了ならT083を未完了に残す。

### 下書きの修正

1. **[P2] 既存fake clientのgate**: 共通gateが旧fetch試験にも効くため、T020/T072へ全fake clientのtemp gate明示注入を追記した。自動bypassや本番control接触を許さない。
2. **[P2] snapshot exportの実行入口**: 機能はplanにあったがCLI入口が欠けていた。CLI契約へexportを追加し、snapshot manifest/隔離Parquet→prepare --base-rowsをT046/T054/T080とquickstartへ同期した。研究の対象・予算・判定は変更していない。
3. **軽微**: T028の実raw集計は、原本があれば任意、なければ未測定理由を保存する文言へ修正し、原本なしのUS1コード受入と整合させた。

両担当による最終再確認は必須追加修正なし。学習/評価側では初稿からP1/P2の追加修正なしだった。

## 形式・依存検証

- taskは全84件とも未完了checkbox、連続ID、必要なUSラベル、具体的なrepo/出力pathを持つ。
- Setup/Foundational/横断にはUSラベルを付けず、story phaseはUS1〜4の該当ラベルを付けた。
- 明示した局所依存104本はすべて既出IDを参照し、逆向き・未定義・循環参照なし。phase前提も別表で示した。
- [P]の同一ファイル衝突なし。共有features.py/runner.py/shadow実装は直列と明記。
- FR-001〜028/SC-001〜007の対応をtasks末尾へ記載。
- 文書リンク、既存回帰試験path、未解決テンプレート、空白を検証。
- setup-tasksはspec179とcore templateを解決。before_tasks/after_tasksのhookは未登録のため実行対象なし。
- 今回は文書生成だけ。CLI実装、DB接続、会員取得、テスト本体、実学習、共有gate反映、前向き運用は実行していない。

次の工程へ渡すタスク一覧として受入済み。チェック済みなのはこの生成レビューであり、tasks.mdの84項目を完了としたものではない。

# 179 Plan独立レビューと完了確認

日付: 2026-11-10。対象: [plan.md](plan.md)、[research.md](research.md)、[data-model.md](data-model.md)、[契約](contracts/cli.md)、[quickstart.md](quickstart.md)。

## 独立調査

AGENTS.mdとspeckit-planの指示に従い、取込/時点担当と学習/評価担当を並走させた。両者は既存ソース・公開仕様・manifestを読取り、実装・会員追加取得・DB接続・実学習をしなかった。主担当が別に既存実装を確認し、意見を突き合わせた。

## 採用した設計判断

| 論点 | 比較した案と決定 |
|---|---|
| 新データの取込 | 既存jrdb-fetchの直接流用は未登録CYB/CHA/SKBで成立しない。JrdbFetcher等の通信・純処理を使う研究専用collectorを採用 |
| 保存 | 業務DB列追加/新DBと比較し、CAS+Parquet+immutable manifestを採用。業務registry/models/skipは保持 |
| 通信 | 研究processだけのロックではlegacyと衝突する。全JrdbFetcher共通file gateを採用し、共通変更の非開催時反映を必須化 |
| CHA時計 | 単位推測・無単位の差・無期限保留と比較し、初回は時計なしの構造化T1を固定。原整数は保存するが学習列に入れない |
| 学習開始 | 全群の有効開始に学習窓を短縮する代案と比較し、全腕2007年の基準履歴を保持し導入前新列NAとする。共通評価窓はmetadata監査で決める |
| カテゴリ | legacy CLIは全df factorizeのため不採用。179専用のfold train-only辞書・manifest・exact-year loaderを採用 |
| 確率と校正 | seed平均raw→NLLだけ正規化、raw ECE/LogLoss/EVを別評価。等幅ではなくequal-mass10/tie-safeに統一し新校正fitなし |
| 統計 | 固定5単体仮説の99%CI・20,000開催日paired反復。選択後unionは探索だけ。15seedを独立母数に数えない |
| 175接続 | 既存CandidateEnsemble/朝rowsは新列非対応。独立shadow sidecarと互換差分handoffにし、正式な175対応と表示切替は行わない |

## 下書きレビューで修正した点

1. **[P1] 観測IDのimmutable性**: blob/record/layoutだけで観測IDを作り、receipt時刻や選択KYIを同entityへ持つ初稿では再観測で衝突する。DecodedRowとObservationBindingを分離し、Binding IDへreceipt/選択KYI/証拠参照を含めた。
2. **[P1] 圧縮archiveと展開memberの来歴**: ArchiveReceipt→MemberReceipt→DecodedRow→ObservationBindingを明記。年度packの複数日で同じ行番号になってもmember SHAで識別できるようにした。
3. **[P2] Shadowの対照**: V5の保存再現だけでは新特徴の純効果が分からない。V5/B179/候補の3予測と基準feature contract gateを記録し、候補−B179と候補−V5を分けた。
4. **[P2] Shadow候補選抜**: 「品質通過」の曖昧さを除き、単体は補正CIを含む全支持条件、単体なしのunionは明示した点ガードで探索候補とする規則へ固定した。
5. **[P2] E1の希少性**: 非空欄比率を一般anchor80%へ当てると希少なブリンカー記載が落ちる。E1は原本/キー供給95%、非空欄コード妥当99%、年200件を別条件とし、空欄はUNKNOWNのまま保持する。
6. **正確な既存契約**: near_postは既存特徴を朝一度作り、判断時に市場だけ置換する。この挙動を継承し、T−3に既存非市場特徴まで自動再構築する計画にはしなかった。

## 最終レビュー

取込/時点担当、学習/評価担当の双方が修正版を再確認し、必須の追加修正なしと回答した。最大69F≤552fit＋smoke12、5仮説99%CI、和集合探索限定、12開催日horizon、formal_display_eligibility=falseの文書間整合を確認した。

## Planning完了条件

- [x] setup-planを実行し、spec179のplan-templateを解決した（core template、branch切替なし）。
- [x] 憲法v1.0.1を初期/設計後に確認し、I〜VIと独立意見gateを通した。
- [x] 未決設計をresearchで決定し、未測定の実データはdata gateとして明示した。
- [x] data-model、CLI/特徴/評価契約、quickstart、要件追跡を作成した。
- [x] 独立レビューを反映した。
- [x] 文書リンク、要件番号、予算式、未解決テンプレート、管理ブロックの更新範囲を検査した。
- [x] Phase1のagent-context更新を実施。設定先CLAUDE.mdと、plan skillが要求するAGENTS.mdの管理ブロックを179へ更新し、外側の内容は保持した。
- [x] before_plan必須hookなし。after_planのagent-context更新は任意hookであり、Phase1の更新と同じ実行を兼ねた。二重実行なし。

tasks.mdは次のspeckit-tasksで作成する。上記はplanningの完了確認であり、実装テスト・データ充足・学習・本採用の合格を表さない。

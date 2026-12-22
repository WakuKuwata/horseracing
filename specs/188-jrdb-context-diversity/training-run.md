# 188 実行記録

2026-11-17に開始した追加研究。結果を見る前に8仮説、B50対照、dual raw品質、期間・選択・予算をspec.mdへ固定した。

- 現本番187のruntime101pin・朝自動化38pinを含む123ファイルを `artifacts/jrdb-feature-probe188/before-research.json` に固定。本番サービス・policy・データは変更していない。
- 独立担当が元181 decoderで2,144正式SEDを再decode。937,475行・7metric・keys/dtype/source_existsが187保存factsと完全一致。`reviews/independent-raw-facts.json` に保存。
- 新特徴V14/C16を含む78テストとRuffを通過。共通202列・937,475行、元172列/eligible895,515の完全維持、追加30列28,124,250セルの独立一致を確認。

本ファイルは段階完了時に更新する。開始・成功・失敗・進捗の正本は188の `training/attempts/`、`completed/`、`stages/`、`cycle-complete.json`。状態確認はquickstart.mdの読取専用コマンドを使う。

## 登録・開始

- 登録semantic SHA: `cf5222e5f59829384855994e8a6ab6f78dfd83adfe4b79a3ab4b837515db4eef`、研究source64pin。
- dataset manifest物理SHA: `481e4b2b273908ba2e823ce1c9b1a30c09182ebbd45c3e42cc061ae843d017fb`。
- 独立pre-fit: `reviews/pre-fit.json`、物理SHA `abbadc8f09c04fd81601d9a4347b5bc40b3d53803451585c1065eb7f58595011`。
- 実cycleを単owned worker/各1threadで開始。`training/cycle-console.log` へ段階ログを保存。実行中だけidle sleepを抑止するcaffeinateを併用し、永続電源設定は変更しない。
- 登録前に相対output引数がArtifactStoreの絶対パス要件で拒否された。登録/fit生成前に停止し、独立確認後に絶対パスで登録した（fit失敗0）。評価readonly/選択guardも登録前に修正・再試験し、登録後sourceは凍結した。詳細は `preparation-events.json`。

## 開発比較完了

開発54fit/54成功/失敗0。全8案がdual raw品質を通過。固定ルールでC144だけを選抜した。C144はB50比NLL差 -0.000173154103、99%区間[-0.001142556743,0.000808356018]。1位的中は3225/9600対B50の3244/9600で19減。点推定と選抜であり、改善確証とはしない。

| 候補 | 開発pooled ΔNLL（候補−B50） |
|---|---:|
| V142 | 0.000078836571 |
| C144 | -0.000173154103 |
| VC158 | 0.000352188136 |
| PL31 | 0.000226460411 |
| PM2K | 0.000069488835 |
| L250 | -0.000149502681 |
| M31 | -0.000049184639 |
| MF1 | -0.000039594040 |

選抜C144の確認2024–25各3seed、その後最終診断2026各15seedへ進む。ほかの候補を後続期間で再選抜しない。

## 確認・最終・終了

確認2024–25各3seedの6fit、最終2026各15seedの15fitをすべて完了。新75開始/75成功/失敗0、全source64/旧保全123不変。確認NLL差−0.000071274083・最終差0.000316782014。最終Top1は968対967で+1だが、NLL/LL/Brier/ECEは僅かに悪化。総合RETROSPECTIVE_NONINFERIOR（改善確証なし）、本番B50を維持。

実worker3,107.911595秒、予約込み81開始/3,227.911595秒。最大fit52.224106秒、最大RSS8,314,535,936bytes、virtual123件。全75新モデルの独立再予測差0、全37比較・区間・選抜・ANDを独立一致確認。cycle CLIはexit0、caffeinateは終了し電源設定を変更していない。詳細はresult-review.md、終端監査はreviews/terminal.json。

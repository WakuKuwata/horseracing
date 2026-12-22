# 187 B50の本番採用結果

**112列とP128列のraw予測を50%ずつ混合するB50を本番へ配備した。** 公開model_versionは `mev-ens15-native187-b50-v1`。既存の朝自動処理へ正式SEDの不足分取得とP16登録を追加し、実際の旧183＋184復旧を確認した後、187へ最終再適用した。

## 採用判断

2026-11-17の利用者指示「では採用したい」に基づく明示採用であり、186の研究結果・採否を変更しない。基準112モデルとP128モデルの保存済み15seedずつを再利用し、今回の追加fitは0。

| 2026評価（11/8まで） | 現行112 | B50 |
|---|---:|---:|
| race NLL（小さいほど良い） | 1.9088837563 | 1.9080305257 |
| 勝ち馬top1的中／2,783レース | 968 | 967 |
| raw logloss | 0.2028651791 | 0.2027923555 |
| Brier | 0.0572064148 | 0.0571941086 |
| ECE | 0.0021407867 | 0.0024610939 |

NLL差は−0.0008532307、開催日bootstrap99%区間は[−0.0021245577,+0.0003999013]。2024–25の確認区間でもNLL差−0.0008076249、99%区間[−0.0020881885,+0.0004656744]。いずれも事前許容幅の非劣化が成立し、統計的な優越は未確認。的中数とECEは2026で改善していない。採用は小幅なNLL点推定改善を選ぶ利用者判断であり、前向き精度・利益を証明するものではない。

## 入力と自動運用

- 真正T2/M1・CHAの09時前sealが成立する従来112経路を維持。そのうえで正式SED由来のP16が成立した場合にB50を使用する。
- P16は推定前半3F順位、コーナー位置・位置変化、上がり順位とのバランス等の直近値・最大3走平均と、原本走数・原本経過日数。対象日から7暦日lagを置き、必要開催日の正式SED全coverageを要求する。
- 保存済み2,144正式SED・937,475頭のfactsを再検証し、181の全P16セル一致を確認。現在観測時刻で封印しており、過去当時の取得証明にはしない。
- 朝の既存5原本/T2/T1処理後に不足正式SEDだけ自動取得する。08:55送信期限・09時以後検証専用・共有5秒gateを維持し、取得・処理・封印は実時計を使う。
- 同一原本のSTARTED/403/429/送信成否不明は開催日をまたいで停止。404・詳細未提供だけ通算4回まで。成功済み原本は再利用する。
- P16不足なら112、CHA不足なら100、T2/M1不足なら77。モデルやpromotionの破損は全体拒否。rawの再正規化なし、混合勝率と独立着内確率の順序不整合は非表示。

既存LaunchAgent `jp.horseracing.jrdb-morning184` のlabel・plist bytes・引数・60秒間隔は維持した。次回開催は11/21。現在は `WAITING_NEXT_MEETING`、`actual_liveB50_prediction_observed=false`。21日用の正式SED11/14、22・23日用の11/15もまだ未保存であり、朝の実取得対象となる。真正入力が揃うまでB50の実予測済みとは扱わない。

## 配備と検証

- 既存9Python＋画面2ファイルを反映し、新187モジュール・回帰テストを追加。現global releaseは `source-adoption187`、runtime101pin・自動化38pinが実ファイルと全一致。
- 関連427テスト（scripts188・training32・API44・ops58・画面105）、typecheck、実package設定のRuff、変更画面のESLintが通過した。
- 初回切替と最終再適用の両方で、実global configから66モデルをload。38,248頭の112/P128保存予測との差は0、B50最大差は2.22e-16（許容1e-12）。staged hash代用なし。
- 実際に旧183＋184へ戻し、旧11source/config/settingsのbytes/mode・48/17pin・51モデルload・112予測差0を確認した後、187へ再適用した。旧retired forecastジョブは復活させていない。
- API health・ops openapi・11/8 archived日次はHTTP200、JSONは切替前と同一。実Vite配信の新native判定とB50説明も確認した。
- 業務8表の全行hashは初回前・復旧・最終再適用・自動ジョブ起動後で一致し、実行中/待機job0。購入・判断・印・旧予測を保持した。
- JRDB/JRA限定policy、研究47/36/31source群・登録・保存モデルを維持。今回の外部HTTP・再学習・業務予測書込は0。APIへ新たな学習/model依存を追加していない（既存NumPy依存は継続）。

## 証跡

- `artifacts/source-adoption187/release-20261117-v3/`：promotion、quality、activation、automation-settings、427tests、未来入力確認、API read-only照合、独立監査。
- `artifacts/source-adoption187/deployment-20261117/activate1/`・`rollback/`・`activate2/`：各切替・実モデル再生・API/画面・業務表照合。
- 同deploymentの `final-runtime.json`・`final-database.json`：最終実配置・実PID/UID/開始時刻・184終了0・起動後8表の確認。
- `artifacts/source-adoption187/past-base-20261117-v4/`：正式原本と181全セル再現。
- `artifacts/source-adoption187/acceptance-final.json`：最終資料と独立監査の物理SHAを集約。

先行するbase-v1～v3・release-v1/v2・staged証跡は切替前の時点記録として保持し、最終配置と混同しない。composed-evidenceは研究素材の集約であり、独立監査の代用にはしない。操作確認はquickstart.mdを参照する。

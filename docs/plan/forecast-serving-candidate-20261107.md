# 配信用12本混合候補の構成と現行6本モデル比較

2026-11-07。ユーザー依頼は「配信用のモデル本体を作り、現行モデルとの比較検証まで進める」。ACTIVE の切替、ROIモデルへの混合、新規の比率・seed・特徴探索は含めない。

## 本体の棚卸しと今回の構成

年次検証用42cacheには native 本体がない一方、2026-08-23までで学習した配信用の追加6本は `artifacts/136-candidate-members/` に、12本 bundle は `artifacts/136-candidate-bundle/` に保存されていた。前段の報告は年次cacheと配信形式の保存先を区別できず、「配信用本体が不足」と広く説明していた。今回は実物と receipts を優先し、追加 fit 0 で同じ本体を検証・複製する。

- 現行 F: `mix-129-nj6`、bundle SHA `28f39715a9c1dba13755ee44f3a439099d5aaffd94685ac11e4d23166b388471`、6本各1/6。
- 候補 U: `136_candidate_allseeds_registered_alloc_v1`、bundle SHA `c0241d5383bc4869fbacf1e092355dd4dea06bfbe975ae28db8d425837a1ef43`。基準6本各1/8、extra_trees / leaves63_child100 の各seed42/43/44は各1/24。`U=.75F+.125mean(A)+.125mean(B)` を維持する。
- 両者の学習末日は2026-08-23。残差補正係数は2025末以前、候補6本にはjoint-42係数をそのまま移送する。保存メンバー48ファイルのSHA・前処理器・OOF校正器・学習receipt・共通populationを検査する。
- 新しい自己完結パッケージを `artifacts/model_versions/mix-136-u12-20261107/` へ create-only で作成する。既存本体・既存凍結成果物を上書きしない。同じcutoffの本体再利用であり、過去の年次モデルを再学習・再現したという意味ではない。

## 配信・DB契約

通常の serving loader は既に6本と12本のprofileを読み込めるため、推論ロジックを変更しない。登録CLIをfile-onlyでもDB無しで使えるようにし、member数・列数・来歴を実物に合わせる。129の固定成績を136へ転記しない。pipelineの監査文字列のmember数だけを実数へ修正し、現行6本の文字列・数値parityを維持する。

パッケージは最初にDB登録なしで検証する。必要な比較用登録は既存 `ModelVersion` の candidate 行のみとし、ACTIVEは変えない。追加API・DB migrationは不要。比較用予測を保存する場合は既存run/snapshot契約と、明示したモデル版・入力時点を使う。

## 学習後期間での固定本体比較

主材料は既存 `artifacts/135-mixture-reproducibility/recent-owned-54586a4bf86c/`。対象2026-08-29〜09-06の144レース、既存の入力復元規則で123レース・1,633頭・4開催日、除外21レースを両arm共通に維持する。既参照の歴史的診断であり、未参照holdout・前向き試験とは称さない。133の比較窓、後続の344レース、結果が良い別期間へ拡張しない。

入力は094で保存した特徴から129の共通 target encoding へ一意変換された値で、raw騎手・調教師IDではない。通常の前処理を再適用しない。全12本のencoder状態が同一であることを確認し、135と同じencoded推論adapterを使用する。そのadapterは既知・未知カテゴリーを含むraw入力に対し、通常のmember推論と完全一致を全12本・両入力regimeで検査する。実際の騎手IDを推定・復元したとは扱わない。

履歴は凍結111のstarted履歴とowned135のappearancesだけ。両armへ同じ行・同じ並び・同じ取消集合・同じ補正入力を渡す。主はpreweight、副はfull。Top2/3は混合WINから共通のowned135凍結λ（2025年まででfit）とeps0で計算し、member別Top2/3の平均は使わない。これはbody差の比較であり、現在のlegacy-runtime λの妥当性を証明する比較ではない。

## 評価・凍結順序

1. source/model/input SHA、入力母集団・除外、2regime、係数・λ、指標をprotocolに固定する。outcomesはSHAだけを記録し、採点関数へ渡さない。
2. packageを通常loaderで再読し、全memberの保存前後SHA、encoded/native経路parity、全頭の単調性・和1/2/3を確認。両armの全予測・時間・メモリ情報を保存し、execution receiptを確定する。
3. その後に初めて今回の採点工程がowned135 outcomesを読み、同じ全頭キーで結合する。すでに過去研究が結果を参照した事実は変わらない。
4. 主指標はpreweightのwinner NLL差一本。開催日paired bootstrap4,000回、seed20261107、95%区間。4日だけなので日別の全4点を併記し、優位確定や採用判定にはしない。
5. 勝率1位の勝率・同馬の3着内率・上位3頭の勝馬捕捉率、各headのLogLoss/Brier/ECE10、full条件は記述的診断。単独勝者とcomplete-resultsの採点母集団を分け、同着等の既存規則を維持する。ROIの改善は主張しない。

## 独立レビュー

独立担当が実際にU12をloadし、全48ファイルSHA、U配分、係数移送、共通学習末日、全12encoder一致を確認した。再fit0案を採用した。135のTE済み値を通常preprocessorへ入れると二重変換になる指摘を採用し、専用adapterと通常経路のparityを必須化した。小標本で複数の有意指標を探す案を避け、NLL一本を主指標に固定した。

## 成果物と検証

実行コードは `scripts/roi_explore/forecast_serving_20261107/`、新protocol・予測・比較結果・auditは `artifacts/forecast-serving-candidate-20261107/`、報告は `docs/research/forecast-serving-candidate-20261107.md`。合成テスト、通常loader/パッケージ改ざん拒否、6本既存parity、12本audit情報、確率整合性、採点前receipt、独立数値再計算を確認する。並列最大2 worker・各数値thread1、本体再学習0、本番ACTIVE変更0。

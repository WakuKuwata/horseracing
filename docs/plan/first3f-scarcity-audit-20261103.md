# テン3F欠損対応の既存学習結果の集計と監査

2026年11月3日。ユーザーは既存42回分の学習結果を集計・監査し、予測精度の改善と不足検証の確認を依頼した。新規学習・本番反映・DB接続・新規取得は行わない。既存136Cの規則・期間・seed・継続基準を変えない。

対象は2020〜2026年×seed42/43/44の21個のfull JSONで、各ファイルに旧学習・欠損注入学習の2条件が保存される。42本のモデル本体が存在するという意味ではなく、保存学習結果42条件として監査する。元ログ・snapshot・原source・登録をSHAで固定する。先行ターンで年別seedのNLL差は既読。今回の集計方法の固定は新しい事前登録ではない。

主評価は事前登録のscarce、補助ガードはnatural。各raceの候補−対照NLL差を同じraceの3seed間で平均し、それを全raceで平均する。確率平均モデルの精度や単勝回収率に読み替えない。主と補助の同race、同日、同seed、top-level mirror、race数・差分平均・元candidate/control平均差・NaN/重複/日付/登録recipeを検査する。独立側で固定snapshotのeligible単独winner母集団と時点を再構築する。

区間は元のrace_day_cluster_bootstrap_ci_v1、4,000回、seed20260907、alpha0.0125の98.75%。sorted日からdefault_rng.integersで日blockを復元抽出し、抽出された全raceの平均差を取る。3seed損失平均の保存seed条件付き区間であり、未知のseedの学習分散を完全には表さない。全期間・年別・seed別を報告する。

元の継続条件は、主差≤−0.002、主区間上端<0、natural差≤+0.002、Top2/3 logloss差≤+0.0005・winECE差≤+0.001、2026主差<0、7年中5年以上の主差<0。欠けた指標を0やPASSで埋めず、三値PASS/FAIL/UNKNOWNで残す。必須FAILがあればSTOP、FAILなしで未確認ありならNO_DECISION、全確認PASSでも研究継続候補にとどまり採用不可。

元コードのOOF/校正・mask母集団・年別時点・評価入力swapを静的調査し、保存値の集計再現と元予測からの再計算を区別する。未保存の確率、本体、校正器、行列、依存sourceの来歴不足は明示する。既存成果物は変更しない。新source/tests/planを固定後に親集計を一度実行し、別実装の集計・母集団監査、資料探索を独立agentで行う。合計CPU最大2process各1thread、重いsnapshot読込は独立側1回のみ。

新出力はartifacts/first3f-scarcity-audit-20261103/primary、独立検算は同independent、資料監査は同material-audit。報告はdocs/research/first3f-scarcity-audit-20261103.md。新旧結果と本番・過去研究資料は上書きしない。

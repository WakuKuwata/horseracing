# 実装・実行

既存live/.venv（Python3.12/pandas3/LightGBM4.6/numpy）を使用し、新依存導入なし。

1. scripts/jrdb_race_probe190/features.py: KYI全宣言馬、CYB2指標、正式SEDのlag7 P4を原本から再構築。相手選択を結果から切り離しR18を作る。
2. objective.py: 純粋なgroup softmax/grad/Hessian。旧loopとのoracle・有限差分・極端値を検証。
3. runner.py: 共通枠内のbinary/conditional学習と4ファイル、SHA、全開始budget、native replay。
4. register.py/evaluate.py/cycle.py: 元112/P128の60親を再利用し、B50固定・元112/B50品質上限、27→6→15の有限比較を制御。
5. scripts/tests/test_jrdb_race_probe190_*: roster/結果非依存、元172保存、native変換、cache拒否、予算、選択、read-only再検証。
6. artifacts/jrdb-race-probe190: private入力・学習前登録・全開始/完了/失敗・独立監査・結果。旧189までの3,615保護ファイルをbefore-research.jsonへ固定済み。

実原本peerframeと目的関数を独立レビュー後にデータを生成し、全入力/コード/規則をモデルfit前に登録・prefit PASSを取得する。モデルを実行して終わりとせず、native再予測・指標/CI再計算・旧本番保護・プロセス終了まで確認する。失敗時は自動再試行しない。新しい損失のgradient benchmarkは教師ありfitと分けて計測する。

予約6開始/120秒の範囲で、生成データ24行×2列の実LightGBM smokeをbinary/conditional各1回実施済み。合計2開始・0.0204秒、保存再読込のnative差0。実JRDB学習48fitとは区別し、実総fitにはこの2件も明記する。

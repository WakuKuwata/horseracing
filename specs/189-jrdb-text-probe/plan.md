# 実装と検証

Python3.12 / pandas3 / LightGBM4.6 / sklearn1.9の既存live/.venvを使う。新しいpip導入なし。scripts/jrdb_text_probe189にfeatures,transforms,runner,evaluate,register,cycle,pilotを分け、scripts/tests/test_jrdb_text_probe189_*でデータ境界・対照・予算・再利用拒否を検証する。

1. 原本/取得メタデータ棚卸しと独立照合。
2. 原本→過去native→同日KYIマスク→本文SHAの全行対応を作り、元172列を全セル照合。
3. 独立前処理レビュー後、ローカルエンコーダの速度・閉路を確認し全件キャッシュ、6年×3変換をfit・全再適用照合。
4. 学習前にデータ/変換/コード/60保存親/本番snapshot/選択規則を登録SHAへ凍結、独立prefit PASS後に有限cycleを実行。
5. 別会計32件ローカルLLM抽出を監査。
6. 全receipt・モデルnative replay・独立指標/CI・本番保護130ファイルを照合し結果を記録。

原本と本文キャッシュはprivate artifact(mode600)、出力はartifacts/jrdb-text-probe189内だけ。既存ファイルを上書きしない。新しい本文は外部HTTPへ送信しない。学習の再開は監査済み完成物を再利用し、失敗開始は消さず独立診断を先行させる。

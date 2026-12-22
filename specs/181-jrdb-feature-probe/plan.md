# Plan: native77からのJRDB追加情報検証

本番180の44code pinと21学習source、policy/activation/servicesを編集しない。別namespace `scripts/jrdb_feature_probe181/`、artifact `artifacts/jrdb-feature-probe181/` を使う。live/.venv Python3.12/pandas/numpy/LightGBMの現runtimeを固定する。新HTTP/DB接続0。

## 設計

- features.py: native180 `dataset/features100.parquet` の全937475行を読み、77列をそのまま保持してP又はTを追加。SEDは採用済原本closure、CHAは179 member receipts/CASから再decode、native血統IDで結合。16本程度のP数値、T1既定12列。原本の会員値はログへ出さない。
- runner.py: current FIXED_PARAMS/300round、binary label、annual cutoff、train-onlyカテゴリ辞書を継承。PRだけ7暦年window。単一childworker、timeout/RSS/全ledgerと完全cache、保存native再予測を実装。
- evaluate.py: 現win77保存予測のcode/data/receipt/hashを検査して同seed平均で対照。新候補も全model原本と保存予測を再照合。NLLだけレース内比を使いraw metricを別表示。選抜規則を固定しscreen→selection create-once→confirm→finalの順。
- registration.json: データがREADYになった後、source/data/schema/params/runtime/評価とbudget/年度/selection rule/旧本番pinsを固定してから新fit開始。旧source-exclusive180登録へ新fitを追加しない。

## 固定実行

P/T/PR各2021..23×seed1..3=27fits。screen適格から最大1候補を凍結し2024/25×3seed=6、2026×15seed=15、最大48。適格0なら27で終了。確認不通過でも同候補の2026診断は実行するが救済・別候補変更はしない。3候補の99%CIは保守的な不確実性表示であり過去の全研究に対する補正ではない。

raw品質許容はECE<=max(control*1.5,control+0.001)、raw logloss差<=0.0002、Brier差<=0.0001、Σp meanとmin/max・勝者p・有限値・完全fieldを報告。screenはpooledと各年度のECE/raw許容を要求し2/3年以上ΔNLL<0。全targetrace coverage100%、100race/20days以上。pooledは馬平均ではなくrace平均NLLで選ぶ。丸め誤差の改善誤認を避けるため、screen改善符号/pooledと改善支持CIは−1e-12未満。改善支持には99%CI上端<−1e-12、非劣化は上端<+0.002−1e-12を別集計する。総合判定は確認pooledと2026最終診断のAND＋各確認/最終年度のraw許容を必須化し、2026だけが良くても前段の不通過を救済しない。

## 品質と保持

未知/未来/同日改変・corner前詰め・全頭欠け・blank0/99・7日境界・カテゴリ未知・annual cutoff・PR学習window・不完全cache・失敗0retryを合成検証。原本とfullfield/source来歴、モデル保存再予測、選抜・metric/CIを別担当が独立検算。本番44/21pinsとglobal configを開始/終了で再照合。変更が他作業から入った場合は勝手に修復せず差分を記録する。

## Constitution

native血統ID/person namespace維持、2007以降、結果の今走混入0、train-only辞書、評価先行、未確認単位/指数を除外、raw確率を再正規化しない、本番自動採用0。初期設計の独立レビューはjrdb181_independentが担当しP/T/PRの情報・期間分離を支持。7日lagのPIT限界とcornerの前詰めを受入条件へ反映した。

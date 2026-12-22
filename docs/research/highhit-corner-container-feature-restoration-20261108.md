# 通過順の型復元：特徴入力の独立確認まで完了

**通過順の保存形式によって失われていた6列の値を、補完せずに復元できた。** 497頭の入力で、5列は416頭、残る1列は404頭に値が戻った。他の135列は元入力と不変で、独立実装でも全141列が一致した。予測精度・回収率の改善はまだ測っていない。目標active・未達。

原Parquet・原予測・元の18条件93選択・保存モデル・校正器・stageは変更していない。メモリ内のcorner_ordersの1次元ndarrayだけをPythonlistへ戻し、元と同じ凍結feature builderで再構築した。天候/馬場や意図的な馬体重欠損は触れていない。歴史的結果の範囲も2026-11-07以前のまま。

| 復元した列 | 元の欠損頭数 | 値が戻った頭数 | 残る欠損 |
|---|---:|---:|---:|
| rel_corner_pos_avg | 497 | 416 | 81 |
| style_mismatch | 497 | 416 | 81 |
| asof_late_gain_avg | 497 | 416 | 81 |
| asof_late_gain_best | 497 | 404 | 93 |
| asof_early_pos_avg | 497 | 416 | 81 |
| asof_mid_move_avg | 497 | 416 | 81 |

残る欠損を推測で埋めていない。原入力を未変更Framesから一回再構築し、元141列×497頭との全値・順序・型の一致を先に確認した。その後の補正入力では、許した6列以外の135列を厳密比較した。新しい非欠損値は有限で、clipや値の足切りはしていない。producerのfeature buildはこの2回だけ、新しいモデルfit・native推論・DB・HTTPは0。型のコピー/非配列保全と2次元拒否の限定2テストは初回PASS、Ruffも初回PASSだった。

独立担当はtolist()を使わず、配列の各scalarを別の方法でPythonlistへ写し、全966,738セルを確認した。966,075配列は1次元・非空で型/長さ/各値を保持し、残るNone663セルは同じ欠損を保持した。原memoryのcorner型/値のfingerprintとファイルSHAも不変。共有された凍結純builderで補正入力だけを一回再構築し、全141列のdtype・欠損配置・非欠損floatのbitをproducerと一致確認した。補正Parquet自体のSHAも一致した。

独立監査は初回26,706検査でPASS、802束縛ファイルのSHAは前後一致。独立側は元入力の再構築や基準nativeの再実行を行っていない。元入力A/Aはproducerの保存証跡とsource/入力SHAを確認した範囲であり、独立に全特徴公式を実装し直したという意味ではない。新native・fit・DB・HTTPは両側とも0。

全5project namespaceのloaded submoduleが凍結source由来であることをimport後・各build後に確認し、外部runtimeファイル・Python起点・非System native画像も前後に確認した。原captureのcredential-containing moduleをimport/実行せず、新しい研究CLIから純feature APIだけを使った。

次は復元済み入力を同じ6モデルへ計216回のnative推論で適用し、固定校正・固定stageを経た全頭予測を保存する。sourceの別レビューとfreeze後に実行する。既に結果を読んだレースの比較と、新forecast ready後の未発走比較を分ける。新しいforecastへ古い朝の価格を割り当てて、正式な前向き回収率や改善確認とは呼ばない。今回の入力復元だけで9方式144条件の採用0を変更しない。

本番/DB変更・購入0。can_adopt/eligible_for_formal_verdict/goal_achievedはfalse。

保存補正入力: `artifacts/highhit-corner-container-replay-20261108/coordinator-private/features-first/features-restored-preweight.parquet`（SHA256 f0ee3dc607b4c644a3ad07f5fea9d228d56351d2d1e4afc141d56fc2f3d35f55）。独立監査: `artifacts/highhit-corner-container-independent-20261108/run-first/audit.json`（SHA256 06bb6a56d42769ee7dbbe7831fbe8cd41e79db89bf1a9e478faca4342aada161）。

原因の切り分けは [保存形式の診断](highhit-forward-corner-container-diagnosis-20261108.md)、12:44の固定予測の途中精算は [前向き精算更新](highhit-forward-db-second-20261108.md)。

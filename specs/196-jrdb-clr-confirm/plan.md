# Plan: 固定FULL_SMALLの15 seed追試196

Python3.12、既存live/.venv、LightGBM4.6、pandas/numpy/pyarrow。新研究をscripts/jrdb_clr_confirm196、artifacts/jrdb-clr-confirm196へ分離する。dirty mainをreset・branch切替しない。195のコード・レコード・本番入力修正を保全する。

1. 独立設計レビューを並走し、h2の旧3モデル再用＋新12、latest新15、単一条件・同じ112/CLR15 seed対照を固定する。既読期間での追試とnominal統計を明記する。
2. 195科学終端・受入・結果文書のcurrent physical reference unionをfreshhashし、新guardへ固定する。歴史runtimeは既存のCAS証跡を保全し、現行pathの例外を新設しない。
3. inputsが3原receipt/全学習・評価projectionを再照合し、rootがregister/evaluate/common、別担当がrunner/cycle、独立担当が数学・native・指標/CI・終端を検証する。
4. 195のrunnerのglobalやseed上限を改変せず、新しい薄いrunnerで固定2fold/15 seed/選抜なしを明示する。既存179の辞書/行列、180のeligibility、190の目的関数のpure helperを再利用する。時間を要した195の選抜再帰は持ち込まない。
5. code/data/guard/親/予算を登録して凍結し、独立prefit後に27新fitを単workerで実行する。live環境の依存importを事前確認し、全実PIDとowner wait/exitを記録する。
6. 同じcanonical targetへ15 seedの予測を再生成し、raw半混合のまま各指標を計算する。h2nominal99%と99.75%補助、latest母数不足を別扱いにする。
7. 全native・ensemble・指標・source保全・費用・プロセスを閉じ、結果文書と機械可読証跡を残す。候補採用はしない。

独立second opinionは薄い新moduleと再用3の原履歴保持を支持した。補助99.75%区間の提案を採用し、過去全探索の補正済みとする案は採らない。新synthetic fit予約は不要で、195の同容量3実モデルとfitを使わない合成検証を利用する。

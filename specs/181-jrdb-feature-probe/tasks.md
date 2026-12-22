# Tasks: 181 JRDB追加精度検証

- [x] T001 現77/100・既存結果・未使用原本の棚卸し、独立設計レビューと固定条件を保存する。
- [x] T002 P/T特徴原本再生成、全field/元77不変/時刻/coverageと意味を検証する。
- [x] T003 fixed runner/cache/年度・7年window/予算/再予測を合成検証する。
- [x] T004 対照保存予測/全頭/metrics/daybootstrap/選抜を学習前に検算する。
- [x] T005 DATA_READY後に新181登録を固定しscreen27fitsを実行する。
- [x] T006 規則で候補0又は1を凍結し確認6・最終診断15fitsを実行する。
- [x] T007 全fit/対照/選抜/指標/費用を独立照合し本番不変を確認する。
- [x] T008 棚卸し・結果・採否と次のlive接続/PIT/前向き課題をresult-review.mdへ保存する。

終端: 全48fit/独立93native再予測PASS、総合NOT_SUPPORTED。改善未確認も事前の成功条件SC-004に含み、本番不変のまま検証を完了。

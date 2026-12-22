# 2026-11-08 発走前の単複比較記録

2026-11-08 09:35 JST時点のsnapshot。**36レース497頭を発走前に予測保存し、価格鮮度等の入力検査を通った29レース395頭を、単勝9＋複勝9の固定条件へ登録した。今日の着順・払戻は未読で、回収率は未確定。** 条件達成の証拠ではない。

| 記録 | 実時刻 JST / 件数 |
| --- | --- |
| 推論・耐久保存ready | 09:27:55 |
| 18条件登録 | 09:29:12 |
| 全条件の選択キー耐久保存 | 09:32:30 |
| 対象の最初の保存post | 09:45:00 |
| 価格鮮度等の検査を通った対象 | 29レース395頭 |
| 価格が古く除外 | 7レース |
| 18条件にまたがる選択行 | 93行（条件間の重複あり） |

選抜は登録済みと同じ式・同じ6mix/preweight/原132の固定過年λで、現行モデルや歴史市場混合へ置き換えていない。単勝p>=20/30/40%×保存EV>=1/1.1/1.2、複勝p>=50/60/70%×保存下限EV>=1/1.1/1.2、各該当100円・順位/頭数上限なし。最も広い各条件では単勝18点、複勝11点の候補を保存した。実際の購入は行っていない。オッズ下限・予測EVは最終払戻や期待回収率の保証ではない。

## 確認済みの範囲

前日の固定233ファイルのうち、現worktreeで別作業によりpipeline.pyだけが変化していた。HEAD原本が旧固定SHAと完全一致したため、旧233ファイルをprivateの隔離コピーへ保存し、元の研究recipeをそのROOTで実行した。現worktreeは変更していない。推論とDB読取が参照したrepo module73元のSHAも、隔離された固定素材と一致した。

別担当が、全233ファイル/73 import元、762時計点、2snapshotのREAD ONLY/REPEATABLE READ/DB-host時刻差、history<D、29全頭集合と静的入力一致を確認した。両pool58件の価格来歴はjra_officialで、観測/公式時刻が一致。最大公式価格ageは約25分55秒で30分以内だった。29対象すべてで登録・選抜耐久保存が保存postより前で、選抜完了から最短postまで約12分30秒あった。

別式で全497予測と価格を読み、登録18式の93選択キー・値・100円stakeが保存版と完全一致した。確認作業によるDB/HTTP/追加native推論/新fit/今日結果払戻読取は0。取得本体でもDB書込・HTTP・新fit・本番変更は0。

## 残る検証

独立確認は時計・全頭・価格来歴・選抜の範囲であり、**今日の全native model推論、encoded features、全履歴内容を再構成した完全な独立監査はまだ行っていない。** 前日のfull監査PASSを今日へ転用しない。今日の予測再構成を確認し、保存post後の原本に裏付けられた全頭結果・払戻へ接続する。未確定・未取込・不整合はpending/nullで、0円にしない。1日だけの損益で目標達成とは判定しない。

- [登録済み18条件](../../artifacts/highhit-forward-evaluation-20261108/registration-first.json)
- [発走前選抜の耐久保存receipt](../../artifacts/highhit-forward-evaluation-20261108/selection-first/selection-receipt.json)
- [独立の入力時点・価格・選抜確認](../../artifacts/highhit-forward-evaluation-20261108/registration-and-selection-independent-review-first.json)
- [今回の過去データ18条件検証結果](highhit-place-return-temporal-audit-20261108.md)

can_adopt/eligible_for_formal_verdict/goal_achievedはfalse。goalはactiveのまま継続する。

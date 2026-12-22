# 単複比較のための新しい発走前同時記録CLI（次段階）

2026年11月7日。歴史の価格条件検証と並行した棚卸しで、今日のPredictionRun保存が全モデル合計0件と判明した。価格だけを保存した9レースは旧規約では適格0。元snapshotや当時時計を後付け予測で昇格させず、新しい予測・新しい判断時刻を持つ別研究レシピとして記録経路を整備する。

この文書は次段階の計画であり、実装・稼働済みの証明ではない。学習・校正器/λfit・本番worker設定変更・DB書込・HTTP取得・自動スケジュール登録を行わない。保存先は新規ローカルartifactのみ。

## 二つの読み取り専用snapshot

1. 初回CLIは実JST当日Dだけを扱い、過去日/未来日の指定を拒否する（将来日フレームの履歴への混入を避ける）。READ ONLY REPEATABLE READをSQLで確認し、当日の未発走対象をDB実時計で選ぶ。モデル/係数学習末日<対象日、12桁race ID、5頭以上、全started ID/馬番unique、発走まで5分以上を要求する。未来時計の注入は禁止。
2. 履歴は `load_frames(end_date=D-1)` で取得し、当日は対象Race/RaceHorseだけ別SELECTする。`load_frames(end_date=D)`は当日結果値を読むため使わない。履歴結果はrace_date<D、対象日/対象raceの着順・結果値・払戻値をSELECTしない。例外はtarget race_idに限定した固定SQLの結果存在COUNTだけで、第1/第2snapshotの開始済みguardに使う（COUNT>0/不明は不適格、予測入力や政策選抜に使わない）。Frames4表と時計・モデルSHAをParquetへ保存し、DB接続を閉じる。
3. 保存ファイルだけから既存 `assemble_feature_matrix` の固定138特徴を生成し、全頭入力・厳密過去started履歴を保存する。既存6mix `predict_mixture` をpreweightで使い、body weight系maskと履歴career/gap整合性を確認する。新特徴・新学習・別seed選抜はしない。
4. 保存された勝率平均からeps=0でTop2/3を導出する。member head平均を本番表示確率と取り違えない。原132の2026/preweight過去年λをSHA固定して用いる場合、現runtime完全一致ではなく固定研究レシピと明示する。全model/member metadataと係数学習期限、各ファイルSHAを検査する。
5. 入力・全頭予測・member出力・実生成/推論ready・耐久保存完了時計をファイルへ保存し、fsyncとreadback SHA確認後にready実時計を採る。その後、**新しい**READ ONLY REPEATABLE READで最新の単勝/複勝価格・全頭・観測時刻・公式時刻・各価格provenanceを取得する。予測が価格観測より後でも、両方を知った実判断時刻が発走前ならこの新規レシピとして検査できる。旧「価格観測以前の保存PredictionRun」規約と混ぜない。
6. 予測ready≤新判断時刻<発走、価格観測と公式配信時刻の両方が判断時刻以前・age30分以内、判断時点で発走まで5分以上、全started/馬番が同じ、core/provenance時計が一致、単複それぞれ価格が全頭有効であることを要求する。単複は「同じ判断時点で利用可能な別観測」と定義し、pool間の公式/観測時刻差も保存して30分以内を要求する。日付/発走時刻/距離/芝ダート等のレース識別条件も照合する。特徴snapshotの対象Race/RaceHorseのモデル入力に影響する静的値（going/weather/騎手/斤量/性齢/枠等を含む）と現在値が変われば不適格として再生成を別記録にする。取消の部分補正・再正規化で通さない。race_statusがstarted/running/finished/cancelled等を示す場合は予定postが未来でも拒否する。NULL/unknownは、専用COUNT=0を含む他guardが揃えば診断flagとして保持し、それだけで研究記録を全拒否しない（市場発売中を確認した意味にはしない）。
7. 判断recordの実耐久保存完了が発走前であることを再確認し、遅ければ不適格理由を保存する。価格が古い、field変化、入力欠損、モデルcutoff違反、保存遅延は全て理由付きで残す。結果によってその記録を更新しない。

## 記録契約と検証

元履歴4表、対象出走表、全特徴とdtype/schema、過去履歴、各member/混合3確率、価格low/high/単勝、出走集合、静的入力digest、provenance、raw/model/source/runtime SHA、全実時計、適格/除外理由を一組にする。価格の下限/中値を最終払戻の保証や期待配当と呼ばない。

合成では、D-1 cutoff/当日結果値SELECT禁止（固定の存在COUNTだけ許可）、READ ONLY/RR、futureclock注入拒否、5〜7頭Top2/8頭以上Top3、固定λ/eps0、fullfield変更拒否、価格age境界、snapshot間の更新、保存が発走後になるケースを検証する。実データ試行はsource/plan/modelを事前freezeし、着順・払戻値を未読のまま一度保存する。証跡は `results_values_read=false/result_presence_count_read=true/payout_values_read=false` を区別し、結果テーブル自体の未読とは主張しない。独立担当が保存原本だけで入力・時点・各body予測と判定を照合する。

最初の実行は記録経路の検証であり、ROI改善や条件達成ではない。集めた記録で新しい価格条件を採点するときは、その条件・窓・複数比較・欠損方針を結果閲覧前に別固定する。購入・推薦の本番切替は含まない。

独立レビューは2snapshotでの因果順を支持し、fsync/readback後ready、公式時刻の鮮度も検査、レース識別条件の再照合を追加提案した。これらを反映した。

追加独立レビューの、RRの固定transaction時計だけでなくclock_timestampとhost実時計を前後で検査（逆行/5秒超のずれは拒否）、既知の発走済みstatus拒否、model/calibrator/encoder/係数/λの全学習期限確認、SHAを検証したローカル不変コピーからのモデルload、pool時刻差の保存を採用する。原body/原sourceは変更しない。各native推論回数（member traceの再生を含む）は実数を保存し、新規fit0と区別する。

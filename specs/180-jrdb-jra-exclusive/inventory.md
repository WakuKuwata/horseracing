# 180 依存棚卸し（2026-11-16）

## 現行と置換先

| 対象 | 残る依存 | 新経路 | 状態 |
|---|---|---|---|
| 通常取得policy | `config/source-operations.json` は netkeiba 有効、直前元も netkeiba | 正の source contract を持つ `config/source-exclusive180.json` | 公式calendar照合済みpolicyへ実切替・3プロセス再起動・復旧確認済み |
| 手動取得 | `scripts/near_post_ops.sh` の旧取得client/robots | `scripts/source_exclusive_ops.sh` / `manual.py` | entries/quote/refresh/resultsをnative serviceへ接続。dry既定・禁止先拒否済み。morning専用CLIと09前原版sealの作成・登録も接続済み |
| JRDB business書込 | `upsert_jrdb.py` が既存人物写像・語彙translator・`bloodline_for` を利用 | `entries.py` のnative人物と原本属性receipt | 合成検証済み。実書込未実施 |
| 人物 | `id_mappings(source=jrdb)` に既存DBとのpairから作られた1,516件、manual55件等 | 正式SED優先・KYI補完の5桁native code、人物種別namespace | 全937,475行を正式原本で照合済み。旧対応表read 0 |
| 脚質・系統 | business向け旧語彙木と既存Horseの属性 | 正本DBのnative脚質・4桁系統＋raw UKC | 正本はnative値と確認。既存Horse属性を当日入力へ流用しない |
| 学習77列 | V5保存行 `rows_v5.parquet` と旧人物集計 | canonical read-only export→原本人物overlay→native集計 | 937,475行・66,089平地レースのnative export完了。旧保存行は生成経路で読取0 |
| T2/M1追加23列 | 旧179派生shardは旧基準行から生成 | 保存JRDB原本CAS/receiptsから新native母集団で再生成 | 原本から23列を全件再生成・独立照合済み |
| 本番特徴量 | `market_ev.ROWS_SQL` がcurrent DBを元に計算し元を制限しない | native履歴snapshot＋承認原本当日field＋JRA公式列証跡 | 原本履歴＋当日entry＋公式列証跡で実装・結合検証済み |
| 公式ID結合 | `alias.resolve_horses` / 人物aliasの旧表到達 | canonical血統ID/公式原本で裏付けた新対応のみ | 血統番号と正規IDのみで結合。人物変更を原本で証明できない場合は未提供。旧表遮断試験済み |
| 公式馬場/天候 | 現公式更新だけではheader更新が不足 | entries/header原本の列別証跡 | 実装・結合検証済み |
| 単勝モデル | 旧V5/179は旧語彙・人物統計で学習済み | 別登録pure77/pure100 | 120fit完了（2026単勝両版15seed、着内各3seed＋歴史診断84fit）。全120保存再予測誤差0 |
| 独立着内 | 旧top2/top3も旧77列依存 | native77列から別学習 | nativeで各年別学習済み。top2品質FAIL・不採用、top3 PASS |
| fallback/API | 179 activation欠落で旧V5へ戻る | source-only時は同contractのpure77又は未提供 | 実装・結合検証済み |
| 履歴水位 | canonicalは2026-11-08まで、currentの11/14・15を無条件に借用できない | JRDB正式版/JRA公式原本によるnative更新receipt | JRA公式原本で11/15まで補完。69平地＋3障害除外、未説明0。公式開催calendarに従って先行日未補完なら拒否 |

## 保全

現179 runtime-v3の89 sourceとactivationを `artifacts/source-exclusive180/legacy/` へ実bytes/hash付きで保存した。既存学習登録、モデル、予測、購入・印・判断記録を移行入力として書き換えない。旧policy/activationをbyte-exact保存し、復旧時の3プロセスと全34レース・日次表示の完全一致を実証した。通常運用は新policy/activationへ切替済み。

「DBのsource列がJRDB」「netkeiba=false」だけでは移行完了にしない。旧人物写像・語彙・派生学習行・旧モデルfallbackを含め、生成経路と運用経路の両方が置換対象である。

## 評価と時刻の制限

旧V5の保存予測・旧headの保存予測は評価の比較対象としてだけ読み、新学習・新予測の入力には使わない。履歴のsourceが許可元だけであることと、全過去データが当日提供原版であることは別であり、後者は未証明。100列版の追加23列は当日09:00前の原版・全頭対応・指数承認が揃う場合だけ許可し、不成立なら同source契約の77列版を使う。100列の77列に対する追加効果は確定していない。

新期間には旧V5/179へ戻らない。最初のsource-only切替日より前の保存予測は明示的に `legacy_historical` として表示し、JRDB/JRA限定に再認定しない。人物・馬場・取消・価格・履歴の証跡不足は未提供とする。

# テン3F欠損学習の6メンバー混合への増分検証

2026年11月3日。前回保存したテン3F欠損対応のjoint枝を現行6メンバーレシピに差し替え、予測精度と回収率への増分を実測する。AGENTS.mdに従い独立担当の設計意見を取得する。既読開発期間の研究であり、本番・DB・既存source/成果物は変更しない。新規学習・係数fit・ハイパラメータ探索は0。

## 比較の固定

基準は130の年次過去学習joint125列×seed42/43/44とanchor138列×同3seed、固定順・各1/6。候補はjoint3本だけを前回の欠損対応学習へ差し替える。anchor3本は両腕とも同じ130年次cacheを使用する。6本すべてを欠損対応再学習した実験とは呼ばない。

111 snapshotのSHAは58397ba94dc685c6e49b509619fb447106702d869adebc38889b021f3be6859a、最終日は2026-08-23。各年の本体・OOF校正は前年末以前の学習。前回の保存42outerを再利用し、自然入力・当日馬体重3列(weight/weight_diff/carried_weight_ratio)を全欠損にするpreweight予測だけを追加する。prev_weightは保持。副fullは前回保存natural予測を使用する。scarce/natural（テン3F）とfull/preweight（当日体重）は別軸であり、今回は自然テン3F条件だけを対象にする。anchorもテン3F3列を持ち、年次本体が未保存のため、全6本へ模擬欠損を適用した混合を捏造しない。

同seed・同評価年の130固定補正係数を両腕へ使用する。jointのcentered_logpは各腕自身の確率から計算する。補正後6本のwinを算術平均した1つのensembleを比較し、前回の3seed別損失平均とは区別する。混合後のTop2/3は現131のeps=0・win保持の演算を使い、132保存の年別/regime別baseline λを両腕へ固定する。λは過年のみ、2020年だけfallback=(1,1)。過去の実運用latest λの来歴再現とは呼ばない。

全21controlのfull/preweightを130同seed年cacheと全valid全頭3headでbit照合する。混合baselineも130保存NLLと132固定λの保存予測へ全件照合し、違えば採点前に独立診断する。変更した新結果を見て閾値や対象を選び直さない。

## 精度

主は自然テン3F・preweight・2021〜2026年。2020年はλの初期化年として主から外し、全7年と2026年単独、全年度別を必ず併記する。fullは副条件。勝馬NLLはcompleteかつ単独勝馬のレースを等重み、Top2/3 binary loglossとwin ECEはcomplete全STARTED馬を等重み。取消除外、DNF/失格0、同着は品質指標に含める。ECEは既存ece_equal_mass目標10bin、同率境界を分割しない。

NLL差は候補−基準。開催日paired ratio bootstrap4000回・seed20260907・98.75%区間を固定する。品質ガードはTop2/3 logloss差各≤+0.0005、win ECE差≤+0.001。主NLL差<0かつ区間上端<0、品質ガード全通過を「混合の精度改善を支持」とする。年別・2026年の符号も報告するが、前回joint単独の−0.002閾値を混合の閾値へ移さない。主条件の失敗を副条件で代用しない。

## 回収率

回収率は精度と別に判定し、6本勝率の改善だけから利益増を推測しない。以下を同一レース・同一価格・同一ルールで比較する。

1. 主下流検証は151保存の2022〜2026-06-21の14,893レース。市場q・MEV確率・6本能力予測を混ぜる既存plus_predictionについて、同年の保存係数を固定し、能力予測だけを候補6本へ差し替える。係数の再fitはしない。元151全頭予測・購入・会計の再現を先に確認する。主EV>1.0・各100円・最大10頭・EV降順/馬番/馬ID順、1レース上限1,000円、残額現金。EV>1.2とfullは感度。151は研究用の下流混合であり、現行注目条件ROI77の配信モデルを改変したとは扱わない。
2. 直接購入の診断は自然6本勝率×保存確定オッズのEV>1.2。143等で固定した予算1,000円/レース・最大10頭・EV降順/馬番/馬ID順・100円単位均等floorを主、各100円・全該当を副にする。2021〜2026-06-21の既存market_ev行との完全field共通集合。race_ok・非同着・全頭価格有限正・教師一致を要求し、部分fieldの行joinで縮めない。不完備や馬番異常はレース全体を除外する。
3. 保存判断時価格の診断はjudged389のうち111評価期間内かつ全STARTED馬集合が一致するレースだけ。価格O_Jは両腕共通、精算は公式payout_yen（100円当たり）。主flat100、副budget1000、EV>1.2。これは年次OOS履歴入力へ判断時価格を重ねる限定診断であり、当時125/138列が発走前に捕捉されたことや全経路の実行可能性を証明しない。8/23後へモデルを流用せず、揃わないfieldを全レース除外する。期間不足も結果として残す。

1/2の精算はwon×確定オッズの払戻近似であり、公式払戻の実収益・購入可能価格ではない。選択は両腕の同一ルールだが投資総額は異なるため、ROIと利益を併記する。購入数・的中・投資・払戻・利益・年別・最大DD・上位5払戻を0にする感度・追加/除外/共通購入を保存する。長期DDはrace_date/race_id順、判断時は保存post_time/race_id順。

全共通開催日（無購入含む）をpaired復元抽出し、各replicateで払戻/投資の比率を計算し直す。4000回・seed20261103・98.75%区間をROI差と共通レース当たり利益差へ併記する。0投資はROI=null、未定義replicate数を報告する。1回でも片腕0投資の反復があればROI差区間はnullとし、有限反復だけで条件付き区間を作らない。利益差区間は全反復を使用し、単日の区間は算出しない。主下流条件でROI差・利益差がともに正を点推定改善とし、両区間の下端も正の場合のみ歴史proxyの改善を支持とする。閾値・年・政策の良いものを後選択しない。少数の判断時診断だけで採用判断をしない。

## 保存と実行

新sourceはscripts/roi_explore/first3f_mixture_increment_20261103/、出力はartifacts/first3f-mixture-increment-20261103/。元保存42outer・校正器・前処理はSHA参照し複製学習しない。追加member予測42本、補正後各6memberのwin、両腕の混合全頭3head/教師/採点フラグ、購入ledger・race/day会計・全指標・CI・判定を保存する。

freeze前の旧来歴検査168binding中、151が参照するdirect_return_model.pyの1件だけが10/28のextra-booster-year追加により旧SHAと異なった。独立診断を行い、旧出力や現在sourceは変更せず、Git履歴から元SHA caf883581ab5429172a5af5056969b4c614efb9f24ab230fd3335de23f9cb676と完全一致するソースをlineage-sourceへ回収した。失敗precheck、現物SHA、旧Git revision、回収SHAを保全して新freezeに結合する。この1件以外のsource/data不一致はfail-closedとする。回収sourceも現在の同moduleも本実験ではimport/実行せず、151の保存予測・同年係数・会計の再計算を行う。旧研究の全来歴を現在sourceから再構築したとは呼ばない。

source/tests/計画/runtime/native/入力/係数/全モデルを採点・全推論前にSHA凍結する。小規模smoke・合成検査後に全件実行し、create-once receiptと出力manifestを残す。旧freezeを保全し、新scopeの全依存を追跡する。max2 heavy process・各1threadを全agent合計で守る。失敗は保存し、再試行前に独立診断する。

独立担当は新runner/scoreをimportせず、補正項・centered_logp・6本平均・同λのhead・指標・選抜/会計・bootstrapを別式で検算する。追加preweightは保存本体から全42本の全頭を再生し、旧130対照parity、時点・全頭・SHAも確認する。最終報告はdocs/research/first3f-mixture-increment-20261103.md。研究判断のみでcan_adopt=false/eligible_for_verdict=false、精度とROIの結論を分ける。

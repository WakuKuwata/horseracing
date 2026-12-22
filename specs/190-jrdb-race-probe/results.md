# 190 レース単位学習・JRDB相対特徴の検証結果

2026-11-17。承認された3案の学習・比較を全段階まで完了した。最終結果と独立監査の証跡を以下に示す。

## 比較条件

CL128はP128と同じ128列でconditional-logit、RELはP128+R18の146列でbinary、CLRは同146列でconditional-logit。各候補の正式比較予測は0.5×保存112+0.5×新親で、現行B50は0.5×保存112+0.5×保存P128。300round・feature_fraction=.8・63leaves・minleaf1000・L2=10・bagging=.8・1thread・無加重を揃えた。CL親はnative raw_scoreに一回だけrace-softmaxを適用し、binary親はnative sigmoid。混合後の追加正規化・校正・offsetなし。

開発2021〜2023年は各3seedで3案27fit。事前のpooled負・3年中2年以上負・全年度raw品質を満たす中でCLRを選択した。CL128はpooled点差が負でも改善年数を満たさず、RELはpooled点差が正。確認2024〜2025年各3seed、最終2026年〜11/8各15seedはCLRのみ。各年は2007年から前年末までで学習し、年をまたいで再選択しない。

## 全宣言馬の相対入力とデータ監査

既存185の937,475行・172列（適格895,515行）を、全セル・型・順序まで維持。追加R18を含む研究共通データは190列。元native SQLがentry_status='started'に限定されていたため、その集合をpeer作成には使用しなかった。

KYI原本2,144日・972,296宣言を血統番号で再構成し、対象レースの940,969頭をpeer入力とした。元データにない宣言馬3,494頭も、CYB2指標と過去正式SEDのlag7集計から独立に復元。185の有無・現レースのラベル・statusで値を補ったり欠測にしたりしていない。

6入力は調教指数・仕上げ指数、P16 mean3のearly_position_frac/last3f_rank_frac/position_gain_frac/pace_rank_balance。各指標の自己値−他馬中央値、他馬に対する値のpercentileを12列にした。さらに宣言数・既知peer率等4列と、他の先行型比率・自己frontnessとの積2列を追加した。方向はrawのままで、高いほど良いとは定義しない。欠測を0や低評価で代用せず、peerの分母は全宣言と既知計測値を区別した。

CYBは凍結原本一覧の2,050archive＋95dailyを正しく識別。旧180と同じ土日限定の歴史assumed-availabilityを全宣言馬へ共通適用した。平日/祝日のraw既知値を新Rだけへ追加せず、元の欠測規則を維持して6入力を元937,475対象へNAまで完全一致させた。この規則は当時の実際の配信時刻や平日未配信の証明ではない。

独立担当は190のbuilderを再使用せず、原本キー/CYB/過去P4/全R18を再計算した。R18は別のsortedfinite self-removal oracle、P4はgrouped rolling/merge_asofで照合し、全値・NAの差0。原本10,954物理参照を作成前後で確認した。

## 目的関数と動作検証

レース単位のgrad=p−y、対角Hessian=max(p(1−p),1e−6)を、旧loop oracle・有限差分・極端score・馬順の置換・部分field/誤label/weight拒否で独立検証。全学習・予測groupに一意の勝者と完全なfieldを要求する。確率化に結果ラベルは使わない。

106テストとRuff合格。予約6開始/120秒の範囲で、生成データ24行・2列の実LightGBM smokeをbinary/conditional各1回、計2開始・約0.0204秒だけ実行した。両方とも保存再読込のnative差0。これは実JRDB学習とは別会計であり、予測精度の改善を示す試験ではない。

## 主結果

**48回の実学習と全段階の集計を完了。組み合わせ案CLRは開発期間と2026年でNLL点推定が改善し、2026年の1位的中数・logloss/Brier/ECEも改善した。一方、確認2024〜2025年のpooled NLLは小幅悪化し、主99%CIはいずれの期間も0を含むため、安定した精度改善の確証は得られていない。総合はRETROSPECTIVE_NONINFERIOR（固定余裕内の非劣性）であり、本番B50は維持する。**

3案すべてを2026年まで比較した結果ではない。3案の開発比較でCLRを事前規則により選び、その1案だけ確認・最終期間を閉じた。新しい学習回数・混合比・校正・入力を途中で追加していない。

### 3案の開発比較：2021〜2023年

全案各3seed、9,600レース・132,324頭・321開催日。差は候補−B50の勝者NLL、負が改善。現行B50のNLLは1.913376812、1位的中数は3,244/9,600。

| 方法 | 候補NLL | 対B50差 | 差の99%CI | 1位的中数 | 選択 |
|---|---:|---:|---:|---:|---|
| 学習目的だけ変更（128列） | 1.913226918 | -0.000149894 | [-0.001409020, +0.001097606] | 3,197 / 9,600 | 改善年数不足（負は2023のみ） |
| 相対特徴だけ追加（146列） | 1.913862031 | +0.000485219 | [-0.000469538, +0.001421213] | 3,213 / 9,600 | pooled点差正 |
| 両方の組み合わせ（146列） | 1.912589014 | -0.000787798 | [-0.002029853, +0.000468081] | 3,218 / 9,600 | 選択（3年全て点差負） |

全案のpooled raw品質はB50/元112の両上限を通過した。CL128はpooled点差が負でも2021/2022が正で、事前の「3年中2年以上負」を満たさなかった。CLR選抜は2026の結果を見た再選択ではない。

### 選定済みCLRと現行B50の比較

| 期間 | レース | B50 NLL | CLR NLL | 差 | 差の99%CI | B50→CLRの1位的中数 |
|---|---:|---:|---:|---:|---:|---:|
| 開発2021〜2023 | 9,600 | 1.913376812 | 1.912589014 | -0.000787798 | [-0.002029853, +0.000468081] | 3,244 → 3,218 |
| 確認2024〜2025 | 6,332 | 1.892801023 | 1.892993141 | +0.000192118 | [-0.001299847, +0.001710798] | 2,182 → 2,172 |
| 最終2026〜11/8 | 2,783 | 1.908030526 | 1.907939272 | -0.000091254 | [-0.001881939, +0.001740809] | 967 → 974 |

確認期間の年別NLL差は2024年+0.001199651、2025年−0.000808438。pooledでは+0.000192118となり改善支持はfalse。2026年は−0.000091254だが99%CI[−0.001881939,+0.001740809]で0を含み、改善支持はfalse。主判定は両期間の改善支持と各年raw品質をANDにしたため、総合改善は未確証。非劣性余裕+.002はconfirm/finalとも通過したが、それを改善の証明へ読み替えない。

### 2026年の確率品質と的中数

| 指標 | 現行B50 | CLR | 差（CLR−B50） |
|---|---:|---:|---:|
| 勝者NLL | 1.908030526 | 1.907939272 | -0.000091254 |
| raw logloss | 0.202792355 | 0.202618194 | -0.000174161 |
| Brier | 0.057194109 | 0.057138939 | -0.000055169 |
| ECE | 0.002461094 | 0.002209758 | -0.000251336 |
| 1位的中率 | 34.74668% | 34.99820% | +0.25153pt |

2026年は1位的中数967→974/2,783（+7件）。これらは点推定としての改善で、的中率差の有意性や前向き改善を主張しない。Top1は事前固定の補助診断であり主NLL条件を救済しない。締切後価格proxyは公式払戻・予測時点価格による利益検証ではなく、今回の採用判断に使わない。

## 完了時の監査と会計

実JRDB学習48開始・48成功・失敗0・未確定0。モデル/manifest/予測/特徴量定義192ファイル、各stage27/6/15、固定raw blend78組を照合した。実worker2253.913683秒、保守予約6開始/120秒を含む54開始・2373.913683秒（54開始/36,000秒以内）。最大1fit56.707461秒、最大RSS8,617,852,928bytes（16GiB以内）、研究cycle wall2537.000926秒。原本再構築・独立監査等の時間はcycle wallと別である。

生成データの実smoke2件は予約6開始内で別記する。実際のモデルfit総数は48実コーパス+2synthetic=50、予約込みの保守計上が54であり、50に予約6をさらに足す計算ではない。教師ありのreal fitを48以外に隠していない。

独立監査では190のobjective/runnerを再利用せず、全48モデルを別のrace-loop softmaxまたはnative binaryで再予測した。最大絶対差3.330669e−16、許容1e−12以内。全3phaseの全seed raw blend/ensemble/NLL/logloss/Brier/ECE/Top1、独立直接RNGによる20,000回paired-day99/95%CI、dual raw品質、CLR選抜・総合AND判定が一致。48モデルの主実装による保存再読込も確認済み。

旧179〜189の3,615保護ファイル、本番B50/朝184設定、研究ソース47ファイルは変更なし。管理対象controller/worker49 PIDはすべて終了。新提供元HTTP・DB接続/書き込み・本番モデル変更0。レース単位の正式softmaxは親の確率定義であり、混合後の生確率を後付正規化したものではない。

証跡:

- [学習前登録](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/training/registration.json)
- [学習前独立監査](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/reviews/prefit.json)
- [開発主解析](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/training/evaluation/screen/report.json)
- [確認主解析](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/training/evaluation/confirm/report.json)
- [最終主解析](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/training/evaluation/final/report.json)
- [実行完了](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/training/cycle-complete.json)
- [科学terminal](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/reviews/scientific-terminal.json)
- [運用terminal](/Users/kuwatawaku/workspace/horseracing/artifacts/jrdb-race-probe190/reviews/operational-terminal.json)


## 限界

全評価年は過去研究で参照済みで、未見holdoutや既往全探索の多重比較補正ではない。原本の一致とlag7は歴史09時PITや正式発行履歴を証明しない。結果はhistorical-revised上の比較であり、前向き精度・利益改善は別である。R追加+.8の特徴抽選変化も含む実用レシピ比較で、Rの純粋な因果的寄与とは断定しない。締切後価格proxyを採否に使わず、NLL・logloss/Brier/ECE・99%CIを既存B50/元112の両raw品質上限で確認する。自動本番採用は行わない。

"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/catboost-family-20261107"
DEST = ROOT / "docs/research/catboost-family-20261107.md"
QA = ROOT / "artifacts/catboost-family-independent-20261107"
ARMS = ("baseline", "catboost", "hybrid")
NAMES = {"baseline": "年次V84", "catboost": "CatBoost84", "hybrid": "固定50%混合"}
COMPARISONS = {"catboost_minus_baseline": "CB−V84", "hybrid_minus_baseline": "固定混合−V84"}


def read(path):
    return json.loads(Path(path).read_text())


def link(path, label):
    return f"[{label}]({path})"


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]*len(headers))+" |",
                      *["| "+" | ".join(str(x) for x in row)+" |" for row in rows]])


def number(value, digits=6):
    return "UNKNOWN" if value is None else f"{value:.{digits}f}"


def yen(value):
    return f"{value:+,.0f}円"


def percent(value):
    return "—" if value is None else f"{value*100:.2f}%"


def interval(value, multiplier=1., suffix="", digits=6):
    return "UNKNOWN" if value is None else f"[{value[0]*multiplier:+.{digits}f}, {value[1]*multiplier:+.{digits}f}]{suffix}"


def policy_rows(report, policies):
    rows = []
    for policy in policies:
        for arm in ARMS:
            p = report["policies"][policy]["arms"][arm]
            rows.append([policy, NAMES[arm], p["n_bets"], p["n_hits"], f'{p["stake_yen"]:,.0f}円',
                         f'{p["return_yen"]:,.0f}円', yen(p["profit_yen"]), percent(p["roi"]), f'{p["max_drawdown_yen"]:,.0f}円'])
    return table(["購入規則", "条件", "買い目", "的中", "賭金", "払戻", "損益", "回収率", "最大DD"], rows)


def accuracy_table(report):
    names = {"winner_nll": "勝者NLL", "win_ece": "勝率ECE", "win_binary_logloss": "勝率binary logloss",
             "win_brier": "勝率Brier", "implied_top2_logloss": "Top2 logloss", "implied_top3_logloss": "Top3 logloss",
             "implied_top2_brier": "Top2 Brier", "implied_top3_brier": "Top3 Brier"}
    return table(["指標（小さい方がよい）", *[NAMES[a] for a in ARMS]],
                 [[label, *[number(report["accuracy"]["arms"][a][key]) for a in ARMS]] for key, label in names.items()])


def comparison_table(report, policy):
    rows = []
    for name, label in COMPARISONS.items():
        accuracy = report["accuracy"]["contrasts"][name]
        p = report["policies"][policy]["contrasts"][name]
        rows.append([label, number(accuracy["differences"]["winner_nll"]), interval(accuracy["nll_difference_family95_ci"]),
            number(p["roi_difference"]*100, 2) if p["roi_difference"] is not None else "UNKNOWN",
            interval(p["roi_difference_family95_ci"], 100., "pt", 2), yen(p["profit_difference_yen"]),
            interval(p["profit_difference_per_race_family95_ci"], 1., "円/race", 2)])
    return table(["比較", "NLL差", "NLL 97.5%CI", "回収率差pt", "回収率 98.75%CI", "合計損益差", "1race損益差 98.75%CI"], rows)


def main():
    long, replay, decision = (read(OUT / n) for n in ("report.json", "replay-report.json", "decision.json"))
    summary, audit = read(OUT / "input-summary.json"), read(QA / "full/result.json")
    assert summary["status"] == "PASS" and summary["new_features"] == 0
    assert all(v["parquet_byte_equal"] for v in summary["cohorts"].values())
    unit = read(OUT / "unit-validation.json")
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 同じV84入力によるCatBoostと固定50%混合の検証", "",
        "2026年11月7日。既存V84の特徴量・対象レースを保ち、CatBoost単独と既存V84との固定50%混合を、事前固定した二つの代替候補として検証した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["candidates"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"] * 100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度支持={d["accuracy_supported"]}、長期ROI支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'全体のeligible_any={decision["eligible_any"]}、support_any={decision["support_any"]}。各候補を独立に判定し、他方の不通過で通過候補を消すANDは要求しない。本番採用不可、現行6混合への自動延長0本。', "",
        "## 選定と検証した介入", "",
        "直近の追加特徴群・四半期更新・月齢2列では、同じV84に対する精度と回収率の共同改善を確認できなかった。CatBoostは過去の改善提案にあったが実験結果が見当たらず、市場校正や既存stage重みの再探索より優先した。LambdaRankやLightGBMのextra_trees等の既往実験とも分ける。全期間24本と直近2年6本を独立に比較し、同じ24855レースを保つ24本を選んだ。", "",
        "baseline=保存年次V84の3seed、catboost=同じ84列を使う新CatBoostの3seed、hybrid=両系列の固定50%混合。旧77対照は今回設けない。新特徴0、月齢・四半期・不通過特徴の併用0。", "",
        "両系列のraw marginへexpitを適用し、それぞれ3seedのpを平均する。hybridは厳密に0.5×(mean3(CB p)+mean3(V p))を作り、その後全STARTED field内で和1にする。baseline/CBも3seed平均の後に和1。正規化後混合や混合比の学習は行わない。単独と固定混合を事後選択した混合比として扱わない。", "",
        "## 同じ材料と学習時点", "",
        "原Vの3frameをbyte copyし、旧全列・行順・dtype・float bits・教師・価格・STARTED集合を保持した。prepared918187行/64701レース、実日付2007-01-06〜2026-06-21（設定上限6/26と区別）。長期採点は2019〜2026の343883頭/24855レース/807日、判断時389レース/5254頭/15日（8/15〜10/4）、直前21レース/265頭/1日（10/31）。", "",
        "入力はNUM73＋CAT11の元V84。数値は元designと同じfloat32でNaNを保持する。各年yの学習は2007〜y−1、元行順と既存年次辞書を使う。カテゴリの辞書コードkは文字列C{k}、未知/欠損は共通Mに変換し、追加情報を増やさない。全カテゴリのtrain辞書size+1≤255をguardする。", "",
        "元143 OOF重みとinformative complete-race規則・正規化・利用不可neutral1を維持。各8年のtrain KEY・辞書・数値float32・重みvector bytesと旧V84の一致を準備・独立監査で確認する。Top2/3教師availability等による新しい学習行選別はしない。外側の予測年や判断時教師はfitへ入れない。", "",
        "後から保存した原料の学習時点を保守的に再構築したもので、当時の全入力の捕捉時刻まで認証しない。旧Vのclock・教師・ID・metadata・クラス混合の留保を継承する。保存判断時価格O_Jは保持するが、静的条件の同時刻捕捉までは保証しない。既読開発期間で未使用holdoutではない。", "",
        "## 固定レシピと隔離runtime", "",
        "CatBoost1.2.10をartifacts/catboost-runtime-20261107/siteへno-depsで隔離導入し、既存numpy2.5.0/pandas3.0.3/scipy1.18.0を再利用した。基の全distribution inventory不変、既存venv/lock変更0。headless学習・推論で描画用optional依存を導入しない。隔離siteのsource/metadata/native全SHAとinstaller閉ログを保存する。", "",
        "iterations300、learning_rate0.05、depth6、l2_leaf_reg10、Logloss、Plain/SymmetricTree、Bernoulli/subsample0.8、rsm0.8、random_strength1、PerTreeLevel/Object、one_hot_max_size255、has_time=True、border_count254、nan_mode=Min、Newton10、score_function=Cosine、boost_from_average=False、CPU/thread1を固定。検証set・early stopping・od・HPO・結果によるround調整なし。requestedとget_all_paramsのresolved値を保存した。", "",
        "全11カテゴリはone-hotで処理し、model.jsonのfeatures_info.ctrsが空/不存在、実splitがFloatFeature/OneHotFeatureだけであることを検証する。ordered CTRの実験とは呼ばない。has_timeだけで同日ラベルを除外する保証はなく、今回のカテゴリ処理はtarget-freeである。内部欠損処理・木・正則化・量子化も変わる固定レシピ全体の比較で、木構造だけの純粋な因果効果とは分離しない。", "",
        "仕様の一次資料: [共通学習パラメータ](https://catboost.ai/docs/en/references/training-parameters/common)、[resolved parameters](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_get_all_params)、[CatBoost1.2.10](https://pypi.org/project/catboost/1.2.10/)。機構の根拠であり、本データでの改善を保証する資料ではない。", "",
        "## 長期精度", "", accuracy_table(long), "",
        "Top2/3は同勝率からHarville λ=(1,1)で導いた診断で、専用head/校正を学習していない。complete教師・非勝者同着の旧留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long, ("budget1000", "flat100")), "", comparison_table(long, "budget1000"), "",
        "strict EV>1.2。長期主budget1000はEV降順/馬番/IDの順で最大10頭、100円単位均等floor、残金現金。副flat100は全該当100円。長期は100×確定側保存odds×y_winのproxy精算で、発走前の実行利益ではない。DDは保存日/race ID順。結果を見て副方策を主へ変更しない。", "", comparison_table(long, "flat100"), "",
        "## 年別結果", ""]
    rows = []
    for year, a in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year, *[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS], *[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年", "NLL CB−V", "NLL混合−V", "ROI V", "ROI CB", "ROI混合"], rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged, ("flat100", "budget1000")), "", comparison_table(judged, "flat100"), "",
        "保存判断時オッズで選抜し、公式payout_yenとy_winで精算する。placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。", "",
        table(["購入入替", "追加件数/的中", "除外件数/的中", "共通件数/的中"], [[label, *[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added", "removed", "common")]] for n, label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near, ("flat100", "budget1000")), "", comparison_table(near, "flat100"), "",
        "1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。", "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4000/seed20261107。NLL2比較97.5%CI、ROI/共通1レース損益差は2比較×2方策98.75%CI。無購入レース/日を共通母数に保持し、各反復で比率を再計算する。0投資反復があればROI CI=null、単日はCI UNKNOWN。保存seed条件付きの標本変動で、再学習分散や研究全体の多重探索は解消しない。", ""]
    rows = []
    for name, label in COMPARISONS.items():
        d = decision["candidates"][name]
        rows.append([label, *["支持あり" if d[k] else "支持なし" for k in ("accuracy_supported", "historical_roi_supported", "judged_roi_supported")], "通過" if d["followup_eligible"] else "不通過"])
    lines += [table(["候補", "精度", "長期ROI", "判断時ROI", "次段階候補資格"], rows), ""]
    for name, label in COMPARISONS.items():
        failed = [k for k, v in decision["candidates"][name]["followup_conditions"].items() if not v]
        lines += [f'{label}の不通過条件: {", ".join(failed) if failed else "なし"}。', ""]
    rows = [[p, NAMES[a], yen(long["policies"][p]["arms"][a]["profit_top5_returns_zero_yen"])] for p in ("budget1000", "flat100") for a in ARMS]
    lines += ["最大5払戻をゼロにした感度診断（選択条件へ使わない）:", "", table(["規則", "条件", "損益"], rows), "",
        "候補ごとの精度支持はNLL点差<0/CI上端<0、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通レース利益差の両CI下端>0。次段階は長期NLL点負/品質guard/主ROI損益点正、判断時NLL非正/主損益非負/候補購入あり、独立PASSのAND。二つの候補間にはANDを要求せず、eligible_any/support_anyを表示する。点推定資格と統計的支持を分ける。", "",
        "## 保存と再現性", "",
        f'新CatBoost主24＋smoke1×3round＋repeat-AA2×300round＝計27CB fit、新LightGBM fit0/calibrator0。作者unit {unit["test_count"]}件とRuff、独立synthetic/preflight/fullがPASS。成否・失敗があった場合のsource/閉ログ/独立診断・限定retryを証跡に保存する。', "",
        "作者unit初回はmaterials9件PASS、runner39件中36件PASS/3件失敗だった。paired_policyの共通会計に旧条件名records[control]が残り、今回のbaseline名で参照できなかったのが原因。失敗source・閉ログ・初回結果を変更せず保存し、独立診断後にbaselineへ1行修正した。全core7のSHAが変わるため両groupを一度だけ限定再実行し、9＋39＝48件PASS。準備・実データ採点・fitの前の修正で、結果による条件調整ではない。", "",
        "補助report/completeのRuff初回には未使用summary1件があり、別に旧sourceと閉じたtool出力を保存。rootの独立診断後、入力summaryのPASS/bytecopyを報告前に確認するguardへ使い、限定retryでRuff PASS。数値coreのunit失敗とは別の補助source検査である。", "",
        "主24本の学習と長期採点はPASSしたが、判断時replayの初回は再ロードしたget_all_paramsと学習時resolved辞書の厳密比較で停止した。全24モデルのrequested paramsは固定recipeとexact一致し、相違はbayesian_matrix_reg/learning_rate/rsm/subsampleの4項目に限られた。全96差分がloaded==float(format(saved,'.10g'))かつfloat32 bits一致であることを独立診断した。任意の許容幅へ緩める修正ではない。", "",
        "凍結した作者7core・独立QA7core・主計画・主protocol・モデル・入力・混合・指標・判定は変更しない。別の補助adapterはキー集合と他値のexact一致を保ち、4項目だけに10桁表示とのexact一致とfloat32 bits一致の両条件を認める。specとreceiptのtraining resolved辞書、requested paramsは従来どおりexact一致。", "",
        "さらに主24/smoke1/AA2の全27CB本体を再ロードしてJSONへ再出力し、元JSONの予測payload {oblivious_trees,features_info,scale_and_bias}との完全一致を確認する。保存直後の全頭raw/p再ロードbit一致に、この独立したpayload証明を追加した。再学習や予測規則の変更は0。", "",
        "初回の失敗source・閉ログ・診断・部分的なbaseline cache3件を保存し、退避前後SHAを記録した。補助source/tests/追補計画/主protocolとモデルSHAを別compatibility protocolへ固定した後、補助adapterを通す唯一の限定replay再実行を行う。独立fullは別実装の厳密な表現検査と全27payload照合を通し、残りの凍結済み数値監査関数を実行する。今回の失敗を含めて保存し、すべて初回成功だったとは報告しない。", "",
        "repeat-AAは主採点の外の2018年、2007〜2017学習/seed1を同じ条件で2回実行する。予測payload {oblivious_trees,features_info,scale_and_bias}と全2018 raw/pのbit一致を要求し、UUID/時刻等のmetadata bytes一致は要求しない。CBの再現性検証で、旧V84のneutral-AAではない。", "",
        "各モデルmodel.cbm/model.json/feature_spec/receipt/train・target KEY/辞書/重みSHA/requested・resolved params/全頭raw・pを保存。実tree_count300（smoke3）、再ロードraw/p bit一致、native Probabilityとexpit(raw)の誤差≤1e-14を照合し、実適用pはexpit(raw)へ統一する。", "",
        f'独立full {audit["status"]}: 旧V24＋CB24の計48native本体と保存raw48本体を再推論。replayは2系列×3seed×2集合の12組のモデル×集合評価で、hybridは算術合成。12個のseed raw/p保存と3条件全頭予測、18会計/36race・day台帳、全指標/年度/CI/固定判定を照合する。AA2/smoke1は主48監査と別計上。', "",
        "成功したreplayは12組のモデル×集合評価（旧V6組＋CB6組）。初回停止前のbaseline3組を含めると作者replayは15組の評価である。CB各評価はRawFormulaValとProbabilityの2回のpredict API呼出しを含むため、低水準のpredict呼出しは成功時18回、初回失敗分も含め21回（主学習中の確認や独立QAを除く）と区別する。初回3cacheと再実行のbaseline3cacheはparquet bytesおよびraw/p bitsが一致することを、追加native推論0の保存比較で確認した。CB fitは27本のまま増えていない。", "",
        "独立QA補助sourceでoptional signed-zero検査の草案作成がcompatibility freezeと競合したため、実データのQA準備・full実行前に、凍結済みの12ケース版とexact同じbytesへ復元した。13ケース版は純粋selftestのみ実行した未使用草案としてsource/logを別保存し、実際のQA推論へ適用していない。source-restorationのSHA・復元時点・新fit/実予測0を証跡に残す。", "",
        "作者core7と対象testsをunit sourceに明示し、補助report/completeをglobへ巻き込まない。prepare-sourceと最終frozen-sourceを分け、runtime/siteを含む全source・閉ログ・最終manifestを保存。本番/DB/旧source・成果物・既存venv/lockを変更しない。can_adopt=false/eligible_for_verdict=false/untouched_holdout=false、有限24本screenで停止する。", "",
        "## 証跡", ""]
    paths = [ROOT / "docs/plan/catboost-family-20261107.md", ROOT / "docs/plan/catboost-family-compatibility-20261107.md", ROOT / "artifacts/catboost-runtime-20261107/runtime.json", OUT / "protocol.json", OUT / "input-summary.json", OUT / "annual-reuse-proof.json", OUT / "fit-complete.json", OUT / "report.json", OUT / "replay-report.json", OUT / "decision.json", QA / "preflight/result.json", QA / "full/result.json", OUT / "completion-validation.json", OUT / "completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()

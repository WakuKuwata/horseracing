"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/actual3-speed-20261106"
DEST = ROOT / "docs/research/actual3-speed-20261106.md"
QA = ROOT / "artifacts/actual3-speed-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "馬場補正V84", "variant": "実走窓88"}
COMPARISONS = {"variant_minus_static": "実走88−V84（主）", "variant_minus_control": "実走88−基準77（副）"}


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
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 直近3実走と直近3有効時計を分ける速度表現の検証", "", "2026年11月6日。未検証の1候補を固定し、3seed×8年の24モデルで比較した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"] * 100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}。精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可・未使用holdoutではない。自動追加96本/現行6メンバー混合への拡張は0本。', "",
        "## 今回の候補を優先した理由", "",
        "前回の条件別速度と相手初回次走はV84へのROI増分を確認できなかった。今回は既存speed figureが欠損実走を落としてから有効時計のrolling3を取る点を変える。近走の時計がないと古い時計が残る機序は、valid観測だけのKF/V、テン3F欠損学習、111/113の観測日齢2列では解消していない。前回opponent-nextもownV7自体は変えていなかった。独立調査も提案15を未解決の最有力と評価した。", "",
        "次点は騎手×当該馬の既存騎乗経験/乗替相互作用、その次は騎手×調教師365日市場超過成績。後者はraw combo率との差はあるが市場残差系の負結果と疎性がある。今回この2案や欠測streak等を追加せず、合意した4列の1bundleだけを実行した。", "",
        "## 固定した4列と時点", "",
        "対象馬h/予測日Tについて、保存IDが同じ全surfaceの全STARTED履歴のR日<Tから最新3実走を先に取る。その中の有限な旧V補正zだけで平均を計算し、欠測枠を古い有効走で補充しない。取消は枠に入れず、中止・結果なし・時計/セル不足・障害でもSTARTEDなら枠へ残す。同日・未来・今走結果/価格は新特徴へ読まない。", "",
        "新4列は①actual3_spdfig_mean=枠内有効z平均、②actual3_spdfig_valid_count=有効件数0〜3、③actual3_spdfig_valid_fraction=有効件数/min(3,過去STARTED数)、④actual_last_spdfig_missing=最新実走のz欠測1/有効0。実走0はmeanNaN/count0/fractionNaN/flagNaN、実走があり選定枠内の時計が全欠測ならmeanNaN/count0/fraction0/flag1。観測z=0は有限値として扱う。LAST=actual3_last_run_dateはz欠測でも最新実走日でXへ入れず、LAST<Tも入口で検査する。", "",
        "fractionとcountには決定関係があり、4列が独立情報とは主張しない。時計欠測は中止だけでなく供給不足・計算条件・ID来歴を含み、馬の状態の悪さとは同定しない。元V7の値/観測pool/補正/欠測は変更せず、今回4列を追加する。", "",
        "合成証明ではvalid時計をd10:z0/d20:z1/d30:z2、T100、過去実走総数5/最新実走d90欠測で固定。Aの欠測実走d15/d90、Bをd80/d90にすると、oldV7/有効時計列/最終有効日齢は同じでもactual3はA平均1.5/件数2/率2/3、B平均2/件数1/率1/3となる。最新欠測flagは双方1。既存のageを足すだけとは異なる情報を、結果を見る前に確認した。", "",
        "## 原料・coverage・窓の差", "",
        "保存race68,498、entry970,647、全STARTED965,617（取消5,030）。結果なしSTARTED14件も枠へ残す。旧V補正z全747,430観測をファイルbytesごと保持し再推定/0埋め/削除しない。全STARTEDとleft joinした6列のstarted-history.parquetを保存し、218,187実走にzがないことも事実として保持する。保存IDの別prefix同定や外部・保存期間前の未収録実走までは保証しない。", ""]
    rows, changes = [], []
    for cohort, c in summary["cohorts"].items():
        f, v = c["feature_audit"], c["old_valid3_value_difference"]
        rows.append([cohort, c["rows"], f["target_no_actual_history_rows"], f["target_with_finite_selected_z_rows"], f["target_with_only_missing_selected_z_rows"], f["target_latest_started_missing_z_rows"]])
        changes.append([cohort, f["old_valid3_would_use_older_started_rows"], v["finite_exact_difference_rows"], v["finite_difference_above_1e_minus12_rows"], v["nan_mask_difference_rows"], number(v["maximum_finite_absolute_difference"])])
    lines += [table(["準備集合", "頭", "実走なし", "枠内時計あり", "実走あり枠内全欠測", "最新実走の時計なし"], rows), "",
        table(["集合", "old窓が古い実走を補充", "有限平均のexact差", "有限平均の差>1e-12", "NaN位置差", "有限平均の最大絶対差"], changes), "",
        "構造上の補充件数と平均値差を区別した。exact差には集計順の丸め差があり、1e-12超も診断表示だけで特徴値をsnap/丸めしていない。独立preflightで検証済みの作者meanと元Vrecent3から、補足helperで上記診断metadataも再計算した。新fit/統計再採点0。", "",
        "元全列・順序・dtype・float bitsは不変。新4列と診断日付だけappendした。全準備2007〜2026-06-26は918,187行/64,701race、評価母集団は下表を維持。", "",
        table(["評価集合", "期間", "レース", "頭", "開催日"], [["長期", "2019〜2026-06-21", 24855, 343883, 807], ["判断時", "2026-08-15〜10-04", 389, 5254, 15], ["直前", "2026-10-31", 21, 265, 1]]), "",
        "全て参照済み開発期間の事後再構築。新特徴を当時捕捉済み、真の前向きholdoutとは呼ばない。元Vの物理馬場差の同定、過去結果/metadata訂正の有効時刻、未収録外部走等の留保を継承する。", "",
        "## 同条件対照", "",
        "control=元143 weighted77、static=旧馬場差V84、variant=V84+今回4列の88。前回joint/opponentの新4列や本体は使わない。主は新4列のV84への増分、副はV7も含む元77への全体差。旧77/V84保存本体各24を再利用し、新候補だけseed1/2/3×2019〜2026の24本・各300round。2007開始/前年末cutoff、行順・カテゴリ辞書・OOF重みbytes・params・LightGBM4.6.0 nativeを一致させる。3seed raw binary pを平均後全STARTED頭で和1へ正規化した1ensembleを評価する。市場特徴を含むbinary screenで、現行joint/anchor6混合の増分ではない。", "",
        "## 長期精度", "", accuracy_table(long), "",
        "主はwinner NLL。Top2/3は同じ勝率からHarville λ=(1,1)で導いた診断で、専用headや校正器を学習した結果ではない。元complete-results集合と非勝者同着の留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long, ("budget1000", "flat100")), "", comparison_table(long, "budget1000"), "",
        "strict EV>1.2。長期主budget1000はEV順最大10頭へ100円単位均等floor、余り現金。副flat100は全該当100円。長期は保存確定側odds×勝者による参考決済で、発走前に実行できた利益ではない。DDは保存日付/race_id順。", "",
        "事前固定の副flat100の比較区間も併記する。点推定が主と逆方向でも主へ昇格せず、改善支持と点上昇を区別する。", "", comparison_table(long, "flat100"), "",
        "## 年別結果", ""]
    rows = []
    for year, a in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year, *[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS], *[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年", "NLL実走−V", "NLL実走−基準", "ROI基準", "ROI V", "ROI実走"], rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged, ("flat100", "budget1000")), "", comparison_table(judged, "flat100"), "",
        "判断時主flat100、副budget1000。保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。15開催日の少標本。DDは日付/保存発走時刻/race_id順。", "",
        table(["判断時購入入替", "追加件数/的中", "除外件数/的中", "共通件数/的中"], [[label, *[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added", "removed", "common")]] for n, label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near, ("flat100", "budget1000")), "", comparison_table(near, "flat100"), "",
        "1開催日の診断。開催日CIとTop2/3はUNKNOWN。無購入ROIはnullで0%や改善成功とはしない。", "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4,000回、seed20261106。NLL2比較の97.5%CI、ROIと共通1race利益差は2比較×2policyの98.75%CI。無購入日/レースを共通母数へ残し、ROI比を各反復で再計算する。0投資反復があればROI CI=null。保存モデル/seed所与の標本変動で、再学習分散や全研究探索の多重性を解消しない。", ""]
    rows = []
    for n, label in COMPARISONS.items():
        d = decision["contrasts"][n]
        rows.append([label, *["支持あり" if d[k] else "支持なし" for k in ("accuracy_supported", "historical_roi_supported", "judged_roi_supported")], "通過" if d["followup_eligible"] else "不通過"])
    lines += [table(["比較", "精度", "長期ROI", "判断時ROI", "次段階候補資格"], rows), ""]
    for n, label in COMPARISONS.items():
        bad = [k for k, v in decision["contrasts"][n]["followup_conditions"].items() if not v]
        lines += [f'{label}の不通過条件: {", ".join(bad) if bad else "なし"}。', ""]
    rows = [[p, NAMES[a], yen(long["policies"][p]["arms"][a]["profit_top5_returns_zero_yen"])] for p in ("budget1000", "flat100") for a in ARMS]
    lines += ["最大5払戻をゼロにした感度診断（選択条件には使わない）:", "", table(["規則", "条件", "損益"], rows), "",
        "## 保存・検証・実費", "",
        "新boosterは主24本＋smoke1本3round＋neutral A/A1本300round＝計26本、calibrator0。実準備・モデル接続smoke・A/A・主学習は各初回。A/Aは旧V84 2026seed1本体bytes/全頭raw/pを完全再現した。70専用テスト/Ruffと独立29synthetic PASS。", "",
        "専用features/prepare unit初回は完全空fixtureのID型推論不整合で30PASS/1FAIL、fit/実採点0。原source/全live閉ログ/失敗receiptを保存し、独立pandas probe診断後にfixture IDを文字列型へ統一するだけの限定retry1回で31PASSした。features.py本体は初回sourceからbyte不変、特徴数式・定数を変えていない。研究prepareにはunit証跡をSHAへ含める入力列挙だけを追加し、最終全70unitでも検証した。", "",
        "最終閉鎖前に、初回unit保存manifestが自己項目1件へ空ファイルのSHAを記載している不整合を検出した。原一覧を修正せず、自己項目以外の7資料が全て一致し、外側17項目と本学習前578bindingが原一覧の実bytesを正しく固定していることを独立補足で確認した。元一覧全体を自己整合PASSとは呼ばず、最終validationのmetadata_exceptionsへ自己項目だけの不備を明示する。特徴・モデル・入力・集計・判定は不変で、追加fit/統計再採点0。補足: [unit archive manifest review](/Users/kuwatawaku/workspace/horseracing/artifacts/actual3-speed-independent-20261106/unit-archive-manifest-review/result.json)。", "",
        "主学習前に578 input/source bindingsをSHA固定。以後core/plan/params変更0。独立preflightは全965,617historyの6列、全918,187+5,254+265行の新4列/NaN/LAST/旧全列bits/監査件数を別の辞書/bisect/math.fsum式で検算した。float64最大8.882e−16≤1e−10、float32cast差は全cohort0。元747,430観測poolと実走選択時点も一致する。", "",
        f'独立fullは新旧72本体の全頭保存sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを照合して{audit["status"]}。元77旧24には保存rawがなく、全72の保存raw parityとは呼ばない。18購入条件と36race/day台帳、全精度/年度別/CI/固定判定も照合し、監査fit0。', "",
        "モデル本体/spec/receipt/全頭raw/p/全会計・閉ログ・source copies/最終SHAを保存。本番・DB・旧source/成果物・外部取得・購入・自動化の変更0。", "", "## 証跡", ""]
    paths = [ROOT / "docs/plan/actual3-speed-20261106.md", OUT / "protocol.json", OUT / "input-summary.json", OUT / "fit-complete.json", OUT / "report.json", OUT / "replay-report.json", OUT / "decision.json", QA / "preflight/result.json", QA / "recent3-comparison-review/result.json", QA / "full/result.json", OUT / "completion-validation.json", OUT / "completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()



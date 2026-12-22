"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/birth-maturity-20261106"
DEST = ROOT / "docs/research/birth-maturity-20261106.md"
QA = ROOT / "artifacts/birth-maturity-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "馬場補正V84", "variant": "月齢追加V86"}
COMPARISONS = {"variant_minus_static": "V86−V84（主）", "variant_minus_control": "V86−基準77（副）"}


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


def subgroup_section():
    path = OUT / "subgroup-diagnostics.json"
    if not path.exists():
        return []
    report = read(path)
    names = {"young_le3": "3歳以下", "older_gt3": "4歳以上", "dob_known": "DOB既知", "dob_unknown": "DOB不明"}
    rows = []
    assert set(report["cohorts"]) == {"long", "judged389", "nearpost21"}
    for cohort, value in report["cohorts"].items():
        assert set(value["groups"]) == set(names)
        for group, label in names.items():
            values = value["groups"][group]
            assert set(values["arms"]) == set(ARMS)
            for arm in ARMS:
                a = values["arms"][arm]
                rows.append([cohort, label, values["rows"], values["wins"], NAMES[arm],
                             number(a["binary_logloss"]), number(a["brier"]), number(a["ece"])])
    return ["## 事前固定の部分集合診断", "",
            "全fieldで計算済みの同じ凍結確率を使う。馬の部分集合で再正規化せず、winner NLLや回収率ゲートを追加しない。新fit/bootstrap0。年齢とDOBで別々に分割するため、4群の件数を母集団の人数として合算しない。", "",
            table(["集合", "部分集合", "頭数", "勝数", "条件", "binary logloss", "Brier", "ECE"], rows), "",
            f'診断保存: [{path.name}]({path})。', ""]


def main():
    long, replay, decision = (read(OUT / n) for n in ("report.json", "replay-report.json", "decision.json"))
    summary, audit = read(OUT / "input-summary.json"), read(QA / "full/result.json")
    unit = read(OUT / "unit-validation.json")
    synthetic = read(QA / "selftest.json")
    inventory = read(ROOT / "artifacts/birthdate-inventory-20261106/report.json")
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 生年月日による月齢・同出生年内の成熟差", "", "2026年11月6日。生年月日から求める月齢と同出生年内の相対月齢の2列を固定し、24モデルで比較した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"]*100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}、精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可、未使用holdoutではない。現行6混合への自動延長0本。', "",
        "## 固定した仮説と既往との差", "",
        "直近の追加特徴群と四半期更新は、同じV84に対する精度と回収率の共同改善を確認できなかった。市場乖離の再校正は048/141/R10や過去の文脈残差・二次元診断との重複が強く、名前を変えた再探索を優先しない。未検証候補だった生年月日の原情報を選んだ。通常ingestは出生年だけを保持するが、原CSVの73列目には日単位のDOBがある。", "",
        "4列案と最小2列案を独立に比較し、既存の年齢・日付との重複を減らした2列を固定した。①birth_exact_age_months=(T−DOB)の日数/30.4375。②birth_peer_age_advantage_months=(同レース・同出生年の他の既知DOB平均日付−自馬DOB)の日数/30.4375。正値は相手より早生まれ。同出生年内で自馬を除外し、既知相手0ならNaN。出生月・若齢ダミーの追加0、結果から月・年齢・列を選び直さない。", "",
        "追加2列のNaN自体もDOBの入手可否をモデルへ伝える。availabilityだけの対照を別に学習していないため、改善が出ても生理的な成熟差だけの効果とは分離できない。", "",
        "## 原料の供給と情報の時点", "",
        f'成績を読まない供給監査で、JRA-VAN原料1986〜2025の{inventory["raw_counts"]["raw_lines"]:,}行からhorse ID・DOB・観測日だけを抽出した。horse×distinct DOBの最初の観測日と原ファイル/行/行SHAを保存。birth-eventsは{inventory["distinct_horse_DOB_events"]:,}件、実原料のDOB矛盾馬は{inventory["conflicting_DOB_horses"]}頭。外部照会・DB呼出し・学習は0。', "",
        "予測日Tより厳密に前のraw観測だけからDOBを決める。初回出走当日のDOBや未来行を使わず、nk:など別IDへの推測結合もしない。過去有効DOBが0種類はUNKNOWN、1種類は使用、2種類以上ならその矛盾が観測された日より後からUNKNOWN。同日・未来の矛盾で過去特徴を遡及変更しない。DOBは観測日より前、targetで0<age_days<30×365.2425のものだけ。", "",
        "原料が2025年までなので、2026年の初出走馬などを補完しない。供給監査のprepared全行のDOB coverageは約89.31%、判断時48.46%、直前31.70%。2026年2歳は既知0頭で、今回の特徴で新馬・2歳世代の成熟差を網羅したとは呼ばない。年齢不一致は診断し、成績に応じた馬選別へ使わない。", ""]
    rows = []
    for cohort, c in summary["cohorts"].items():
        f = c["audit"]
        rows.append([cohort, c["rows"], c["races"], c["days"], f["known_rows"], percent(f["known_rows"] / c["rows"]), f["relative_known_rows"]])
    lines += [table(["集合", "頭", "レース", "日", "自馬DOB既知", "coverage", "比較相手あり"], rows), "",
        "全STARTEDの元集合を使い、欠損・矛盾馬は相手平均へ寄与しない。結果・価格・騎手・速度を新特徴へ使わない。自馬/相手の最大観測日birth_last_observation_dateはgraph診断のみでXへ入れない。全3graphで使用観測日<Tを照合し、同日境界・未来矛盾・自己除外・価格結果変更の影響を独立に検証する。", "",
        "旧全列/順序/dtype/float bitsを保持し、新2列と診断日だけ追加。prepared918187行/64701レース、実日付2007-01-06〜2026-06-21。長期採点は2019〜2026-06-21の24855レース/343883頭/807日、判断時389レース/5254頭/15日、直前21レース/265頭/1日。供給監査の89.31%はprepared全行の値であり、長期採点行に限定したcoverageとは区別する。", "",
        "厳密な事前観測の再構築であり、後から保存された原料の当時の捕捉時刻までは認証しない。元Vのclock・教師・ID・metadata・クラス混合の留保を継承する。判断時価格は保存O_Jを保持し、静的条件の同時刻捕捉までは保証しない。", "",
        "## 同条件対照と長期精度", "",
        "control=元143 weighted77、static=旧馬場補正V84、variant=V84+今回2列の86。主はvariant−static、副はvariant−control。保存対照48本体を再利用し、新86のみ3seed×2019〜2026の24本/300round。同じ2007開始/前年末cutoff・行順/辞書/OOF重みbytes/params/nativeを使う。3seed raw binary pを平均してから全STARTED fieldで和1正規化する。市場特徴を含むbinary初期screenで、現行joint/anchor6混合の増分ではない。", "", accuracy_table(long), "",
        "Top2/3は同勝率からHarville λ=(1,1)で導いた診断で専用head/校正学習ではない。complete教師/非勝者同着の旧留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long,("budget1000","flat100")), "", comparison_table(long,"budget1000"), "",
        "strict EV>1.2。主budget1000はEV順最大10頭/100円単位均等floor/余り現金、副flat100は全該当100円。長期は100×保存確定側odds×y_winのproxy精算で、発走前実行利益ではない。DDは保存日/race ID順。副policyを結果後に主へ変更しない。", "", comparison_table(long,"flat100"), "",
        "## 年別結果", ""]
    rows=[]
    for year,a in long["accuracy_by_year"].items():
        p=long["policies"]["budget1000"]["by_year"][year]
        rows.append([year,*[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS],*[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年","NLL V86−V","NLL V86−基準","ROI基準","ROI V","ROI V86"],rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged,("flat100","budget1000")), "", comparison_table(judged,"flat100"), "",
        "保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。", "",
        table(["購入入替","追加件数/的中","除外件数/的中","共通件数/的中"],[[label,*[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added","removed","common")]] for n,label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near,("flat100","budget1000")), "", comparison_table(near,"flat100"), "",
        "1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。", "",
        *subgroup_section(), "## 不確実性と固定判定", "",
        "paired開催日bootstrap4000回/seed20261106。NLL2比較97.5%CI、ROI/共通1race利益差は2比較×2policy98.75%CI。無購入日/レースも保持し各反復で比率再計算、0投資反復はROI CI=null、単日はCI UNKNOWN。保存seed所与の標本変動であり、再学習分散や既読期間の全研究探索の多重性は解消しない。", ""]
    rows=[]
    for n,label in COMPARISONS.items():
        d=decision["contrasts"][n]
        rows.append([label,*["支持あり" if d[k] else "支持なし" for k in ("accuracy_supported","historical_roi_supported","judged_roi_supported")],"通過" if d["followup_eligible"] else "不通過"])
    lines += [table(["比較","精度","長期ROI","判断時ROI","次段階候補資格"],rows), ""]
    for n,label in COMPARISONS.items():
        bad=[k for k,v in decision["contrasts"][n]["followup_conditions"].items() if not v]
        lines += [f'{label}の不通過条件: {", ".join(bad) if bad else "なし"}。', ""]
    rows=[[p,NAMES[a],yen(long["policies"][p]["arms"][a]["profit_top5_returns_zero_yen"])] for p in ("budget1000","flat100") for a in ARMS]
    lines += ["最大5払戻をゼロにした感度診断（選択条件には使わない）:", "", table(["規則","条件","損益"],rows), "",
        "精度支持はNLL差CI上端<0/点負、ECE差≤+.001、Top2/3 LL差≤+.0005。長期ROI支持は主ROI差/共通race利益差の両CI下端>0。次段階は両比較で長期NLL負/品質guard/主ROI利益正、判断時NLL非正/主利益非負/購入あり、独立PASSのAND。支持と点推定資格を分ける。", "",
        "## 保存と再現性", "",
        f'主24booster＋smoke1×3round＋neutralAA1×300round＝計26、calibrator0。neutralは旧V84 2026seed1本体bytes/全頭raw/p bit一致。作者unit {unit["test_count"]}件（feature/prepare16件、runner39件）は初回PASS、Ruffも初回PASS。独立synthetic/preflight/fullもPASS。実準備・smoke・AA・主24の各段階の成否/閉ログは証跡に保存する。', "",
        f'独立syntheticは{synthetic["synthetic_cases"]}ケースは初回PASS。実準備・unit・smoke・AA・主学習・採点・監査の成否は保存証跡で確認できる。', "",
        "独立oracleは作者feature builderをimportせず、各馬のDOB候補とstrict-prior観測を解決し、同出生年の相手を自己除外して平均を再計算する。全graph/2特徴/NaN/診断日と元全列bitsを照合した。float64の相対月齢の最大絶対差は約5.64×10^-14、学習へ渡すfloat32値の差は全特徴で0だった。", "",
        "主24本前のprotocolで数値core/plan/入力/runtimeの655 bindingsをSHA固定し、その後にcore/planを変更しない。独立syntheticの歴史的source mapには未importのfull監査sourceも含まれていたため、その範囲をsource-scope証跡で明示し、元のsource証拠を保存した。", "",
        f'独立full {audit["status"]}: 保存72本体の全頭sigmoid pをnative再推論し、新86/旧V84の保存rawを持つ48本体のmarginも照合。元77旧24本体はraw未保存なので全72のraw保存一致とは呼ばない。replayは3条件×3seed×2集合の18推論で、18本を追加fitしたわけではない。18購入条件/36race・day台帳、全指標/年度/CI/固定判定を照合し、監査fit0。', "",
        "若齢≤3歳とDOB既知/不明は事前固定の精度診断だけに使い、購入ゲートにしない。馬の部分集合では元の全field確率を再正規化せず、binaryLL/Brier/ECEと頭数・勝数を表示し、部分集合のwinner NLLは定義しない。任意の保存補助診断は主の固定判定を変更しない。", "",
        "本体/spec/receipt/全頭raw/p/全会計/source copies/閉ログ/最終SHAを保存する。prepare-sourceと最終frozen-sourceを分け、作者core7と対象testsだけをunit sourceへ束縛する。本番/DB/旧source・成果物を変更しない。既読開発期間でcan_adopt=false/eligible_for_verdict=false/untouched_holdout=false、現行6混合への自動延長0本。", "",
        "## 証跡", ""]
    paths=[ROOT/"docs/plan/birth-maturity-20261106.md",ROOT/"artifacts/birthdate-inventory-20261106/report.json",OUT/"protocol.json",OUT/"input-summary.json",OUT/"fit-complete.json",OUT/"report.json",OUT/"replay-report.json",OUT/"decision.json",QA/"preflight/result.json",QA/"full/result.json",OUT/"completion-validation.json",OUT/"completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    print(DEST)


if __name__ == "__main__":
    main()

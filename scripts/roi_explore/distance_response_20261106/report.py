"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/distance-response-20261106"
DEST = ROOT / "docs/research/distance-response-20261106.md"
QA = ROOT / "artifacts/distance-response-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "馬場補正V84", "variant": "距離応答88"}
COMPARISONS = {"variant_minus_static": "距離88−V84（主）", "variant_minus_control": "距離88−基準77（副）"}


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
    unit = read(OUT / "unit-validation.json")
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 馬ごとの距離と速度の連続応答の検証", "", "2026年11月6日。過去の検証結果を見直し、時間傾向も含めた距離応答4列を固定して24モデルで比較した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"]*100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}、精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可、未使用holdoutではない。現行6混合への自動延長0本。', "",
        "## 候補比較と固定した仮説", "",
        "独立担当と既往を横断し、①距離と速度の連続応答、②同レース相手の事前能力を基準にした時計評価、③前月末expanding再学習の順とした。市場log(q)offsetは060で既に評価済みなので新案としない。②はrelative timeとの近さと測定誤差、③は学習費用から今回は下げた。出生月・過去200mラップは原料と捕捉時点の確認が必要で下位とした。①だけを固定して完遂し、複数結果から選ばない。", "",
        "距離帯率やjoint条件近傍平均は未経験距離への変化の方向を直接表さない。今回は同馬・同flat surfaceのcorrected zと距離を連続回帰する。距離延長と成長の共変動があるため、独立指摘に従い時間nuisance付き2変量centered ridgeとした。生理的適性や因果効果を同定するものではない。", "",
        "原料は旧Vのcorrected z全747430観測と一意のrace metadata。exact ID/日付でsurfaceと距離を付与し、観測pool・z・元V7と旧全入力を不変に保つ。同馬、同canonical flat surface、R日<Tの有効zだけを使う。target結果・価格・当日/未来履歴は新4列に使わない。", "",
        "x=距離m/400、xT=今走距離m/400、t=(R−T)/365、w=exp(−(T−R)/365)。weighted center後のSxx,Sxt,Stt,Sxz,Stzから、A=Sxx+5−Sxt²/(Stt+5)、βd=(Sxz−Sxt*Stz/(Stt+5))/A。λdistance=λtime=5を採点前固定。4列は①βd、②βd(xT−xbar)、③(xT−xbar)²/A、④(Σw)²/Σw²。③は支持の弱さの指標で、較正済み予測分散ではない。βtや時間projectionは追加しない。", "",
        "true wを保持してridge momentsを計算し、means/neffだけmaxlogで安定化する。正規化重みでλの強さを変えない。全true w underflow時はS=0、βd=0、A=5、xbar/neffはmaxlogで定義。slope/deltaのみabs≤1e-12を+0へsnap。global target-trained係数fit/HPOは0だが、行ごとの局所2係数ridge計算は実施する。", "",
        "surface aliasesはNFKC/strip後の芝/turf、ダ/ダート/dirt。goingは新4列へ使わない。valid targetで同surface履歴0ならslope/delta/leverage NaN・neff0。1観測/距離一定はslope/delta0でleverage公式を保つ。unsupported surface/不正距離なら4列全NaN。LAST=dr_last_observation_dateは最後のprior有効日で診断専用、Xに含めない。", "",
        "新規性fixtureはT距離2000m、同z=[1,−1,.5,0]・age=[30,60,90,120]・surface/goingを固定し、距離A=[1600,2400,2800,2000]とB=[2400,1600,2800,2000]を比較する。各行のtarget距離絶対差は同じなので旧V7/recency平均/joint4は同一だが、距離係数とtarget deltaは異なる。旧全77pipelineを全て再計算してbit同一と証明したとは呼ばない。", "",
        "## Coverageと情報の時点", ""]
    rows = []
    for cohort, c in summary["cohorts"].items():
        f = c["feature_audit"]
        rows.append([cohort,c["rows"],f["unsupported_target_rows"],f["valid_target_no_history_rows"],f["valid_target_with_history_rows"],f["single_observation_rows"],f["constant_distance_rows"],f["true_weight_all_underflow_rows"]])
    lines += [table(["集合","頭","対象条件不明","履歴なし","局所ridge計算行","1観測","距離一定","true w全underflow"],rows), "",
        "旧全列/順序/dtype/float bitsを保持し、frameは旧欄＋4特徴＋LASTのみ。長期prepared918187行/64701raceを保つ。共通採点は長期2019〜2026-06-21の24855race/343883頭/807日、判断時389race/5254頭/15日、直前21race/265頭/1日。", "",
        "履歴R<Tは全行検査済みだが、後から保存した原料の訂正・全target metadataの当時の捕捉時刻までは認証しない。判断時の価格は保存O_Jを保持し、距離/surface等の静的再構築が同時刻捕捉だったとはしない。nearpost旧保存欄も不変。旧Vの教師/clock/metadata・class混合z・物理馬場差の同定の留保を継承する。", "",
        "## 同条件対照と長期精度", "",
        "control=元143 weighted77、static=旧馬場補正V84、variant=V84+今回4列の88。主はvariant−static、副はvariant−control。保存対照48本体を再利用し、新88のみ3seed×2019〜2026の24本/300round。同じ2007開始/前年末cutoff・行順/辞書/OOF重みbytes/params/nativeを使う。3seed raw binary pを平均してから全STARTED fieldで和1正規化する。市場特徴を含むbinary初期screenで、現行joint/anchor6混合の増分ではない。", "", accuracy_table(long), "",
        "Top2/3は同勝率からHarville λ=(1,1)で導いた診断で専用head/校正学習ではない。complete教師/非勝者同着の旧留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long,("budget1000","flat100")), "", comparison_table(long,"budget1000"), "",
        "strict EV>1.2。主budget1000はEV順最大10頭/100円単位均等floor/余り現金、副flat100は全該当100円。長期は100×保存確定側odds×y_winのproxy精算で、発走前実行利益ではない。DDは保存日/race ID順。副policyを結果後に主へ変更しない。", "", comparison_table(long,"flat100"), "",
        "## 年別結果", ""]
    rows=[]
    for year,a in long["accuracy_by_year"].items():
        p=long["policies"]["budget1000"]["by_year"][year]
        rows.append([year,*[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS],*[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年","NLL距離−V","NLL距離−基準","ROI基準","ROI V","ROI距離"],rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged,("flat100","budget1000")), "", comparison_table(judged,"flat100"), "",
        "保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。主flat100/副budget1000、15開催日の少標本。", "",
        table(["購入入替","追加件数/的中","除外件数/的中","共通件数/的中"],[[label,*[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added","removed","common")]] for n,label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near,("flat100","budget1000")), "", comparison_table(near,"flat100"), "",
        "1開催日の診断。開催日CI/Top2/3はUNKNOWN。無購入ROIはnullで0%としない。", "",
        "## 不確実性と固定判定", "",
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
        f'主24booster＋smoke1×3round＋neutralAA1×300round＝計26、calibrator0。neutralは旧V84 2026seed1本体bytes/全頭raw/p bit一致。作者unit {unit["test_count"]}件/Ruffと独立synthetic/preflight/fullがPASS。実準備・smoke・AA・主24の各段階の成否/閉ログは証跡に保存する。', "",
        "独立oracleはmath.fsumのcentered momentsから2×2連立方程式を解き、作者Schur式をimportせず全新4列/NaN/LAST/旧全列bitsを検算。true weightsを保持し、float32 cast差は診断として記録する。主学習前のSHA凍結後にcore/planを変更しない。", "",
        f'独立full {audit["status"]}: 保存72本体の全頭sigmoid pをnative再推論し、新88/旧V84の保存rawを持つ48本体のmarginも照合。元77旧24はraw未保存なので全72のraw保存一致とは呼ばない。18購入条件/36race・day台帳、全精度/年度/CI/固定判定を照合。監査fit0。', "",
        "本体/spec/receipt/全頭raw/p/全会計/source copies/閉ログ/最終SHAを保存。局所ridgeは記述量計算でglobal target-trained係数fitは0。本番/DB/旧source・成果物を変更しない。既読開発期間でcan_adopt=false/eligible_for_verdict=false/untouched_holdout=false。", "",
        "## 証跡", ""]
    paths=[ROOT/"docs/plan/distance-response-20261106.md",OUT/"protocol.json",OUT/"input-summary.json",OUT/"fit-complete.json",OUT/"report.json",OUT/"replay-report.json",OUT/"decision.json",QA/"preflight/result.json",QA/"full/result.json",OUT/"completion-validation.json",OUT/"completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    print(DEST)


if __name__ == "__main__":
    main()

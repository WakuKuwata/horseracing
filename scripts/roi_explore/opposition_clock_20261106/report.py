"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/opposition-clock-20261106"
DEST = ROOT / "docs/research/opposition-clock-20261106.md"
QA = ROOT / "artifacts/opposition-clock-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "馬場補正V84", "variant": "相手基準88"}
COMPARISONS = {"variant_minus_static": "相手88−V84（主）", "variant_minus_control": "相手88−基準77（副）"}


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
    synthetic = read(QA / "selftest.json")
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 相手の事前能力を基準にした過去走時計の再評価", "", "2026年11月6日。ユーザー指定の相手事前能力による時計再評価4列を固定し、24モデルで比較した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"]*100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}、精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可、未使用holdoutではない。現行6混合への自動延長0本。', "",
        "## 固定した仮説と既往との差", "",
        "既存Vは別レースの時計残差による馬場差proxy、相手次走法はR後の成績、BTは順位、rel_timeはR内の時計差を使う。今回は過去Rの相手のR以前の能力を当日の時計と対応させ、対象馬の時計指数を再評価する。前回の距離応答4列を積み重ねず、元V84へ今回4列だけを追加する。", "",
        "原料は旧Vのcorrected z全747430観測とrace metadata。元観測pool/z/時計/セル/全入力を不変に保ち、canonical flat surfaceはNFKC/strip後の芝/turf、ダ/ダート/dirtのみ。nonflat/unknownは補正0、元zを保持する。", "",
        "各(o,R)のA_o,Rは同馬・同flat surfaceのS日<R日の最新3valid V z平均、require3、再評価z*を再帰投入しない。focal h以外の同R相手でAがfiniteのdonorについてe_o=z_o,R−A_o,R、n=donor数。n>=3ならc_h=n/(n+3)*clip(median(e),−2,+2)、n<3ならexact0、z*_h=z_h−c_h。最後のz*を再clipせず±7まで許容。c==0のz*は元z bitcopy、後付けsnapなし。", "",
        "h自身の当日zや事前Aは自身cから除外する。n1/2でもcount/median/maxpeerSを診断として保持し、n0はmedianNaN/maxpeerSNaT。n>=3でmedian0もeligible=trueとし、支持不足のc0と観測されたc0を分ける。", "",
        "SのV補正がS日全体の別レースを見る場合もS日<R日、RのV補正がR日全体を見る場合もR日<T日を保つ。全参照はS<R<T。相手のRより後の成績や予測対象Tの結果・価格は新特徴に使わない。R当日の相手時計はTより前の履歴として使う。", "",
        "target(h,T)は元V7と同じ全surfaceのvalid観測R<Tから最新最大3を選ぶ。4列は①選択z*平均、②最新z*、③n>=3の選択観測割合、④選択n平均（n1/2含む）。履歴0はmean/lastNaN、share/count0、LASTNaT。oc_last_observation_dateは診断専用でXには使わない。targetsurface/distance/goingは新4列へ使わず、actual-start3への履歴選択変更もしない。", "",
        "補正には相手の当日の不調/成長/選抜/クラス混合z尺度の差も入り、真のpaceや物理的時計水準を同定したとは呼ばない。4列は補正とsupportのbundleで、個別有効性や因果効果は分離しない。新特徴計算のglobal係数fit/HPO/rowwise regression fit0。", "",
        "新規性fixtureはfocal R z=.2、相手R z=.1/.2/.3を固定し、相手のR前3走を全0から全1へ変える。前者はc=.1/z*=.1、後者はc=−.4/z*=.6。focal履歴/R時計・順位/R後初回次走を不変にしても今回だけ変わる。固定V観測層のfixtureであり、元77/V全raw pipelineを再計算してbit同一と証明したとは呼ばない。", "",
        "## Coverageと情報の時点", ""]
    ob = summary["observation_audit"]
    lines += [table(["観測graph指標", "件数/値"], [[k, ob[k]] for k in ["history_rows", "flat_history_rows", "eligible_prior_ability_rows", "eligible_correction_rows", "peer_count_one_or_two_rows", "nonzero_correction_rows", "zero_correction_rows", "max_abs_correction"]]), "",
        "prior-ability-graphは最新1/2/3のsource race ID/暦日、A/count/maxSを保存し、3未満でも存在slotsを残す。clock-revaluation-graphは各観測のA/e/n/中央値/c/z*/maxpeerSを保存する。同Rのexact IDと全A/eからfocal除外集合を復元できる。全747430観測でS<Rを検査し、全targetでR<Tを検査した。", ""]
    rows = []
    for cohort, c in summary["cohorts"].items():
        f = c["feature_audit"]
        rows.append([cohort, c["rows"], f["target_no_history_rows"], f["target_any_adjustment_eligible_rows"], f["target_all_adjustment_eligible_rows"], f["selected_observation_pairs"], f["selected_adjustment_eligible_pairs"]])
    lines += [table(["集合", "頭", "履歴なし", "補正eligible履歴あり", "全選択eligible", "選択観測uses", "eligible uses"], rows), "",
        "旧全列/順序/dtype/float bitsを保持、frameは旧欄＋新4列＋LASTのみ。prepared918187行/64701race。共通採点は長期2019〜2026-06-21の24855race/343883頭/807日、判断時389race/5254頭/15日、直前21race/265頭/1日。", "",
        "履歴S<R<Tは全件検査するが、後から保存した原料の訂正・全target metadataの当時の捕捉時刻までは認証しない。判断時価格は保存O_Jを維持し、静的条件の同時刻捕捉を保証しない。nearpost旧保存欄も不変。元Vの教師/clock/metadata・class混合z・物理馬場差の同定の留保を継承する。", "",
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
    lines += [table(["年","NLL相手−V","NLL相手−基準","ROI基準","ROI V","ROI相手"],rows), "",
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
        f'独立syntheticは{synthetic["synthetic_cases"]}ケースPASS。初回はoracle sourceの余分な閉じ括弧1文字でimport停止し、実履歴読込/fit/score0。失敗source/閉ログを保存しroot独立診断後の限定retry1で修正・PASS。モデルや定数を変更した再試行ではない。', "",
        "独立oracleは辞書で馬/surface履歴を再構成し、相手を別に列挙してstatistics.medianで自己除外中央値を計算する。Aの3値平均は古い→新しいscalar左加算の基本丸めrecipeを共有するが、作者builderはimportしない。target meanはmath.fsumでabs1e-10検算。全graph/4列/NaN/LAST/元全列bitsを照合し、float32差は診断とする。主学習前SHA固定後にcore/planを変更しない。", "",
        f'独立full {audit["status"]}: 保存72本体の全頭sigmoid pをnative再推論し、新88/旧V84の保存rawを持つ48本体のmarginも照合。元77旧24はraw未保存なので全72のraw保存一致とは呼ばない。18購入条件/36race・day台帳、全精度/年度/CI/固定判定を照合。監査fit0。', "",
        "本体/spec/receipt/全頭raw/p/全会計/source copies/閉ログ/最終SHAを保存。新特徴のglobal target-trained係数fit/rowwise regression fitは0。本番/DB/旧source・成果物を変更しない。既読開発期間でcan_adopt=false/eligible_for_verdict=false/untouched_holdout=false。", "",
        "## 数値監査の範囲", ""]
    pre = read(QA / "preflight/result.json")
    errors = [v["maximum_float64_absolute_difference"] for v in pre["graph_differences"].values()]
    errors += [v["maximum_float64_absolute_difference"] for c in pre["cohorts"].values() for v in c["differences"].values()]
    lines += [f'独立graph/targetの最大float64絶対差={max(errors):.17g}、c==0の元z bitcopy検証={pre["true_zero_correction_bitcopy_rows"]}観測。参照slots3/graph2表と全監査数を一致確認。', ""]
    casts = []
    for cohort, c in pre["cohorts"].items():
        for name, v in c["differences"].items():
            casts.append([cohort, name, v["different_cast_values"], v["maximum_cast_absolute_difference"], v["maximum_ulp_distance"]])
    lines += [table(["集合", "特徴", "float32差行数", "cast最大絶対差", "最大ULP"], casts), "",
        "float64数式一致とcast/native再現は別の契約。cast bit一致や近ゼロの木分岐まで不変とは主張せず、native72監査は作者の凍結入力から行う。主24本前のprotocolと全実行ログ/失敗履歴が証跡であり、本文で成功した結果だけを選び直さない。", "",
        "## 証跡", ""]
    paths=[ROOT/"docs/plan/opposition-clock-20261106.md",OUT/"protocol.json",OUT/"input-summary.json",OUT/"fit-complete.json",OUT/"report.json",OUT/"replay-report.json",OUT/"decision.json",QA/"preflight/result.json",QA/"full/result.json",OUT/"completion-validation.json",OUT/"completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    print(DEST)


if __name__ == "__main__":
    main()

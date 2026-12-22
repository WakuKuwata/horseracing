"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/jockey-horse-20261106"
DEST = ROOT / "docs/research/jockey-horse-20261106.md"
QA = ROOT / "artifacts/jockey-horse-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "馬場補正V84", "variant": "騎乗経験88"}
COMPARISONS = {"variant_minus_static": "騎乗88−V84（主）", "variant_minus_control": "騎乗88−基準77（副）"}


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
    lines = ["# 騎手と当該馬の過去騎乗経験・乗替相互作用の検証", "", "2026年11月6日。ユーザー指定の1候補を固定し、3seed×8年の24モデルで比較した。", "", "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        roi = number(p["roi_difference"] * 100, 2) if p["roi_difference"] is not None else "UNKNOWN"
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {roi}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}。精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可・未使用holdoutではない。自動追加96本/現行6メンバー混合への拡張0本。', "",
        "## 既往との差と固定した方法", "",
        "既存のjockey_changeは変更有無、combo率は騎手×調教師の全体成績で、馬hと今走騎手jが以前に組んだかを区別しない。107の騎手時変切片や市場残差系とも情報が異なる。独立設計レビューを経て、結果/時計/価格を一切使わない純粋な騎乗履歴4列に限定した。成長や騎手選定の交絡と疎性を増やす速度成績差、365日窓、縮約、streak等は追加していない。", "",
        "全surfaceの全STARTED履歴からR日<Tだけを使い、取消は除外、中止/結果なしでも実走なら含む。N=馬hの全prior実走数、n=今走騎手jとhのprior組合せ数。4列は①log1p(n)、②n/N、③同pairの最終騎乗日からTまでの日数、④最新実走騎手と今走騎手が既知で異なりn>0なら1の復帰乗替indicator。継続/保存履歴内未観測pairへの乗替は④0、履歴なし/最新過去騎手不明は④NaN。", "",
        "既知current jでN0はlog0/shareNaN/gapNaN/returnNaN。current jがNone/NaN/空なら4列すべてNaN。過去騎手不明行もNへ残しpairにはmatchせず、latest不明を古い既知騎手で補充しない。LAST=jh_last_prior_run_dateはpair/currentIDの有無に関わらず全prior実走の最大日、N0ならNaT。Xへ入れず、LAST<Tを入口でも検査した。", "",
        "IDは保存文字列の先頭0/nk:prefixを維持し、alias推測・strip・数値への変換をしない。『初組合せ』は保存履歴内の未観測pairで、生涯初騎乗ではない。復帰indicatorは他列と厳密な乗替情報から派生する交互作用を木へ明示しており、4列が全て独立情報とは主張しない。相性能力や騎手変更の因果効果を同定する研究ではない。", "",
        "合成例ではhの過去A,C,BとC,C,B、Tcurrent A、latest B、過去日時/実走数を固定。別馬fの同日別raceのA/Cを逆swapしglobal騎乗数も保つと、既存binarychange1は同じでもpairn1/0・return1/0となる。同trainer/同結果0/q等も保つ構成で旧人/コンビ要約との違いを説明するが、旧77pipeline全列の実計算bit一致を証明したとは呼ばない。", "",
        "## 原料・今走騎手の来歴・coverage", "",
        "保存race68,498、entry970,647、全STARTED965,617（取消5,030）、全過去騎手ID既知。全surfaceを保持し4列rider-history.parquetを保存。元V補正747,430観測は不変でcopyし、新4列の計算には結果/clock/オッズを読まない。", "",
        "長期preparedにはraw jockey_idがないため、同じ(race_id,horse_id)の保存STARTED entryへexact key/day joinして別target-context表へ復元した。全918,187行一致、欠損0。今走の事前属性を事後保存表から再構築したもので、当時の予測時刻以前に捕捉済みとは認証しない。", "",
        "判断時5,254行と直前265行は元のraw jockey_idを保持した。判断時はhistoryと全ID一致しても元R02静的再構築の来歴を継承し、O_J同時捕捉とは認証しない。直前は10/31でhistory末10/30より後の全265行がhistory外、当時保存されたIDをそのまま使った。履歴集計はすべてR<Tだが、全入力の捕捉有効時刻・後日訂正・保存外実走を保証するものではない。", ""]
    rows, switches, contexts = [], [], []
    for cohort, c in summary["cohorts"].items():
        f, s, t = c["feature_audit"], c["old_switch_difference"], c["target_context_audit"]
        rows.append([cohort, c["rows"], f["target_no_horse_history_rows"], f["target_pair_experienced_rows"], f["known_continuation_rows"], f["first_observed_pair_switch_rows"], f["returning_switch_rows"]])
        switches.append([cohort, s["finite_difference_rows"], s["nan_mask_difference_rows"], s["both_finite_rows"]])
        contexts.append([cohort, t["target_rider_source"], t["exact_history_key_matches"], t["target_rows_outside_history"], t["overlap_raw_rider_disagreements"], t["unknown_target_rider_rows"]])
    lines += [table(["準備集合", "頭", "馬の履歴なし", "pair経験あり", "継続", "未観測pairへの乗替", "復帰乗替"], rows), "",
        table(["集合", "targetID来歴", "history同key", "history外", "overlap ID差", "currentID不明"], contexts), "",
        "old jockey_changeはbit保持したまま、全prior実走から厳密なchangeを別計算しstrict-switch別表と差を保存した。長期にだけ差があり、全surface等の範囲差が示唆されるが原因と同定せず、この診断で定義や列を調整しない。", "",
        table(["集合", "old/strict finite値差", "NaN位置差", "両finite"], switches), "",
        "元の全列・順序・dtype・float bitsは不変。long currentIDをmodel frameへ新規追加せず、元frame+4特徴+LASTだけを学習へ渡す。context5列とstrict-switch5列は別保存。準備918,187行/64,701race、共通評価母集団は下表を保持した。", "",
        table(["評価集合", "期間", "レース", "頭", "開催日"], [["長期", "2019〜2026-06-21", 24855, 343883, 807], ["判断時", "2026-08-15〜10-04", 389, 5254, 15], ["直前", "2026-10-31", 21, 265, 1]]), "",
        "参照済み開発期間の事後再構築で未使用holdoutではない。元Vの時計補正/教師/ID/metadataの留保を継承する。", "",
        "## 同じ条件の対照", "",
        "control=元143 weighted77、static=旧馬場差V84、variant=V84+今回4列の88。前回の新4列や本体を流用しない。主は今回4列のV84への増分、副はV7も含む元77への全体差。元77/V84保存本体各24を再利用し、新候補だけseed1/2/3×2019〜2026の24本・各300round。2007開始/前年末cutoff、行順・カテゴリ辞書・OOF重みbytes・params・LightGBM4.6.0 nativeを一致させる。3seed raw binary pを平均後、全STARTED頭で和1へ正規化した1ensembleとして採点する。市場特徴を含むbinary初期screenで、現行joint/anchor6混合の増分ではない。", "",
        "## 長期精度", "", accuracy_table(long), "",
        "主はwinner NLL。Top2/3は同じ勝率からHarville λ=(1,1)で導いた診断で、専用headや校正器の学習ではない。元complete-results集合と非勝者同着の留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long, ("budget1000", "flat100")), "", comparison_table(long, "budget1000"), "",
        "strict EV>1.2。長期主budget1000はEV順最大10頭へ100円単位均等floor、余り現金。副flat100は全該当100円。長期は保存確定側odds×勝者による参考決済で、発走前に実行できた利益ではない。DDは保存日付/race_id順。", "",
        "事前固定の副flat100の差も併記し、結果後に主へ昇格しない。", "", comparison_table(long, "flat100"), "",
        "## 年別結果", ""]
    rows = []
    for year, a in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year, *[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS], *[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年", "NLL騎乗−V", "NLL騎乗−基準", "ROI基準", "ROI V", "ROI騎乗"], rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged, ("flat100", "budget1000")), "", comparison_table(judged, "flat100"), "",
        "判断時主flat100、副budget1000。保存判断時オッズで選抜し公式payout_yen精算、placeholder wonを使わない。15開催日の少標本、DDは日付/保存発走時刻/race_id順。", "",
        table(["判断時購入入替", "追加件数/的中", "除外件数/的中", "共通件数/的中"], [[label, *[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added", "removed", "common")]] for n, label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near, ("flat100", "budget1000")), "", comparison_table(near, "flat100"), "",
        "1開催日の診断。開催日CIとTop2/3はUNKNOWN。無購入ROIはnullで0%や改善成功とはしない。", "",
        "## 不確実性と固定判定", "",
        "paired開催日bootstrap4,000回、seed20261106。NLL2比較の97.5%CI、ROIと共通1race利益差は2比較×2policyの98.75%CI。無購入日/レースを残しROI比は反復ごとに再計算、0投資反復があればROI CI=null。保存モデル/seed所与の標本変動で、再学習分散や全研究探索の多重性を解消しない。", ""]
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
        "## 保存・再現性・実費", "",
        "新boosterは主24本＋smoke1本3round＋neutral A/A1本300round＝計26本、calibrator0。実準備/smoke/A/A/主学習は各初回。A/Aは旧V84 2026seed1本体bytes/全頭raw/pを完全再現。専用features/prepare33件とrunner27件は初回PASS、最終一括73テスト/Ruffと独立36syntheticもPASS。", "",
        "主学習前に569 input/source bindingsをSHA固定。以後core/plan/params変更0。独立preflightは全965,617history4列、3target-context/strict-switch、全918,187+5,254+265行の新4列/NaN/LAST/旧全列bits/全監査数を別の辞書/bisect/log1p式で検算。float64差0、float32cast差0/ULP0。元V747,430観測copy bytesも一致した。", "",
        f'独立fullは新旧72本体の全頭保存sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを再推論し{audit["status"]}。元77旧24には保存rawがなく、全72の保存raw parityとは呼ばない。18購入条件・36race/day台帳、全精度/年度別/CI/固定判定を照合し監査fit0。', "",
        "本体/spec/receipt/全頭raw/p/全会計/閉ログとsource copies・最終SHAを保存。本番・DB・旧source/成果物・外部取得・購入・自動化の変更0。", "", "## 証跡", ""]
    paths = [ROOT / "docs/plan/jockey-horse-20261106.md", OUT / "protocol.json", OUT / "input-summary.json", OUT / "fit-complete.json", OUT / "report.json", OUT / "replay-report.json", OUT / "decision.json", QA / "preflight/result.json", QA / "full/result.json", OUT / "completion-validation.json", OUT / "completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()



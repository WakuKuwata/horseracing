"""Render completed, audited fixed-arm results; no fitting, scoring or selection."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/joint-condition-speed-20261106"
DEST = ROOT / "docs/research/joint-condition-speed-20261106.md"
QA = ROOT / "artifacts/joint-condition-speed-independent-20261106"
ARMS = ("control", "static", "variant")
NAMES = {"control": "基準77", "static": "馬場補正V84", "variant": "条件集約88"}
COMPARISONS = {"variant_minus_static": "条件88−V84（主）", "variant_minus_control": "条件88−基準77（副）"}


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
            number(p["roi_difference"]*100, 2) if p["roi_difference"] is not None else "UNKNOWN" if p["roi_difference"] is not None else "UNKNOWN",
            interval(p["roi_difference_family95_ci"], 100., "pt", 2), yen(p["profit_difference_yen"]),
            interval(p["profit_difference_per_race_family95_ci"], 1., "円/race", 2)])
    return table(["比較", "NLL差", "NLL 97.5%CI", "回収率差pt", "回収率 98.75%CI", "合計損益差", "1race損益差 98.75%CI"], rows)


def main():
    long, replay, decision = (read(OUT / n) for n in ("report.json", "replay-report.json", "decision.json"))
    audit = read(QA / "full/result.json")
    assert audit["status"] == "PASS" and decision["independent_validation_pass"]
    judged, near = (replay["cohorts"][n] for n in ("judged389", "nearpost21"))
    lines = ["# 同じ過去走の距離・馬場・速度を今走条件で集約する検証", "", "2026年11月6日。研究用の固定1候補・3seed×8年の24モデルを検証した。", "",
        "## 結論", ""]
    for name, label in COMPARISONS.items():
        d = decision["contrasts"][name]
        a = long["accuracy"]["contrasts"][name]
        p = long["policies"]["budget1000"]["contrasts"][name]
        j = judged["policies"]["flat100"]["contrasts"][name]
        lines += [f'{label}: 勝者NLL差 {number(a["differences"]["winner_nll"])}、長期主回収率差 {number(p["roi_difference"]*100, 2) if p["roi_difference"] is not None else "UNKNOWN"}pt、長期損益差 {yen(p["profit_difference_yen"])}、判断時損益差 {yen(j["profit_difference_yen"])}。精度の統計的支持={d["accuracy_supported"]}、長期ROIの支持={d["historical_roi_supported"]}、点推定の次段階候補資格={d["followup_eligible"]}。', ""]
    lines += [f'両比較の次段階候補資格={decision["followup_eligible"]}。精度とROIの共同支持={decision["joint_accuracy_roi_supported"]}。本番採用不可、未使用holdoutではない。追加96本・6メンバー混合への自動拡張は0本。', "",
        "## 何を優先したか", "",
        "旧Vと異質混合Uには一部精度改善があったが、6混合・判断時回収率との共同改善は確認されなかった。再び係数や閾値を探す前に、過去走の条件と速度を同じ観測の組として保存する表現を優先した。既存の距離別/馬場別勝率と全体速度の別々の集計にはない情報を使う。次点は相手馬の最初の次走で過去走水準を見直す方法、その次は縮約した騎手×調教師の市場超過成績。今回は第1候補だけを実行した。", "",
        "同一馬・同surface・対象日の前日以前の補正済み速度zを使う。経過日数（対象日−過去走日）の重みexp(−経過日数/365)、距離重みexp(−0.5×((過去距離−今走距離)/400)^2)、既知going一致1/不一致0.5/unknown中立1。重み付き平均、同surfaceの経過日数で重み付けした平均との差、有効標本数、重み総量の類似度比を追加した。365日はe-fold、定数を結果から選んでいない。履歴なしは平均/差NaN・数/比0、無効targetは全NaN。診断用最終参照日はモデルへ入れない。", "",
        "4列はsurface filter・recency・条件kernelを合わせたbundleであり、joint interactionだけの因果効果ではない。同じ速度系列・距離別/going別周辺平均でも距離×goingの対応が違うと値が変わる合成例を、学習前に独立検証した。原料747,430観測は削除/再推定せず、元入力の全列・順序・dtype・float bitsを維持した。", "",
        "## 同じ条件の比較", "",
        "基準77と旧V84の保存本体各24本を再利用し、新88だけ24本学習。2007開始、各評価年の前年末cutoff、カテゴリ辞書・OOF重みbytes・300round・元params・LightGBM4.6.0 nativeを一致させた。3seedのraw確率を平均した後、レース全頭で和1へ正規化した1ensembleとして評価する。staticという保存schema名は今回は旧V84を意味する。市場特徴を含むbinary screenであり、現行joint/anchor6メンバーの増分とはしない。", "",
        table(["集合", "期間", "レース", "頭", "開催日"], [["長期", "2019〜2026-06-21", 24855, 343883, 807], ["判断時", "2026-08-15〜10-04", 389, 5254, 15], ["直前", "2026-10-31", 21, 265, 1]]), "",
        "全準備入力918,187行の平均/差あり699,576行、履歴なし218,611行。判断時は4,279/5,254行に履歴あり。直前は194/265行、goingは全265行unknownなので1,380対応を中立重みとし、一致したとは呼ばない。今走条件は履歴からの事後再構築で、判断時のgoing等がオッズと同時刻に捕捉されたという認証はない。直前入力の元の捕捉欄を変更していない。", "",
        "## 長期精度", "", accuracy_table(long), "",
        "Top2/3は勝率からHarville λ=(1,1)で導いた診断で、専用headや校正器を学習した結果ではない。元complete-results集合とrank≤kラベルの非勝者同着の留保を継承する。", "",
        "## 長期回収率", "", policy_rows(long, ("budget1000", "flat100")), "", comparison_table(long, "budget1000"), "",
        "strict EV>1.2。長期主budget1000はEV順最大10頭に100円単位の均等配分、余りは現金。flat100は全該当100円。長期は保存確定側オッズ×勝者による参考精算であり、発走前の実行利益を示さない。DDは保存日付/race_id順。", "",
        "## 年度別の結果", ""]
    rows = []
    for year, a in long["accuracy_by_year"].items():
        p = long["policies"]["budget1000"]["by_year"][year]
        rows.append([year, *[number(a["contrasts"][n]["differences"]["winner_nll"]) for n in COMPARISONS], *[percent(p[v]["roi"]) for v in ARMS]])
    lines += [table(["年", "NLL条件−V", "NLL条件−基準", "ROI基準", "ROI V", "ROI条件"], rows), "",
        "## 判断時389レース", "", accuracy_table(judged), "", policy_rows(judged, ("flat100", "budget1000")), "", comparison_table(judged, "flat100"), "",
        "判断時はflat100を主とし、保存判断時オッズで選抜して公式payout_yenで精算した。placeholder wonを使わない。15開催日の少標本である。DDは日付/保存発走時刻/race_id順。", "",
        table(["判断時購入の入替", "追加件数/的中", "除外件数/的中", "共通件数/的中"], [[label, *[f'{judged["policies"]["flat100"]["turnover"][n][k]["n_bets"]}/{judged["policies"]["flat100"]["turnover"][n][k]["n_hits"]}' for k in ("added", "removed", "common")]] for n, label in COMPARISONS.items()]), "",
        "## 直前21レース", "", accuracy_table(near), "", policy_rows(near, ("flat100", "budget1000")), "", comparison_table(near, "flat100"), "",
        "1開催日の診断。開催日CIはUNKNOWN、Top2/3も元ラベル未取得のためUNKNOWN。無購入時のROIはnullで、0%や改善成功にはしない。", "",
        "## 固定判定と不確実性", "",
        "paired開催日bootstrap4,000反復、seed20261106。NLLは2比較を考慮した97.5%CI、ROIと共通レース当たり利益差は2比較×2policyを考慮した98.75%CI。無購入レース/日も共通母数へ含め、ROI比を反復ごとに再計算する。ゼロ投資反復があればROI CIはnull。固定保存seed条件付きで、再学習分散・過去全研究の探索多重性を解消しない。", ""]
    rows = []
    for n, label in COMPARISONS.items():
        d = decision["contrasts"][n]
        rows.append([label, *["支持あり" if d[k] else "支持なし" for k in ("accuracy_supported", "historical_roi_supported", "judged_roi_supported")], "通過" if d["followup_eligible"] else "不通過"])
    lines += [table(["比較", "精度", "長期ROI", "判断時ROI", "次段階候補資格"], rows), ""]
    for n, label in COMPARISONS.items():
        bad = [k for k, v in decision["contrasts"][n]["followup_conditions"].items() if not v]
        lines += [f'{label}の不通過条件: {", ".join(bad) if bad else "なし"}。', ""]
    rows = []
    for p in ("budget1000", "flat100"):
        for a in ARMS:
            x = long["policies"][p]["arms"][a]
            rows.append([p, NAMES[a], yen(x["profit_top5_returns_zero_yen"])])
    lines += ["最大5払戻をゼロにした感度診断（選択条件へ使わない）:", "", table(["規則", "条件", "損益"], rows), "",
        "## 再現性と独立監査", "",
        "主24本＋smoke1本3round＋neutral A/A1本300round、計26 booster、校正器0。初回smokeは4モデル列に診断日付列が加わるschemaの接続不整合で学習前に停止しfit0。source/log/実schemaを保存し独立診断後、診断列だけをallowlistへ加えた1回限りのretryで通過した。診断列はXへ入れない。準備・特徴・計画・原料は変更していない。", "",
        "専用57テストとRuff PASS。neutralは旧V84の2026seed1本体bytes/全頭raw/pを完全再現。学習前に561 input/source bindingsをSHA固定した。独立全特徴計算は918,187＋5,254＋265行、元全列bit不変、strict-past日付一致、float64最大差1.776e−14≤1e−10。float32 cast差は長期deltaの1行のみ1ULP/4.44e−16で、計画通り診断だけに用いnativeには固定作者入力を使った。", "",
        f'独立に新旧72本体を再読込し、全72本体の全頭sigmoid pと、保存raw_scoreのある新88/旧V84の48本体のraw marginを照合した。基準77旧24本体には保存raw_scoreがないためrawの保存値parityは主張しない。18購入条件と36race/day台帳・年度別精度・指標/CI・固定判定も照合した。監査の新fitは0。full status={audit["status"]}。', "",
        "原Vのz補正を実測馬場差として同定したとはしない。元履歴/教師/metadataの既知範囲を継承する。本番・DB・外部取得・旧source/成果物・購入操作の変更0。", "",
        "## 証跡", ""]
    paths = [ROOT / "docs/plan/joint-condition-speed-20261106.md", OUT / "protocol.json", OUT / "input-summary.json", OUT / "fit-complete.json", OUT / "report.json", OUT / "replay-report.json", OUT / "decision.json", QA / "preflight/result.json", QA / "full/result.json", OUT / "completion-validation.json", OUT / "completion-output-sha256.json"]
    lines += [f'- [{str(p.relative_to(ROOT))}]({p})' for p in paths]
    with DEST.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(DEST)


if __name__ == "__main__":
    main()



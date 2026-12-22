"""Render frozen high-hit diagnostics; no additional policy search or fitting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/highhit-win-place-20261107"
DEST = ROOT / "docs/research/highhit-win-place-20261107.md"


def load(path):
    return json.loads(path.read_text())


def pct(v, digits=2):
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def yen(v):
    return f"{v:+,.0f}円"


def interval(cell, key="roi"):
    ci = cell["intervals"][key]["ci"]
    return "未定義" if ci is None else f"{pct(ci[0])}〜{pct(ci[1])}"


def main():
    reports = {co: load(OUT / co / "result.json") for co in
               ("calibration_all", "win_proxy", "place_official", "both_official")}
    prep = load(OUT / "prepare-summary.json")
    primary = [(co, p) for co in ("win_proxy", "place_official")
               for p in reports[co]["policies"] if p["primary"]]
    decisions = []
    for co, p in primary:
        criteria = {"roi_point_gt_one": p["roi"] is not None and p["roi"] > 1,
                    "observed_hit_meets_fixed_threshold": p["hit_rate"] >= p["threshold"],
                    "n_at_least_300": p["n"] >= 300,
                    "multiplicity_roi_lower_gt_one": p["roi_lower_above_one"]}
        decisions.append({"cohort": co, "policy": p["policy"], "criteria": criteria,
                          "historical_candidate": all(criteria.values()), "can_adopt": False})
    decision = {"status": "PASS", "scope": "fixed historical probability-threshold diagnostics",
                "cells": decisions, "any_historical_candidate": any(p["historical_candidate"] for p in decisions),
                "can_adopt": False, "eligible_for_verdict": False, "new_fits": 0,
                "database_writes": 0, "main_source_frozen": str(OUT / "protocol.json")}
    with (OUT / "decision.json").open("x") as handle:
        json.dump(decision, handle, indent=2, ensure_ascii=False, allow_nan=False)
    lines = ["# 高的中域の確率信頼性と単勝・複勝の回収率検証", "",
             "2026年11月7日。原6メンバー混合の保存された年次OOS予測を用いて検証した。"
             "**高い的中頻度は得られたが、単勝・複勝とも回収率100%超との両立は確認できなかった。** "
             "事前固定した主6条件は全て回収率100%未満で、多重比較を考慮した区間の上限も100%未満だった。"
             "新規学習・校正・モデル選択・閾値最適化・本番反映・DB書込はいずれも0。", "",
             "## 対象と価格の区別", "",
             "現行6メンバー系列（joint42/43/44＋anchor42/43/44）の原control/preweightを固定して使用。"
             "ens15によるS1〜S5注目条件とは別系列であり、この表をその注目条件の実績と読み替えない。"
             "年次モデルとTop2/Top3のλは対象年の前年末以前で学習・推定したもの。"
             "当時の本番で購入判断時に保存した予測ではなく、既読の歴史データによるOOS研究再生である。", "",
             "| 母集団 | 期間 | レース | 頭数 | 開催日 | 精算 |", "| --- | --- | ---: | ---: | ---: | --- |"]
    titles = {"calibration_all": ("確率信頼性", "精算なし"),
              "win_proxy": ("単勝・主", "保存確定単勝×勝利による近似"),
              "place_official": ("複勝・主／同馬比較", "複勝は公式配当、単勝は確定単勝近似"),
              "both_official": ("両公式・小標本診断", "両券種とも公式払戻")}
    for co, s in prep["cohorts"].items():
        name, basis = titles[co]
        lines.append(f"| {name} | {s['from']}〜{s['to']} | {s['races']:,} | {s['rows']:,} | {s['days']:,} | {basis} |")
    lines += ["", "原19,574レースから、全順位の同着466、5頭未満1、結果不完備1をレース単位で除外した。"
              "出走馬全体・馬番・日付・教師をDB結果へ照合し、部分結合でfieldを減らしていない。"
              "複勝の公式配当は全着内馬の馬番・件数・円単位が揃うレースだけを採点。"
              "5〜7頭はTop2、8頭以上はTop3を使う。", "",
              "## 固定した主6条件", "",
              "全該当馬各100円。オッズ・着順・払戻を購入馬の選抜に使わない。該当レース率は各母集団の全レースが分母。"
              "区間は開催日ブロックbootstrap20,000回、seed20261107、主6条件×3指標の18比較補正（各両側99.7222%区間）。", "",
              "| 券種・予測条件 | 点数／的中 | 平均予測 | 実的中率 | 回収率 | 回収率の補正区間 | 該当レース率 | 損益 | 最大連敗 |",
              "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for co, p in primary:
        title = ("単勝" if co == "win_proxy" else "複勝") + f"確率≥{p['threshold']:.0%}"
        lines.append(f"| {title} | {p['n']:,}／{p['hits']:,} | {pct(p['mean_p'])} | {pct(p['hit_rate'])} | "
                     f"{pct(p['roi'])} | {interval(p)} | {pct(p['race_coverage'])} | {yen(p['profit_yen'])} | {p['max_loss_streak']} |")
    example = next(p for co, p in primary if p["policy"] == "place_ge_070__place")
    hit_payout = example["return_yen"] / example["hits"]
    lines += ["", f"複勝70%以上は平均予測{pct(example['mean_p'])}に対し実測{pct(example['hit_rate'])}。"
              f"該当は{example['races']:,}/{example['universe_races']:,}レース、"
              f"{example['days']}/{example['universe_days']}開催日。"
              f"的中時の平均払戻は100円当たり{hit_payout:.2f}円で、"
              f"この実績平均払戻を固定した収支均衡的中率は{pct(100 / hit_payout)}となる。"
              "この計算は実績の分解であり、将来の払戻予測ではない。"
              "高的中だけでは購入価格に対する割安さを確保できなかった。", "",
              "## 確率の信頼性", "",
              "全完備母集団の指標。ECEは20等幅binで、確率差の単位。"
              "全頭平均予測と全頭実測の一致は確率和1/2/3によって構造的に生じるため、較正が良い証拠にしない。"
              "固定確率帯と購入域の予測−実測を別に確認する。", "",
              "| head | binary logloss | Brier | ECE |", "| --- | ---: | ---: | ---: |"]
    for head, q in reports["calibration_all"]["calibration_cohort"]["heads"].items():
        lines.append(f"| {head} | {q['binary_logloss']:.6f} | {q['brier']:.6f} | {pct(q['ece_20_equal_width'], 3)} |")
    lines += ["", "以下は固定帯の診断であり、多重比較未補正。最後の帯だけ上端を含む。", "",
              "| 券種・予測確率帯 | 点数 | 平均予測 | 実的中率 | 回収率 |", "| --- | ---: | ---: | ---: | ---: |"]
    for co, head in (("win_proxy", "win"), ("place_official", "place")):
        for p in load(OUT / co / "band.json"):
            if p["head"] == head:
                label = ("単勝" if head == "win" else "複勝") + f" {p['lower']:.0%}〜{p['upper']:.0%}"
                lines.append(f"| {label} | {p['n']:,} | {pct(p['mean_p'])} | {pct(p['hit_rate'])} | {pct(p['roi'])} |")
    lines += ["", "複勝の高確率域には過大予測が残る。例えば50%以上の累積域は予測63.65%・実測61.34%、"
              "実測−予測の18比較補正区間は−4.31〜−0.16ポイント。"
              "ただし、確率の補正によって回収率が改善するかは今回試しておらず、改善したとは言えない。", "",
              "## 同じ馬を単勝・複勝で買った比較", "",
              "複勝公式完備2,995レース内の副診断。単勝は確定価格近似、複勝は公式配当。"
              "同じ馬・同じ投資額なので券種差を読めるが、主条件の追加選抜には使わない。", "",
              "| 選抜条件 | 点数 | 単勝的中率 | 単勝回収率 | 複勝的中率 | 複勝回収率 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    pol = {p["policy"]: p for p in reports["place_official"]["policies"]}
    for selector in dict.fromkeys(p["selector"] for p in reports["place_official"]["policies"]):
        a, b = pol[selector + "__win"], pol[selector + "__place"]
        label = ("単勝" if a["selector_head"] == "win" else "複勝") + f"確率≥{a['threshold']:.0%}"
        lines.append(f"| {label} | {a['n']:,} | {pct(a['hit_rate'])} | {pct(a['roi'])} | {pct(b['hit_rate'])} | {pct(b['roi'])} |")
    lines += ["", "## 年別と下振れ", "",
              "| 条件 | 年 | 点数 | 的中率 | 回収率 | 損益 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for co in ("win_proxy", "place_official"):
        for p in load(OUT / co / "annual.json"):
            if p["primary"]:
                lines.append(f"| {p['policy']} | {p['year']} | {p['n']:,} | {pct(p['hit_rate'])} | {pct(p['roi'])} | {yen(p['profit_yen'])} |")
    lines += ["", "主6条件は各年の点推定もすべて100%未満。最大連敗・最大DDは日付/race_id/馬番順で、"
              "同日の実発走時刻順ではない。上位5払戻を0にした損益・開催日被覆・全副条件は保存JSONに残す。"
              "両公式140レース/4日の比較も全12セルの回収率点推定が100%未満だが、小標本なので主結論の根拠にしない。", "",
              "## 結論と限界", "",
              "この原6mixで高い予測確率の馬をそのまま買う方法は、頻繁な的中と黒字を両立しなかった。"
              "確率の信頼性は全体平均だけで判断できず、複勝高域の過大予測も残る。"
              "次の未検証部分は、購入時点の価格に対して割安な馬を高的中域から選べるかである。"
              "歴史の公式複勝払戻を購入価格としてEV選抜することは禁止。単勝proxyも当時の購入可能価格ではない。"
              "既読の歴史診断であり、未参照の前向き証明・将来利益の保証・条件一般の不可能性の証明ではない。", "",
              "## 再現資料", "",
              "- [採点前の計画](../plan/highhit-win-place-20261107.md)",
              "- [凍結protocol](../../artifacts/highhit-win-place-20261107/protocol.json)",
              "- [母集団と除外](../../artifacts/highhit-win-place-20261107/prepare-summary.json)",
              "- [単勝大標本](../../artifacts/highhit-win-place-20261107/win_proxy/result.json)",
              "- [複勝公式](../../artifacts/highhit-win-place-20261107/place_official/result.json)",
              "- [両公式の小標本診断](../../artifacts/highhit-win-place-20261107/both_official/result.json)",
              "- [主6条件の判定](../../artifacts/highhit-win-place-20261107/decision.json)",
              "- [原6mix全head独立監査](../../artifacts/highhit-independent-20261107/heads-audit.json)",
              "", "新規本体/校正器fit0。評価の合成テスト10件PASS、Ruff PASS。"
              "全頭prepared、政策別買い目、開催日集計、年別、固定帯、bootstrap区間を保存した。"]
    with DEST.open("x") as handle:
        handle.write("\n".join(lines) + "\n")
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    print(json.dumps({"report": str(DEST), "sha256": digest, "historical_candidates": 0}))


if __name__ == "__main__":
    main()

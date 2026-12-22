"""Report all finite high-hit price screens without selecting a successful cell."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/highhit-continuation-20261107"
REPORT = ROOT / "docs/research/highhit-continuation-20261107.md"
PHASES = (
    (1, "原6mixの能力確率", "highhit-price-20261107", "score", "highhit-price-independent-20261107"),
    (2, "市場q・市場連動モデルと能力の混合", "highhit-market-price-20261107", "score", "highhit-market-price-independent-20261107"),
    (3, "長期間の過去年次較正済み市場確率", "highhit-calibrated-market-20261107", "score-retry01", "highhit-calibrated-market-independent-20261107"),
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value):
    return "—" if value is None else f"{value*100:.2f}%"


def cells(summary):
    return summary["policies"] if "policies" in summary else summary["cohorts"]["priceconsistent"]["policies"]


def main():
    phases = []
    for number, name, folder, score, qa in PHASES:
        path = ROOT / "artifacts" / folder / score
        summary, decision = read(path / "summary.json"), read(path / "decision.json")
        audit = ROOT / "artifacts" / qa / "audit.json"
        if read(audit)["status"] != "PASS":
            raise ValueError(f"Missing independent PASS: phase {number}")
        phases.append({"number": number, "name": name, "folder": folder, "score": score,
                       "summary": summary, "decision": decision, "audit": audit, "cells": cells(summary)})
    data = {"status": "THREE_FINITE_SCREENS_COMPLETED", "goal_achieved": False,
            "frequency_target_provisional": {"race_coverage": .1, "actual_win_hit_rate": .2},
            "phases": [], "new_fits": 0, "can_adopt": False}
    any_candidate = any(p["decision"]["any_historical_candidate"] for p in phases)
    if any_candidate:
        raise ValueError("Candidate found: rewrite conclusions explicitly before delivery")
    lines = ["# 高的中・高回収・十分な機会を目指す継続検証", "",
             "2026年11月7日。**追加の3検証・固定36条件を実施したが、回収率100%超・高的中・十分な機会を同時に満たす歴史候補は0件だった。目標は未達であり、達成したとは扱わない。** "
             "市場価格を含めた確率では黒字の点推定も出るが、頻度と不確実性の基準を満たさない。新規booster/校正/係数fit、本番変更、DB書込、外部取得は0。", "",
             "## 先に固定した目安", "",
             "単勝の実的中率20%以上、全レースの10%以上で該当、300点以上・購入50日以上、ROI>100%かつ比較数を考慮した区間下限>100%。"
             "2025〜2026年の後期でもROI>100%・同じ点数/日数/頻度/的中の目安を要求した。"
             "頻度10%等は今回の暫定的な操作上の目安であり、ユーザーが指定した数値でも検出力の保証でもない。"
             "後期も既読であり、未参照holdoutではない。", "",
             "## 実施した検証", "",
             "| 検証 | 主レース数 | 固定条件数 | ROI点推定100%超 | 全基準通過 |", "| --- | ---: | ---: | ---: | ---: |"]
    for phase in phases:
        s = phase["summary"]
        n_races = s["price_join"]["races"] if "price_join" in s else s["cohorts"]["priceconsistent"]["races"]
        positive = sum(r["roi"] is not None and r["roi"] > 1 for r in phase["cells"])
        n_pass = sum(r["historical_candidate"] for r in phase["decision"]["cells"])
        lines.append(f"| {phase['number']}: {phase['name']} | {n_races:,} | {len(phase['cells'])} | {positive} | {n_pass} |")
        data["phases"].append({"number": phase["number"], "name": phase["name"], "races": n_races,
                               "policies": len(phase["cells"]), "point_roi_gt_one": positive,
                               "historical_candidates": n_pass, "summary_sha256": sha(ROOT/"artifacts"/phase["folder"]/phase["score"]/"summary.json"),
                               "independent_audit_sha256": sha(phase["audit"])})
    lines += ["", "各母集団は大きく重複するため、レース数を合計して独立標本数にはしない。"
              "すべて保存確定単勝による精算近似であり、当時の購入可能価格の証明ではない。"
              "各検証内で比較数を補正したが、これまでの全研究の選択バイアスまで消えたとは主張しない。", "",
              "## 全36条件", "",
              "p/EVはそれぞれその系列自身の確率・保存確定価格から計算。inclusive、各該当馬100円、上限なし。"
              "151の元strict閾値/最大10頭政策とは別である。最後の感度検証も、新しい独立確認や因果的改善差とは呼ばない。", "",
              "| 検証 | 系列 | p下限 | EV下限 | 点数 | 平均予測 | 実的中率 | ROI | 補正ROI区間 | 該当レース率 | 損益 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for phase in phases:
        for r in phase["cells"]:
            ci = r["intervals"]["roi"]["ci"]
            ci_text = "未定義" if ci is None else f"{pct(ci[0])}〜{pct(ci[1])}"
            lines.append(f"| {phase['number']} | {r.get('model', 'original_six')} | {pct(r['probability_threshold'])} | "
                         f"{pct(r['ev_threshold'])} | {r['n']:,} | {pct(r['mean_p'])} | {pct(r['hit_rate'])} | {pct(r['roi'])} | "
                         f"{ci_text} | {pct(r['race_coverage'])} | {r['profit_yen']:+,.0f}円 |")
    lines += ["", "検証1は全9条件でROI点推定100%未満。p≥20%/EV≥1では平均予測28.53%に対して実測18.40%となり、"
              "市場と食い違う馬を割安と見た選抜域で大きな過大予測が出た。"
              "全頭での較正の良さを購入域へそのまま移せない。", "",
              "検証2の市場q＋市場連動モデルでは、p≥20%/EV≥1は470点・的中26.60%・ROI106.77%だが、"
              "該当レース率3.14%、補正区間78.88%〜136.60%。能力を加えた混合も446点・的中26.91%・ROI106.48%、"
              "該当レース率2.98%、区間77.98%〜137.88%。高い点推定の4点や10点のセルを達成扱いしない。", "",
              "## 長期資料の同一性異常と限定再実行", "",
              "検証3の初回は政策採点前に停止した。原44,791レースのうち202504040407だけ、馬番15が通常IDとnk:IDに二重登録されていた。"
              "原16行を丸ごと評価から除外し、残り44,790レース/631,135頭を同一性上の有効母集団とした。"
              "原15seed・14年レシピ・全確率の来歴照合は元44,791レースのまま維持し、その後に除外した。"
              "原run/protocol/失敗を保存し、独立診断後の新retry01 sourceと別freezeで一度だけ再実行した。"
              "元2026年の係数学習にはこのレースが含まれており、データを直して再fitしたモデルではない。", "",
              "## 購入時点の記録を増やす調査", "",
              "発走前の最新複勝観測375レースが見つかり、過去分でモデル時点・全頭を満たす候補も237レースあった。"
              "ただし過去分には価格provenanceがなく、当時価格へのbindingが不足するため適格追加数には数えなかった。", "",
              "11月7日14:38:12 JST、未発走9レース/133頭の複勝価格と来歴を結果・払戻未読で保存したが、"
              "価格観測以前の6mix予測がなく適格0だった。別途14:41:47時点の棚卸しでも、同日のprediction_runsは全モデル合計0件だった。"
              "この0件は単複比較用PredictionRunの保存状況を指し、注目条件用market_ev等の別経路の稼働を判定したものではない。"
              "後付け予測で元スナップショットを適格へ昇格させていない。", "",
              "次のデータ経路は、前日までの履歴と未発走の当日出走表をREAD ONLYで保存し、DB接続を閉じた後に既存6mixをfile-only推論する方法。"
              "その後の別READ ONLY snapshotで最新の価格・全頭・来歴を照合し、予測と価格を共に知った実判断時刻を発走前に保存する設計である。"
              "古い価格、取消等のfield変化、発走後保存は不適格とする。これは現時点では経路調査であり、新しい同時記録CLIを実装・稼働したとは扱わない。", "",
              "## 再現資料", ""]
    for phase in phases:
        lines += [f"- 検証{phase['number']}: [全結果](../../artifacts/{phase['folder']}/{phase['score']}/summary.json) / "
                  f"[候補判定](../../artifacts/{phase['folder']}/{phase['score']}/decision.json) / "
                  f"[独立監査](../../artifacts/{phase['audit'].parent.name}/audit.json)"]
    lines += ["- [発走前価格の追加棚卸し](../../artifacts/highhit-next-inventory-20261107/metadata.json)",
              "- [今日の結果未読スナップショット](../../artifacts/highhit-forward-snapshot-20261107/summary.json)",
              "- [保存予測の欠落診断](../../artifacts/highhit-forward-diagnosis-20261107/diagnosis.json)",
              "- [同一性異常と限定再実行の計画](../plan/highhit-calibrated-market-identity-20261107.md)",
              "", "目標は継続中。未達の条件を満たしたように見せる閾値変更や、少数の高回収セルだけの採用は行わない。"]
    with REPORT.open("x") as f:
        f.write("\n".join(lines) + "\n")
    data["report_sha256"] = sha(REPORT)
    with (OUT / "three-phase-summary.json").open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"status": data["status"], "report_sha256": data["report_sha256"], "goal_achieved": False}))


if __name__ == "__main__":
    main()

"""検証の台帳の遡りの記入(2026-12-17 に 1 回だけ作る。以後は `validation_ledger register/close` で足す)。

出典:
- 12-05 の試行(v18〜v24 を選んだ 43 回):`stable-goal-annual-campaign-20261205-v1` の日付の台帳(sha 固定)と各回の記録。
  結果を見て次を選ぶ進め方だったので、全部 selection として数える(その台帳自身の方針も「後の選択に使わない」)。
- 12-05 より前の安定予測の研究(v2〜v17・障害 v1〜v8):成果物の報告 398 件を読んで、年・面ごとの件数に
  まとめたもの(approximate)。平地の 2007〜2017 年と障害の 2007〜2014 年は一度も採点に使われていない。
- 221 の過去比較(芝の据え置き・H25 の道筋・J4):spec 221 §10・§14・§16 と報告。
- 218・220(native の着内の頭):results.md。
- 回収率のループ:独自の α の勘定を持つので、出典への 1 行だけ。

    live/.venv/bin/python -m scripts.validation_ledger_backfill --output docs/validation-ledger/ledger.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from scripts import validation_ledger as vl

ROOT = vl.ROOT
CAMPAIGN = ROOT / "artifacts/jrdb-morning-dataset/stable-goal-annual-campaign-20261205-v1"
CAMPAIGN_LEDGER = CAMPAIGN / "evaluated-date-ledger-through-043.json"
CAMPAIGN_LEDGER_SHA = "125df9fc505109f129aaeef3ab9558f8df44f5570e931dcae0b023e620156185"
CAMPAIGN_SURFACE = {"001": "obstacle", "002": "turf"}  # every other round is dirt (006/007 are dirt variants)
DECISIONS = {
    "scheduled_production": "ADOPTED", "retained_production": "RETAINED", "not_adopted": "NOT_ADOPTED",
    "superseded": "OTHER", "advanced_to_peer_comparison": "OTHER", "advanced_to_v20_head_to_head": "OTHER",
    "advanced_to_v21_head_to_head": "OTHER",
}


def entry(id, recorded, family, surfaces, role, question, periods, *, comparisons=None, protocol=None,
          frozen=None, result=None, decision=None, source, approximate=False, note=None):
    return {
        "id": id, "recorded": recorded, "family": family, "surfaces": list(surfaces), "role": role,
        "question": question, "periods": periods, "comparisons": comparisons, "protocol": protocol,
        "frozen_before_scoring": frozen, "result": result, "decision": decision, "source": source,
        "approximate": approximate, "note": note,
    }


def period(start, until, races=None, note=None):
    out = {"from": start, "until": until}
    if races is not None:
        out["races"] = races
    if note is not None:
        out["note"] = note
    return out


def campaign_entries():
    ledger = json.loads(CAMPAIGN_LEDGER.read_text())
    vl.require(ledger["ledger_sha"] == CAMPAIGN_LEDGER_SHA, "BACKFILL_CAMPAIGN_LEDGER")
    out = []
    for path in sorted((CAMPAIGN / "rounds").glob("*.json")):
        number = path.name[:3]
        record = json.loads(path.read_text())
        periods = []
        for item in ledger["coverage"][number]:
            for year, value in sorted(item["by_calendar_year"].items()):
                days = sorted(value["matched_racing_days"])
                last = dt.date.fromisoformat(days[-1]) + dt.timedelta(days=1)
                periods.append(period(days[0], last.isoformat(), value["matched_races"]))
        surface = CAMPAIGN_SURFACE.get(number, "dirt")
        out.append(entry(
            f"campaign-20261205-{number}", "2026-12-05",
            "stable-obstacle" if surface == "obstacle" else "stable-flat", [surface], "selection",
            record["candidate"], periods,
            result={"verdict": DECISIONS[record["decision"]], "label": None, "metrics": None},
            decision=record["decision"],
            source=str(path.relative_to(ROOT)),
            note="12-05 campaign (v18-v24): outcome-led stepwise selection; counted as selection",
        ))
    return out


def rollover221_entries():
    spec = "specs/221-stable-rollover-2027/plan.md"
    return [
        entry(
            "221-turf-analogue", "2026-12-16", "stable-flat", ["turf"], "decision",
            "Turf foundation refit with the upper layers held (X) vs the previous vintage (I), January anchors",
            [period("2024-01-01", "2024-07-01"), period("2025-01-01", "2025-07-01"), period("2026-01-01", "2026-07-01")],
            comparisons=1, protocol={"path": "scripts/stable_rollover221/turf_analogue_protocol.json",
                                     "sha": "52b6eb91d8b85fde8df1776f613e63483e4a255ff28ef24e936168bc6064d9fd"},
            frozen=True,
            result={"verdict": "INCONCLUSIVE", "label": None, "metrics": {
                "winner_nll": [-0.00182, -0.00373, 0.00002], "top2_bce": [-0.00012, -0.00031, 0.00006],
                "top3_bce": [-0.00009, -0.00029, 0.00011]}},
            decision="(i) extend the July turf (user, 2026-12-16)", source=f"{spec} §10",
        ),
        entry(
            "221-turf-analogue-july", "2026-12-16", "stable-flat", ["turf"], "diagnostic",
            "Same, July anchors (supporting only)",
            [period("2024-07-01", "2025-01-01"), period("2025-07-01", "2026-01-01"), period("2026-07-01", "2026-12-01")],
            frozen=True, source=f"{spec} §10",
        ),
        entry(
            "221-h25-analogue", "2026-12-16", "stable-flat", ["turf", "dirt"], "decision",
            "H25 route (turf held, dirt refit, v16 corrections) vs v16 route, January halves",
            [period("2024-01-01", "2024-07-01"), period("2025-01-01", "2025-07-01")],
            comparisons=1, protocol={"path": "scripts/stable_rollover221/h25_analogue_protocol.json",
                                     "sha": "76ec6f2fc53a307f7692ff82d50041ce08a154c8865420e706491688f893168f"},
            frozen=True,
            result={"verdict": "IMPROVES", "label": None, "metrics": {
                "winner_nll": [-0.00259, -0.00515, -0.00001], "top2_bce": [-0.00060, -0.00085, -0.00035],
                "top3_bce": [-0.00083, -0.00114, -0.00053]}},
            decision="H25 built as the January route (later superseded by J4/X26)", source=f"{spec} §14",
        ),
        entry(
            "221-h25-analogue-july", "2026-12-16", "stable-flat", ["turf", "dirt"], "diagnostic",
            "Same, July halves available (supporting only)",
            [period("2024-07-01", "2025-01-01"), period("2025-07-01", "2026-01-01")],
            frozen=True, source=f"{spec} §14",
        ),
        entry(
            "221-j4-b-minus-a", "2026-12-16", "stable-flat", ["dirt"], "decision",
            "2027H1 dirt: July v24 extended (B) vs H25 dirt (A), two 2026 halves",
            [period("2026-01-01", "2026-07-01", 830), period("2026-07-01", "2026-11-02", 478)],
            comparisons=2, protocol={"path": "scripts/stable_rollover221/j4_extension_protocol.json",
                                     "sha": "74b397506ec4a567eff61871c1106335ffd6735bc320662c4adb7fd5fa5745c7"},
            frozen=True,
            result={"verdict": "IMPROVES", "label": None, "metrics": {
                "winner_nll": [-0.01462, -0.01972, -0.00953], "top2_bce": [-0.00152, -0.00202, -0.00101],
                "top3_bce": [-0.00151, -0.00205, -0.00095]}},
            decision="extend v24 from 2027-01-04 (X26; user, 2026-12-17; activation pending)",
            source=f"{spec} §16", note="the period was used to select v24's components (campaign rounds 025-043)",
        ),
        entry(
            "221-j4-c-minus-b", "2026-12-16", "stable-flat", ["dirt"], "decision",
            "2027H1 dirt: January refit (C) vs July v24 extended (B)",
            [period("2026-01-01", "2026-07-01", 830), period("2026-07-01", "2026-11-02", 478)],
            comparisons=2, protocol={"path": "scripts/stable_rollover221/j4_extension_protocol.json",
                                     "sha": "74b397506ec4a567eff61871c1106335ffd6735bc320662c4adb7fd5fa5745c7"},
            frozen=True,
            result={"verdict": "IMPROVES", "label": None, "metrics": {
                "winner_nll": [-0.00144, -0.00285, -0.00002], "top2_bce": [-0.00013, -0.00025, -0.00001],
                "top3_bce": [-0.00017, -0.00029, -0.00005]}},
            decision="C not adopted: SEEN+MARGINAL and no reserved-period confirmation is feasible (user, 2026-12-17)",
            source=f"{spec} §16, §18",
        ),
    ]


def native_entries():
    out = []
    for study, decisions in (
        ("218", [("v1", "NOT_CONFIRMED", 2, "2026-12-14"), ("v2", "IMPROVES", 2, "2026-12-15")]),
        ("220", [("v1", "NOT_CONFIRMED", 3, "2026-12-15")]),
    ):
        source = f"specs/{'218-place-head-accuracy' if study == '218' else '220-jrdb-untested'}/results.md"
        out.append(entry(
            f"{study}-development", decisions[0][3], "native-place-heads", ["flat"], "selection",
            f"{study}: candidate screening on the development window", [period("2019-01-01", "2024-01-01")],
            source=source,
        ))
        for version, verdict, submissions, day in decisions:
            out.append(entry(
                f"{study}-decision-{version}", day, "native-place-heads", ["flat"], "decision",
                f"{study}: submission {version} on the decision window (own alpha budget: 8 per year)",
                [period("2024-01-01", "2026-11-09")], comparisons=submissions, frozen=True,
                result={"verdict": verdict, "label": None, "metrics": None}, source=source,
                note="the window was already read by the incumbent quality check (stated in the results)",
            ))
    return out


def roi_entries():
    return [entry(
        "roi-loop-20261211", "2026-12-16", "roi", ["win", "place", "exotic"], "decision",
        "ROI loop rounds 1-8 (own alpha accounting: 0.05/72)", [period("2003-01-01", "2026-12-01")],
        source="docs/roi-loop-20261211/past-cycle-protocol.md", approximate=True,
        note="pointer only; the ROI loop keeps its own ledger of periods and alpha",
    )]


# Inventory of stable research folders before the 12-05 campaign (398 folders, read 2026-12-17; heuristic):
# folders that scored each calendar year, by surface. Unsplit flat reports count for both turf and dirt.
# Obstacle 2015-17 and flat 2018 appear only as older-vintage checks of candidates chosen elsewhere.
PRE_CAMPAIGN_FOLDERS = {
    "turf": {2018: 1, 2019: 11, 2020: 13, 2021: 21, 2022: 29, 2023: 62, 2024: 132, 2025: 159, 2026: 163},
    "dirt": {2018: 2, 2019: 10, 2020: 16, 2021: 24, 2022: 36, 2023: 72, 2024: 134, 2025: 167, 2026: 168},
    "obstacle": {2015: 31, 2016: 31, 2017: 31, 2018: 12, 2019: 19, 2020: 19, 2021: 24, 2022: 24,
                 2023: 40, 2024: 86, 2025: 90, 2026: 92},
}
CONFIRMATION_ONLY = {("turf", 2018), ("dirt", 2018), ("obstacle", 2015), ("obstacle", 2016), ("obstacle", 2017)}


def pre_campaign_entries():
    out = []
    for surface, years in PRE_CAMPAIGN_FOLDERS.items():
        for year, folders in years.items():
            role = "confirmation" if (surface, year) in CONFIRMATION_ONLY else "selection"
            until = "2026-12-01" if year == 2026 else f"{year + 1}-01-01"
            out.append(entry(
                f"pre-campaign-{surface}-{year}", "2026-12-04",
                "stable-obstacle" if surface == "obstacle" else "stable-flat", [surface], role,
                f"stable research before the 12-05 campaign that scored {year} ({surface})",
                [period(f"{year}-01-01", until)], comparisons=folders,
                source="artifacts/jrdb-morning-dataset/stable-* (inventory of 2026-12-17)", approximate=True,
                note="aggregated by calendar year from folder reports; roles and periods are heuristic",
            ))
    return out


def reservations():
    reason = ("Never scored by the stable obstacle line (inventory 2026-12-17; 2007-2014 were fit years only). "
              "For a fixed candidate's confirmation only; the analogue must keep as many years of history as production.")
    window_reason = ("Never scored by the stable flat line (inventory 2026-12-17). Stage 1 of the two-stage protocol "
                     "(docs/validation-ledger/two-stage-protocol.md): one frozen batch of at most 4 candidates, once. "
                     "Option A chosen by the user on 2026-12-17; materials rebuilt from 2007 (base2007.md).")
    return [
        {"id": "stable-flat-2013-2015", "family": "stable-flat", "surfaces": ["turf", "dirt"], "from": "2013-01-01",
         "until": "2016-01-01", "reserved_on": "2026-12-17", "max_uses": 1,
         "reason": window_reason + " Window A (first batch)."},
        {"id": "stable-flat-2016-2018", "family": "stable-flat", "surfaces": ["turf", "dirt"], "from": "2016-01-01",
         "until": "2019-01-01", "reserved_on": "2026-12-17", "max_uses": 1,
         "reason": window_reason + " Window B (second batch). 2016 trained production but was never scored; "
                   "dirt 2018 was read once before as a holdout check."},
        {"id": "stable-obstacle-2013-2014", "family": "stable-obstacle", "surfaces": ["obstacle"],
         "from": "2013-01-01", "until": "2015-01-01", "reserved_on": "2026-12-17", "max_uses": 1, "reason": reason},
    ]


def build():
    entries = sorted(
        campaign_entries() + rollover221_entries() + native_entries() + roi_entries() + pre_campaign_entries(),
        key=lambda e: (e["recorded"], e["id"]),
    )
    ledger = {"schema": vl.SCHEMA, "entries": [], "reservations": reservations()}
    for item in entries:  # labels are computed in recording order, from what was recorded before
        result = item["result"]
        if result is not None and result["verdict"] == "IMPROVES" and result["metrics"]:
            result["label"] = vl.label(ledger, item, result["metrics"])
        ledger["entries"].append(item)
    vl.validate(ledger)
    return ledger


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    vl.require(not args.output.exists(), "BACKFILL_OUTPUT_EXISTS")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    vl.write(build(), args.output)
    print(args.output)


if __name__ == "__main__":
    main()

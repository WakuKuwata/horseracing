"""220: paired evaluation against the stored baselines (218 C3 for the place heads, the research
mixture with the 197 S+K parent for the winner).

    live/.venv/bin/python -m scripts.jrdb_untested220.evaluate screen --target place --arms C3+H,C3+B
    live/.venv/bin/python -m scripts.jrdb_untested220.evaluate screen --target win --arms SK+H

The rule is ``protocol.json``; its hash is checked before anything is scored. Losses, day blocks,
bootstrap and the retraining pad are the 218 functions; the winner loss is the race-normalised
NLL of the 181 ``summary`` (one value per race, the denominator is races). Research only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_eval.metrics import ece_equal_mass

from scripts.jrdb_clr_probe192.evaluate import weighted_raw
from scripts.jrdb_feature_probe181.evaluate import ensemble
from scripts.jrdb_loop_probe197 import evaluate as E197
from scripts.place_accuracy218 import evaluate as E218
from scripts.place_accuracy218 import fit as P218

from . import fit as F

HERE = Path(__file__).resolve().parent
EPS = 1e-15
BOOTSTRAP = {"b": 20000, "seed": 20261215}
KEYS = ["race_id", "horse_id", "horse_number"]


def protocol():
    raw = (HERE / "protocol.json").read_bytes()
    F.require(hashlib.sha256(raw).hexdigest() == (HERE / "protocol.hash.txt").read_text().strip(), "PROTOCOL_CHANGED")
    return json.loads(raw)


PROTOCOL = protocol()
WINDOWS = {k: tuple(v) for k, v in PROTOCOL["windows"].items() if isinstance(v, list)}


def years_of(window):
    first, last = WINDOWS[window]
    return list(range(first, last + 1))


# ---------------------------------------------------------------- predictions


def _place_seed(arm, head, year, seed):
    if arm == "C3":
        return pd.read_parquet(P218.out_path("C3", head, year, seed))
    return pd.read_parquet(F.out_path("place", arm, head, year, seed))


def _clr_seed(arm, year, seed):
    if arm == "SK":
        stored = E197.out_dir("S+K", year, seed) / "predictions.parquet"
        if stored.exists():
            return pd.read_parquet(stored)
    return pd.read_parquet(F.out_path("win", arm, "win", year, seed))


def fixed112(year):
    """The 112 half of the research mixture: mean of the saved C112 seeds 1..3 of the year."""
    return ensemble([E197.native112(year, s) for s in (1, 2, 3)], [1, 2, 3])


def place_frame(arm, head, years, seeds):
    parts = []
    for year in years:
        frames = [_place_seed(arm, head, year, s) for s in seeds]
        for other in frames[1:]:
            F.require(other[KEYS].equals(frames[0][KEYS]), "SEED_ROWS_DIFFER")
        out = frames[0][P218.KEEP].copy()
        out["p"] = np.mean([f.p_raw.to_numpy(float) for f in frames], axis=0)
        parts.append(out)
    frame = pd.concat(parts, ignore_index=True)
    frame["y"] = P218.labels_of(frame, head)
    frame["day"] = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    return frame


def win_frame(arm, years, seeds):
    parts = []
    for year in years:
        parent = ensemble([_clr_seed(arm, year, s) for s in seeds], list(seeds))
        mixed = weighted_raw({"native112": fixed112(year), "parent": parent}, E197.HALF)
        parts.append(mixed)
    frame = pd.concat(parts, ignore_index=True)
    total = frame.groupby("race_id").p_raw.transform("sum")
    frame["p"] = frame.p_raw / total  # race-normalised win probability (181 summary)
    frame["y"] = frame.won.astype(float)
    frame["day"] = pd.to_datetime(frame.race_date).dt.strftime("%Y-%m-%d")
    return frame


def frame_of(target, arm, years, seeds):
    if target == "win":
        return win_frame(arm, years, seeds)
    return place_frame(arm, target, years, seeds)


def loss(target, frame):
    """(per-row numerator, per-row denominator): BCE over horses, or NLL over races."""
    p, y = np.clip(frame.p.to_numpy(float), EPS, 1 - EPS), frame.y.to_numpy(float)
    if target == "win":
        return np.where(y == 1, -np.log(p), 0.0), y
    return -(y * np.log(p) + (1 - y) * np.log1p(-p)), np.ones(len(frame))


# ---------------------------------------------------------------- comparisons


def _key_of(frame):
    return frame[["race_id", "horse_id"]]


def paired(target, candidates, baselines, mask=None, alpha=0.05):
    """218 ``paired`` with the target's loss; one day axis and one draw set for every bundle."""
    F.require(len(candidates) == len(baselines) >= 1, "BUNDLE_COUNT")
    nums, points, days, den = [], [], None, None
    for c, b in zip(candidates, baselines, strict=True):
        F.require(_key_of(c).equals(_key_of(b)) and np.array_equal(c.y, b.y), "PAIRED_ROWS_DIFFER")
        keep = np.ones(len(c), bool) if mask is None else mask(c)
        if not keep.any():
            return None
        lc, dc = loss(target, c)
        lb, _ = loss(target, b)
        table = (
            pd.DataFrame({"day": c.day.to_numpy()[keep], "v": (lc - lb)[keep], "n": dc[keep]})
            .groupby("day", sort=True).sum()
        )
        days, den = list(table.index), table.n.to_numpy(float)
        nums.append(table.v.to_numpy(float))
        points.append(nums[-1].sum() / den.sum())
    out = {
        "alpha": alpha,
        "point": float(np.mean(points)),
        "by_bundle": [float(x) for x in points],
        "days": len(days),
        "units": float(den.sum()),
    }
    if len(candidates) >= 2:
        boot = race_block_ratio_bootstrap_ci_v1(np.mean(nums, axis=0), den, days, alpha=alpha, **BOOTSTRAP).row(0)
        out |= {
            "bundle_sd": float(np.std(points, ddof=1)),
            "sampling_se": float(np.std(boot.replicates, ddof=1)),
            "sampling_low": boot.ci_low,
            "sampling_high": boot.ci_high,
        }
    return out


def level(target, frame):
    lv, dv = loss(target, frame)
    return float(lv.sum() / dv.sum())


def screen(target, arm):
    """Dev window, seeds 1..3 as one bundle: pooled and yearly differences against the baseline."""
    base_arm = F.BASELINE["win" if target == "win" else "place"]
    seeds = PROTOCOL["seeds"]["screen"]
    years = years_of("dev")
    cand = frame_of(target, arm, years, seeds)
    base = frame_of(target, base_arm, years, seeds)
    pooled = paired(target, [cand], [base])["point"]
    yearly = {
        str(y): paired(target, [cand], [base], mask=lambda f, y=y: f.day.str[:4].eq(str(y)).to_numpy())["point"]
        for y in years
    }
    negative = sum(v < 0 for v in yearly.values())
    return {
        "target": target,
        "arm": arm,
        "pooled": pooled,
        "by_year": yearly,
        "negative_years": negative,
        "passes": bool(pooled < 0 and negative >= 4),
        "candidate_level": level(target, cand),
        "baseline_level": level(target, base),
        "candidate_ece": float(ece_equal_mass(cand.p.to_numpy(float), cand.y.to_numpy(float), bins=10)["ece"]),
        "baseline_ece": float(ece_equal_mass(base.p.to_numpy(float), base.y.to_numpy(float), bins=10)["ece"]),
    }


# ---------------------------------------------------------------- confirmation (primary window)


def missing_2026_days():
    """2026 meeting days without a captured CHA, KAB or KKA single-day file (removed from primary)."""
    import sqlite3
    from contextlib import closing

    archive = F.ROOT / "artifacts/jrdb-archive200/catalog.sqlite3"
    with closing(sqlite3.connect(f"file:{archive}?mode=ro", uri=True)) as con:
        rows = con.execute(
            "select day, kind, max(outcome='CAPTURED') from targets where variant='daily' and url like '%.zip' "
            "and kind in ('CHA','KAB','KKA') and day between '2026-01-01' and '2026-11-08' group by day, kind"
        ).fetchall()
    have = {}
    for day, _kind, ok in rows:
        have.setdefault(day, []).append(bool(ok))
    return sorted(day for day, oks in have.items() if len(oks) < 3 or not all(oks))


def _three_way(result, margin):
    if result is None:
        return {"state": "NO_ROWS"}
    total = E218.total_interval(result)
    state = "PASS" if total["high"] < margin else "FAIL" if total["low"] > margin else "INCONCLUSIVE"
    return {"state": state, "point": result["point"], "low": total["low"], "high": total["high"]}


def _field_size(frame):
    return frame.groupby("race_id").race_id.transform("size").to_numpy()


SIZES = {"<=4": (0, 4), "5-7": (5, 7), "8+": (8, 99)}


def confirm(target, arm):
    spec = PROTOCOL["confirmation"]
    base_arm = F.BASELINE["win" if target == "win" else "place"]
    years = years_of("primary")
    bundles = [tuple(b) for b in PROTOCOL["seeds"]["bundles"]]
    cand = [frame_of(target, arm, years, b) for b in bundles]
    base = [frame_of(target, base_arm, years, b) for b in bundles]
    dropped = missing_2026_days()
    window = [~f.day.isin(dropped).to_numpy() for f in cand]
    F.require(all(np.array_equal(window[0], w) for w in window), "WINDOW_ROWS_DIFFER")
    keep = window[0]
    cand = [f.loc[keep].reset_index(drop=True) for f in cand]
    base = [f.loc[keep].reset_index(drop=True) for f in base]
    alpha = 2 * spec["one_sided_alpha_per_target"]
    main = paired(target, cand, base, alpha=alpha)
    total = E218.total_interval(main)
    margin = PROTOCOL["guards"]["margin"][target]
    guards = {"recent": _three_way(paired(target, cand, base, alpha=0.05,
                                          mask=lambda f: f.day.str[:4].eq("2026").to_numpy()), margin)}
    for name, (low, high) in SIZES.items():
        guards[f"size {name}"] = _three_way(
            paired(target, cand, base, alpha=0.05,
                   mask=lambda f, low=low, high=high: (_field_size(f) >= low) & (_field_size(f) <= high)),
            margin,
        )
    ece_c = [float(ece_equal_mass(f.p.to_numpy(float), f.y.to_numpy(float), bins=10)["ece"]) for f in cand]
    ece_b = [float(ece_equal_mass(f.p.to_numpy(float), f.y.to_numpy(float), bins=10)["ece"]) for f in base]
    ece_ok = float(np.mean(ece_c) - np.mean(ece_b)) <= 0.001 and float(np.mean(ece_c)) < 0.05
    guards["ece"] = {"state": "PASS" if ece_ok else "FAIL", "candidate": float(np.mean(ece_c)),
                     "baseline": float(np.mean(ece_b))}
    # amendment v1 (report only): rows whose race day has every source file stamped before 09:00
    timing = json.loads((F.ART / "features/source_timing.json").read_text())
    kinds = {F.F.SOURCE[g] for g in F.split("win" if target == "win" else "place", arm)}
    late = sorted({d for k in kinds for d in timing[k]["late_days"]})
    sensitivity = paired(target, cand, base, alpha=alpha, mask=lambda f: ~f.day.isin(late).to_numpy())
    if sensitivity is not None and "bundle_sd" in sensitivity:
        sensitivity["total"] = E218.total_interval(sensitivity)
    sensitivity = {"removed_days": len([d for d in late if d[:4] in {str(y) for y in years}]), "result": sensitivity}
    vetoes = [guards["recent"], guards["size 5-7"], guards["size 8+"], guards["ece"]]
    confirmed = total["high"] < 0 and not any(g["state"] == "FAIL" for g in vetoes)
    return {
        "target": target, "arm": arm, "baseline": base_arm, "years": years,
        "dropped_2026_days": dropped, "main": main, "total": total,
        "verdict": "CONFIRMED" if confirmed else "NOT_CONFIRMED",
        "guards": guards,
        "report_only_timely_days": sensitivity,
        "levels": {"candidate": float(np.mean([level(target, f) for f in cand])),
                   "baseline": float(np.mean([level(target, f) for f in base]))},
    }


def order(arms):
    """Share of races with win <= top2 <= top3 for every horse (seeds 1..3, primary window): the
    final candidates (``arms``: target -> arm, the baseline for a target without a submission)
    against the baseline combination. The win component is the unnormalised research mixture."""
    years, seeds = years_of("primary"), tuple(PROTOCOL["seeds"]["screen"])

    def combo(choice):
        top2 = place_frame(choice["top2"], "top2", years, seeds)
        top3 = place_frame(choice["top3"], "top3", years, seeds)
        win = win_frame(choice["win"], years, seeds)
        return E218.order_rate(top2, top3, win)

    baseline = {"win": "SK", "top2": "C3", "top3": "C3"}
    cand, base = combo(arms), combo(baseline)
    return {"arms": arms, "candidate": cand, "baseline": base,
            "state": "PASS" if cand >= base - 0.005 else "FAIL"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "confirm"])
    parser.add_argument("--target", required=True, choices=["win", "top2", "top3"])
    parser.add_argument("--arms", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args(argv)
    report = {"protocol_sha": (HERE / "protocol.hash.txt").read_text().strip(), "results": []}
    if args.stage == "confirm":
        F.require(len(args.arms.split(",")) == 1, "ONE_SUBMISSION_PER_TARGET")
        path = F.ART / f"evaluation/confirm-{args.target}.json"
        F.require(not path.exists(), "TARGET_ALREADY_SUBMITTED")
        result = confirm(args.target, args.arms)
        report["results"].append(result)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        t = result["total"]
        print(f"{args.target} {args.arms}: {result['verdict']} point {result['main']['point']:+.6f} "
              f"[{t['low']:+.6f}, {t['high']:+.6f}] guards "
              + " ".join(f"{k}={v['state']}" for k, v in result["guards"].items()), flush=True)
        return
    for arm in args.arms.split(","):
        report["results"].append(screen(args.target, arm))
        r = report["results"][-1]
        years = " ".join(f"{y}:{v:+.6f}" for y, v in r["by_year"].items())
        print(f"{args.target} {arm}: pooled {r['pooled']:+.6f} neg {r['negative_years']}/5 pass={r['passes']} | {years}", flush=True)
    out = F.ART / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"screen-{args.target}-{args.tag}.json"
    F.require(not path.exists(), "REPORT_EXISTS")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

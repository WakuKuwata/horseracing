"""Frozen, outcome-independent high-hit win/place policy diagnostics (no fitting)."""
# ruff: noqa: E402 -- thread limits must precede numpy/pandas imports.
from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HEADS = ("win", "top2", "top3", "place")
THRESHOLDS = {"win": (.2, .3, .4), "place": (.5, .6, .7)}
BANDS = {"win": (0., .1, .2, .3, .4, .5, .7, 1.),
         "place": (0., .2, .4, .5, .6, .7, .8, .9, 1.)}
BOOTSTRAP = {"b": 20000, "seed": 20261107, "alpha": .05 / 18}
KEYS = ["race_id", "horse_id"]
ORDER = ["race_date", "race_id", "horse_number"]


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def validate(frame, tickets=("win", "place")):
    required = set(KEYS + ORDER + ["n", "official_pair_eligible", "win_return_yen", "place_return_yen"])
    required |= {f"{prefix}_{head}" for prefix in ("p", "y") for head in HEADS}
    if not required.issubset(frame.columns) or frame.empty or frame.duplicated(KEYS).any():
        raise ValueError("Missing fields, empty input or duplicate horse keys")
    if frame[ORDER + ["n", "official_pair_eligible"]].isna().any().any():
        raise ValueError("Missing ordering/eligibility data")
    if not frame.race_date.astype(str).str.match(r"^202[1-6]-\d\d-\d\d$").all():
        raise ValueError("Main evaluation dates must be 2021 through 2026")
    grouped = frame.groupby("race_id", sort=False)
    if (grouped.size() != grouped.n.first()).any():
        raise ValueError("Incomplete race field")
    if grouped.race_date.nunique().gt(1).any() or grouped.n.nunique().gt(1).any():
        raise ValueError("Race metadata differs within a race")
    if grouped.official_pair_eligible.nunique().gt(1).any():
        raise ValueError("Official payout eligibility must be race-level")
    if frame.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("Duplicate horse numbers")
    if not frame.official_pair_eligible.isin([True, False]).all():
        raise ValueError("Invalid official_pair_eligible")
    for head in HEADS:
        selected = frame if head != "place" else frame.loc[frame.n.ge(5)]
        p = selected[f"p_{head}"].to_numpy(float)
        y = selected[f"y_{head}"].to_numpy(float)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or not np.isin(y, [0, 1]).all():
            raise ValueError(f"Invalid probability/label for {head}")
    if (np.diff(frame[["p_win", "p_top2", "p_top3"]].to_numpy(), axis=1) < -1e-10).any():
        raise ValueError("Head probabilities are not monotone")
    for head, k in (("win", 1), ("top2", 2), ("top3", 3)):
        expected = np.minimum(grouped.n.first().to_numpy(), k)
        if not np.allclose(grouped[f"p_{head}"].sum().to_numpy(), expected, atol=1e-8, rtol=0):
            raise ValueError("Head probabilities do not sum to 1/2/3 per race")
        if not np.array_equal(grouped[f"y_{head}"].sum().to_numpy(), expected):
            raise ValueError("Outcome cardinality differs (ties/incomplete labels)")
    place = frame.n.ge(5)
    top2 = frame.n.between(5, 7)
    for prefix in ("p", "y"):
        expected = np.where(top2, frame[f"{prefix}_top2"], frame[f"{prefix}_top3"])
        if not np.array_equal(frame.loc[place, f"{prefix}_place"].to_numpy(), expected[place]):
            raise ValueError("Place must use Top2 for 5-7 and Top3 for 8+ horses")
        if frame.loc[~place, f"{prefix}_place"].notna().any():
            raise ValueError("No place target for fewer than 5 horses")
    official = frame.official_pair_eligible.astype(bool)
    if (official & ~place).any():
        raise ValueError("No official paired place evaluation below 5 horses")
    if any(ticket not in ("win", "place") for ticket in tickets):
        raise ValueError("Unknown ticket")
    if "place" in tickets and not place.all():
        raise ValueError("Place ROI cohort cannot include fewer than 5 horses")
    for head in tickets:
        values = frame[f"{head}_return_yen"].to_numpy(float)
        y = frame[f"y_{head}"].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid official payouts")
        if not np.allclose(values, np.round(values), rtol=0, atol=1e-6) or not np.array_equal(values > 0, y == 1):
            raise ValueError("Official payouts and labels disagree")
        if (values[y == 1] < 100).any():
            raise ValueError("Unexpected payout units")


def quality(frame):
    result = {"n": len(frame), "races": int(frame.race_id.nunique()),
              "days": int(frame.race_date.nunique()), "heads": {}}
    for head in HEADS:
        data = frame.loc[frame[f"p_{head}"].notna()]
        if data.empty:
            result["heads"][head] = None
            continue
        p, y = data[f"p_{head}"].to_numpy(float), data[f"y_{head}"].to_numpy(float)
        clipped = np.clip(p, 1e-15, 1 - 1e-15)
        bins = np.minimum((p * 20).astype(int), 19)
        n = np.bincount(bins, minlength=20)
        difference = np.bincount(bins, weights=y - p, minlength=20)
        result["heads"][head] = {
            "n": len(data), "hits": int(y.sum()), "mean_p": float(p.mean()),
            "hit_rate": float(y.mean()), "gap_actual_minus_predicted": float((y - p).mean()),
            "brier": float(np.square(p-y).mean()),
            "binary_logloss": float(-(y*np.log(clipped)+(1-y)*np.log1p(-clipped)).mean()),
            "ece_20_equal_width": float(np.abs(difference[n > 0]).sum()/len(data)),
            "ece_bin_counts": n.tolist(),
        }
    return result


def selector_specs():
    for head, thresholds in THRESHOLDS.items():
        for threshold in thresholds:
            yield f"{head}_ge_{round(threshold*100):03d}", head, threshold


def is_primary(cohort, selector_head, ticket):
    return ((cohort == "win_proxy" and selector_head == ticket == "win")
            or (cohort == "place_official" and selector_head == ticket == "place"))


def select_bets(frame, tickets=("win", "place"), cohort="both_official"):
    """Outcome/payout values never enter a selection mask."""
    frames = []
    source = frame
    for selector, head, threshold in selector_specs():
        selected = source.loc[source[f"p_{head}"].ge(threshold)]
        for ticket in tickets:
            bets = selected[ORDER + ["horse_id", "n"]].copy()
            bets["selector"] = selector
            bets["selector_head"] = head
            bets["threshold"] = threshold
            bets["ticket"] = ticket
            bets["policy"] = selector + "__" + ticket
            bets["primary"] = is_primary(cohort, head, ticket)
            bets["p"] = selected[f"p_{ticket}"].to_numpy(float)
            bets["hit"] = selected[f"y_{ticket}"].to_numpy(int)
            bets["stake_yen"] = 100
            bets["return_yen"] = selected[f"{ticket}_return_yen"].to_numpy(float)
            frames.append(bets)
    if not frames:
        return pd.DataFrame(columns=ORDER + ["horse_id", "n", "selector", "selector_head", "threshold", "ticket",
                                           "policy", "primary", "p", "hit", "stake_yen", "return_yen"])
    return pd.concat(frames, ignore_index=True).sort_values(["policy"] + ORDER).reset_index(drop=True)


def account(bets, universe):
    n = len(bets)
    if n:
        ordered = bets.sort_values(ORDER)
        returns = ordered.return_yen.to_numpy(float)
        profit = returns-100
        cumulative = np.r_[0., np.cumsum(profit)]
        dd = float((np.maximum.accumulate(cumulative)-cumulative).max())
        run = longest = 0
        for hit in ordered.hit:
            run = 0 if hit else run+1
            longest = max(longest, run)
        total = float(returns.sum())
        hits = int(ordered.hit.sum())
        mean_p = float(ordered.p.mean())
    else:
        total, hits, mean_p, dd, longest = 0., 0, None, 0., 0
    races, days = int(bets.race_id.nunique()), int(bets.race_date.nunique())
    all_races, all_days = int(universe.race_id.nunique()), int(universe.race_date.nunique())
    return {"n": n, "races": races, "days": days, "hits": hits, "stake_yen": n*100,
            "return_yen": total, "profit_yen": total-n*100,
            "roi": total/(n*100) if n else None, "hit_rate": hits/n if n else None,
            "mean_p": mean_p, "gap_actual_minus_predicted": hits/n-mean_p if n else None,
            "points_per_100_races": n*100/all_races if all_races else None,
            "race_coverage": races/all_races if all_races else None,
            "day_coverage": days/all_days if all_days else None,
            "max_loss_streak": longest, "max_drawdown_yen": dd,
            "top5_removed_profit_yen": total-float(bets.return_yen.nlargest(5).sum())-n*100,
            "universe_races": all_races, "universe_days": all_days}


def draws(days, b, seed):
    if not len(days):
        return np.empty((b, 0), dtype=np.int64)
    return np.random.default_rng(seed).multinomial(len(days), np.full(len(days), 1/len(days)), size=b)


def ratio_ci(numerator, denominator, alpha):
    undefined = int((denominator <= 0).sum())
    if undefined:
        return {"ci": None, "undefined_replicates": undefined, "alpha": alpha}
    values = numerator/denominator
    return {"ci": np.quantile(values, [alpha/2, 1-alpha/2]).tolist(),
            "undefined_replicates": 0, "alpha": alpha}


def daily_matrix(frame, days, columns):
    grouped = frame.groupby("race_date", sort=True)[columns].sum()
    return grouped.reindex(days, fill_value=0).to_numpy(float)


def policy_results(bets, universe, b, seed, alpha, tickets, cohort):
    days = sorted(universe.race_date.unique())
    weights = draws(days, b, seed)
    policies, annual, daily_records = [], [], []
    for selector, head, threshold in selector_specs():
        for ticket in tickets:
            name = selector + "__" + ticket
            selected = bets.loc[bets.policy.eq(name)]
            result = {"policy": name, "selector": selector, "selector_head": head,
                      "threshold": threshold, "ticket": ticket, "primary": is_primary(cohort, head, ticket),
                      **account(selected, universe)}
            daily = selected.assign(count=1, p_sum=selected.p, gap_sum=selected.hit-selected.p)
            columns = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
            matrix = daily_matrix(daily, days, columns)
            boot = weights @ matrix
            count, hit, _, gap, returns = boot.T
            result["intervals"] = {"roi": ratio_ci(returns, count*100, alpha),
                                   "hit_rate": ratio_ci(hit, count, alpha),
                                   "gap": ratio_ci(gap, count, alpha)}
            result["roi_lower_above_one"] = bool(result["intervals"]["roi"]["ci"] is not None
                                                     and result["intervals"]["roi"]["ci"][0] > 1)
            result["observed_hit_rate_meets_selector_threshold"] = bool(
                head == ticket and result["hit_rate"] is not None and result["hit_rate"] >= threshold)
            policies.append(result)
            daily_records += [{"policy": name, "race_date": str(day), **dict(zip(columns, row.tolist()))}
                              for day, row in zip(days, matrix)]
            for year in sorted(universe.race_date.astype(str).str[:4].unique()):
                year_universe = universe.loc[universe.race_date.astype(str).str.startswith(year)]
                year_bets = selected.loc[selected.race_date.astype(str).str.startswith(year)]
                annual.append({"policy": name, "year": int(year), "primary": is_primary(cohort, head, ticket),
                               **account(year_bets, year_universe)})
    return policies, annual, pd.DataFrame(daily_records)


def band_results(frame, cohort, b, seed, tickets=()):
    days = sorted(frame.race_date.unique())
    weights = draws(days, b, seed)
    rows = []
    for head, edges in BANDS.items():
        for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
            mask = frame[f"p_{head}"].ge(lower) & (frame[f"p_{head}"].le(upper) if i == len(edges)-2
                                                        else frame[f"p_{head}"].lt(upper))
            selected = frame.loc[mask]
            n = len(selected)
            hits = int(selected[f"y_{head}"].sum())
            p_sum = float(selected[f"p_{head}"].sum())
            row = {"cohort": cohort, "head": head, "lower": lower, "upper": upper,
                   "upper_inclusive": i == len(edges)-2, "n": n,
                   "races": int(selected.race_id.nunique()), "days": int(selected.race_date.nunique()),
                   "hits": hits, "mean_p": p_sum/n if n else None, "hit_rate": hits/n if n else None,
                   "gap_actual_minus_predicted": (hits-p_sum)/n if n else None}
            daily = pd.DataFrame({"race_date": selected.race_date, "count": 1,
                                  "hit": selected[f"y_{head}"],
                                  "gap": selected[f"y_{head}"]-selected[f"p_{head}"]})
            boot = weights @ daily_matrix(daily, days, ["count", "hit", "gap"])
            row["gap_interval_nominal95"] = ratio_ci(boot[:, 2], boot[:, 0], .05)
            row["hit_rate_interval_nominal95"] = ratio_ci(boot[:, 1], boot[:, 0], .05)
            row["roi"] = None
            if head in tickets:
                returns = float(selected[f"{head}_return_yen"].sum())
                row.update({"stake_yen": n*100, "return_yen": returns, "profit_yen": returns-n*100,
                            "roi": returns/(n*100) if n else None})
                daily["returns"] = selected[f"{head}_return_yen"]
                return_boot = weights @ daily_matrix(daily, days, ["returns"])
                row["roi_interval_nominal95"] = ratio_ci(return_boot[:, 0], boot[:, 0]*100, .05)
            rows.append(row)
    return rows


def evaluate(frame, b=20000, seed=20261107, alpha=.05/18,
             tickets=("win", "place"), cohort="both_official"):
    validate(frame, tickets)
    frame = frame.copy()
    frame.race_date = frame.race_date.astype(str)
    official = frame.loc[frame.official_pair_eligible.astype(bool)].copy()
    bets = select_bets(frame, tickets, cohort)
    policies, annual, daily = policy_results(bets, frame, b, seed, alpha, tickets, cohort)
    result = {
        "scope": "Exploratory historical diagnostics; not prospective or an adoption decision",
        "bootstrap": {"b": b, "seed": seed, "alpha": alpha,
                      "family": "6 primary cells (3 win_proxy win + 3 place_official place) x ROI/hit_rate/gap = 18",
                      "sampling_unit": "common eligible race days, multinomial counts",
                      "undefined": "any zero denominator replicate makes its interval null"},
        "ordering": ORDER, "ordering_caveat": "race_id ordering within a day is not actual post-time ordering",
        "cohort": cohort, "tickets": list(tickets),
        "return_basis": {"win_proxy": {"win": "saved closing win odds proxy; not a purchase-time quote"},
                         "place_official": {"win": "saved closing win odds proxy", "place": "official place dividend"},
                         "both_official": {"win": "official win payout", "place": "official place dividend"},
                         "calibration_all": {}}[cohort],
        "cohort_filter": "input cohort is already fixed; official_pair_eligible is not used for selection",
        "calibration_cohort": quality(frame), "calibration_official_pair_subset": quality(official),
        "policies": policies, "can_adopt": False, "eligible_for_verdict": False,
        "annual_quality": [{"year": int(year), **quality(part)} for year, part in
                           frame.groupby(frame.race_date.str[:4], sort=True)],
        "band_intervals": "nominal 95%, descriptive and not multiplicity-adjusted",
    }
    bands = band_results(frame, cohort, b, seed, tickets)
    return result, bets, annual, bands, daily


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--cohort", choices=("win_proxy", "place_official", "both_official", "calibration_all"), required=True)
    parser.add_argument("--tickets", default="win,place")
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("bootstrap") != BOOTSTRAP:
        raise ValueError("Bootstrap must match the frozen 20,000 / 20261107 / 18-family specification")
    bindings = protocol["inputs_and_source_sha256"]
    root = Path(__file__).resolve().parents[3]
    bound = {}
    for name, expected in bindings.items():
        path = Path(name) if Path(name).is_absolute() else root/name
        if sha(path) != expected:
            raise ValueError(f"Protocol SHA mismatch: {name}")
        bound[path.resolve()] = expected
    if args.input.resolve() not in bound or Path(__file__).resolve() not in bound:
        raise ValueError("Input and metrics source must both be frozen before scoring")
    if args.out.exists():
        raise FileExistsError("Use a new output directory; prior scoring is immutable")
    frame = pd.read_parquet(args.input)
    tickets = () if args.calibration_only else tuple(args.tickets.split(","))
    if len(set(tickets)) != len(tickets):
        raise ValueError("Duplicate ticket argument")
    results = evaluate(frame, **BOOTSTRAP, tickets=tickets, cohort=args.cohort)
    args.out.mkdir(parents=True)
    report, bets, annual, bands, daily = results
    report["protocol_sha256"] = sha(args.protocol)
    report["input_sha256"] = sha(args.input)
    write_json(args.out/"result.json", report)
    write_json(args.out/"annual.json", annual)
    write_json(args.out/"band.json", bands)
    for name, data in (("policy-bets.parquet", bets), ("policy-days.parquet", daily)):
        with (args.out/name).open("xb") as handle:
            data.to_parquet(handle, index=False)
    write_json(args.out/"output-sha256.json", {p.name: sha(p) for p in sorted(args.out.iterdir())})
    print(json.dumps({"status": "PASS", "n": len(frame), "official_pair_n": int(frame.official_pair_eligible.sum()),
                      "policies": len(report["policies"]), "new_model_fits": 0, "new_calibrator_fits": 0}))


if __name__ == "__main__":
    main()

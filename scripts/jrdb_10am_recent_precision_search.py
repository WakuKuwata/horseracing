"""Walk-forward precision experiments selected on 2019–2023 races."""

import argparse
from collections import defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts import jrdb_10am_precision_confirm as confirm
from scripts import jrdb_10am_precision_search as previous


C, E, O, runner = previous.C, previous.E, previous.O, previous.runner
OUT = previous.OUT.with_name("sk-10am-recent-precision-search-20261127")
DEV, HELD = (2019, 2023), (2024, 2026)
ROUNDS, BLOCK_SIZE = 100, 10
FAMILIES = ("field", "within", "mass", "tail", "older_market")
CORE = ("log_market_probability", "morning_rank")
BLOCKS = {
    "市場と現行の見解差": ("incumbent_log_share_vs_market", "incumbent_log_band_share_vs_market", "field_size", "q_entropy_norm"),
    "過去走力": ("career_starts", "days_since_last", "prev_finish_pct", "jrdb197_s_mean3_idm", "jrdb197_s_max5_idm", "class_change"),
    "JRDB事前指数": previous.BLOCKS["JRDB事前指数"],
    "調教・休養": (*previous.BLOCKS["調教"], "days_since_last"),
    "過去走の位置取り": previous.BLOCKS["過去走の位置取り"],
    "騎手・厩舎": previous.BLOCKS["騎手・厩舎"],
    "条件替わり": previous.BLOCKS["条件替わり"],
    "コース・枠": previous.BLOCKS["コース・枠"],
}
DERIVED = ("morning_rank", "incumbent_log_share_vs_market", "incumbent_log_band_share_vs_market")
FEATURES = tuple(dict.fromkeys([*CORE, *(col for cols in BLOCKS.values() for col in cols)]))
ABLATIONS = {
    "field": {"field_33": ("field", 1 / 3), "field_67": ("field", 2 / 3), "field_100": ("field", 1.0)},
    "within": {"within_50": ("within", .5), "within_100": ("within", 1.), "top_middle_100": ("top_middle", 1.)},
    "mass": {"mass_25": ("mass", .25), "mass_50": ("mass", .5), "mass_100": ("mass", 1.)},
    "tail": {"tail_33": ("tail", 1 / 3), "tail_67": ("tail", 2 / 3), "tail_100": ("tail", 1.0)},
    "older_market": {"market_25": ("field", .25), "market_50": ("field", .5), "market_within_50": ("within", .5)},
}
CAPACITY = {
    "shallow": {"num_leaves": 5, "max_depth": 2, "min_data_in_leaf": 350, "trees": 32},
    "conservative": {"num_leaves": 3, "max_depth": 2, "min_data_in_leaf": 700, "trees": 20},
    "interactions": {"num_leaves": 9, "max_depth": 3, "min_data_in_leaf": 350, "trees": 48},
}
WINDOWS = (None, 6, 4)


def registration(output):
    path = output / "registration.json"
    if not path.exists():
        prior = previous.registration(previous.OUT)
        code = (__file__, previous.__file__, confirm.__file__, O.__file__, runner.__file__, previous.metrics.__file__)
        C.write(path, C.seal({
            "registered_at": datetime.now(UTC).isoformat(), "sources": prior["sources"],
            "previous_registration": E.as_ref(previous.OUT / "registration.json"),
            "code": {Path(p).name: E.as_ref(p) for p in code}, "rounds": ROUNDS, "block_size": BLOCK_SIZE,
            "development": {"years": DEV, "races": 11238}, "confirmation": {"years": HELD, "races": 6249},
            "target": prior["target"], "bootstrap": {**prior["bootstrap"], "samples": 20000},
            "training_first_year": {family: 2007 if family == "older_market" else 2010 for family in FAMILIES},
            "early_warmup_races": 6764, "families": FAMILIES, "blocks": BLOCKS, "ablation": ABLATIONS,
            "capacity": CAPACITY, "window_choices": WINDOWS, "parameters": previous.PARAMETERS,
            "screening": "All variants with strictly negative pooled 2019–2023 NLL difference enter confirmation. No confirmation feedback.",
            "adoption": "Original absolute NLL target and simultaneous upper 95% bound below zero on matched historical confirmation, plus serving parity for live release.",
            "confirmation_limits": "Historical 2024–2026 races used in previous projects; exact historical release of all inputs not proved.",
            "uncertainty": "One-sided simultaneous basic bootstrap across matched race days.",
            "budget": {"max_fits": BLOCK_SIZE * 5, "max_attempts": 75, "max_worker_seconds": 21600},
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(path), "registration_sha")
    for source in (*reg["sources"].values(), *reg["code"].values(), reg["previous_registration"]):
        E.verified(source)
    return reg


def proposal(number, history):
    family = FAMILIES[(number - 1) % len(FAMILIES)]
    visit = (number - 1) // len(FAMILIES)
    blocks = [key for key in BLOCKS if family != "older_market" or key != "市場と現行の見解差"]
    ancestors = [p for p in history if p["recipe"]["family"] == family]
    seen = {p["id"] for p in ancestors}
    leaders = sorted(ancestors, key=lambda p: previous.rank(p["best"], p["id"]))
    options = [(None, "過去走力と市場の情報を照合", keys, "shallow", window)
               for keys in [("市場と現行の見解差", "過去走力") if family != "older_market" else ("JRDB事前指数", "過去走力")]
               for window in (6, None)]
    options.extend((None, "特徴群を単独で検証", (key,), "shallow", None) for key in blocks)
    if visit >= 4 and visit % 4:
        neighbors = []
        for top in leaders[:5]:
            recipe = top["recipe"]
            keys, cap, window = recipe["blocks"], recipe["capacity"], recipe["window"]
            neighbors.extend((top["id"], "直近の上位案に特徴を追加", (*keys, key), cap, window)
                             for key in blocks if key not in keys and len(keys) < 3)
            neighbors.extend((top["id"], "直近の上位案の容量を変更", keys, cap2, window)
                             for cap2 in CAPACITY if cap != cap2)
            neighbors.extend((top["id"], "直近の上位案の学習期間を変更", keys, cap, window2)
                             for window2 in WINDOWS if window2 != window)
        kinds = ("直近の上位案に特徴を追加", "直近の上位案の容量を変更", "直近の上位案の学習期間を変更")
        neighbors.sort(key=lambda x: x[1] != kinds[(visit // 2) % len(kinds)])
        options = neighbors + options
    options.extend((None, "市場との相互作用を検証", keys, capacity, window) for capacity in CAPACITY
                   for window in WINDOWS for keys in combinations(blocks, 2))
    for parent, hypothesis, keys, capacity, window in options:
        recipe = {"family": family, "blocks": sorted(keys), "capacity": capacity, "window": window}
        identity = C.digest(recipe)
        if identity not in seen:
            return {"round": number, "id": identity, "recipe": recipe, "parent": parent, "hypothesis": hypothesis}
    raise RuntimeError("Hypothesis space exhausted")


def area(reg, last):
    filters = [("year", "<=", last)]
    sources = reg["sources"]
    features = pd.read_parquet(sources["features"]["path"], filters=filters,
                               columns=[*previous.BASE.META, *(x for x in FEATURES if x not in DERIVED)])
    labels = pd.read_parquet(sources["labels"]["path"], columns=previous.META, filters=filters)
    fixed = pd.read_parquet(sources["incumbent"]["path"], columns=[*previous.META, "current"], filters=filters)
    has_base = features.year.ge(2010)
    pd.testing.assert_frame_equal(features[previous.BASE.META], labels[previous.BASE.META], check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(labels.loc[has_base].reset_index(drop=True), fixed[previous.META], check_dtype=False, check_exact=True)
    assert not features.duplicated(["race_id", "horse_id"]).any() and features.loc[~has_base].race_id.nunique() == reg["early_warmup_races"]
    assert fixed.current.between(0, 1, inclusive="right").all()
    features["won"] = labels.won.astype(bool)
    features["current"] = np.nan
    features.loc[has_base, "current"] = fixed.current.to_numpy()
    race = features.groupby("race_id", sort=False)
    features["morning_rank"] = race.odds.rank(method="min")
    features["band"] = np.searchsorted([3, 9], features.morning_rank, side="left")
    features["market"] = np.exp(features.log_market_probability)
    features["incumbent_log_share_vs_market"] = np.log(features.current / race.current.transform("sum")) - features.log_market_probability
    by_band = features.groupby(["race_id", "band"], sort=False)
    features["incumbent_log_band_share_vs_market"] = np.log(features.current / by_band.current.transform("sum")) - np.log(features.market / by_band.market.transform("sum"))
    return features


def band_panel(frame):
    group_keys = ["race_id", "band"]
    cols = ["year", "race_date"]
    aggregations = {name: "mean" for name in FEATURES}
    aggregates = frame.loc[frame.year.ge(2010)].groupby(group_keys, sort=True)
    grouped = aggregates.agg({**aggregations, **dict.fromkeys(cols, "first"), "won": "sum", "current": "sum", "market": "sum"}).reset_index()
    grouped["log_market_probability"] = np.log(grouped.market)
    grouped["morning_rank"] = grouped.band + 1
    grouped["incumbent_log_share_vs_market"] = np.log(grouped.current / grouped.groupby("race_id").current.transform("sum")) - grouped.log_market_probability
    return grouped


class Panel:
    def __init__(self, frame, reg):
        self.reg = reg
        self.rows = frame
        self.bands = band_panel(frame)
        self.matrix = {"horse": frame[list(FEATURES)].to_numpy(float), "band": self.bands[list(FEATURES)].to_numpy(float)}
        self.years = {"horse": frame.year.to_numpy(), "band": self.bands.year.to_numpy()}
        assert all(not (np.diff(years) < 0).any() for years in self.years.values())
        win = frame.loc[frame.won].set_index("race_id").band
        assert win.index.is_unique and len(win) == frame.race_id.nunique()
        winning_band = frame.band.eq(frame.race_id.map(win))
        valid = winning_band & winning_band.groupby(frame.race_id, sort=False).transform("sum").ge(2)
        self.eligible = {"within": valid.to_numpy(), "tail": (valid & frame.band.eq(2)).to_numpy(),
                         "mass": self.bands.groupby("race_id", sort=False).band.transform("size").ge(2).to_numpy()}

    @lru_cache(maxsize=100)
    def fold(self, year, family, window):
        unit = "band" if family == "mass" else "horse"
        frame = self.bands if unit == "band" else self.rows
        start = self.reg["training_first_year"][family]
        if window is not None:
            start = max(start, year - window)
        yy = self.years[unit]
        cut = int(np.searchsorted(yy, year))
        train = np.arange(np.searchsorted(yy, start), cut)
        if family in self.eligible:
            train = train[self.eligible[family][train]]
        held = slice(cut, int(np.searchsorted(yy, year + 1)))
        x = frame.iloc[train]
        sizes = O.sizes_from_ids(x.race_id)
        offset = x.log_market_probability if family == "older_market" else np.log(x.current)
        assert x.year.max() == year - 1 and x.race_date.max() < frame.race_date.iloc[held].min()
        return unit, train, held, sizes, offset.to_numpy(), x.won.to_numpy(float), x.race_date.min(), x.race_date.max()


def protect_mass(target, raw, family, shape, strength):
    race = target.race_id.factorize(sort=False)[0]
    band = race * 3 + target.band.to_numpy()
    race_count, band_count = int(race[-1]) + 1, (int(race[-1]) + 1) * 3
    p = target.current.to_numpy()
    base = target.log_market_probability.to_numpy() if family == "older_market" else np.log(p)
    raw_stable = base + strength * raw
    if family == "older_market":
        raw_stable = np.log(p) + strength * (base + raw - np.log(p))
    score = np.exp(raw_stable)
    group, count = (race, race_count) if shape == "field" else (band, band_count)
    mass = previous.groups(group, p, count)
    proposed = mass * score / previous.groups(group, score, count)
    if shape in ("tail", "top_middle"):
        proposed = np.where(target.band.eq(2) if shape == "tail" else target.band.ne(2), proposed, p)
    return proposed


def band_mass(target, groups, raw, strength):
    race = groups.race_id.factorize(sort=False)[0]
    count = int(race[-1]) + 1
    p = groups.current.to_numpy()
    score = p * np.exp(raw * strength)
    ratio = score / p * previous.groups(race, p, count) / previous.groups(race, score, count)
    multiplier = pd.Series(ratio, index=pd.MultiIndex.from_frame(groups[["race_id", "band"]]))
    return target.current.to_numpy() * multiplier.reindex(pd.MultiIndex.from_frame(target[["race_id", "band"]])).to_numpy()


def finish_probability(target, proposed, shape):
    assert np.isfinite(proposed).all() and (proposed > 0).all()
    out_of_range = target.race_id.isin(target.loc[proposed > 1, "race_id"])
    adjusted = proposed.copy()
    adjusted[out_of_range] = target.loc[out_of_range, "current"]
    keys = [target.race_id, target.band] if shape in ("within", "tail", "top_middle") else target.race_id
    after = pd.Series(adjusted, index=target.index).groupby(keys, sort=False).sum()
    np.testing.assert_allclose(after, target.current.groupby(keys, sort=False).sum(), rtol=0, atol=1e-12)
    if shape in ("tail", "top_middle"):
        unchanged = target.band.ne(2) if shape == "tail" else target.band.eq(2)
        np.testing.assert_array_equal(adjusted[unchanged], target.loc[unchanged, "current"])
    return adjusted


def fit_year(panel, year, trial, output, projections):
    recipe = trial["recipe"]
    family = recipe["family"]
    unit, train, held, sizes, offset, y, first, last = panel.fold(year, family, recipe["window"])
    names = list(dict.fromkeys([*CORE, *(name for key in recipe["blocks"] for name in BLOCKS[key])]))
    cols = [FEATURES.index(name) for name in names]
    objective = O.conditional_objective(sizes, y)
    checked = False

    def loss(scores, dataset):
        nonlocal checked
        if not checked:
            np.testing.assert_array_equal(scores, offset)
            checked = True
        return objective(scores, dataset)

    x = panel.matrix[unit]
    data = lgb.Dataset(x[np.ix_(train, cols)], label=y, init_score=offset, feature_name=names)
    params = CAPACITY[recipe["capacity"]].copy()
    iterations = params.pop("trees")
    model = lgb.train({**previous.PARAMETERS, **params, "objective": loss}, data, num_boost_round=iterations)
    assert checked and model.current_iteration() == iterations
    output.mkdir()
    model_path = output / "model.txt"
    model.save_model(str(model_path))
    raw = model.predict(x[held][:, cols], raw_score=True, num_threads=1)
    np.testing.assert_array_equal(raw, lgb.Booster(model_file=str(model_path)).predict(x[held][:, cols], raw_score=True, num_threads=1))
    target = panel.rows.loc[panel.rows.year.eq(year)] if unit == "band" else panel.rows.iloc[held]
    probabilities = {}
    for key in projections:
        shape, strength = ABLATIONS[family][key]
        prediction = band_mass(target, panel.bands.iloc[held], raw, strength) if unit == "band" else protect_mass(target, raw, family, shape, strength)
        probabilities[key] = finish_probability(target, prediction, shape)
    frame = target[[*previous.META, "current"]].assign(**probabilities)
    frame.to_parquet(output / "forecast.parquet", index=False)
    w = previous.prior.review.winner_nll
    return {"year": year, "train_first": first, "train_last": last, "test_first": frame.race_date.min(),
            "training_groups": len(sizes), "races": int(frame.won.sum()), "current_nll": w(frame, "current"),
            "candidate_nll": {key: w(frame, key) for key in probabilities}, "proposal": trial["id"]}


def run_folds(panel, trial, years, root, reg, projections):
    jobs = [runner.Job(trial["id"], year=year, seed=1) for year in years]

    def fit(job, path):
        return fit_year(panel, job.year, trial, path, projections)

    outcome = runner.run_jobs(jobs, trainer=fit, output=root, identity=reg["registration_sha"],
                              budget=runner.ResourceBudget(**reg["budget"]))
    if outcome["status"] != "COMPLETE":
        raise RuntimeError(f"round {trial['round']}: {outcome['reason']} ({outcome['completed']}/{len(jobs)})")
    records, refs = [], []
    for item in outcome["outputs"]:
        path = root / item["output"]
        record = C.read(path.with_name("result.json"))
        assert runner.identity_sha(record) == item["result_sha"] and record["proposal"] == trial["id"]
        assert int(record["train_last"][:4]) == record["year"] - 1 and record["train_last"] < record["test_first"]
        records.append(record)
        refs.append(E.as_ref(path / "forecast.parquet"))
    return records, refs


def round_result(output, reg, panel, number, history):
    trial = proposal(number, history)
    folder = output / "rounds" / f"{number:03d}"
    context = {**trial, "registration_sha": reg["registration_sha"],
               "previous_rounds": C.digest([r["result_sha"] for r in history])}
    C.write(folder / "proposal.json", C.seal(context, "proposal_sha"), immutable=True)
    path = folder / "result.json"
    if path.exists():
        existing = C.sealed(C.read(path), "result_sha")
        assert all(existing[key] == val for key, val in context.items())
        return existing
    block = (number - 1) // BLOCK_SIZE + 1
    fits, refs = run_folds(panel, trial, range(DEV[0], DEV[1] + 1), output / "jobs" / f"dev-{block:02d}", reg,
                          ABLATIONS[trial["recipe"]["family"]])
    variants = previous.summarize_records(fits)
    assert all(v["races"] == reg["development"]["races"] for v in variants)
    best = min(variants, key=lambda v: previous.rank(v, trial["id"]))
    body = C.seal({**context, "annual_fits": fits, "forecasts": refs, "variants": variants, "best": best}, "result_sha")
    C.write(path, body, immutable=True)
    print(f"{number:03d}/{ROUNDS} {trial['recipe']} {best['projection']} ΔNLL {best['delta_nll']:+.6f}", flush=True)
    return body


def confirmation(output, reg, history):
    candidates = [{"round": r["round"], "id": r["id"], "recipe": r["recipe"], "projection": v["projection"], "development": v}
                  for r in history for v in r["variants"] if v["delta_nll"] < 0]
    freeze = C.seal({"registration_sha": reg["registration_sha"], "candidates": candidates,
                     "development_receipts": [r["result_sha"] for r in history]}, "finalists_sha")
    C.write(output / "finalists.json", freeze, immutable=True)
    if not candidates:
        return freeze, [], 0
    print(f"Confirmation: {len(candidates)} improving development variants", flush=True)
    panel = Panel(area(reg, HELD[-1]), reg)
    expected = panel.rows.loc[panel.rows.year.between(*HELD), [*previous.META, "current"]].reset_index(drop=True)
    grouped = defaultdict(list)
    for candidate in candidates:
        grouped[candidate["round"]].append(candidate)
    results, daily = [], []
    for block, trials in enumerate(grouped.values()):
        fits, refs = run_folds(panel, trials[0], range(HELD[0], HELD[1] + 1), output / "jobs" / f"confirm-{block // BLOCK_SIZE:02d}",
                              reg, [t["projection"] for t in trials])
        frame = pd.concat([pd.read_parquet(E.verified(ref)) for ref in refs], ignore_index=True)
        pd.testing.assert_frame_equal(frame[expected.columns], expected, check_exact=True)
        assert frame.won.sum() == reg["confirmation"]["races"]
        current = previous.prior.review.race_normalized_probability(frame, "current")[frame.won]
        for candidate in trials:
            name = candidate["projection"]
            p = previous.prior.review.race_normalized_probability(frame, name)[frame.won]
            gaps = frame.loc[frame.won, ["race_date"]].assign(gap=np.log(current / p))
            daily.append(gaps.groupby("race_date").gap.agg(["sum", "size"]))
            results.append({**candidate, "confirmation": previous.report_quality(frame, name, {**reg["bootstrap"], "samples": 5000}),
                            "annual_fits": fits, "forecasts": refs})
    panel.fold.cache_clear()
    for result, upper in zip(results, confirm.simultaneous_upper(results, daily, reg["bootstrap"]), strict=True):
        result["upper_95_simultaneous_nll"] = float(upper)
        result["passes"] = bool(previous.prior.review.reaches_target(result["confirmation"]["delta_nll"], upper, reg["target"]))
    return freeze, results, len(grouped) * (HELD[-1] - HELD[0] + 1)


def run(output, reg):
    panel = Panel(area(reg, DEV[-1]), reg)
    history = []
    for number in range(1, ROUNDS + 1):
        history.append(round_result(output, reg, panel, number, history))
    panel.fold.cache_clear()
    del panel
    assert len({r["id"] for r in history}) == ROUNDS
    freeze, results, final_fits = confirmation(output, reg, history)
    best_dev = min(history, key=lambda r: previous.rank(r["best"], r["id"]))
    return {"state": "COMPLETED", "registration_sha": reg["registration_sha"], "finalists_sha": freeze["finalists_sha"],
            "rounds": len(history), "development_fits": sum(len(r["annual_fits"]) for r in history), "confirmation_fits": final_fits,
            "development_variants": sum(len(r["variants"]) for r in history), "best_development": best_dev,
            "confirmation_variants": len(results), "confirmed": results,
            "eligible": [{k: r[k] for k in ("round", "id", "projection", "recipe")} for r in results if r["passes"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output = parser.parse_args().output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with C.lock(output / ".loop.lock"):
        reg = registration(output)
        report = output / "report.json"
        if report.exists():
            saved = C.sealed(C.read(report), "report_sha")
            assert saved["registration_sha"] == reg["registration_sha"]
        else:
            C.write(report, C.seal(run(output, reg), "report_sha"), immutable=True)
    print(report, flush=True)


if __name__ == "__main__":
    main()

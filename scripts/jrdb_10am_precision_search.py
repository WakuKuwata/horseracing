"""Restartable year-forward search for more accurate morning win probabilities."""

import argparse
from datetime import UTC, datetime
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from horseracing_eval import metrics
from scripts import jrdb_adaptive_experiment_loop as prior


C, E, O, runner = prior.C, prior.E, prior.O, prior.runner
BASE = prior.residual.base
OUT = prior.review.ART / "sk-10am-precision-search-20261127"
META = [*BASE.META, "won"]
DEV = (2010, 2023)
CONFIRM = (2024, 2026)
FIRST_TRAIN_YEAR = 2007
ROUNDS, BLOCK_SIZE = 100, 10
BLOCKS = {
    "市場環境": ("q_entropy_norm", "fav_odds", "q_share_of_fav", "field_size"),
    "JRDB事前指数": ("jrdb197_k_idm_rank_frac", "jrdb197_k_sogo_rank_frac", "jrdb197_k_log_odds_over_kijun"),
    "過去走力": ("jrdb197_s_mean3_idm", "jrdb197_s_max5_idm", "prev_finish_pct", "prev_beat_market"),
    "条件替わり": ("career_starts", "days_since_last", "class_change", "dist_change", "age", "distance"),
    "調教": ("jrdb179_workout_index", "jrdb179_finish_index", "jrdb190_r_workout_peer_percentile", "jrdb179_stable_days"),
    "騎手・厩舎": ("jockey_excess_365", "trainer_excess_365", "jockey_change", "jockey_weight"),
    "過去走の位置取り": ("jrdb181_p_mean3_early_position_frac", "jrdb181_p_mean3_last3f_rank_frac", "jrdb181_p_mean3_position_gain_frac"),
    "コース・枠": ("frame", "jrdb197_k_distance_aptitude", "jrdb197_k_pred_ten_index", "jrdb197_k_pred_agari_index"),
}
CORE = ("log_market_probability", "morning_rank")
FEATURES = (*CORE, *(column for block in BLOCKS.values() for column in block))
OBJECTIVES = ("field", "within", "longshot")
PROJECTIONS = {
    "field": (("field", .5), ("within", .5), ("mass", .5)),
    "within": (("within", .25), ("within", .5), ("within", 1.0)),
    "longshot": (("longshot", .25), ("longshot", .5), ("longshot", 1.0)),
}
CAPACITY = {
    "small": {"num_leaves": 5, "max_depth": 2, "min_data_in_leaf": 350, "trees": 24},
    "medium": {"num_leaves": 7, "max_depth": 3, "min_data_in_leaf": 240, "trees": 36},
    "large": {"num_leaves": 11, "max_depth": 4, "min_data_in_leaf": 180, "trees": 48},
}
WINDOWS = (None, 8, 5)
PARAMETERS = prior.residual.PARAMETERS


def registration(output):
    path = output / "registration.json"
    if not path.exists():
        full = C.sealed(C.read(BASE.INPUTS), "inputs_sha")
        comparison = C.sealed(C.read(prior.residual.INPUTS), "inputs_sha")
        sources = {"features": full["features"], "labels": full["labels"], "incumbent": comparison["paired"],
                   "feature_receipt": E.as_ref(BASE.INPUTS), "incumbent_receipt": E.as_ref(prior.residual.INPUTS)}
        code = (Path(__file__), Path(prior.__file__), Path(O.__file__), Path(runner.__file__), Path(metrics.__file__))
        C.write(path, C.seal({
            "registered_at": datetime.now(UTC).isoformat(), "sources": sources,
            "code": {p.name: E.as_ref(p) for p in code}, "rounds": ROUNDS, "block_size": BLOCK_SIZE,
            "dev": {"years": DEV, "races": 31356}, "confirm": {"years": CONFIRM, "races": 6249},
            "first_train_year": FIRST_TRAIN_YEAR, "warmup_races": 6764, "target": prior.review.TARGET,
            "bootstrap": prior.review.BOOTSTRAP, "objectives": OBJECTIVES, "projections": PROJECTIONS,
            "blocks": BLOCKS, "window_choices": WINDOWS, "capacity": CAPACITY, "parameters": PARAMETERS,
            "proposal": "Cycle objectives. Interleave new starting blocks and local changes to development leaders. Select via development NLL only.",
            "confirmation": "Run once after all development rounds for the single frozen champion. Previously used retrospective cohort.",
            "source_limits": "Archived JRDB morning odds and JRDB/JRA feature and outcome panel. Exact original feature release not proven for all years.",
            "precision_only": True,
            "budget": {"max_fits": BLOCK_SIZE * (DEV[1] - DEV[0] + 1), "max_attempts": 164,
                       "max_worker_seconds": 21600},
        }, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(path), "registration_sha")
    for ref in (*reg["sources"].values(), *reg["code"].values()):
        E.verified(ref)
    return reg


def propose(number, history):
    objective = OBJECTIVES[(number - 1) % len(OBJECTIVES)]
    visit = (number - 1) // len(OBJECTIVES)
    family = [item for item in history if item["recipe"]["objective"] == objective]
    tried = {item["id"] for item in family}
    leaders = sorted(family, key=lambda item: rank(item["best"], item["id"]))
    anchors = [(key,) for key in BLOCKS]
    configs = [(blocks, "small", None, None, "特徴群単独の効果") for blocks in anchors]
    if visit >= len(anchors) and visit % 4:
        neighbors = []
        for parent in leaders[:6]:
            recipe = parent["recipe"]
            blocks, capacity, window = recipe["blocks"], recipe["capacity"], recipe["window"]
            for key in BLOCKS:
                if key not in blocks and len(blocks) < 3:
                    neighbors.append((tuple(sorted([*blocks, key])), capacity, window, parent["id"], "上位案に特徴群を追加"))
            neighbors.extend((blocks, option, window, parent["id"], "上位案の木の容量を変更")
                             for option in CAPACITY if option != capacity)
            neighbors.extend((blocks, capacity, option, parent["id"], "上位案の学習年数を変更")
                             for option in WINDOWS if option != window)
            if len(blocks) > 1:
                neighbors.extend((tuple(x for x in blocks if x != key), capacity, window, parent["id"], "上位案から特徴群を除く")
                                 for key in blocks)
        # Try different kinds of changes before exhausting any one direction.
        purposes = ("上位案に特徴群を追加", "上位案の木の容量を変更", "上位案の学習年数を変更", "上位案から特徴群を除く")
        neighbors.sort(key=lambda item: purposes[(visit - len(anchors)) % len(purposes)] != item[-1])
        configs.extend(neighbors)
    configs.extend((tuple(sorted(blocks)), cap, window, None, "未検証の組み合わせを比較")
                   for cap in CAPACITY for window in WINDOWS
                   for size in (2, 1, 3) for blocks in combinations(BLOCKS, size))
    for blocks, capacity, window, parent, hypothesis in configs:
        recipe = {"objective": objective, "blocks": list(blocks), "capacity": capacity, "window": window}
        identity = C.digest(recipe)
        if identity not in tried:
            return {"round": number, "id": identity, "recipe": recipe, "parent": parent, "hypothesis": hypothesis}
    raise ValueError("Registered hypothesis space exhausted")


def rank(score, identity):
    return score["delta_nll"], -score["better_years"], identity, score["projection"]


def read_panel(reg, last):
    sources = reg["sources"]
    filters = [("year", "<=", last)]
    cols = list(dict.fromkeys([*BASE.META, *(x for x in FEATURES if x != "morning_rank")]))
    features = pd.read_parquet(sources["features"]["path"], columns=cols, filters=filters)
    labels = pd.read_parquet(sources["labels"]["path"], columns=META, filters=filters)
    fixed = pd.read_parquet(sources["incumbent"]["path"], columns=[*META, "current"], filters=filters)
    pd.testing.assert_frame_equal(features[BASE.META], labels[BASE.META], check_exact=True, check_dtype=False)
    late = features.year.ge(DEV[0])
    pd.testing.assert_frame_equal(labels.loc[late, META].reset_index(drop=True), fixed[META], check_exact=True, check_dtype=False)
    assert not features.duplicated(["race_id", "horse_id"]).any()
    assert features.loc[~late, "race_id"].nunique() == reg["warmup_races"]
    expected = reg["dev"]["races"] + (reg["confirm"]["races"] if last == CONFIRM[-1] else 0)
    assert fixed.race_id.nunique() == expected and fixed.current.between(0, 1, inclusive="right").all()
    features["won"] = labels.won.astype(bool)
    features["current"] = np.nan
    features.loc[late, "current"] = fixed.current.to_numpy()
    features["morning_rank"] = features.groupby("race_id", sort=False).odds.rank(method="min")
    features["band"] = np.searchsorted([3, 9], features.morning_rank, side="left")
    return features


class Panel:
    def __init__(self, frame):
        self.frame = frame
        self.matrix = frame[list(FEATURES)].to_numpy(dtype=float)
        self.labels = frame.won.to_numpy(dtype=float)
        self.market = frame.log_market_probability.to_numpy(dtype=float)
        self.contiguous = frame.race_id.factorize(sort=False)[0]
        year = frame.year.to_numpy()
        self.year_start = {y: int(np.searchsorted(year, y)) for y in range(FIRST_TRAIN_YEAR, int(year.max()) + 2)}
        assert not (np.diff(year) < 0).any()
        winners = frame.loc[frame.won].set_index("race_id", verify_integrity=True).band
        assert len(winners) == frame.race_id.nunique()
        winning_band = frame.race_id.map(winners)
        within = frame.band.eq(winning_band)
        count = within.groupby(frame.race_id, sort=False).transform("sum")
        self.eligible = {"within": (within & count.ge(2)).to_numpy(),
                         "longshot": (within & count.ge(2) & frame.band.eq(2)).to_numpy()}

    @lru_cache(maxsize=120)
    def fold(self, year, window, objective):
        first = FIRST_TRAIN_YEAR if window is None else max(FIRST_TRAIN_YEAR, year - window)
        start, cut, end = (self.year_start[y] for y in (first, year, year + 1))
        train = np.arange(start, cut)
        if objective != "field":
            train = train[self.eligible[objective][train]]
        held = slice(cut, end)
        train_counts = O.sizes_from_ids(self.contiguous[train])
        assert self.frame.race_date.iloc[train[-1]] < self.frame.race_date.iloc[cut]
        return train, held, train_counts


def groups(index, weights, size):
    return np.bincount(index, weights=weights, minlength=size)[index]


def project(test, market, raw, shape, fraction):
    race = test.race_id.factorize(sort=False)[0]
    band = race * 3 + test.band.to_numpy()
    field_size, band_size = int(race[-1]) + 1, (int(race[-1]) + 1) * 3
    current = test.current.to_numpy()
    mass = groups(race, current, field_size)
    band_mass = groups(band, current, band_size)
    posterior = np.exp(market + raw)
    if shape == "field":
        target = mass * posterior / groups(race, posterior, field_size)
    elif shape == "mass":
        probability = posterior / groups(race, posterior, field_size)
        target = current / band_mass * groups(band, probability, band_size) * mass
    else:
        target = band_mass * posterior / groups(band, posterior, band_size)
        if shape == "longshot":
            target = np.where(test.band.eq(2), target, current)
    result = current + fraction * (target - current)
    bad = (result <= 0) | (result > 1) | ~np.isfinite(result)
    if bad.any():
        result = np.where(np.isin(race, race[bad]), current, result)
    np.testing.assert_allclose(groups(race, result, field_size), mass, rtol=0, atol=1e-12)
    if shape in {"within", "longshot"}:
        np.testing.assert_allclose(groups(band, result, band_size), band_mass, rtol=0, atol=1e-12)
    return result


def project_key(shape, fraction):
    return f"{shape}_{int(fraction * 100)}"


def fit_year(panel, year, proposal, output, selected=None):
    recipe = proposal["recipe"]
    objective = recipe["objective"]
    train, held, sizes = panel.fold(year, recipe["window"], objective)
    target = panel.frame.iloc[held]
    names = [*CORE, *(name for block in recipe["blocks"] for name in BLOCKS[block])]
    cols = [FEATURES.index(name) for name in names]
    labels, offset = panel.labels[train], panel.market[train]
    loss = O.conditional_objective(sizes, labels)
    checked = False

    def market_offset_loss(scores, data):
        nonlocal checked
        if not checked:
            np.testing.assert_array_equal(scores, offset)
            checked = True
        return loss(scores, data)

    data = lgb.Dataset(panel.matrix[np.ix_(train, cols)], label=labels, init_score=offset, feature_name=names)
    settings = CAPACITY[recipe["capacity"]].copy()
    trees = settings.pop("trees")
    model = lgb.train({**PARAMETERS, **settings, "objective": market_offset_loss}, data, num_boost_round=trees)
    assert checked and model.current_iteration() == trees
    x = panel.matrix[held][:, cols]
    raw = model.predict(x, raw_score=True, num_threads=1)
    output.mkdir()
    path = output / "model.txt"
    model.save_model(str(path))
    np.testing.assert_array_equal(raw, lgb.Booster(model_file=str(path)).predict(x, raw_score=True, num_threads=1))
    pairs = PROJECTIONS[objective]
    scores = {project_key(*pair): project(target, panel.market[held], raw, *pair)
              for pair in pairs if selected is None or project_key(*pair) == selected}
    frame = target[[*META, "current"]].assign(**scores)
    frame.to_parquet(output / "forecast.parquet", index=False)
    current = prior.review.winner_nll(frame, "current")
    return {"year": year, "train_first": panel.frame.iloc[train[0]].race_date,
            "train_last": panel.frame.iloc[train[-1]].race_date, "test_first": target.race_date.iloc[0],
            "training_races": len(sizes), "races": int(frame.won.sum()), "current_nll": current,
            "candidate_nll": {key: prior.review.winner_nll(frame, key) for key in scores}, "proposal": proposal["id"]}


def run_folds(panel, proposal, years, folder, reg, *, selected=None):
    jobs = [runner.Job(proposal["id"], year=year, seed=1) for year in years]

    def fit(job, destination):
        return fit_year(panel, job.year, proposal, destination, selected)

    limits = reg["budget"] if selected is None else {**reg["budget"], "max_fits": len(jobs)}
    outcome = runner.run_jobs(jobs, trainer=fit, output=folder, identity=reg["registration_sha"],
                              budget=runner.ResourceBudget(**limits))
    if outcome["status"] != "COMPLETE":
        raise RuntimeError(f"Round {proposal['round']}: {outcome['reason']}; {outcome['completed']} fits ready")
    records, refs = [], []
    for item in outcome["outputs"]:
        path = folder / item["output"]
        record = C.read(path.with_name("result.json"))
        assert runner.identity_sha(record) == item["result_sha"]
        assert record["proposal"] == proposal["id"] and record["train_last"] < record["test_first"]
        records.append(record)
        refs.append(E.as_ref(path / "forecast.parquet"))
    return records, refs


def summarize_records(records):
    keys = records[0]["candidate_nll"].keys()
    counts = [r["races"] for r in records]
    current = [r["current_nll"] for r in records]
    results = []
    for key in keys:
        values = [r["candidate_nll"][key] for r in records]
        yearly = {str(r["year"]): value - r["current_nll"] for r, value in zip(records, values, strict=True)}
        results.append({"projection": key, "races": sum(counts), "current_nll": float(np.average(current, weights=counts)),
                        "candidate_nll": float(np.average(values, weights=counts)),
                        "delta_nll": float(np.average(list(yearly.values()), weights=counts)),
                        "year_delta_nll": yearly, "better_years": sum(x < 0 for x in yearly.values())})
    return results


def quality(frame, name):
    p, won = frame[name].to_numpy(), frame.won.to_numpy()
    return {"nll": prior.review.winner_nll(frame, name), "logloss": metrics.log_loss_label(p, won),
            "brier": metrics.brier_label(p, won), "ece": metrics.ece_equal_mass(p, won)["ece"]}


def report_quality(frame, candidate, bootstrap):
    assert not frame.duplicated(["race_id", "horse_id"]).any()
    current, selected = (prior.review.race_normalized_probability(frame, name) for name in ("current", candidate))
    days = frame.loc[frame.won, ["race_date"]].assign(gap=np.log(current[frame.won] / selected[frame.won]))
    daily = days.groupby("race_date").gap.agg(["sum", "size"])
    margins, counts = daily["sum"].to_numpy(), daily["size"].to_numpy()
    rng = np.random.default_rng(bootstrap["seed"])
    q = (1 - bootstrap["interval"]) / 2
    resamples = []
    for first in range(0, bootstrap["samples"], 250):
        idx = rng.integers(len(daily), size=(min(250, bootstrap["samples"] - first), len(daily)))
        resamples.append(margins[idx].sum(axis=1) / counts[idx].sum(axis=1))

    def block(rows):
        return {"races": int(rows.won.sum()), "current": quality(rows, "current"), "candidate": quality(rows, candidate)}

    return {**block(frame), "delta_nll": float(margins.sum() / counts.sum()),
            "nll_day_bootstrap": np.quantile(np.concatenate(resamples), [q, 1 - q]).tolist(),
            "by_year": {str(y): block(rows) for y, rows in frame.groupby("year", sort=True)}}


def sealed_round(output, reg, panel, number, history):
    proposal = propose(number, history)
    folder = output / "rounds" / f"{number:03d}"
    context = {"registration_sha": reg["registration_sha"], **proposal,
               "prior_development_sha": C.digest([{k: r[k] for k in ("id", "best")} for r in history])}
    C.write(folder / "proposal.json", C.seal(context, "proposal_sha"), immutable=True)
    receipt = folder / "result.json"
    if receipt.exists():
        saved = C.sealed(C.read(receipt), "result_sha")
        assert all(saved[k] == v for k, v in context.items())
        return saved
    block = (number - 1) // BLOCK_SIZE + 1
    records, refs = run_folds(panel, proposal, range(DEV[0], DEV[1] + 1), output / "jobs" / f"block-{block:02d}", reg)
    results = summarize_records(records)
    assert all(item["races"] == reg["dev"]["races"] for item in results)
    best = min(results, key=lambda item: rank(item, proposal["id"]))
    body = C.seal({**context, "best": best, "variants": results, "forecasts": refs, "annual_fits": records}, "result_sha")
    C.write(receipt, body, immutable=True)
    print(f"{number:03d}/{ROUNDS} {proposal['recipe']} {best['projection']} ΔNLL {best['delta_nll']:+.6f}", flush=True)
    return body


def run(output, reg):
    panel = Panel(read_panel(reg, DEV[-1]))
    history = []
    for number in range(1, ROUNDS + 1):
        history.append(sealed_round(output, reg, panel, number, history))
    assert len({r["id"] for r in history}) == ROUNDS
    champion = min(history, key=lambda r: rank(r["best"], r["id"]))
    projection = champion["best"]["projection"]
    frozen = {"registration_sha": reg["registration_sha"], "rounds": len(history), "id": champion["id"],
              "recipe": champion["recipe"], "projection": projection, "selected_round": champion["round"],
              "development_receipts": [r["result_sha"] for r in history]}
    C.write(output / "finalist.json", C.seal(frozen, "finalist_sha"), immutable=True)
    panel.fold.cache_clear()
    del panel
    confirmation_panel = Panel(read_panel(reg, CONFIRM[-1]))
    annual, refs = run_folds(confirmation_panel, champion, range(CONFIRM[0], CONFIRM[1] + 1),
                            output / "jobs" / "confirmation", reg, selected=projection)
    confirmation_panel.fold.cache_clear()

    def forecasts(refs_to_read):
        return pd.concat([pd.read_parquet(E.verified(ref), columns=[*META, "current", projection])
                          for ref in refs_to_read], ignore_index=True)

    dev, confirm = forecasts(champion["forecasts"]), forecasts(refs)
    assert dev.won.sum() == reg["dev"]["races"] and confirm.won.sum() == reg["confirm"]["races"]
    development = report_quality(dev, projection, reg["bootstrap"])
    final = report_quality(confirm, projection, reg["bootstrap"])
    complete = report_quality(pd.concat([dev, confirm], ignore_index=True), projection, reg["bootstrap"])
    np.testing.assert_allclose(development["delta_nll"], champion["best"]["delta_nll"], rtol=0, atol=1e-12)
    target = bool(prior.review.reaches_target(final["delta_nll"], final["nll_day_bootstrap"][1], reg["target"]))
    return {**frozen, "state": "COMPLETED", "stop_reason": "REGISTERED_100_ROUNDS_COMPLETED", "native_annual_fits":
            sum(len(r["annual_fits"]) for r in history) + len(annual), "development_variants_scored":
            sum(len(r["variants"]) for r in history), "target_met": target, "independent_holdout": False,
            "development": development, "confirmation": final, "pooled": complete, "confirmation_fits": annual,
            "confirmation_forecasts": refs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output = parser.parse_args().output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with C.lock(output / ".loop.lock"):
        report = output / "report.json"
        reg = registration(output)
        if report.exists():
            saved = C.sealed(C.read(report), "report_sha")
            assert saved["registration_sha"] == reg["registration_sha"] and saved["rounds"] == ROUNDS
        else:
            C.write(report, C.seal(run(output, reg), "report_sha"), immutable=True)
    print(report, flush=True)


if __name__ == "__main__":
    main()

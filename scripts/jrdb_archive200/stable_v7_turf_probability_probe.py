"""Research-only v7 turf correction using lagged JRDB outcome residuals."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_probability_ensemble_search as scoring
from . import stable_v7_roi as roi

ROOT = roi.common.ROOT / "artifacts/jrdb-morning-dataset"
FORECAST = ROOT / "stable-v7-roi-forecasts-20261202-v1"
PRICE = ROOT / "stable-v7-roi-prices-20261202-v1"
LONG = ROOT / "long-2007-20261108-v1"
MORNING = ROOT / "20261121-20261130-history-v1"
KEYS = roi.KEYS
PROB = list(roi.serving.PROBABILITIES)
DAYS_LAG = 8
CARD = ["track_code", "jockey_id", "trainer_id", "venue_code", "distance", "sire_line"]
PERIODS = ("2023", "2024", "2025", "2026", "morning")
METRICS = scoring.OBJECTIVES
GROUPS = {
    "horse": ("horse_id",),
    "horse_distance": ("horse_id", "distance_band"),
    "jockey": ("jockey_id",),
    "trainer": ("trainer_id",),
    "partnership": ("trainer_id", "jockey_id"),
    "jockey_venue": ("jockey_id", "venue_code"),
    "trainer_venue": ("trainer_id", "venue_code"),
    "trainer_distance": ("trainer_id", "distance_band"),
    "sire_course": ("sire_line", "venue_code", "distance_band"),
}
WINDOWS = (180, 730)
PRIORS = (2.0, 8.0)
STRENGTHS = (0.25, 0.50, 1.0)
MODES = ("exact_finish", "pooled_top3")
BOOTSTRAP_SEED = 20261202


def _sealed(path, key, pins):
    pins[str(path)] = roi.common.file_sha(path)
    return scoring.c._sealed(path, key)


def _parquet(path, pin, pins, columns=None):
    roi.common.require(roi.common.file_sha(path) == pin, f"PROBE_SOURCE_CHANGED: {path}")
    pins[str(path)] = pin
    return pd.read_parquet(path, columns=columns)


def _load_card(period, long, morning, pins):
    if period == "morning":
        folder, token = MORNING, morning["files"]["features.parquet"]
    else:
        folder, token = LONG, long["years"][period]["files"]["features"]
    return _parquet(folder / token["path"], token["sha256"], pins, KEYS + CARD)


def _frame(period, forecasts, long, morning, pins):
    name = f"{period}/forecasts.parquet"
    base = _parquet(FORECAST / name, forecasts["outputs"][name], pins)
    card = _load_card(period, long, morning, pins)
    joined = base.merge(card, on=KEYS, how="left", validate="one_to_one")
    roi.common.require(
        len(base) == len(joined) and joined.track_code.isin([1, 2]).all(),
        f"PROBE_CARD_FORECAST_KEY_MISMATCH: {period}",
    )
    turf = joined.loc[joined.track_code.eq(1)].sort_values(KEYS[:2] + ["horse_number"])
    turf = turf.reset_index(drop=True)
    roi.common.require(turf.race_id.nunique() == forecasts["periods"][period]["turf_races"],
                       f"PROBE_TURF_RACES_CHANGED: {period}")
    return turf.assign(distance_band=1 + np.digitize(turf.distance, (1600, 2200)))


def _rank_mass(prob):
    return np.diff(np.column_stack([np.zeros(len(prob)), prob, np.ones(len(prob))]))


def _outcomes(frame):
    return frame[["win", "top2", "top3"]].to_numpy(dtype=bool)


def _history_totals(frame, is_history, combos):
    p = _rank_mass(frame[PROB].to_numpy(float))[:, :3]
    outcomes = _rank_mass(_outcomes(frame).astype(float))[:, :3]
    delta = np.column_stack([outcomes - p, p * (1 - p)])
    day = pd.to_datetime(frame.race_date).to_numpy(dtype="datetime64[D]").astype(int)
    totals = {}
    for name, columns in combos.items():
        group = frame.loc[:, list(columns)].astype("string")
        valid = (~group.isin(["", "0", "00", "000", "0000", "00000", "00000000"])
                 & group.notna()).all(axis=1)
        existing = group.loc[valid].groupby(list(columns), sort=False, observed=True).indices
        row_indices = np.flatnonzero(valid)
        sums = {window: np.zeros((len(frame), 6)) for window in WINDOWS}
        for local in existing.values():
            query = row_indices[local]
            past = query[is_history[query]]
            if len(past) == 0:
                continue
            past = past[np.argsort(day[past], kind="stable")]
            cum = np.vstack([np.zeros(6), delta[past].cumsum(axis=0)])
            stop = np.searchsorted(day[past], day[query] - DAYS_LAG, side="right")
            for window, values in sums.items():
                first = np.searchsorted(day[past], day[query] - window)
                values[query] = cum[stop] - cum[first]
        for window, values in sums.items():
            totals[name, window] = values
    return totals


def _tilt(base, signal, sizes, strength):
    """Project onto a rank table with the original field mass and one rank per horse."""
    if not np.any(signal):
        return base
    starts = np.r_[0, sizes.cumsum()[:-1]]
    field_index = np.repeat(np.arange(len(sizes)), sizes)
    shape = np.column_stack([np.ones((len(sizes), 3)), sizes - 3])
    nonempty = shape[field_index] > 0
    initial = _rank_mass(base)
    table = np.where(nonempty, np.maximum(initial, 1e-15), 0)
    table[:, :3] *= np.exp(strength * signal)
    for step in range(75):
        table /= table.sum(axis=1, keepdims=True)
        column_sum = np.add.reduceat(table, starts, axis=0)
        if step % 4 == 0 and np.max(np.abs(column_sum - shape)) < 2e-10:
            break
        scales = np.divide(shape, column_sum, out=np.ones_like(shape), where=shape > 0)
        table *= scales[field_index]
    else:
        raise ValueError("PROBE_RANK_MASS_NOT_CONVERGED")
    return table[:, :3].cumsum(axis=1)


def _trial_book():
    trials = []
    for group, window, prior, strength, mode in product(
        GROUPS, WINDOWS, PRIORS, STRENGTHS, MODES
    ):
        spec = dict(group=group, window=window, prior=prior, strength=strength, mode=mode)
        trials.append({**spec, "id": roi.common.digest(spec)})
    return trials


def _prediction(frame, residuals, trial):
    packed = residuals[trial["group"], trial["window"]]
    score, exposure = packed[:, :3], packed[:, 3:]
    if trial["mode"] == "pooled_top3":
        score = score.sum(axis=1, keepdims=True)
        exposure = exposure.sum(axis=1, keepdims=True)
    scale = np.clip(score / (exposure + trial["prior"]), -1, 1)
    return _tilt(frame.base, scale, frame.layout[0], trial["strength"])


class Evaluation:
    def __init__(self, rows):
        self.rows = rows
        self.base = rows[PROB].to_numpy(float)
        self.layout = scoring.refine.prev._fast_layout(rows)
        self.starts = np.r_[0, self.layout[0].cumsum()[:-1]]
        self.days = rows.race_date.iloc[self.starts].to_numpy()
        self.events = scoring._metrics(self.base, self.layout)
        self.baseline = scoring.a._summarize(self.events)

    def score(self, prediction, detailed=False):
        scoring._probability_contract(prediction, self.layout[0])
        events = scoring._metrics(prediction, self.layout)
        losses = scoring.a._summarize(events)
        record = {"losses": losses, "delta": {m: losses[m] - self.baseline[m] for m in METRICS}}
        if detailed:
            record["paired_day95"] = scoring._day_interval(events, self.events, self.days)
            record["leave_one_day_out_all_three"] = sum(
                all((events[m][0] - self.events[m][0])[self.days != day].sum() < 0 for m in METRICS)
                for day in np.unique(self.days)
            )
        return record


def _ticket_slices(rows, prices):
    base = rows.assign(row_index=np.arange(len(rows)))
    scoped = prices.merge(base[KEYS + PROB + ["row_index"]], on=KEYS, validate="many_to_one")
    sizes = base.groupby(KEYS[:2]).size().rename("field_size")
    by_book = ["source_book", "slot", "market"]
    scoped = scoped.join(sizes, on=KEYS[:2])
    full = scoped.groupby(by_book + KEYS[:2]).price_low.transform("size").eq(scoped.field_size)
    result = []
    for key, group in scoped.loc[full].groupby(by_book, sort=True):
        _, slot, market = key
        group = group.sort_values(KEYS[:2] + ["horse_number"])
        head = 0 if market == "win" else 2
        book = roi.Book(group.assign(probability=group[PROB[head]]), market, slot)
        picked = book.pick(roi._reference(book))[book.active]
        if not picked.any():
            continue
        result.append((key, head, group.loc[picked & ~group.refunded.to_numpy(bool)]))
    return result


def _ticket_scores(base, prediction, slices):
    report = []
    for key, head, taken in slices:
        indices = taken.row_index.to_numpy(dtype=int)
        if not len(indices):
            continue
        actual = taken.payout_yen.to_numpy() > 0
        prior, updated = base[indices, head], prediction[indices, head]
        report.append({
            **dict(zip(("source_book", "slot", "market"), key, strict=True)),
            "tickets": len(indices), "races": taken.race_id.nunique(),
            "days": taken.race_date.nunique(), "hits": int(actual.sum()),
            "v7_expected_hits": float(prior.sum()), "probe_expected_hits": float(updated.sum()),
            "v7_brier": float(np.square(prior - actual).mean()),
            "delta_brier": float((np.square(updated - actual) - np.square(prior - actual)).mean()),
        })
    return report


def run(output):
    store = ArtifactStore(output.resolve())
    code = [Path(__file__), Path(roi.__file__), Path(scoring.__file__), roi.PLACE_POLICY_PATH]
    pins = {str(path.resolve()): roi.common.file_sha(path) for path in code}
    forecasts = _sealed(FORECAST / "report.json", "report_sha", pins)
    long = _sealed(LONG / "manifest.json", "manifest_sha", pins)
    morning = _sealed(MORNING / "manifest.json", "manifest_sha", pins)
    price_proof = _sealed(PRICE / "report.json", "report_sha", pins)
    histories = {name: _frame(name, forecasts, long, morning, pins) for name in PERIODS}
    trials = _trial_book()
    start = roi.common.seal({
        "release_sha": forecasts["release_sha"], "model_version": forecasts["model_version"],
        "study": "Time-lagged exact-finish residual correction of current v7, turf only",
        "excluded_same_day_odds_from_probability": True,
        "data_limit": "Annual race cards are reconstructed. The saved morning race cards are original; their correction history still uses reconstructed data and no saved morning outcomes are added.",
        "price_use": "Only fixed baseline-v7 candidate slices after selection. No odds or payout values influence forecasts or nomination.",
        "outcome_cutoff_days": DAYS_LAG, "groups": GROUPS, "trials": trials,
        "history_seed": "2023", "selection_year": "2024", "evaluations": list(PERIODS[2:]),
        "selection_criterion": "Minimize worst relative v7 change across the three proper losses on 2024. Nominate one overall and one per group before checking 2025, 2026 and saved morning.",
        "source_pins": pins.copy(),
    }, "registration_sha")
    store.write_json("registration.json", start)
    pack = pd.concat(histories, names=["period"]).reset_index(level=0)
    is_history = pack.period.ne("morning").to_numpy()
    totals = _history_totals(pack, is_history, GROUPS)
    development = Evaluation(histories["2024"])
    selector = pack.period.eq("2024").to_numpy()
    dev_totals = {k: value[selector] for k, value in totals.items()}
    dev = {}
    for trial in trials:
        pred = _prediction(development, dev_totals, trial)
        dev[trial["id"]] = development.score(pred)
    store.write_json("development.json", {"races": len(development.starts), "baseline": development.baseline, "trials": dev})

    def objective(trial):
        value = dev[trial["id"]]["delta"]
        return max(value[m] / development.baseline[m] for m in METRICS), trial["id"]

    selection = roi.common.seal({
        "registration_sha": start["registration_sha"],
        "overall": min(trials, key=objective),
        "by_group": {name: min((t for t in trials if t["group"] == name), key=objective) for name in GROUPS},
    }, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"2024: {len(trials)} trials, frozen {selection['overall']['id'][:12]}", flush=True)
    prices = _parquet(PRICE / "prices.parquet", price_proof["outputs"]["prices.parquet"], pins)
    nominees = {s["id"]: s for s in selection["by_group"].values()}
    results = {}
    for period in PERIODS[2:]:
        selector = pack.period.eq(period).to_numpy()
        matrix = {k: value[selector] for k, value in totals.items()}
        frame = Evaluation(histories[period])
        prices_source = "official" if period == "morning" else "archive_proxy"
        slices = _ticket_slices(frame.rows, prices.loc[prices.source_book.eq(prices_source)])
        results[period] = {"races": len(frame.starts), "days": len(np.unique(frame.days)),
                           "baseline": frame.baseline, "nominees": {}}
        for trial in nominees.values():
            pred = _prediction(frame, matrix, trial)
            scores = frame.score(pred, detailed=True)
            scores["fixed_v7_candidate_slices"] = _ticket_scores(frame.base, pred, slices)
            results[period]["nominees"][trial["id"]] = scores
            if trial["id"] == selection["overall"]["id"]:
                path = f"{period}/overall_forecasts.parquet"
                store.write_parquet(path, frame.rows[KEYS].assign(**dict(zip(PROB, pred.T, strict=True))))
        print(f"{period}: {len(frame.starts)} races, {len(slices)} fixed candidate slices", flush=True)
    return store.write_json("report.json", roi.common.seal({
        "registration_sha": start["registration_sha"], "selection_sha": selection["selection_sha"],
        "release_sha": forecasts["release_sha"], "trials": len(trials),
        "development_improves_all_three": sum(max(r["delta"].values()) < 0 for r in dev.values()),
        "overall": selection["overall"], "results": results,
        "all_evaluations_improve_all_three": [key for key in nominees if all(
            max(r["nominees"][key]["delta"].values()) < 0 for r in results.values())],
        "source_pins": pins, "outputs": {str(p.relative_to(store.root)): roi.common.file_sha(p)
                                          for p in store.root.rglob("*") if p.is_file()},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))

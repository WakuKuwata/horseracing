"""Chronological residual learning on archived turf forecasts. Research only."""

from pathlib import Path
import json
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import turf_pressure_fixed_win as archive
from . import stable_v7_probability_probe as probe

base = archive.base
KEYS, LABELS, STAGES, RACE = archive.KEYS, archive.LABELS, archive.STAGES, archive.RACE
OUT = archive.OUT.with_name("turf-overrating-v1")
PROTOCOL = Path(__file__).with_suffix(".json")
FIELDS = """relative_idm_rank form_time_gap_km_mean3 form_time_gap_km_last
form_last3f_frac_mean3 form_finish_frac_mean3 form_finish_frac_last form_first3f_frac_mean3
form_finish_gain_frac_mean3 early_fast_share age previous_days_ago form_last_distance_gap
form_last_same_surface form_surface_starts cyb_workout_index cyb_finish_index""".split()
EVENTS = ["win", "top2", "place"]


def read_inputs(plan, pins):
    pieces = []
    for year in range(int(plan["training_start"][:4]), int(plan["stop"][:4])):
        folder = archive.specialist.ROOT / archive.SOURCES[year]
        report = base.flat.production._doc(folder / "corrected-report.json", "report_sha", pins)
        raw = base.flat.production._doc(folder / "raw-report.json", "report_sha", pins)
        assert report["raw_report_sha"] == raw["report_sha"]
        assert max(report["correction_fits_through"].values()) < f"{year}-01-01"
        name = archive.specialist.TAPE
        path = base.flat._checked_file(folder / name, report["files"][name], pins)
        cols = [c for s in STAGES for c in archive.columns(s, "control")]
        part = pd.read_parquet(path, columns=[*KEYS, *LABELS, "training_anchor", *cols])
        assert part.race_date.str.startswith(str(year)).all() and part.place_training_eligible.all()
        assert part.race_date.str[:7].nunique() == 12
        expected = np.where(part.race_date.str[5:7].lt("07"), f"{year}-01-01", f"{year}-07-01")
        assert (part.training_anchor == expected).all()
        for stamp in part.training_anchor.unique():
            assert raw["fits"][stamp]["calibration"]["last_day"] < stamp
        pieces.append(part)
    source, _, contract = base._load_source(pins)
    assert set(FIELDS).issubset(contract["numeric"])
    cards = pd.read_parquet(
        source["training_full.parquet"],
        columns=[*KEYS, *FIELDS],
        filters=[
            ("race_date", ">=", plan["training_start"]),
            ("track_code", "=", 1),
            ("race_date", "<", plan["stop"]),
        ],
    )
    tape = pd.concat(pieces, ignore_index=True)
    rows = base.flat._order(tape.merge(cards, on=KEYS, validate="one_to_one"))
    assert len(rows) == len(cards) == len(tape)
    assert rows.race_date.is_monotonic_increasing and not rows.duplicated(["horse_id", "race_date"]).any()
    assert rows.groupby(RACE).win.sum().eq(1).all()
    assert rows.groupby(RACE).place.sum().isin([2, 3]).all()
    return rows


def historical_features(rows, stage, plan):
    """Query earlier signed errors only, including when two starts are close together."""
    depth = rows.groupby(RACE).place.transform("sum").to_numpy()
    p = rows[archive.columns(stage, "control")].to_numpy(float, copy=True)
    p[depth == 2, 2] = p[depth == 2, 1]
    observed = rows[EVENTS].to_numpy(float)
    day = pd.to_datetime(rows.race_date).to_numpy(dtype="datetime64[D]").astype(int)
    amount = np.zeros_like(p)
    count = np.zeros(len(rows))
    latest = np.full(len(rows), -1)
    for group in rows.groupby("horse_id", sort=False).indices.values():
        dates = day[group]
        left = np.searchsorted(dates, dates - plan["history_days"])
        right = np.searchsorted(dates, dates - plan["lag_days"], side="right")
        summed = np.vstack([np.zeros(3), np.cumsum(p[group] - observed[group], axis=0)])
        amount[group] = summed[right] - summed[left]
        count[group] = right - left
        known = right > left
        latest[group[known]] = dates[right[known] - 1]
    assert (latest[count > 0] <= day[count > 0] - plan["lag_days"]).all()
    support = count + plan["prior_starts"]
    out = pd.DataFrame(amount / support[:, None], index=rows.index, columns=["past_" + h for h in EVENTS])
    # Independently reproduce every history with a left-closed, date-indexed rolling sum.
    indexed = pd.DataFrame(p - observed, columns=EVENTS, index=pd.to_datetime(rows.race_date))
    indexed["n"] = 1
    indexed["horse"] = rows.horse_id.to_numpy()
    grouped = indexed.groupby("horse", sort=False)

    def recent(days):
        return grouped[[*EVENTS, "n"]].rolling(f"{days}D", closed="neither").sum().fillna(0)

    reference = recent(plan["history_days"] + 1) - recent(plan["lag_days"])
    reference = reference.reindex(pd.MultiIndex.from_arrays([indexed.horse, indexed.index]))
    np.testing.assert_allclose(reference[EVENTS].to_numpy(), amount, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(reference["n"].to_numpy(), count)
    out["past_support"] = count / support
    return out


def design(inputs, stage, history):
    # Only allow pre-race columns. Within-field ranks avoid cross-date normalizers.
    r = inputs[[*RACE, *FIELDS, *archive.columns(stage, "control")]]
    win, top2, top3 = (r[k].astype(float) for k in archive.columns(stage, "control"))

    def rank(value):
        return value.astype(float).groupby([r[k] for k in RACE]).rank(pct=True)

    level = rank(win)
    confidence = pd.DataFrame(
        dict(
            log_win=np.log(win.clip(lower=1e-6)),
            win_rank=level,
            top2_shape=top2 - 2 * win,
            top3_shape=top3 - 1.5 * top2,
        )
    )
    pressure = r.early_fast_share.astype(float)
    early = 1 - r.form_first3f_frac_mean3
    late = 1 - r.form_last3f_frac_mean3
    clock = -r.form_time_gap_km_mean3
    finish = -r.form_finish_frac_mean3
    rest = r.previous_days_ago
    starts = r.form_surface_starts.fillna(0)
    form = pd.DataFrame(
        dict(
            ahead_idm=level - r.relative_idm_rank,
            ahead_clock=level - rank(clock),
            ahead_finish=level - rank(finish),
            ahead_late=level - rank(late),
            ahead_workout=level - rank(r.cyb_workout_index),
            ahead_condition=level - rank(r.cyb_finish_index),
            last_improved_clock=clock + r.form_time_gap_km_last,
            last_improved_finish=finish + r.form_finish_frac_last,
            early_in_pressure=early * pressure,
            early_weak_finish=early * (1 - late),
            fading=-r.form_finish_gain_frac_mean3,
            age=r.age,
            rest=np.log1p(rest),
            long_rest_high=rest.ge(90) * level,
            distance_change=r.form_last_distance_gap.clip(upper=600),
            switch=r.form_last_same_surface.eq(0) * level,
            thin_turf=level / (1 + starts),
            debut=rest.isna() * level,
        )
    )
    form["last_improved_clock"] *= -1
    form["last_improved_finish"] *= -1
    combined = pd.concat([confidence, form], axis=1)
    return {"confidence": confidence, "form": combined, "full": pd.concat([combined, history], axis=1)}


def standardize(features, mean, scale):
    return np.clip(np.nan_to_num((features.to_numpy(float, na_value=np.nan) - mean) / scale, nan=0), -3, 3)


def train(rows, stage, features, plan):
    p = rows[archive.columns(stage, "control")].to_numpy(float, copy=True)
    two = rows.groupby(RACE).place.transform("sum").eq(2).to_numpy()
    p[two, 2] = p[two, 1]
    residual = (p - rows[EVENTS].to_numpy(float)).mean(axis=1)
    curvature = (p * (1 - p)).mean(axis=1)
    mean = features.mean().to_numpy(float)
    scale = features.std(ddof=0).clip(lower=1e-6).to_numpy(float)
    x = standardize(features, mean, scale)
    lhs = (x.T * curvature) @ x / len(x) + plan["penalty"] * np.eye(x.shape[1])
    w = np.linalg.solve(lhs, x.T @ residual / len(x))
    assert np.isfinite(w).all()
    return {"mean": mean.tolist(), "scale": scale.tolist(), "weights": dict(zip(features, w.tolist()))}


def predict(rows, stage, features, model, plan):
    assert list(features) == list(model["weights"])
    x = standardize(features, np.array(model["mean"]), np.array(model["scale"]))
    risk = x @ np.array(list(model["weights"].values()))
    shift = -np.outer(risk.clip(0, plan["log_penalty_cap"]), plan["profile"])
    prior = rows[archive.columns(stage, "control")].to_numpy(float)
    layout = archive.separate.Layout.create(rows)
    view = SimpleNamespace(
        p=prior,
        starts=layout.starts,
        rows_by_size=layout.batches,
        mass=np.diff(np.column_stack((np.zeros(len(prior)), prior, np.ones(len(prior)))), axis=1),
    )
    pred = probe.Panel._balanced(view, shift)
    probe.Panel.check(view, pred)
    return pred, risk


def fit(plan):
    files = [
        Path(__file__),
        PROTOCOL,
        archive.SCORER,
        Path(probe.__file__),
        Path(archive.__file__),
        Path(archive.separate.__file__),
    ]
    pins = {str(p.resolve()): base.c.file_sha(p.resolve()) for p in files}
    rows = read_inputs(plan, pins)
    anchors = pd.date_range(plan["first_anchor"], plan["stop"], freq="6MS", inclusive="left")
    result = rows[[*KEYS, *LABELS, "training_anchor"]].copy()
    proof = {}
    for stage in STAGES:
        controls = archive.columns(stage, "control")
        result[controls] = rows[controls]
        history = historical_features(rows, stage, plan)
        designs = design(rows, stage, history)
        for stamp in anchors.strftime("%Y-%m-%d"):
            cutoff = (pd.Timestamp(stamp) - pd.Timedelta(days=plan["lag_days"])).date().isoformat()
            learn = rows.loc[rows.race_date.le(cutoff)]
            target = rows.loc[rows.training_anchor.eq(stamp)]
            assert learn.race_date.max() <= cutoff < stamp <= target.race_date.min()
            block = proof.setdefault(
                stamp,
                dict(
                    last=learn.race_date.max(),
                    cutoff=cutoff,
                    races=int(learn.race_id.nunique()),
                    heads=len(learn),
                    scored=int(target.race_id.nunique()),
                    with_history=int(history.loc[target.index, "past_support"].gt(0).sum()),
                ),
            )
            block[stage] = {}
            changed = target.assign(**base.PRICE_AND_LABEL_PROBES)
            alt = design(changed, stage, history.loc[target.index])
            for arm, x in designs.items():
                model = train(learn, stage, x.loc[learn.index], plan)
                pred, risk = predict(target, stage, x.loc[target.index], model, plan)
                check, _ = predict(changed, stage, alt[arm], model, plan)
                np.testing.assert_array_equal(pred, check)
                result.loc[target.index, archive.columns(stage, arm)] = pred
                if arm == "full":
                    result.loc[target.index, f"{stage}_risk"] = risk
                block[stage][arm] = model
            print(stamp, stage, block["races"], block["scored"], flush=True)
    result = result[result.race_date.ge(plan["first_anchor"])]
    assert result.filter(regex="probability|risk").notna().all().all()
    tape = OUT / "paired.parquet"
    result.to_parquet(tape, index=False)
    receipt = dict(
        sha=base.c.file_sha(tape), fits=proof, pins=pins, odds_and_label_invariant_at_inference=True
    )
    (OUT / "fitting.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def risk_audit(rows, scorer):
    grouped = rows.groupby(RACE).corrected_risk
    pick = grouped.rank(ascending=False, method="first").le(np.ceil(grouped.transform("size") / 5))
    data = {}
    for key, sample in (("highest", rows[pick]), ("other", rows[~pick])):
        summary = dict(heads=len(sample))
        for event in EVENTS:
            actual = sample[event].to_numpy(float)
            d = {}
            for arm in ("control", "candidate"):
                pred = sample[f"{arm}_corrected_{event}"].to_numpy(float)
                bias, bounds = scorer["mean_and_interval"](pred - actual, sample.race_date.to_numpy(), 1)
                d[arm] = dict(
                    bias=bias,
                    bias_day_95=bounds,
                    mean=float(pred.mean()),
                    brier=float(np.mean((pred - actual) ** 2)),
                )
            summary[event] = dict(actual=float(actual.mean()), **d)
        data[key] = summary
    return data


def summarize(rows, market, scorer):
    proper = scorer["proper_scores"](rows, STAGES)
    groups = scorer["market_scores"](market, STAGES)
    for stage in STAGES:
        gap = groups[stage]
        for arm in ("control", "candidate"):
            gap[arm] = float(
                np.mean(
                    [
                        abs(gap["groups"][g]["heads"][h][arm + "_residual"])
                        for g in ("model_higher", "model_lower")
                        for h in EVENTS
                    ]
                )
            )
        assert abs(gap["candidate"] - gap["control"] - gap["absolute_error_macro_delta"]) < 1e-12
    return dict(
        races=int(rows.race_id.nunique()),
        heads=len(rows),
        days=int(rows.race_date.nunique()),
        market_races=int(market.race_id.nunique()),
        market_heads=len(market),
        proper=proper,
        market=groups,
    )


def evaluate(plan, receipt):
    tape = OUT / "paired.parquet"
    assert base.c.file_sha(tape) == receipt["sha"]
    scorer = runpy.run_path(str(archive.SCORER))
    result = {"sha": receipt["sha"], "production_changed": False}
    for label, (begin, stop, races, heads) in plan["periods"].items():
        out = {}
        pairs = {}
        for arm in plan["arms"]:
            mapping = {
                f"{s}_{a}_{h}_probability": f"{'control' if a == 'control' else 'candidate'}_{s}_{h}"
                for s in STAGES
                for a in ("control", arm)
                for h in ("win", "top2", "top3")
            }
            frame = scorer["load_pair"](tape, begin, stop, mapping, STAGES)
            assert len(frame) == heads and frame.race_id.nunique() == races
            assert frame.race_date.str[:7].nunique() == 12 * (int(stop[:4]) - int(begin[:4]))
            pairs[arm] = frame
        full = pairs[plan["primary_arm"]]
        with TemporaryDirectory() as temp:
            prices, out["source"] = scorer["market_panel"](
                full,
                {"surface": "turf", "from": begin, "until_exclusive": stop},
                Path(temp) / "control.parquet",
                "corrected",
            )
        marked = prices[[*KEYS, "market_group"]]
        out["risk"] = risk_audit(full, scorer)
        out["arms"] = {}
        for arm, rows in pairs.items():
            market = rows.merge(marked, on=KEYS, validate="one_to_one")
            out["arms"][arm] = summarize(rows, market, scorer)
        out["halves"] = {
            stamp: scorer["proper_scores"](part, STAGES) for stamp, part in full.groupby("training_anchor")
        }
        out["years"] = {
            year: summarize(v, prices[prices.race_date.str.startswith(year)], scorer)
            for year, v in full.groupby(full.race_date.str[:4])
        }
        out["increments"] = {}
        for previous, current in (("confidence", "form"), ("form", "full"), ("confidence", "full")):
            frame = pairs[current].copy()
            assert frame[KEYS].equals(pairs[previous][KEYS])
            for stage in STAGES:
                for event in EVENTS:
                    field = f"{stage}_{event}"
                    frame["control_" + field] = pairs[previous]["candidate_" + field]
            out["increments"][current + "_vs_" + previous] = scorer["proper_scores"](frame, STAGES)
        result[label] = out
        print(label, "evaluated", flush=True)
    (OUT / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True)
    plan = json.loads(PROTOCOL.read_text())
    (OUT / "protocol.json").write_bytes(PROTOCOL.read_bytes())
    receipt = fit(plan)
    evaluate(plan, receipt)


if __name__ == "__main__":
    main()

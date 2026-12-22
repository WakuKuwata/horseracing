"""Independent turf risk adjustments restricted to repeatedly overpredicted conditions."""

import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import turf_overrating as prev

archive, base = prev.archive, prev.base
KEYS, STAGES, RACE, EVENTS = prev.KEYS, prev.STAGES, prev.RACE, prev.EVENTS
OUT = prev.OUT.with_name("turf-persistent-overrating-v1")
SOURCE = Path(__file__).with_suffix(".json")
ARMS = ("stable", "pooled")


def load(pins, plan):
    later = prev.read_inputs({**plan, "training_start": "2022-01-01", "stop": "2026-01-01"}, pins)
    folder = archive.specialist.ROOT / archive.SOURCES[2021]
    receipt = base.flat.production._doc(folder / "v14-analogue-report.json", "report_sha", pins)
    raw = base.flat.production._doc(folder / "raw-report.json", "report_sha", pins)
    assert (
        raw["report_sha"] == receipt["raw_report_sha"] and receipt["correction_labels_through"] < "2021-01-01"
    )
    name = archive.specialist.TAPE
    tape = base.flat._checked_file(folder / name, receipt["files"][name], pins)
    control = pd.read_parquet(tape, columns=[c for c in later if c not in prev.FIELDS])
    paths, _, _ = base._load_source(pins)
    cards = pd.read_parquet(
        paths["training_full.parquet"],
        columns=[*KEYS, *prev.FIELDS],
        filters=[("track_code", "=", 1), ("race_date", ">=", "2021-01-01"), ("race_date", "<", "2022-01-01")],
    )
    early = base.flat._order(control.merge(cards, on=KEYS, validate="one_to_one"))
    assert len(early) == len(control) == len(cards) == 20752 and early.place_training_eligible.all()
    assert early.groupby(RACE).place.sum().isin([2, 3]).all() and early.groupby(RACE).win.sum().eq(1).all()
    assert not early.duplicated(["horse_id", "race_date"]).any()
    for stamp, block in early.groupby("training_anchor"):
        assert raw["fits"][stamp]["calibration"]["last_day"] < stamp <= block.race_date.min()
        assert pd.Timestamp(block.race_date.max()) < pd.Timestamp(stamp) + pd.DateOffset(months=6)
    primary = pd.concat([early, later[later.race_date.lt("2023-01-01")]], ignore_index=True)
    assert primary.race_date.is_monotonic_increasing
    return {"primary": primary, "repeat": later}


def flags(rows, stage, event, history, plan):
    head = archive.columns(stage, "control")[EVENTS.index(event)]
    r = rows[[*RACE, head, *prev.FIELDS]]

    def rank(v):
        return v.astype(float).groupby([r[k] for k in RACE]).rank(pct=True)

    level = rank(r[head])
    x = pd.DataFrame(
        dict(
            rest_le21=r.previous_days_ago.le(21),
            rest_ge90=r.previous_days_ago.ge(90),
            age_ge5=r.age.ge(5),
            turf_starts_le2=r.form_surface_starts.le(2),
            distance_change_ge400=r.form_last_distance_gap.ge(400),
            switched_surface=r.form_last_same_surface.eq(0),
            ahead_idm=(level - r.relative_idm_rank).ge(0.25),
            ahead_clock=(level - rank(-r.form_time_gap_km_mean3)).ge(0.25),
            ahead_finish=(level - rank(-r.form_finish_frac_mean3)).ge(0.25),
            ahead_closing=(level - rank(-r.form_last3f_frac_mean3)).ge(0.25),
            ahead_workout=(level - rank(r.cyb_workout_index)).ge(0.25),
            ahead_condition=(level - rank(r.cyb_finish_index)).ge(0.25),
            early_under_pressure=r.form_first3f_frac_mean3.le(0.25) & r.early_fast_share.ge(0.30),
            past_over=history.past_support.ge(2 / (2 + plan["prior_starts"]))
            & history["past_" + event].gt(0),
        )
    )
    assert list(x) == plan["conditions"] and x.index.equals(rows.index)
    return x.fillna(False).astype(bool)


def fit_head(train, stage, event, x, plan):
    prior = train[archive.columns(stage, "control")].to_numpy(float)
    p = prior[:, EVENTS.index(event)].copy()
    if event == "place":
        two = train.groupby(RACE).place.transform("sum").eq(2).to_numpy()
        p[two] = prior[two, 1]
    y = train[event].to_numpy(float)
    half = train.training_anchor.to_numpy()
    assert x.index.equals(train.index) and len(set(half)) == 2
    cells = {}
    for name in x:
        stats = []
        for stamp in sorted(set(half)):
            mask = x[name].to_numpy() & (half == stamp)
            n = int(mask.sum())
            days = int(train.loc[mask, "race_date"].nunique())
            expected = float(p[mask].sum())
            stats.append(
                dict(
                    half=stamp,
                    n=n,
                    days=days,
                    expected=expected,
                    hits=int(y[mask].sum()),
                    excess=float((p[mask] - y[mask]).sum()),
                    support=n >= plan["min_heads"]
                    and days >= plan["min_days"]
                    and expected >= plan["min_expected"],
                )
            )
        cells[name] = stats
    proof = {"conditions": cells}
    for arm in ARMS:
        keep = [
            k
            for k, v in cells.items()
            if all(s["support"] for s in v)
            and (all(s["excess"] > 0 for s in v) if arm == "stable" else sum(s["excess"] for s in v) > 0)
        ]
        proof[arm] = {}
        if not keep:
            continue
        z = x[keep].to_numpy(float)
        offset = logit(p.clip(1e-12, 1 - 1e-12))

        def objective(w):
            score = offset - z @ w
            loss = np.mean(np.logaddexp(0, score) - y * score) + 0.5 * plan["ridge"] * (w @ w)
            grad = z.T @ (y - expit(score)) / len(y) + plan["ridge"] * w
            return loss, grad

        zero = np.zeros(len(keep))
        result = minimize(
            objective,
            zero,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, plan["max_logit_cut"])] * len(keep),
            options={"gtol": 1e-8, "ftol": 1e-14, "maxls": 60},
        )
        assert result.success and np.isfinite(result.x).all() and result.fun <= objective(zero)[0] + 1e-12
        loss, gradient = objective(result.x)
        projected = result.x - np.clip(result.x - gradient, 0, plan["max_logit_cut"])
        assert np.max(abs(projected)) < 1e-7 and loss <= objective(zero)[0] + 1e-12
        proof[arm + "_fit"] = dict(gradient_inf=float(np.max(abs(projected))), iterations=int(result.nit))
        proof[arm] = dict(zip(keep, result.x.tolist()))
    return proof


def adjust(rows, stage, inputs, models, arm, plan):
    prior = rows[archive.columns(stage, "control")].to_numpy(float)
    sizes = rows.groupby(RACE, sort=False).size().to_numpy()
    starts = np.r_[0, sizes.cumsum()[:-1]]

    def totals(values):
        return np.repeat(np.add.reduceat(values, starts), sizes)

    out = prior.copy()
    direct = np.zeros_like(out, dtype=bool)
    for j, event in enumerate(EVENTS):
        weights = models[event][arm]
        if not weights:
            continue
        x = inputs[event]
        assert x.index.equals(rows.index)
        cut = np.clip(
            x[list(weights)].to_numpy(float) @ np.array(list(weights.values())), 0, plan["max_logit_cut"]
        )
        hit = cut > 0
        direct[:, j] = hit
        p = prior[:, j]
        lower = prior[:, j - 1] if j else 0.0
        upper = prior[:, j + 1] if j < 2 else 1.0
        # The two neighbouring heads can move toward each other by at most half the gap each.
        loss = p - expit(logit(p.clip(1e-12, 1 - 1e-12)) - cut)
        debit = np.where(hit, np.minimum(loss, 0.5 * (p - lower)).clip(min=0), 0.0)
        room = np.where(hit, 0.0, np.minimum(0.5 * (upper - p), p * (1 - p)).clip(min=0))
        need, capacity = totals(debit), totals(room)
        budget = np.minimum(need, capacity)
        debit *= np.divide(budget, need, out=np.zeros_like(need), where=need > 0)
        credit = room * np.divide(budget, capacity, out=np.zeros_like(capacity), where=capacity > 0)
        out[:, j] = p - debit + credit
    assert (
        np.isfinite(out).all() and np.all((out >= 0) & (out <= 1)) and np.all(np.diff(out, axis=1) >= -1e-12)
    )
    assert not ((out < prior) & ~direct).any() and not ((out > prior) & direct).any()
    np.testing.assert_allclose(
        np.add.reduceat(out, starts, axis=0), np.tile([1, 2, 3], (len(starts), 1)), atol=1e-9, rtol=0
    )
    return out, direct


def fit(plan):
    paths = [Path(__file__), SOURCE, Path(prev.__file__), Path(archive.__file__), archive.SCORER]
    pins = {str(p.resolve()): base.c.file_sha(p.resolve()) for p in paths}
    datasets = load(pins, plan)
    pieces, proof = [], {}
    for label, (begin, end, races, n) in plan["periods"].items():
        rows = datasets[label]
        keep = rows.race_date.between(begin, end, inclusive="left")
        saved = rows.loc[keep, [*KEYS, *prev.LABELS, "training_anchor"]].copy()
        assert len(saved) == n and saved.race_id.nunique() == races
        for stage in STAGES:
            cols = archive.columns(stage, "control")
            saved[cols] = rows.loc[keep, cols]
            history = prev.historical_features(rows, stage, plan)
            all_flags = {e: flags(rows, stage, e, history, plan) for e in EVENTS}
            for stamp, target in rows.loc[keep].groupby("training_anchor"):
                start = pd.Timestamp(stamp)
                cutoff = (start - pd.Timedelta(days=plan["lag_days"])).date().isoformat()
                first = (start - pd.DateOffset(years=1)).date().isoformat()
                train = rows.loc[rows.race_date.between(first, cutoff)]
                assert train.race_date.max() <= cutoff < stamp <= target.race_date.min()
                assert set(train.training_anchor) == {
                    first,
                    (start - pd.DateOffset(months=6)).date().isoformat(),
                }
                models = {
                    e: fit_head(train, stage, e, v.loc[train.index], plan) for e, v in all_flags.items()
                }
                entry = proof.setdefault(
                    stamp,
                    dict(
                        first=train.race_date.min(),
                        last=train.race_date.max(),
                        trained=int(train.race_id.nunique()),
                        scored=int(target.race_id.nunique()),
                    ),
                )
                entry[stage] = models
                inputs = {e: x.loc[target.index] for e, x in all_flags.items()}
                dirty = target.assign(**base.PRICE_AND_LABEL_PROBES)
                mutated = {e: flags(dirty, stage, e, history.loc[target.index], plan) for e in EVENTS}
                for arm in ARMS:
                    p, direct = adjust(target, stage, inputs, models, arm, plan)
                    check, other = adjust(dirty, stage, mutated, models, arm, plan)
                    np.testing.assert_array_equal(check, p)
                    np.testing.assert_array_equal(other, direct)
                    saved.loc[target.index, archive.columns(stage, arm)] = p
                    if arm == "stable":
                        for j, event in enumerate(EVENTS):
                            saved.loc[target.index, f"{stage}_direct_{event}"] = direct[:, j].astype(int)
                print(stamp, stage, [len(models[e]["stable"]) for e in EVENTS], flush=True)
        assert saved.filter(regex="direct|probability").notna().all().all()
        pieces.append(saved)
    tape = OUT / "paired.parquet"
    pd.concat(pieces, ignore_index=True).to_parquet(tape, index=False)
    receipt = dict(sha=base.c.file_sha(tape), pins=pins, folds=proof, odds_outcome_invariant=True)
    (OUT / "fitting.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def audit(rows):
    out = {}
    two = rows.groupby(RACE).place.transform("sum").eq(2)
    for e in EVENTS:
        direct = rows["corrected_direct_" + e].eq(1)
        if e == "place":
            direct = direct.where(~two, rows.corrected_direct_top2.eq(1))
        before = rows["control_corrected_" + e]
        after = rows["candidate_corrected_" + e]
        assert not ((after < before) & ~direct).any()
        down = after < before
        out[e] = dict(
            direct=int(direct.sum()),
            decreased=int(down.sum()),
            increased=int((after > before).sum()),
            races=int(rows.loc[down, "race_id"].nunique()),
        )
        if down.any():
            actual = rows.loc[down, e].astype(float)
            out[e].update(
                actual=float(actual.mean()),
                before=float(before[down].mean()),
                after=float(after[down].mean()),
                brier_delta=float(((after[down] - actual) ** 2 - (before[down] - actual) ** 2).mean()),
            )
    return out


def evaluate(plan, receipt):
    tape = OUT / "paired.parquet"
    assert base.c.file_sha(tape) == receipt["sha"]
    scorer = runpy.run_path(str(archive.SCORER))
    result = {"sha": receipt["sha"], "production_changed": False}
    for label, (start, end, n, m) in plan["periods"].items():
        out = {}
        pairs = {}
        for arm in ARMS:
            mapping = {
                f"{stage}_{a}_{h}_probability": f"{'control' if a == 'control' else 'candidate'}_{stage}_{h}"
                for stage in STAGES
                for a in ("control", arm)
                for h in ("win", "top2", "top3")
            }
            rows = scorer["load_pair"](tape, start, end, mapping, STAGES)
            assert rows.race_id.nunique() == n and len(rows) == m
            assert rows.race_date.str[:7].nunique() == 12 * (int(end[:4]) - int(start[:4]))
            pairs[arm] = rows
        stable = pairs["stable"]
        with TemporaryDirectory() as temp:
            matched, out["source"] = scorer["market_panel"](
                stable,
                {"surface": "turf", "from": start, "until_exclusive": end},
                Path(temp) / "incumbent.parquet",
                "corrected",
            )
        marked = matched[[*KEYS, "market_group"]]
        for arm, rows in pairs.items():
            prices = rows.merge(marked, on=KEYS, validate="one_to_one")
            out[arm] = prev.summarize(rows, prices, scorer)
        out["targets"] = audit(stable)
        out["years"] = {}
        for year, block in stable.groupby(stable.race_date.str[:4]):
            prices = matched.loc[matched.race_date.str.startswith(year)]
            out["years"][year] = dict(**prev.summarize(block, prices, scorer), targets=audit(block))
        out["halves"] = {
            stamp: dict(proper=scorer["proper_scores"](block, STAGES), targets=audit(block))
            for stamp, block in stable.groupby("training_anchor")
        }
        compare = stable.copy()
        assert compare[KEYS].equals(pairs["pooled"][KEYS])
        for stage in STAGES:
            for event in EVENTS:
                compare[f"control_{stage}_{event}"] = pairs["pooled"][f"candidate_{stage}_{event}"]
        out["stable_vs_pooled"] = prev.summarize(
            compare, compare.merge(marked, on=KEYS, validate="one_to_one"), scorer
        )
        result[label] = out
        print(label, "scored", flush=True)
    (OUT / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True)
    plan = json.loads(SOURCE.read_text())
    (OUT / "protocol.json").write_bytes(SOURCE.read_bytes())
    receipt = fit(plan)
    evaluate(plan, receipt)


if __name__ == "__main__":
    main()

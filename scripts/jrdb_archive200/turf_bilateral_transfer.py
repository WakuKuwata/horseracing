"""Fit persistent two-sided errors and move probability within field and event."""

import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from . import turf_transfer_warmup as warm

old, OUT = warm.old, warm.OUT
archive, base, prev = old.archive, old.base, old.prev
KEYS, STAGES, RACE, EVENTS = old.KEYS, old.STAGES, old.RACE, old.EVENTS
PLAN = Path(__file__).with_suffix(".json")


def inputs(pins, plan):
    earlier = old.load(pins, plan)
    receipt = json.loads((OUT / "warmup.json").read_text())
    assert receipt["pins"][str(Path(warm.__file__).resolve())] == base.c.file_sha(
        Path(warm.__file__).resolve()
    )
    path = base.flat._checked_file(OUT / "warmup.parquet", receipt["sha"], pins)
    history = pd.read_parquet(path)
    assert len(history) == 21708 and history.race_id.nunique() == 1585
    target = earlier["primary"].loc[lambda v: v.race_date.lt("2022-01-01")]
    separate = pd.concat([history, target], ignore_index=True)
    assert (
        separate.race_date.is_monotonic_increasing
        and not separate.duplicated(["horse_id", "race_date"]).any()
    )
    return dict(separate=separate, earlier=earlier["primary"], recent=earlier["repeat"])


def conditions(rows, stage, event, history, plan):
    x = old.flags(rows, stage, event, history, plan)

    def rank(values):
        return values.astype(float).groupby([rows[k] for k in RACE]).rank(pct=True)

    forecast = rank(rows[archive.columns(stage, "control")[EVENTS.index(event)]])
    scores = dict(
        idm=rows.relative_idm_rank,
        clock=rank(-rows.form_time_gap_km_mean3),
        finish=rank(-rows.form_finish_frac_mean3),
        closing=rank(-rows.form_last3f_frac_mean3),
        workout=rank(rows.cyb_workout_index),
        condition=rank(rows.cyb_finish_index),
    )
    for name, s in scores.items():
        x["behind_" + name] = (s - forecast).ge(0.25).fillna(False)
    x["past_under"] = history.past_support.ge(2 / (2 + plan["prior_starts"])) & history["past_" + event].lt(0)
    assert list(x) == plan["conditions"] + plan["additional"]
    return x.astype(bool)


def train_event(rows, x, stage, event, plan):
    if event == "place":
        rows = rows[rows.groupby(RACE).place.transform("sum").eq(3)]
    name = archive.columns(stage, "control")[EVENTS.index(event)]
    halves = {}
    for stamp, part in rows.groupby("training_anchor"):
        p = part[name].to_numpy(float)
        y = part[event].to_numpy(float)
        mask = x.loc[part.index]
        data = mask.to_numpy(float)
        days = mask.groupby(part.race_date).any().sum()
        counts = data.sum(axis=0)
        expected = p @ data
        errors = (p - y) @ data
        info = (p * (1 - p)) @ data
        halves[stamp] = {
            k: dict(
                heads=int(counts[i]),
                days=int(days[k]),
                expected=float(expected[i]),
                excess=float(errors[i]),
                information=float(info[i]),
                offset=float(errors[i] / (info[i] + plan["prior_information"])),
                supported=bool(
                    counts[i] >= plan["min_heads"]
                    and days[k] >= plan["min_days"]
                    and expected[i] >= plan["min_expected"]
                ),
            )
            for i, k in enumerate(mask)
        }
    assert len(halves) == 2
    weights = {}
    for key in x:
        a, b = (half[key] for half in halves.values())
        if not (a["supported"] and b["supported"]) or a["offset"] * b["offset"] <= 0:
            continue
        small, big = sorted([abs(a["offset"]), abs(b["offset"])])
        reproducibility = 2 * small / (small + big)
        effect = min(plan["limit"], reproducibility * (small + big) / 2)
        weights[key] = dict(reproducibility=reproducibility, logit=float(np.copysign(effect, a["offset"])))
    return dict(halves=halves, weights=weights)


def transfer(rows, stage, features, models):
    prior = rows[archive.columns(stage, "control")].to_numpy(float)
    sizes = rows.groupby(RACE, sort=False).size().to_numpy()
    starts = np.r_[0, sizes.cumsum()[:-1]]

    def total(x):
        return np.repeat(np.add.reduceat(x, starts), sizes)

    def allocate(value, budget):
        amount = total(value)
        return value * np.divide(budget, amount, out=np.zeros_like(amount), where=amount > 0)

    adjusted, untargeted = prior.copy(), prior.copy()
    roles = np.zeros_like(prior, dtype=np.int8)
    for j, event in enumerate(EVENTS):
        x = features[event]
        assert x.index.equals(rows.index)
        slopes = np.array([models[event]["weights"].get(k, {}).get("logit", 0.0) for k in x])
        evidence = x.to_numpy(float) * slopes
        over = evidence.max(axis=1, initial=0)
        under = -evidence.min(axis=1, initial=0)
        conflict = (over > 0) & (under > 0)
        over[conflict] = 0
        under[conflict] = 0
        roles[:, j] = np.select([conflict, over > 0, under > 0], [2, -1, 1], default=0)
        p = prior[:, j]
        log_odds = logit(p.clip(1e-14, 1 - 1e-14))
        down = 0.5 * (p - (prior[:, j - 1] if j else 0))
        up = 0.5 * ((prior[:, j + 1] if j < 2 else 1) - p)
        offered = np.where(over > 0, np.clip(p - expit(log_odds - over), 0, down), 0.0)
        wanted = np.where(under > 0, np.clip(expit(log_odds + under) - p, 0, up), 0.0)
        budget = np.minimum(total(offered), total(wanted))
        debit = allocate(offered, budget)
        credit = allocate(wanted, budget)
        adjusted[:, j] = p - debit + credit
        # Same donors and budget, but spread credits over all other runners.
        room = np.where(over == 0, np.maximum(up, 0), 0.0)
        untargeted[:, j] = p - debit + allocate(room, budget)
        unchanged = (budget == 0) | ((over == 0) & (under == 0))
        np.testing.assert_array_equal(adjusted[unchanged, j], p[unchanged])
    assert not ((adjusted < prior) & (roles != -1)).any() and not ((adjusted > prior) & (roles != 1)).any()
    for out in (adjusted, untargeted):
        assert (
            np.isfinite(out).all()
            and np.all((out >= 0) & (out <= 1))
            and np.all(np.diff(out, axis=1) >= -1e-12)
        )
        np.testing.assert_allclose(
            np.add.reduceat(out, starts, axis=0), np.tile([1, 2, 3], (len(starts), 1)), atol=1e-9, rtol=0
        )
    return adjusted, untargeted, roles


def fit(plan):
    paths = [
        Path(__file__),
        PLAN,
        Path(old.__file__),
        Path(warm.__file__),
        Path(prev.__file__),
        archive.SCORER,
        OUT / "warmup.json",
    ]
    pins = {str(p.resolve()): base.c.file_sha(p.resolve()) for p in paths}
    datasets = inputs(pins, plan)
    items, folds = [], {}
    for label, (begin, end, races, n) in plan["periods"].items():
        rows = datasets[label]
        keep = rows.race_date.between(begin, end, inclusive="left")
        saved = rows.loc[keep, [*KEYS, *prev.LABELS, "training_anchor"]].copy()
        assert len(saved) == n and saved.race_id.nunique() == races
        for stage in STAGES:
            cols = archive.columns(stage, "control")
            saved[cols] = rows.loc[keep, cols]
            history = prev.historical_features(rows, stage, plan)
            x = {e: conditions(rows, stage, e, history, plan) for e in EVENTS}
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
                models = {e: train_event(train, v, stage, e, plan) for e, v in x.items()}
                entry = folds.setdefault(
                    stamp,
                    dict(
                        first=train.race_date.min(),
                        last=train.race_date.max(),
                        trained=int(train.race_id.nunique()),
                        scored=int(target.race_id.nunique()),
                    ),
                )
                entry[stage] = models
                features = {e: v.loc[target.index] for e, v in x.items()}
                dirty = target.assign(**base.PRICE_AND_LABEL_PROBES)
                changed = {e: conditions(dirty, stage, e, history.loc[target.index], plan) for e in EVENTS}
                pred = transfer(target, stage, features, models)
                for a, b in zip(pred, transfer(dirty, stage, changed, models), strict=True):
                    np.testing.assert_array_equal(a, b)
                for arm, values in zip(("candidate", "untargeted"), pred[:2], strict=True):
                    saved.loc[target.index, archive.columns(stage, arm)] = values
                for j, e in enumerate(EVENTS):
                    saved.loc[target.index, f"{stage}_role_{e}"] = pred[2][:, j]
                print(stamp, stage, entry["trained"], entry["scored"], flush=True)
        assert saved.filter(regex="role|probability").notna().all().all()
        items.append(saved)
    paired = pd.concat(items, ignore_index=True)
    # Match the previous experiment on identical 2022-25 controls and labels.
    existing = json.loads((old.OUT / "fitting.json").read_text())
    path = base.flat._checked_file(old.OUT / "paired.parquet", existing["sha"], pins)
    before = pd.read_parquet(path)
    shared = [*KEYS, *prev.LABELS, *[k for s in STAGES for k in archive.columns(s, "control")]]
    pd.testing.assert_frame_equal(
        paired.loc[paired.race_date.ge("2022-01-01"), shared].reset_index(drop=True),
        before[shared],
        check_exact=True,
        check_dtype=False,
    )
    columns = [k for s in STAGES for k in archive.columns(s, "stable")]
    paired = paired.merge(before[[*KEYS, *columns]], on=KEYS, how="left", validate="one_to_one")
    tape = OUT / "paired.parquet"
    paired.to_parquet(tape, index=False)
    report = dict(sha=base.c.file_sha(tape), pins=pins, folds=folds, odds_outcome_invariant=True)
    (OUT / "fitting.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def audit(rows, stage):
    two = rows.groupby(RACE).place.transform("sum").eq(2)
    outcomes = {}
    active = pd.Series(False, index=rows.index)
    for event in EVENTS:
        role = rows[f"{stage}_role_{event}"]
        if event == "place":
            role = role.where(~two, rows[f"{stage}_role_top2"])
        p = rows[f"control_{stage}_{event}"]
        q = rows[f"candidate_{stage}_{event}"]
        y = rows[event].astype(float)
        loss = ((q - y) ** 2 - (p - y) ** 2) / len(rows)
        if event == "win":
            loss = np.log(p.clip(lower=1e-15) / q.clip(lower=1e-15)) * y / y.sum()
        down, up = q < p, q > p
        assert not (down & role.ne(-1)).any() and not (up & role.ne(1)).any()
        down_ids = set(rows.loc[down, "race_id"])
        assert down_ids == set(rows.loc[up, "race_id"])
        changed = rows.race_id.isin(down_ids)
        active |= changed
        stats = dict(
            races=len(down_ids),
            conflicts=int(role.eq(2).sum()),
            unchanged=int(p.eq(q).sum()),
            transferred=float((p - q)[down].sum()),
        )
        for name, use in (("donor", down), ("receiver", up)):
            stats[name] = dict(heads=int(use.sum()))
            if use.any():
                stats[name].update(
                    before=float(p[use].mean()),
                    actual=float(y[use].mean()),
                    after=float(q[use].mean()),
                    loss_contribution=float(loss[use].sum()),
                )
        outcomes[event] = stats
    return dict(active=int(rows.loc[active, "race_id"].nunique()), events=outcomes)


def evaluate(plan, receipt):
    tape = OUT / "paired.parquet"
    assert base.c.file_sha(tape) == receipt["sha"]
    scorer = runpy.run_path(str(archive.SCORER))
    result = {"sha": receipt["sha"], "production_changed": False}
    for label, (start, end, n, m) in plan["periods"].items():
        out = {}

        def load(arm):
            mapping = {
                f"{stage}_{a}_{h}_probability": f"{'control' if a == 'control' else 'candidate'}_{stage}_{h}"
                for stage in STAGES
                for a in ("control", arm)
                for h in ("win", "top2", "top3")
            }
            return scorer["load_pair"](tape, start, end, mapping, STAGES)

        pair = load("candidate")
        assert pair.race_id.nunique() == n and len(pair) == m
        assert pair.race_date.str[:7].nunique() == 12 * (int(end[:4]) - int(start[:4]))
        with TemporaryDirectory() as temp:
            matched, out["source"] = scorer["market_panel"](
                pair,
                {"surface": "turf", "from": start, "until_exclusive": end},
                Path(temp) / "incumbent.parquet",
                "corrected",
            )
        marked = matched[[*KEYS, "market_group"]]
        out["main"] = prev.summarize(pair, matched, scorer)
        out["audit"] = {stage: audit(pair, stage) for stage in STAGES}
        out["halves"] = {
            stamp: scorer["proper_scores"](v, STAGES) for stamp, v in pair.groupby("training_anchor")
        }
        out["years"] = {}
        for year, v in pair.groupby(pair.race_date.str[:4]):
            prices = matched.loc[matched.race_date.str.startswith(year)]
            out["years"][year] = dict(**prev.summarize(v, prices, scorer), audit=audit(v, "corrected"))
        for arm in ["untargeted"] if label == "separate" else ["untargeted", "stable"]:
            comparison = load(arm)
            assert comparison[KEYS].equals(pair[KEYS])
            against = pair.copy()
            for stage in STAGES:
                for event in EVENTS:
                    h = f"{stage}_{event}"
                    if arm == "untargeted":
                        debit = pair[f"candidate_{h}"] < pair[f"control_{h}"]
                        np.testing.assert_array_equal(
                            pair.loc[debit, f"candidate_{h}"], comparison.loc[debit, f"candidate_{h}"]
                        )
                    against["control_" + h] = comparison["candidate_" + h]
            out["vs_" + arm] = prev.summarize(
                against, against.merge(marked, on=KEYS, validate="one_to_one"), scorer
            )
        result[label] = out
        print(label, "scored", flush=True)
    (OUT / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


@threadpool_limits.wrap(limits=1)
def main():
    plan = json.loads(PLAN.read_text())
    (OUT / "protocol.json").write_bytes(PLAN.read_bytes())
    receipt = fit(plan)
    evaluate(plan, receipt)


if __name__ == "__main__":
    main()

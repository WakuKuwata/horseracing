"""Test hurdle winner-only updates restricted to runners with one or two jump starts."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_hold as hold

h, hv, hi, c, early = hold.h, hold.hv, hold.hi, hold.c, hold.early
OUT = hold.OUT.parents[1] / "rolling-hurdle-win-v1"
METHODS = ("strict", "shallow", "direct", "direct_shallow")
STAGES = hold.STAGES
PLAN = dict(
    main="strict: keep the current top2 and place for all. Redistribute current win mass only among 1-2 starts, proportional to the previous refit's locked predictions.",
    shallow="Keep prior locked top2 and place for inexperienced runners. Same win restriction.",
    direct="Alternate specialized conditional winner NLL for IDM and rank, using vintage win offsets on fields with two or more eligible runners and the winner in that group. Predict on all fields.",
    direct_shallow="Direct win with prior locked top2 and place for inexperienced runners.",
    cutoff="Rolling three years through D-8 on each Jan/Jul anchor. Never include prices.",
    decision="Decrease all four final losses pooled and yearly, same v7 cohorts; no deployment.",
)


def design(rows):
    fields = rows.groupby("race_id", sort=False).idm
    rank = fields.rank(pct=True).to_numpy(float)
    relative = (rows.idm - fields.transform("mean")).to_numpy(float)
    x = np.column_stack([np.clip(relative / 4, -4, 4), rank - 0.5])
    assert np.isfinite(x).all()
    return x


def direct(rows, base):
    y = rows.win.to_numpy(float)
    mid = rows.jump_starts.between(1, 2)
    count = mid.groupby(rows.race_id).transform("sum")
    winner = (mid & rows.win).groupby(rows.race_id).transform("any")
    mask = (mid & count.ge(2) & winner).to_numpy()
    key = rows.race_id[mask]
    sizes = key.groupby(key, sort=False).size().to_numpy()
    np.testing.assert_array_equal(key, np.repeat(key.unique(), sizes))
    head = hi.Head(base[mask, 0], sizes, 1, "winner")
    beta = head.fit(design(rows)[mask], y[mask], early.v2.IDM_PENALTY)
    return dict(beta=beta.tolist(), races=len(sizes), runners=int(mask.sum()))


def allocate(weights, cap, target):
    # Preserve relative scores unless constrained by the top2 probabilities.
    assert weights.min() > 0 and cap.sum() >= target
    out = np.zeros_like(weights)
    free = np.ones(len(weights), bool)
    for _ in range(len(weights)):
        out[free] = weights[free] * (target - out[~free].sum()) / weights[free].sum()
        bound = out > cap
        if not bound.any():
            break
        out[bound] = cap[bound]
        free[bound] = False
    np.testing.assert_allclose(out.sum(), target, rtol=0, atol=1e-12)
    assert (out <= cap).all()
    return out


def update(rows, base, previous, theta):
    bands = hold.prior.group(rows.jump_starts.to_numpy(float))
    middle = bands == 1
    raw = base[:, 0] * np.exp(design(rows) @ theta)
    answers = {}
    for name in METHODS:
        shallow = "shallow" in name
        out = previous.copy() if shallow else base.copy()
        out[:, 0] = base[:, 0]
        weights = raw if "direct" in name else previous[:, 0]
        for idx in rows.groupby("race_id", sort=False).indices.values():
            ix = idx[middle[idx]]
            if len(ix) > 1:
                out[ix, 0] = allocate(weights[ix], out[ix, 1], base[ix, 0].sum())
            assert early.v2._valid_forecast(out[idx])
        np.testing.assert_array_equal(out[~middle, 0], base[~middle, 0])
        np.testing.assert_array_equal(out[bands == 2], base[bands == 2])
        np.testing.assert_array_equal(
            out[:, 1:], (previous if shallow else base)[:, 1:]
        )
        answers[name] = out
    return answers


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    plan = OUT / "plan.json"
    if not plan.exists():
        c.write(plan, PLAN)
    assert c.read(plan) == PLAN
    rows, data, receipt = hv.load(h.OUT)
    assert not set(h.PROBE) & set(rows)
    pins = {}
    _, _, frozen, _ = h.s.graph._frozen(pins)
    old = h.prior._read(hold.OUT / "report.json", "report_sha", pins)
    earlier = h.prior._read(hold.prior.OUT / "report.json", "report_sha", pins)
    assert old["inputs"] == receipt["input_sha"] == earlier["inputs"]
    refs = {}
    for stage in STAGES:
        key = "locked_idm_" + stage
        refs[stage] = h.prior._table(
            hold.OUT / (key + ".parquet"), old["files"][key], pins
        )
    project = h.Projection(rows, data, receipt["bridge"])
    stamps = rows.race_date.map(h.study.prior._anchor)
    baseline = {stage: np.full_like(data["raw"], np.nan) for stage in STAGES}
    keys = [*h.KEYS, *hi.EVENTS]
    outputs, folds, warmup = {}, {}, {}
    with patch.object(early.research, "_form", project.form):
        for anchor in h.ANCHORS:
            if anchor.year < 2021:
                continue
            mask = stamps.eq(anchor).to_numpy()
            card = rows.loc[mask].reset_index(drop=True)
            raw = data["raw"][mask]
            coef = h.vintage(anchor.year, pins) if anchor.year < 2024 else frozen
            control, held = h.checked(card, raw, coef, project)
            for stage in STAGES:
                baseline[stage][mask] = control[stage]
            if anchor.year < 2024:
                warmup[str(anchor)] = {k: len(v) for k, v in held.items()}
                continue
            assert not any(held.values())
            fold, proof = hi.sample(rows, data, anchor)
            assert fold.rows.race_date.max() <= proof["cutoff"] < str(anchor)
            beta = hold.train(
                fold, frozen[1], earlier["folds"][str(anchor)]["beta"]["separate"]
            )["refit"]
            np.testing.assert_array_equal(
                beta, old["folds"][str(anchor)]["beta"]["refit"]
            )
            with hold.overlay(beta, frozen[1]):
                refit, held = h.checked(card, raw, frozen, project)
            assert not any(held.values())
            past = rows.race_date.between(proof["lower"], proof["cutoff"]).to_numpy()
            history = rows.loc[past].reset_index(drop=True)
            info = folds[str(anchor)] = dict(
                fit=proof, beta=beta.tolist(), direct={}, changes={}
            )
            for stage in STAGES:
                base = control[stage]
                previous = hold.lock(card, base, refit[stage])
                np.testing.assert_array_equal(
                    previous, hold.lock(card.assign(**h.PROBE), base, refit[stage])
                )
                matched = (
                    refs[stage]
                    .loc[refs[stage].race_id.isin(card.race_id)]
                    .reset_index(drop=True)
                )
                pd.testing.assert_frame_equal(
                    card[keys], matched[keys], check_dtype=False, check_exact=True
                )
                for prefix, arr in [("base", base), ("new", previous)]:
                    np.testing.assert_array_equal(
                        hv.paid(card, arr),
                        matched[[prefix + "_" + name for name in hi.EVENTS]],
                    )
                starts = baseline[stage][past]
                assert np.isfinite(starts).all()
                fitted = direct(history, starts)
                info["direct"][stage] = fitted
                feed = card[["race_id", "jump_starts", "idm"]]
                answers = update(feed, base, previous, fitted["beta"])
                probe = update(feed.assign(**h.PROBE), base, previous, fitted["beta"])
                for method, forecast in answers.items():
                    np.testing.assert_array_equal(forecast, probe[method])
                    key = method + "_idm_" + stage
                    changed = forecast[:, 0] != base[:, 0]
                    info["changes"][key] = dict(
                        races=card.race_id[changed].nunique(),
                        runners=int(changed.sum()),
                    )
                    frame = card[keys].copy()
                    for prefix, arr in [("base", base), ("new", forecast)]:
                        frame[[prefix + "_" + name for name in hi.EVENTS]] = hv.paid(
                            card, arr
                        )
                    outputs.setdefault(key, []).append(frame)
            print(anchor, info["direct"]["v7"], flush=True)

    files = {}
    for key, pieces in outputs.items():
        result = pd.concat(pieces, ignore_index=True)
        pd.testing.assert_frame_equal(
            result[keys], refs["v7"][keys], check_dtype=False, check_exact=True
        )
        path = OUT / (key + ".parquet")
        result.to_parquet(path, index=False)
        files[key] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                inputs=receipt["input_sha"],
                files=files,
                sources=pins,
                script_sha=c.file_sha(__file__),
                warmup=warmup,
                odds_invariant=True,
                current_and_legacy_verified=True,
                folds=folds,
                production_changed=False,
                plan=PLAN,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()

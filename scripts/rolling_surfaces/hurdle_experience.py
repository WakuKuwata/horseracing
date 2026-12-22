"""Half-year JRDB hurdle specialists, trained without market data."""

from datetime import timedelta
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_novice as n
from . import hurdle_novice_inputs as i

h, w, c = n.h, n.w, n.c
OUT = n.OUT.with_name("rolling-hurdle-experience-v1")
DESIGNS = ("growth", "joint")
ARMS = {
    f"{group}_{design}_{factor}": (group, design, factor)
    for group, design, factor in product(
        ("split", "pooled", "partial"), (*DESIGNS, "mix"), ("full", "shrink", "byrank")
    )
}
PLAN = dict(
    arms=list(ARMS),
    features=i.BLOCKS,
    l2=n.L2,
    training="3 years to D-8 before each Jan/Jul 2022-26. Same offset and targets as novice. Remove constant terms in split fits.",
    scores="partial averages pooled and split logits. mix averages growth and joint logits. Both weights .5.",
    shrink="Per experience squared aggregate error / (squared aggregate error + day-cluster variance). shrink uses shared utility 1/.8/.65/0; byrank shrinks each adjacent logit contrast using cumulative win/top2/top3 error.",
    decision="Strictly lower all 4 vs incumbent in 2024-26 pooled and each year plus lower pooled absolute target win bias; require all 4 and no worse target win bias in 2022-23 pooled. Inspect latest year, uncertainty and previous growth. Dates reused. No deployment.",
    novice=c.file_sha(n.__file__),
    source=c.file_sha(i.__file__),
)


def history(pins):
    # Earlier two years supply training history for the additional 2022-23 check.
    proof = c.sealed(c.read(n.OUT / "inputs.json"), "input_sha")
    assert proof["sha"] == c.file_sha(n.OUT / "panel.parquet")
    assert proof["plan"] == n.PLAN and proof["odds_invariant"]
    rows, data, receipt = w.hv.load(h.OUT)
    assert proof["inputs"] == receipt["input_sha"]
    jumps, flat = i.sources(receipt, pins)
    _, _, frozen, _ = h.s.graph._frozen(pins)
    project = h.Projection(rows, data, receipt["bridge"])
    stamps = rows.race_date.map(h.study.prior._anchor)
    parts = []
    with patch.object(h.early.research, "_form", project.form):
        for day in h.ANCHORS:
            mask = stamps.eq(day)
            card = rows.loc[mask].reset_index(drop=True)
            coef = h.vintage(day.year, pins) if day.year < 2024 else frozen
            control, held = h.checked(card, data["raw"][mask], coef, project)
            if day.year >= 2024:
                assert not any(held.values())
            block = card[
                n.K
                + [
                    "jump_starts",
                    "idm",
                    "field_size",
                    "distance",
                    "flat_starts",
                    "win",
                    "top2",
                    "top3",
                    "place",
                    "place_training_eligible",
                ]
            ].copy()
            block[n.H] = control["v7"]
            parts.append(block)
    z = pd.concat(parts, ignore_index=True)
    z["target"] = n.protect.eligible(z)
    target = z.loc[z.target, n.K + ["jump_starts", "distance", "flat_starts"]]
    x = i.project(target, jumps, flat.loc[flat.horse_id.isin(target.horse_id)])
    z = z.join(x)
    old = pd.read_parquet(n.OUT / "panel.parquet")
    pd.testing.assert_frame_equal(
        z.loc[z.race_date.ge("2021"), old.columns].reset_index(drop=True),
        old,
        check_exact=True,
        check_dtype=False,
    )
    return z


def reliability(e, days):
    # Estimate the variance of the residual sum, preserving within-day dependence.
    total = e.sum(axis=0)
    cluster = pd.DataFrame(e - e.mean(axis=0)).groupby(np.asarray(days)).sum()
    d = len(cluster)
    assert d > 1
    variance = (cluster.to_numpy() ** 2).sum(axis=0) * d / (d - 1)
    denom = total**2 + variance
    factor = np.divide(total**2, denom, out=np.zeros_like(denom), where=denom > 0)
    assert np.all((0 <= factor) & (factor <= 1))
    return dict(
        error=total.tolist(), variance=variance.tolist(), factor=factor.tolist()
    )


def train(learn):
    models = {}
    for label, sub in [
        ("pooled", learn),
        ("1", learn.loc[learn.jump_starts.eq(1)]),
        ("2", learn.loc[learn.jump_starts.eq(2)]),
    ]:
        assert sub.race_date.map(h.study.prior._anchor).nunique() == 6
        fits = {}
        for design in DESIGNS:
            cols = n.DESIGNS[design]
            if label != "pooled":
                cols = [k for k in cols if sub[k].nunique() > 1]
            with patch.dict(n.DESIGNS, {design: cols}):
                fits[design] = n.train(sub, design)
        e = sub[["win", "top2", "top3"]].to_numpy(float) - sub[n.H].to_numpy(float)
        residual = np.column_stack([e @ [0.2, 0.15, 0.65], e])
        models[label] = dict(
            fits=fits,
            rows=len(sub),
            wins=int(sub.win.sum()),
            days=sub.race_date.nunique(),
            first=sub.race_date.min(),
            last=sub.race_date.max(),
            **reliability(residual, sub.race_date),
        )
    return models


def predict(feed, models):
    assert not set(feed) & set(n.EVENTS + ["top3"])
    active = n.protect.eligible(feed)
    per_group = {}
    scale = np.zeros((len(feed), 4))
    for group in ("pooled", "split"):
        values = {d: np.zeros((len(feed), 4)) for d in DESIGNS}
        for label in ["pooled"] if group == "pooled" else ["1", "2"]:
            idx = (
                active
                if label == "pooled"
                else active & feed.jump_starts.eq(int(label))
            )
            for d, fit in models[label]["fits"].items():
                values[d][idx] = n.matrix(feed.loc[idx], fit) @ np.array(fit["beta"])
            if label != "pooled":
                scale[idx] = models[label]["factor"]
        per_group[group] = values
    per_group["partial"] = {
        d: (per_group["pooled"][d] + per_group["split"][d]) / 2 for d in DESIGNS
    }
    for values in per_group.values():
        values["mix"] = (values["growth"] + values["joint"]) / 2
    base = feed[n.H].to_numpy(float)
    unchanged = ~active.groupby(feed.race_id).transform("any")
    for name, (group, design, factor) in ARMS.items():
        raw = per_group[group][design]
        if factor == "shrink":
            raw = raw * scale[:, :1]
        if factor == "byrank":
            gaps = -np.diff(raw, axis=1) * scale[:, 1:]
            raw = np.column_stack(
                [gaps[:, ::-1].cumsum(axis=1)[:, ::-1], np.zeros(len(raw))]
            )
        assert not raw[~active].any()
        out = n.balance(base, raw, feed.race_id)
        np.testing.assert_array_equal(out[unchanged], base[unchanged])
        yield name, out


def check_controls(name, frame):
    if name not in ("pooled_growth_full", "pooled_joint_full"):
        return
    key = ARMS[name][1]
    proof = c.sealed(c.read(n.OUT / "report.json"), "report_sha")
    path = n.OUT / (key + ".parquet")
    assert proof["files"][key] == c.file_sha(path)
    main = frame.race_date.ge("2024")
    pd.testing.assert_frame_equal(
        frame.loc[main].reset_index(drop=True),
        pd.read_parquet(path),
        check_dtype=False,
        rtol=0,
        atol=1e-12,
    )
    if key == "growth":
        path = n.OUT / "early/growth.parquet"
        early = c.sealed(c.read(n.OUT / "early/report.json"), "report_sha")
        assert early["predictions"] == c.file_sha(path)
        pd.testing.assert_frame_equal(
            frame.loc[~main].reset_index(drop=True),
            pd.read_parquet(path),
            check_dtype=False,
            rtol=0,
            atol=1e-12,
        )


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert PLAN == c.read(OUT / "plan.json")
    pins = {}
    z = history(pins)
    stamps = z.race_date.map(h.study.prior._anchor)
    folds, output = {}, {k: [] for k in ARMS}
    for day in h.ANCHORS:
        if day.year < 2022:
            continue
        start, cutoff = (
            str(day.replace(year=day.year - 3)),
            str(day - timedelta(days=8)),
        )
        learn = z.loc[z.target & z.race_date.between(start, cutoff)]
        test = z.loc[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= cutoff < test.race_date.min()
        models = train(learn)
        folds[str(day)] = dict(
            start=start, cutoff=cutoff, models=models, test=int(test.target.sum())
        )
        feed = test[["race_id", "jump_starts", "idm", *n.H, *n.FEATURES]]
        assert test.target.equals(n.protect.eligible(feed))
        probe = dict(predict(feed.assign(**h.PROBE), models))
        frame = test[n.K + n.EVENTS].copy()
        frame[["base_" + k for k in n.EVENTS]] = w.hv.paid(
            test, test[n.H].to_numpy(float)
        )
        for name, pred in predict(feed, models):
            np.testing.assert_array_equal(probe[name], pred)
            block = frame.copy()
            block[["new_" + k for k in n.EVENTS]] = w.hv.paid(test, pred)
            output[name].append(block)
        print(day, len(learn), len(test), flush=True)
    assert len(folds) == 10
    profile = z.loc[
        z.race_date.ge("2022"), n.K + ["jump_starts", "target"]
    ].reset_index(drop=True)
    profile.to_parquet(OUT / "profile.parquet", index=False)
    files = {}
    for name, parts in output.items():
        frame = pd.concat(parts, ignore_index=True)
        pd.testing.assert_frame_equal(frame[n.K], profile[n.K], check_exact=True)
        check_controls(name, frame)
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                folds=folds,
                files=files,
                pins=pins,
                profile=c.file_sha(OUT / "profile.parquet"),
                plan=PLAN,
                code=c.file_sha(__file__),
                odds_invariant=True,
                production_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()

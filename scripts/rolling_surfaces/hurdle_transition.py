"""Locked one-start replication and two-start progress models, no market inputs."""

from datetime import timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from . import hurdle_transition_history as archive
from . import hurdle_experience_attribution as fixed

OUT, c, h, n, prev = archive.OUT, archive.c, archive.h, archive.n, archive.prev
i, hv = prev.i, prev.w.hv
SURPRISE = ["rank_residual", "podium_residual"]
FORM = ["relative_time", "late_progress", "rival_adjusted", "completion_transition"]
BLOCKS = {"surprise": SURPRISE, "form": FORM, "combined": SURPRISE + FORM}
ARMS = ["only_one", *BLOCKS, *["one_" + b for b in BLOCKS]]
PLAN = dict(
    arms=ARMS,
    blocks=BLOCKS,
    l2=n.L2,
    one=fixed.MODEL,
    one_source=c.file_sha(fixed.__file__),
    trainer=c.file_sha(prev.__file__),
    training="Each Jan/Jul 2018-26. Trailing 3 years through D-8, previous races observed through D-7. Same offset and eligibility as fixed only_one.",
    two="No intercept, ridge multinomial offset with common 1/.8/.65/0 utility. Standardize observed changes on training only. Surprise unavailable for incomplete OOF pairs. Missing features give zero contribution.",
    test="2018 outside previous specialist training and scores. 2019-21 additional earlier comparison. 2022-23 and 2024-26 already examined. Earlier studies include 2018.",
    decision="All 4 errors must fall vs matched control in 2018, pooled 2019-21, 2022-23 and 2024-26. Inspect annual variation and target bias. For combinations compare against only_one too. No activation.",
)


def changes(q, jumps, past):
    # The archived predictions belong to each earlier race and predate its results.
    a = jumps.merge(past, on=n.K, how="left", validate="one_to_one").sort_values(
        ["horse_id", "race_date"]
    )
    complete = a.finish_order.notna()
    merit = 1 - (a.finish_order - 1) / (a.field_size - 1)
    a["done"] = complete.astype(float)
    a["rank_residual"] = merit - a.expected_rank
    a["podium_residual"] = sum(
        (a.finish_order.le(k).fillna(False).astype(float) - a["raw" + str(k)]) * w
        for k, w in enumerate([0.2, 0.15, 0.65], 1)
    )
    sec = a.seconds.where(a.seconds.between(140, 430))
    a["relative_time"] = (
        (sec.groupby(a.race_id).transform("median") - sec) * 1000 / a.distance
    ).clip(-10, 10)
    a["late_progress"] = merit - a.late
    a["merit"] = merit
    prior, _, _ = i.memory(a, a, 3)
    last = prior("merit")
    ability = pd.Series(
        (np.nansum(last, axis=1) + 1) / (np.isfinite(last).sum(axis=1) + 2),
        index=a.index,
    )
    rivals = ability.groupby(a.race_id)
    a["rival_adjusted"] = merit + (rivals.transform("sum") - ability) / (
        rivals.transform("size") - 1
    ).clip(lower=1)
    take, valid, _ = i.memory(q, a, 3)
    assert (valid.sum(1) == 2).all()
    features = pd.DataFrame(index=q.index)
    for key in SURPRISE + FORM:
        both = take("done" if key == "completion_transition" else key)
        features[key] = both[:, 0] - both[:, 1]
    assert not np.isinf(features.to_numpy(float)).any()
    return features


def make_panel(pins):
    z = prev.history(pins)
    proof = c.sealed(c.read(OUT / "archive.json"), "archive_sha")
    assert (
        proof["sha"] == c.file_sha(OUT / "archive.parquet") and proof["odds_invariant"]
    )
    assert proof["code"] == c.file_sha(archive.__file__)
    old = pd.read_parquet(OUT / "archive.parquet")
    old["target"] = n.protect.eligible(old)
    prior = []
    for folder in [hv.OUT, h.OUT]:
        rows, data, receipt = hv.load(folder)
        pins[str(folder / "inputs.json")] = c.file_sha(folder / "inputs.json")
        if folder == hv.OUT:
            assert receipt["input_sha"] == proof["source"]
        for day, fold in receipt["root_folds"].items():
            assert fold["calibration_last"] <= str(
                pd.Timestamp(day).date() - timedelta(days=8)
            )
        raw = data["raw"]
        chunks = []
        for race, group in rows.groupby("race_id", sort=False):
            p = raw[group.index, 0]
            expected = ((p[:, None] / (p[:, None] + p)).sum(1) - 0.5) / (len(group) - 1)
            chunks.append(
                group[n.K].assign(
                    expected_rank=expected,
                    **{"raw" + str(k + 1): raw[group.index, k] for k in range(3)},
                )
            )
        prior.extend(chunks)
    past = pd.concat(prior, ignore_index=True)
    jumps, flat = i.sources(receipt, pins)
    target = old.loc[old.target, n.K + ["jump_starts", "distance", "flat_starts"]]
    old = old.join(
        i.project(target, jumps, flat.loc[flat.horse_id.isin(target.horse_id)])
    )
    panel = pd.concat([old[z.columns], z], ignore_index=True)
    assert panel.target.equals(n.protect.eligible(panel))
    assert not panel[n.K].duplicated().any()
    q = panel.loc[panel.target & panel.jump_starts.eq(2), n.K]
    x = changes(q, jumps, past)
    for year in range(2018, 2027):
        sample = q.loc[q.race_date.str.startswith(str(year))].head(10)
        limit = str(pd.Timestamp(sample.race_date.max()).date() - timedelta(days=7))
        trimmed = changes(
            sample.assign(**h.PROBE),
            jumps.loc[jumps.race_date <= limit],
            past.loc[past.race_date <= limit],
        )
        pd.testing.assert_frame_equal(trimmed, x.loc[sample.index], check_exact=True)
    return panel.join(x)


def fit_two(learn, columns):
    keep = learn[columns].notna().any(axis=1)
    z = learn.loc[keep]
    fit = dict(
        features=columns,
        center=z[columns].mean().tolist(),
        scale=z[columns].std(ddof=0).clip(lower=1e-6).tolist(),
        rows=len(z),
    )
    x = n.matrix(z, fit)[:, 1:]
    offset = np.log(n.mass(z[n.H].to_numpy(float)))
    y = n.mass(z[["win", "top2", "top3"]].to_numpy(float))
    weights = np.array([1.0, 0.8, 0.65, 0.0])

    def loss(b):
        logits = offset + (x @ b)[:, None] * weights
        value = (logsumexp(logits, axis=1) - (y * logits).sum(1)).mean() + n.L2 * (
            b @ b
        ) / 2
        grad = x.T @ ((softmax(logits, axis=1) - y) @ weights) / len(z) + n.L2 * b
        return value, grad

    result = minimize(
        loss,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-14},
    )
    assert result.success and np.max(abs(result.jac)) < 1e-6
    return dict(**fit, beta=(result.x[:, None] * weights).tolist())


def predict(feed, models, two):
    assert not set(feed) & set(n.EVENTS + ["top3"])
    active = n.protect.eligible(feed)
    first = active & feed.jump_starts.eq(1)
    second = active & feed.jump_starts.eq(2)
    one = np.zeros((len(feed), 4))
    fit = models["1"]["fits"]["growth"]
    s = n.matrix(feed.loc[first], fit) @ np.asarray(fit["beta"])
    gaps = -np.diff(s, axis=1) * np.asarray(models["1"]["factor"][1:])
    one[first, :3] = gaps[:, ::-1].cumsum(axis=1)[:, ::-1]
    corrections = {"only_one": one}
    for name, fit in two.items():
        delta = np.zeros_like(one)
        delta[second] = n.matrix(feed.loc[second], fit)[:, 1:] @ np.asarray(fit["beta"])
        corrections[name] = delta
        corrections["one_" + name] = one + delta
    base = feed[n.H].to_numpy(float)
    result = {
        key: n.balance(base, raw, feed.race_id) for key, raw in corrections.items()
    }
    with patch.object(prev, "ARMS", {fixed.MODEL: prev.ARMS[fixed.MODEL]}):
        reference = dict(prev.predict(feed, models))[fixed.MODEL]
    np.testing.assert_array_equal(result["only_one"], reference)
    return result


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    old = c.sealed(c.read(prev.OUT / "report.json"), "report_sha")
    assert old["code"] == PLAN["trainer"] and old["plan"] == prev.PLAN
    pins = {}
    z = make_panel(pins)
    stamps = z.race_date.map(h.study.prior._anchor)
    folds, output = {}, {k: [] for k in ARMS}
    for day in hv.DATES:
        if day.year < 2018:
            continue
        start = str(day.replace(year=day.year - 3))
        end = str(day - timedelta(days=8))
        learn = z.loc[z.target & z.race_date.between(start, end)]
        test = z.loc[stamps.eq(day)].reset_index(drop=True)
        assert learn.race_date.max() <= end < test.race_date.min()
        models = prev.train(learn)
        if day.year >= 2022:
            previous = old["folds"][str(day)]["models"]["1"]
            for key in ["beta", "center", "scale"]:
                np.testing.assert_allclose(
                    previous["fits"]["growth"][key],
                    models["1"]["fits"]["growth"][key],
                    rtol=0,
                    atol=1e-12,
                )
            np.testing.assert_allclose(
                previous["factor"], models["1"]["factor"], rtol=0, atol=1e-12
            )
        models["2"]["factor"] = [0.0] * 4
        two = {
            b: fit_two(learn.loc[learn.jump_starts.eq(2)], cols)
            for b, cols in BLOCKS.items()
        }
        folds[str(day)] = dict(
            start=start,
            cutoff=end,
            first=learn.race_date.min(),
            last=learn.race_date.max(),
            one=models["1"],
            two=two,
        )
        feed = test[
            ["race_id", "jump_starts", "idm", *n.H, *n.FEATURES, *SURPRISE, *FORM]
        ]
        probe = predict(feed.assign(**h.PROBE), models, two)
        for name, pred in predict(feed, models, two).items():
            np.testing.assert_array_equal(pred, probe[name])
            frame = test[n.K + n.EVENTS].copy()
            for tag, a in (("base", test[n.H].to_numpy(float)), ("new", pred)):
                frame[[tag + "_" + k for k in n.EVENTS]] = hv.paid(test, a)
            output[name].append(frame)
        print(day, len(learn), len(test), flush=True)
    assert len(folds) == 18
    profile = z.loc[
        z.race_date.ge("2018"), n.K + ["jump_starts", "target", *SURPRISE, *FORM]
    ].reset_index(drop=True)
    profile.to_parquet(OUT / "profile.parquet", index=False)
    files = {}
    for name, blocks in output.items():
        frame = pd.concat(blocks, ignore_index=True)
        pd.testing.assert_frame_equal(frame[n.K], profile[n.K], check_exact=True)
        path = OUT / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                input_files=pins,
                plan=PLAN,
                folds=folds,
                archive=c.file_sha(OUT / "archive.json"),
                files=files,
                odds_invariant=True,
                profile=c.file_sha(OUT / "profile.parquet"),
                code=c.file_sha(__file__),
                deployment_changed=False,
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()

"""Score locked jump class coefficient experiments after predictions are sealed."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_shrink as m
from . import hurdle_class_scores as prev

OUT, c, n, inp, sc = m.OUT, m.c, m.n, m.inp, prev.sc
KEYS = prev.KEYS


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (sc.s.DOCS / ("hurdle-shrink-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def coefficients(proof):
    for day, fold in proof["folds"].items():
        fits = fold["fits"]
        for k in fits["maiden"]:
            g = fits["common"].get(k, fits["common"]["base"])
            for group, model in [
                ("global", g),
                ("maiden", fits["maiden"][k]),
                ("open", fits["open"][k]),
            ]:
                spec = model["scaler"]
                if "two" not in spec["features"]:
                    continue
                i = spec["features"].index("two")
                coef = model["beta"][i + 1][0]
                mean = spec["center"][i]
                std = spec["scale"][i]
                x = np.clip((1 - mean) / std, -3, 3)
                yield dict(
                    day=day,
                    model=k,
                    group=group,
                    coef=coef,
                    center=mean,
                    scale=std,
                    value=x,
                    effect=coef * x,
                )


def method(k):
    if "scale_" in k:
        return "control"
    if k.startswith(("frozen_", "refit_")):
        return "combine"
    return k.split("_")[0]


def details(names, period, p, y, marks):
    for g in sc.market_scores.GROUPS:
        sel = marks == g
        actual = y[sel].mean(0)
        means = p[:, sel].mean(1)
        for j, name in enumerate(names):
            for i, event in enumerate(n.EVENTS):
                yield dict(
                    model=name,
                    period=period,
                    group=g,
                    metric=event,
                    rows=sel.sum(),
                    forecast=means[j, i],
                    actual=actual[i],
                    error_pp=100 * abs(means[j, i] - actual[i]),
                )


def evaluate(z, probs, marks):
    names = list(probs)
    arr = np.stack(list(probs.values()))
    masks = prev.groups(z)
    rows, focus, market = [], [], []
    for period, a in [*sc.periods(z), *prev.without_first_half(z)]:
        idx = a.index.to_numpy()
        p = arr[:, idx]
        y = a[n.EVENTS].to_numpy(float)
        prices = marks[idx]
        scores = prev.score(p, y, prices)
        # Compare scaling and regularization separately, with matching specialist.
        for j, k in enumerate(names[1:], 1):
            prefix = k.split("limit_")[0] if "limit_" in k else ""
            match = "locked"
            if "limit_" in k and prefix != "frozen_":
                match = prefix + "scale_" + k.split("limit_")[1].split("_")[0]
            if k in (
                "share_fixed",
                "share_joint",
                "refit_share_fixed",
                "refit_share_joint",
            ):
                match = ("refit_" if k.startswith("refit_") else "") + "scale_two"
            changed = np.max(abs(p[j] - p[1]), axis=1) > 1e-12
            row = dict(
                model=k,
                method=method(k),
                period=period,
                rows=len(a),
                races=a.race_id.nunique(),
                market_races=a.race_id[prices != "absent"].nunique(),
                affected=a.race_id[changed].nunique(),
                matched=match,
            )
            for i, key in enumerate(KEYS):
                row[key + "_new"] = scores[j, i]
                row[key + "_base"] = scores[0, i]
                for label, t in [
                    ("", 0),
                    ("delta_", 1),
                    ("old_", 2),
                    ("matched_", names.index(match)),
                ]:
                    row[label + key] = scores[j, i] - scores[t, i]
            rows.append(row)
        if period in prev.PERIODS:
            for label, mask in masks.items():
                sel = mask[idx]
                if sel.any():
                    focus.extend(
                        sc.prev.subset(
                            names, period, label, p[:, sel], y[sel], prices[sel]
                        )
                    )
            market.extend(details(names, period, p, y, prices))
    return pd.DataFrame(rows), focus, market


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(m.__file__) and proof["odds_invariant"]
    assert proof["plan"] == m.PLAN == c.read(OUT / "plan.json")
    assert proof["sha"] == c.file_sha(OUT / "predictions.npz") and proof[
        "history"
    ] == c.file_sha(OUT / "history.parquet")
    parent, prices, frozen = prev.load()
    assert parent["report_sha"] == m.PLAN["parent"]
    z = sc.panel()
    ref = pd.read_parquet(sc.podium.OUT / "anchor.parquet")
    pd.testing.assert_frame_equal(
        ref[n.K + n.EVENTS + inp.BASE], z[n.K + n.EVENTS + inp.BASE]
    )
    with np.load(OUT / "predictions.npz") as data:
        probs = {
            "incumbent": z[inp.BASE].to_numpy(float),
            "locked": data["locked"],
            "previous": data["previous"],
        }
        probs.update({k: data[k] for k in sorted(data.files) if k not in probs})
    ref[sc.b.NEW] = probs["locked"]
    _, market = sc.s.rs.cohorts_for(ref, prices, frozen, True)
    marks = (
        z[n.K]
        .merge(
            market[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one"
        )
        .market_group.fillna("absent")
        .to_numpy()
    )
    d, focus, detail = evaluate(z, probs, marks)
    old = pd.read_csv(prev.OUT / "metrics.csv")
    for key, target in [
        ("locked", m.PLAN["lock"]),
        ("previous", m.PLAN["previous"]),
        ("veteran_only_25", "split_veteran_shared_25"),
        ("veteran_only_50", "split_veteran_shared_50"),
    ]:
        expected = old[old.model.eq(target)].set_index("period")
        np.testing.assert_allclose(
            d[d.model.eq(key)].set_index("period").loc[expected.index, KEYS],
            expected[KEYS],
            rtol=0,
            atol=1e-12,
        )
    decisions = sc.summary(d)
    co = pd.DataFrame(coefficients(proof))
    effect = co.pivot(index=["day", "model"], columns="group", values="effect")
    for key in ["share_fixed", "share_joint"]:
        part = effect.xs(key, level="model")
        np.testing.assert_array_equal(part.maiden, part.open)
        if key == "share_fixed":
            np.testing.assert_array_equal(part.maiden, part["global"])
    files = {
        k: save(k, v)
        for k, v in dict(
            metrics=d, decisions=decisions, focus=focus, market=detail, coefficients=co
        ).items()
    }
    print(
        decisions.groupby("method")[
            [
                "base_blocks",
                "locked_prob_blocks",
                "locked_blocks",
                "locked_all",
                "locked_main",
                "locked_2022-25",
                "locked_latest_year",
                "eligible",
            ]
        ]
        .sum()
        .to_string(),
        flush=True,
    )
    selected = decisions[
        decisions.locked_all
        | decisions.locked_main
        | decisions["locked_2022-25"]
        | decisions.eligible
    ].model.tolist()
    check = sorted(
        set(
            selected
            + [
                "share_fixed",
                "refit_share_fixed",
                "refit_share_joint",
                "refit_limit_two_48",
                "refit_limit_all_48",
                "veteran_only_25",
                "refit_drop_two",
            ]
        )
        - {"previous", "locked"}
    )
    files["sensitivity"] = save(
        "sensitivity",
        prev.sensitivity(
            check, probs, ref, prices, frozen, d.set_index(["model", "period"])
        ),
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(code=c.file_sha(__file__), files=files, report=proof["report_sha"]),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()

"""Paired retrospective comparison of the adopted probabilities since STEP1."""

from pathlib import Path
import pandas as pd
import numpy as np
from . import hurdle_field_scores as hurdle, flat_podium as flat
from .dirt_joint import K, EVENTS, cols, c
from . import flat_podium_score as scores

ROOT = flat.AR
OUT = ROOT / "market-progress-v1"
DOC = c.ROOT / "docs/research"
PICK = "joint_active_full_shared_48_10"


def load(name, file, proof, seal, field):
    folder = ROOT / name
    rec = c.sealed(c.read(folder / proof), seal)
    assert rec[field] == c.file_sha(folder / file) and rec["odds_invariant"]
    return pd.read_parquet(folder / file)


def forecasts():
    path = ROOT / "turf-layers-v1/all_3.parquet"
    assert c.read(ROOT / "turf-three-year-2023-v1/history.json")["inputs"][
        str(path)
    ] == c.file_sha(path)
    before = pd.read_parquet(path)
    turf = load(
        "rolling-flat-podium-v1", "turf.parquet", "turf.json", "fit_sha", "predictions"
    )
    names = ["control_corrected_" + n + "_probability" for n in ("win", "top2", "top3")]
    z = turf.merge(before[K + names], on=K, validate="one_to_one")
    assert len(z) == len(turf) == len(before)
    z[cols("old")] = z[names].to_numpy(float)
    small = z.groupby("race_id").win.transform("size").lt(8)
    z.loc[small, "old_place"] = z.loc[small, "old_top2"]
    base = z[cols("base")].to_numpy(float)
    z[cols("v29")] = base
    z[cols("new")] = base + 0.25 * (z[cols("form_shared_12")].to_numpy(float) - base)
    yield "turf", z, ["old", "v29", "new"]

    b = load(
        "rolling-retention-v1/dirt",
        "predictions.parquet",
        "report.json",
        "report_sha",
        "predictions",
    )
    aux = load(
        "rolling-dirt-top2-v1", "history.parquet", "history.json", "history_sha", "sha"
    )
    a = load(
        "rolling-dirt-win33-v1",
        "predictions.parquet",
        "predictions.json",
        "pred_sha",
        "sha",
    )
    z = b.merge(aux[K + cols("v30") + cols("v32")], on=K, validate="one_to_one").merge(
        a[K + cols("v33")], on=K, validate="one_to_one"
    )
    assert len(z) == len(a) == len(b)
    np.testing.assert_allclose(
        z[cols("v30")], z[cols("history_simple")].to_numpy(float), rtol=0, atol=1e-10
    )
    z[cols("old")] = z[cols("base")].to_numpy(float)
    z[cols("new")] = z[cols("v33")].to_numpy(float)
    np.testing.assert_array_equal(z.v32_win, z.new_win)
    yield "dirt", z, ["old", "v30", "v32", "new"]

    z = pd.read_parquet(hurdle.sc.podium.OUT / "anchor.parquet")
    proof = c.sealed(c.read(hurdle.OUT / "report.json"), "report_sha")
    path = hurdle.OUT / "predictions.npz"
    assert proof["sha"] == c.file_sha(path) and proof["odds_invariant"]
    pd.testing.assert_frame_equal(
        z[K + EVENTS + cols("base")], hurdle.sc.panel()[K + EVENTS + cols("base")]
    )
    z[cols("old")] = z[cols("base")].to_numpy(float)
    with np.load(path) as data:
        z[cols("new")] = data[PICK]
    yield "obstacle", z[z.race_date.ge("2024")].copy(), ["old", "new"]


def groups(p, m):
    return np.select([p > 1.5 * m, p < m * 2 / 3, m > 0], [1, -1, 0], default=2)


def metrics(z, tags):
    first = np.flatnonzero(~z.race_date.duplicated())
    n = len(first)
    w = np.random.default_rng(1528).multinomial(n, np.full(n, 1 / n), size=4000)
    mat = np.vstack([np.ones(n), w])
    y = z[EVENTS].to_numpy(float)
    by = z.groupby("race_id")
    masses = by[EVENTS].sum().to_numpy(float)
    for tag in tags:
        p = z[cols(tag)].to_numpy(float)
        assert p.min() > 0 and p.max() <= 1 and np.diff(p, axis=1).min() >= -1e-12
        np.testing.assert_allclose(by[cols(tag)].sum(), masses, atol=1e-9, rtol=0)
        stats = scores.daily(z, p)
        chosen = z[cols(tag)[0]].eq(by[cols(tag)[0]].transform("max")).to_numpy(bool)
        assert chosen.sum() == int(y[:, 0].sum())
        top = np.add.reduceat(y * chosen[:, None], first, axis=0)
        with np.errstate(invalid="ignore"):
            result = np.column_stack(
                [scores.metrics(mat @ stats), 100 * (mat @ top) / (mat @ stats[:, 3:4])]
            )
        if tag == "old":
            baseline = result
        res = dict(
            model=tag,
            days=n,
            races=z.race_id.nunique(),
            horses=len(z),
            market_races=z.loc[z.group.ne(2), "race_id"].nunique(),
            changed=int(
                (np.abs(p - z[cols("old")].to_numpy(float)) > 1e-10).any(1).sum()
            ),
        )
        for i, k in enumerate(
            scores.METRICS + ["first_win_pct", "first_top2_pct", "first_place_pct"]
        ):
            diff = result[:, i] - baseline[:, i]
            res[k] = result[0, i]
            res[k + "_delta"] = diff[0]
            res[k + "_lo"], res[k + "_hi"] = np.nanquantile(diff[1:], [0.025, 0.975])
        yield res


def sample(z):
    day = z.race_date
    return (
        (z.surface.eq("turf") & day.lt("2026"))
        | (z.surface.eq("dirt") & day.ge("2025-11-02"))
        | z.surface.eq("obstacle")
    )


def returns(q, tag):
    p = q[cols(tag)].to_numpy(float)
    y = q[EVENTS].to_numpy(float)
    odds = q.odds10_win.to_numpy(float)
    res = dict(
        model=tag,
        rows=len(q),
        races=q.race_id.nunique(),
        hits=int(y[:, 0].sum()),
        market=100 * q.market.mean(),
        expected=100 * (p[:, 0] * odds).mean(),
        quote_hits=100 * (y[:, 0] * odds).mean(),
        realized=q.actual_return.mean(),
    )
    for i, k in enumerate(EVENTS):
        res["pred_" + k] = 100 * p[:, i].mean()
        res["actual_" + k] = 100 * y[:, i].mean()
        res["bias_" + k] = 100 * (p[:, i] - y[:, i]).mean()
    return res


def inspect_prices(z, tags):
    m = z[z.market.notna()]
    orig = m[sample(m)].copy()
    orig[cols("old")] = orig[cols("step")].to_numpy(float)
    orig["group"] = groups(orig.old_win, orig.market)
    for key, rows in (("main", m), ("step1", orig)):
        for tag in tags:
            p = rows[cols(tag)[0]]
            dynamic = groups(p, rows.market)
            ev = p * rows.odds10_win
            masks = dict(
                high_old=rows.group.eq(1),
                low_old=rows.group.eq(-1),
                high_now=dynamic == 1,
                low_now=dynamic == -1,
                near_now=dynamic == 0,
                ev100=ev.gt(1),
                ev150=ev.ge(1.5),
                ev100_old=(rows.old_win * rows.odds10_win).gt(1),
            )
            for name, sel in masks.items():
                if np.any(sel):
                    yield dict(period=key, subset=name, **returns(rows.loc[sel], tag))


def build():
    parts = []
    for surface, z, tags in forecasts():
        part = z[K + EVENTS + sum(map(cols, tags), [])].copy()
        part["surface"] = surface
        assert (
            not part.duplicated(K).any()
            and part.race_id.nunique()
            == dict(turf=4465, dirt=4417, obstacle=331)[surface]
        )
        print(surface, len(part), part.race_id.nunique(), flush=True)
        parts.append(part)
    result = pd.concat(parts, ignore_index=True).sort_values(K).reset_index(drop=True)
    result[cols("step")] = result[cols("old")].to_numpy(float)
    registration = c.read(
        ROOT / "stable-v24-longshot-purchase-validation-20261205-v2/registration.json"
    )
    case = next(
        u
        for u in registration["sources"]
        if u["surface"] == "dirt" and u["phase"] == "test"
    )
    assert c.file_sha(case["path"]) == case["file_sha"]
    rows = sample(result) & result.surface.eq("dirt")
    fields = [
        case["winner_column"].replace("win_probability", h + "_probability")
        for h in ("win", "top2", "top3")
    ]
    prior = pd.read_parquet(case["path"], columns=K + EVENTS + fields)
    q = result.loc[rows, K + EVENTS].merge(prior, on=K, validate="one_to_one")
    np.testing.assert_array_equal(q[K], result.loc[rows, K])
    for h in EVENTS:
        np.testing.assert_array_equal(q[h + "_x"], q[h + "_y"])
    q.loc[q.groupby("race_id").horse_id.transform("size").lt(8), fields[2]] = q[
        fields[1]
    ]
    result.loc[rows, cols("step")] = q[fields].to_numpy(float)
    return result


def run():
    OUT.mkdir(exist_ok=True)
    pred = build()
    assert not pred.duplicated(K).any()
    path = OUT / "adopted.parquet"
    pred.to_parquet(path, index=False)
    quotes = OUT / "prices.parquet"
    assert c.sealed(c.read(OUT / "prices.json"), "prices_sha")["sha"] == c.file_sha(
        quotes
    )
    prices = pd.read_parquet(quotes)
    z = pred.merge(
        prices[K + ["odds10_win", "actual_return"]],
        how="left",
        on=K,
        validate="one_to_one",
    )
    np.testing.assert_array_equal(z[K], pred[K])
    inverse = 1 / z.odds10_win
    z["market"] = inverse / inverse.groupby(z.race_id).transform("sum")
    priced = z.market.notna()
    assert priced.groupby(z.race_id).nunique().eq(1).all()
    assert z.win[priced].eq(z.actual_return[priced].gt(0)).all()
    z["group"] = groups(z.old_win, z.market)
    assert z[priced & sample(z)].race_id.nunique() == 3607
    outputs = []
    reports = []
    for surface, q in [*z.groupby("surface"), ("all", z)]:
        tags = ["old", *dict(turf=["v29"], dirt=["v30", "v32"]).get(surface, []), "new"]
        reports.extend(dict(surface=surface, **v) for v in inspect_prices(q, tags))
        for period, sub in [
            ("all", q),
            *q.groupby(q.race_date.str[:4]),
            ("last_year", q[q.race_date.ge("2025-11-02")]),
        ]:
            outputs.extend(
                dict(surface=surface, period=period, **v) for v in metrics(sub, tags)
            )
    a = DOC / "market-progress.csv"
    b = DOC / "market-progress-gap.csv"
    pd.DataFrame(outputs).to_csv(a, index=False)
    pd.DataFrame(reports).to_csv(b, index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                predictions=c.file_sha(path),
                prices=c.file_sha(quotes),
                accuracy=c.file_sha(a),
                groups=c.file_sha(b),
            ),
            "report_sha",
        ),
    )


if __name__ == "__main__":
    run()

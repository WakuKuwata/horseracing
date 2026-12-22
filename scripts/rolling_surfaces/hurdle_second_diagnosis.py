"""Separate first/second errors and check the IDM-band combination on matched cards."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_second_scores as sc
from .hurdle_sustain_robustness import leave_one_out

OUT, n, s = sc.OUT, sc.n, sc.s
PRIMARY = "fixed_second_split_pair"


def forecast(name):
    return pd.read_parquet(OUT / (name + ".parquet"))


def breakdown(market):
    card = (
        pd.read_parquet(OUT / "panel.parquet")
        .query("race_date >= '2018'")
        .reset_index(drop=True)
    )
    fixed = forecast("fixed")
    pair = forecast("fixed_pair")
    z = forecast(PRIMARY)
    pd.testing.assert_frame_equal(card[n.K], z[n.K])
    two = card.jump_starts.eq(2)
    mid = two & card.band.eq(1)
    tied = card.duplicated(["race_id", "idm"], keep=False)
    promoted = card.promoted.eq(1)
    up = mid & (card.op.eq(0) | promoted) & fixed.new_place.gt(fixed.base_place + 1e-12)
    groups = dict(
        two=two,
        other=~two,
        upper=two & card.band.eq(0),
        lower=two & card.band.eq(2),
        mid=mid,
        mid_tied=mid & tied,
        mid_unique=mid & ~tied,
        mid_promoted=mid & promoted,
        mid_maiden=mid & card.op.eq(0),
        mid_up=up,
        mid_up_promoted=up & promoted,
        mid_up_maiden=up & card.op.eq(0),
        mid_near=mid & card.close_loss.eq(1),
        mid_fade=mid & card.faded.gt(0),
        mid_weak_loss=mid & card.lost_weak.gt(0),
    )
    records, contributions, focus = [], [], []
    marked = (
        z[n.K]
        .merge(
            market[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one"
        )
        .market_group
    )
    for period, a in sc.old.prior.periods(z):
        if period.endswith(("H1", "H2")):
            continue
        target = two.loc[a.index]
        target_card = a.race_id.isin(a.loc[target, "race_id"])
        for name, mask in [("target", target), ("target_card", target_card)]:
            b = a[mask]
            w = b.win.eq(1)
            row = dict(
                period=period,
                group=name,
                rows=len(b),
                races=b.race_id.nunique(),
                winners=w.sum(),
            )
            for key, frame, prefix in [
                ("base", b, "base_"),
                ("prior", pair.loc[b.index], "new_"),
                ("new", b, "new_"),
            ]:
                row[key + "_winner_nll"] = -np.log(frame.loc[w, prefix + "win"]).mean()
                errors = []
                for k in n.EVENTS:
                    prob = frame[prefix + k]
                    row[key + "_" + k + "_brier"] = ((prob - b[k]) ** 2).mean()
                    for label in ["model_higher", "model_lower"]:
                        sel = marked.loc[b.index].eq(label)
                        row[label] = sel.sum()
                        errors.append(abs((prob[sel] - b.loc[sel, k]).mean()))
                row[key + "_market_pp"] = 100 * np.mean(errors)
            focus.append(row)
        for label in ["model_higher", "model_lower"]:
            m = a.loc[marked.loc[a.index].eq(label)]
            p = pair.loc[m.index]
            # Decompose the absolute group calibration change using a common secant slope.
            for k in ["top2", "place"]:
                shift = m["new_" + k] - p["new_" + k]
                old = (p["new_" + k] - m[k]).mean()
                new = (m["new_" + k] - m[k]).mean()
                slope = (abs(new) - abs(old)) / (new - old) if new != old else 0.0
                total = 0.0
                for key in ["upper", "mid", "lower", "other"]:
                    sel = groups[key].loc[m.index]
                    change = shift[sel].sum()
                    score = 100 * slope * change / len(m) / 6
                    total += score
                    contributions.append(
                        dict(
                            period=period,
                            market=label,
                            metric=k,
                            group=key,
                            rows=sel.sum(),
                            actual=m.loc[sel, k].sum(),
                            prior=p.loc[sel, "new_" + k].sum(),
                            new=m.loc[sel, "new_" + k].sum(),
                            contribution_pp=score,
                        )
                    )
                np.testing.assert_allclose(
                    total, 100 * (abs(new) - abs(old)) / 6, atol=1e-12, rtol=0
                )
        for group, mask in groups.items():
            b = a[mask.loc[a.index]]
            p = pair.loc[b.index]
            row = dict(
                period=period, group=group, rows=len(b), races=b.race_id.nunique()
            )
            for name, data, prefix in [
                ("actual", b, ""),
                ("base", b, "base_"),
                ("prior", p, "new_"),
                ("new", b, "new_"),
            ]:
                for k in n.EVENTS:
                    row[name + "_" + k] = data[prefix + k].sum()
                row[name + "_second"] = row[name + "_top2"] - row[name + "_win"]
            for name, v, u in [
                ("prior_base", p.new_top2, b.base_top2),
                ("new_prior", b.new_top2, p.new_top2),
                ("new_base", b.new_top2, b.base_top2),
            ]:
                diff = (v - u) * (v + u - 2 * b.top2.astype(float))
                row[name + "_brier"] = diff.mean()
                row[name + "_sum"] = diff.sum()
            win = (p.new_win - b.base_win) * (
                p.new_top2 + b.base_top2 - 2 * b.top2.astype(float)
            )
            row["prior_base_win_sum"] = win.sum()
            row["prior_base_second_sum"] = row["prior_base_sum"] - win.sum()
            for key in ["top2", "place"]:
                for which, pred in [
                    ("prior", p["new_" + key]),
                    ("base", b["base_" + key]),
                ]:
                    row["new_" + which + "_" + key] = (
                        (b["new_" + key] - b[key]) ** 2 - (pred - b[key]) ** 2
                    ).mean()
            records.append(row)
    sc.save("contributions", contributions)
    sc.save("focus", focus)
    return records


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = sc.load()
    ev = sc.c.sealed(sc.c.read(OUT / "scores.json"), "evaluation_sha")
    assert ev["training"] == proof["report_sha"] and ev["code"] == sc.c.file_sha(
        sc.__file__
    )
    assert ev["files"]["metrics"] == sc.c.file_sha(OUT / "metrics.csv")
    metrics = pd.read_csv(OUT / "metrics.csv").set_index(["model", "period"])
    results = []
    for model in [PRIMARY, "fixed_second_split", "agreement_second_split_pair"]:
        z = forecast(model)
        ref = forecast(sc.reference(model))
        _, y = s.rs.cohorts_for(z, prices, frozen, True)
        if model == PRIMARY:
            sc.save("slices", breakdown(y))
        prev = y.merge(
            ref[n.K + sc.model.NEW], on=n.K, how="left", validate="one_to_one"
        )
        prev[["control_corrected_" + k for k in n.EVENTS]] = prev[
            sc.model.NEW
        ].to_numpy()
        prev.index = y.index
        alt = z.copy()
        alt[["base_" + k for k in n.EVENTS]] = ref[sc.model.NEW].to_numpy()
        for period, a in sc.old.prior.periods(z):
            if period not in sc.PERIODS:
                continue
            g = y[y.race_id.isin(a.race_id)]
            draws = sc.old.samples(a, g)
            for control, b, q, prefix in [
                ("incumbent", a, g, ""),
                (sc.reference(model), alt.loc[a.index], prev.loc[g.index], "delta_"),
            ]:
                loss = s.measures(b, q)
                src = metrics.loc[(model, period)]
                np.testing.assert_allclose(
                    [loss[k] for k in sc.KEYS],
                    [src[prefix + k] for k in sc.KEYS],
                    atol=1e-12,
                    rtol=0,
                )
                ex = leave_one_out(b, q)
                valid = (
                    ex[sc.KEYS if not prefix else sc.KEYS[1:]].lt(-1e-12).all(axis=1)
                )
                results.append(
                    dict(
                        model=model,
                        control=control,
                        period=period,
                        **loss,
                        **sc.old.intervals(b, q, draws),
                        loo_pass=valid.sum(),
                        **{"loo_" + k: int(ex[k].lt(-1e-12).sum()) for k in sc.KEYS},
                    )
                )
    sc.save("sensitivity", results)


if __name__ == "__main__":
    run()

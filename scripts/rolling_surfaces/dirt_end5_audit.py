"""Read-only audit of all January / July correction comparisons and score tables."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from . import dirt_joint_audit as audit
from .dirt_win33_audit import KEY, Y, DIRECT, enumerate_orders, cols, c

PREV = audit.ROOT
ROOT = PREV.parent / "rolling-dirt-end5-v1"
OUT = ROOT / "audit"
DOC = c.ROOT / "docs/research/dirt-end5.csv"
DECISIONS = DOC.with_name("dirt-end5-decisions.csv")
REFS = ["v33", "end5"]
HALVES = {str(d.date()) for d in pd.date_range("2024-01", "2026-07", freq="6MS")}


def locked():
    """Construct end5 independently from distinct ordered triples of race runners."""
    source = audit.anchor()
    root = PREV / "ablation"
    previous = c.sealed(c.read(PREV / "audit/audit.json"), "audit_sha")
    assert previous["controls"]["scores"] == c.file_sha(
        audit.DOC.with_name("dirt-joint-controls.csv")
    )
    z = source.copy()
    for base, fields in [(audit.PREVIOUS, ["logit1"]), (DIRECT, ["logit2", "logit3"])]:
        proof = c.sealed(c.read(base / "stage.json"), "stage_sha")
        f = base / "stage.parquet"
        assert c.file_sha(f) == proof["sha"] and proof["odds_invariant"]
        z = z.merge(
            pd.read_parquet(f, columns=KEY + fields), on=KEY, validate="one_to_one"
        )
    proof = c.sealed(c.read(root / "predictions.json"), "control_sha")
    upstream = c.sealed(c.read(root / "zero.json"), "up_sha")
    assert proof["upstream"] == upstream["up_sha"]
    assert proof["odds_invariant"] and upstream["odds_invariant"]
    assert proof["sha"] == c.file_sha(root / "predictions.parquet")
    assert upstream["sha"] == c.file_sha(root / "zero.parquet")
    assert (
        proof["code"]
        == upstream["code"]
        == c.file_sha(Path(__file__).with_name("dirt_joint_zero.py"))
    )
    for day, models in proof["folds"].items():
        last = pd.Timestamp(day) - pd.Timedelta(days=8)
        assert pd.Timestamp(models["last"]) <= last
        if day in HALVES:
            rec = models["specialists"]
            assert pd.Timestamp(rec["last"]) <= last
            for event in ("second", "third"):
                assert not any(
                    "odds" in label or label in Y for label in rec[event]["features"]
                )
    for group in ("conversion", "legacy"):
        for stamp, record in upstream[group].items():
            assert pd.Timestamp(record["last"]) <= pd.Timestamp(stamp) - pd.Timedelta(
                days=8
            )
    z = z.merge(
        pd.read_parquet(root / "predictions.parquet"), on=KEY, validate="one_to_one"
    )
    np.testing.assert_array_equal(z[KEY], source[KEY])
    p = z[cols("zero")].to_numpy(float)
    target = p.copy()
    active = z.field_size.ge(8).to_numpy(bool)
    exp = np.exp(z.logit1)
    target[active, 0] = (exp / exp.groupby(z.race_id).transform("sum")).to_numpy(float)[
        active
    ]
    raw = enumerate_orders(z, target)
    direct = p.copy()
    direct[active] = 0.95 * p[active] + 0.05 * raw[active]
    left = source[cols("v33_joint5")].to_numpy(float) + 0.95 * (
        p - source[cols("v33")].to_numpy(float)
    )
    gap = float(np.max(np.abs(direct - left)))
    assert gap < 1e-13
    source[cols("end5")] = direct
    return source, dict(
        proof=proof["control_sha"],
        rows=len(z),
        races=int(z.race_id.nunique()),
        max_diff=gap,
    )


def read(name):
    return c.sealed(c.read(ROOT / (name + ".json")), "sha256")


def gradients(panel, x, coeff, penalty):
    """Evaluate the score equation at the saved coefficients, without refitting."""
    raw = np.log(np.maximum(panel.mass, 1e-14)) + x @ coeff
    grad = x.T @ (softmax(raw, axis=1) - panel.outcomes) / len(raw) + penalty * coeff
    return float(abs(grad).max())


def verify_upper():
    """Verify fit dates, vintage coefficients, three-year identity and KKT residuals."""
    from . import dirt as d
    from . import retention_inputs as ri

    plan = read("plan")
    fit = read("fit")
    assert plan["code"] == c.file_sha(Path(__file__).with_name("dirt_end5_fit.py"))
    assert fit["plan"] == plan["sha256"] and fit["odds_invariant"]
    assert set(fit["folds"]) == HALVES
    old = c.sealed(c.read(PREV / "ablation/zero.json"), "up_sha")
    assert old["up_sha"] == plan["prior"]
    assert fit["sha"] == c.file_sha(ROOT / "upstream.parquet")
    data = pd.read_parquet(ROOT / "upstream.parquet")
    assert not data.duplicated(KEY).any()
    assert not any("odds" in k for k in data)
    summary = {}
    for day, row in sorted(fit["folds"].items()):
        year = int(day[:4])
        vintage = d.fixed(year) if year < 2025 else d.deployed()
        assert row["vintage"] == d.record(vintage)
        assert set(row["windows"]) == {"1", "2", "3"}
        assert row["windows"]["3"]["coeff"] == old["legacy"][day]["coeff"]
        summary[day] = {}
        for n, model in row["windows"].items():
            start = str((pd.Timestamp(day) - pd.DateOffset(years=int(n))).date())
            stop = str((pd.Timestamp(day) - pd.Timedelta(days=8)).date())
            sample = data[data.race_date.between(start, stop)]
            assert (
                sample.race_date.min() == model["first"]
                and sample.race_date.max() == model["last"]
            )
            assert sample.race_id.nunique() == model["races"]
            assert sample.race_date.str[:7].nunique() == int(n) * 12
            for layer, params in model["coeff"].items():
                assert (
                    np.shape(params) == np.shape(row["vintage"][layer])
                    and np.isfinite(params).all()
                )
            summary[day][n] = dict(
                first=model["first"], last=model["last"], races=model["races"]
            )
    cards, _, _, opp, _ = d.load()
    blocks = []
    with patch.object(d.g.dirt.parents, "_panel", d.stock._panel):
        for day in pd.date_range("2021-01", "2026-01", freq="6MS"):
            key = str(day.date())
            stop = str((day + pd.DateOffset(months=6)).date())
            rows = data[
                data.race_date.between(key, stop, inclusive="left")
            ].reset_index(drop=True)
            f = old["legacy"].get(key)
            coeff = d.stock._from_weights(f["coeff"]) if f else d.fixed(day.year)
            q = ri.v.frame(rows, rows[d.cols("v7")].to_numpy(float))
            card, _, _ = d.g.dirt.parents._project(q, cards)
            draw = d.g.dirt.parents._draw(card, q, coeff.draw)
            pace = d.g.dirt._pace(q, card, draw, coeff.pace)
            rows[d.cols("v8")] = draw
            rows[d.cols("v9")] = pace.p
            blocks.append(rows)
    whole = pd.concat(blocks, ignore_index=True)
    p7, p8, p9 = [
        d.stock.PriorFitPanel(whole, whole[d.cols(stage)].to_numpy(float))
        for stage in ("v7", "v8", "v9")
    ]
    card, draw, pace = d.g.dirt.parents._project(p7, cards)
    terms = d.g._opponent(p9, card, opp)
    for day, model in fit["folds"].items():
        for n, item in model["windows"].items():
            take = whole.race_date.between(item["first"], item["last"]).to_numpy(bool)
            part = whole[take].reset_index(drop=True)
            check = {}
            for key, stage, x, penalty in [
                ("draw", "v7", draw, d.g.dirt.parents.draw_study.PENALTY),
                ("pace", "v8", pace, 0.04),
                ("opponent", "v9", terms, d.g.product.RECIPE["penalty"]),
            ]:
                q = d.stock.PriorFitPanel(part, part[d.cols(stage)].to_numpy(float))
                check[key] = gradients(
                    q, x[take], np.asarray(item["coeff"][key]), penalty
                )
            summary[day][n]["gradient"] = check
    err = max(
        max(model["gradient"].values())
        for stamp in summary.values()
        for model in stamp.values()
    )
    print("gradient max", err, flush=True)
    assert err < 1e-4
    return dict(fit=fit["sha256"], folds=summary, max_gradient=err)


def replay_check():
    """Check intervention masks and exercise uncached modules on real 2025H2 cards."""
    from . import dirt as d
    from . import retention_inputs as ri

    fit = read("fit")
    rules = read("rules")
    replay = read("replay")
    assert fit["sha256"] == rules["fit"] and rules["sha256"] == replay["rules"]
    assert rules["code"] == c.file_sha(Path(__file__).with_name("dirt_end5_replay.py"))
    assert replay["odds_invariant"] and set(replay["files"]) == HALVES
    layers = ["draw", "pace", "opponent", "incident"]
    expect = {
        "vintage": [0] * 4,
        "control": [3] * 4,
        "all_1": [1] * 4,
        "all_2": [2] * 4,
    }
    for layer in layers:
        for window in (0, 1, 2):
            expect[f"{layer}_{window}"] = [window if layer == k else 3 for k in layers]
    assert rules["rules"] == expect
    timeline = pd.read_parquet(PREV / "ablation/zero.parquet")
    for key, digest in replay["files"].items():
        path = ROOT / (key + ".parquet")
        assert digest == c.file_sha(path)
        last = str((pd.Timestamp(key) + pd.DateOffset(months=6)).date())
        rows = timeline[
            timeline.race_date.between(key, last, inclusive="left")
        ].reset_index(drop=True)
        pred = pd.read_parquet(path)
        assert not pred.duplicated(KEY).any()
        np.testing.assert_array_equal(rows[KEY], pred[KEY])
        fields = [k for k in rows if k not in KEY]
        np.testing.assert_array_equal(
            pred[["control_" + k for k in fields]], rows[fields]
        )
        for layer in layers:
            for win in (0, 1, 2):
                name = f"{layer}_{win}"
                assert (pred[name + "_new_place"] != pred.control_new_place).any()
    stamp = "2025-07-01"
    value = fit["folds"][stamp]
    z = pd.read_parquet(ROOT / "upstream.parquet")
    z = z[z.race_date.between(stamp, "2025-12-31")]
    ids = z.groupby("race_id", sort=False).size().reset_index(name="size")
    test = ids[ids["size"].ge(8)].drop_duplicates("size").race_id
    batch = z[z.race_id.isin(test)].reset_index(drop=True)
    saved = pd.read_parquet(ROOT / (stamp + ".parquet"))
    actual = batch[KEY].merge(saved, on=KEY, validate="one_to_one")
    assert len(actual) == len(batch)
    cards, _, _, opp, form = d.load()
    cards = cards[cards.race_id.isin(test)].copy()
    odds = {k: (999.9 if "win" in k else 1.1) for k in d.f.parent.ODDS_PROBES}
    alt = cards.assign(**odds)
    error = 0.0
    with patch.object(d.g.dirt.parents, "_panel", d.stock._panel):
        panels = {
            k: ri.v.frame(batch, batch[d.cols(k)].to_numpy(float))
            for k in ("before", "v7")
        }
        for name, windows in expect.items():
            weights = {
                layer: (
                    value["vintage"] if n == 0 else value["windows"][str(n)]["coeff"]
                )[layer]
                for layer, n in zip(layers, windows, strict=True)
            }
            w = d.stock._from_weights(weights)
            prior, revised = (d.g.apply(p, alt, opp, form, w) for p in panels.values())
            q = np.column_stack(
                [
                    revised["v13"],
                    (revised["v12"] - revised["v9"])[:, :2],
                    revised["v13"][:, 0] - prior["v13"][:, 0],
                ]
            )
            fields = [
                "new_win",
                "new_top2",
                "new_place",
                "opp_shift",
                "opp_top2_shift",
                "conversion_shift",
            ]
            have = actual[[name + "_" + k for k in fields]].to_numpy(float)
            error = max(error, float(np.max(np.abs(have - q))))
    assert error < 1e-10, error
    return dict(
        prior=replay["sha256"],
        test_races=len(test),
        rows=len(batch),
        arms=len(expect),
        max_diff=error,
    )


def history_check():
    """Audit older time windows and the independent 2022/23 scoring table."""
    path = ROOT / "history"
    doc = DOC.with_name("dirt-end5-history.csv")
    forecast = c.sealed(c.read(path / "predictions.json"), "pred_sha")
    record = c.sealed(c.read(path / "scores.json"), "score_sha")
    assert forecast["odds_invariant"] and forecast["sha"] == c.file_sha(
        path / "predictions.parquet"
    )
    assert record["sha"] == c.file_sha(doc) and record["code"] == c.file_sha(
        Path(__file__).with_name("dirt_end5_history_score.py")
    )
    coeff = c.sealed(c.read(path / "upper.json"), "up_sha")
    assert forecast["upstream"] == coeff["up_sha"]
    for fits in [forecast[k] for k in ["common", "refit", "basefits"]] + list(
        coeff["fits"].values()
    ):
        for day, fit in fits.items():
            assert pd.Timestamp(fit["last"]) <= pd.Timestamp(day) - pd.Timedelta(days=8)
    z = pd.read_parquet(path / "predictions.parquet")
    assert (
        len(z) == 45022 and z.race_id.nunique() == 3173 and z.race_date.max() < "2024"
    )
    assert not z.duplicated(KEY).any() and z.race_date.is_monotonic_increasing
    base = audit.anchor(True)
    np.testing.assert_array_equal(z.loc[z.race_date.ge("2023"), KEY + Y], base[KEY + Y])
    np.testing.assert_allclose(
        z.loc[z.race_date.ge("2023"), cols("v33")],
        base[cols("v33")],
        atol=1e-12,
        rtol=0,
    )
    p = z[cols("zero")].to_numpy(float)
    rebuilt = z[cols("v33_joint5")].to_numpy(float) + 0.95 * (
        p - z[cols("v33")].to_numpy(float)
    )
    np.testing.assert_allclose(rebuilt, z[cols("end5")], atol=1e-13, rtol=0)
    tape = audit.PREVIOUS.parent / "rolling-surfaces-v1/market/market.parquet"
    assert record["prices"] == c.file_sha(tape)
    odds = z[KEY].merge(
        pd.read_parquet(tape), how="left", on=KEY, validate="one_to_one"
    )
    price = 1 / odds.odds10_win
    ratio = (z.v33_win / (price / price.groupby(z.race_id).transform("sum"))).to_numpy(
        float
    )
    days, daily, stats = audit.score_frames(z, forecast["arms"], ratio)
    table = pd.read_csv(doc)
    assert (
        len(table) == 28 and not table.duplicated(["arm", "reference", "period"]).any()
    )
    maxdiff = 0.0
    for interval, rows in table.groupby("period"):
        take = (
            days.lt("2024").to_numpy()
            if interval == "all"
            else audit.dates_of(days, interval)
        )
        n = int(take.sum())
        weights = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(45821).multinomial(
                    n, np.full(n, 1 / n), size=4000
                ),
            ]
        )
        counts = weights @ daily[take]
        scores = {
            arm: audit.sample(weights, counts, a[take]) for arm, a in stats.items()
        }
        for row in rows.itertuples():
            assert (
                row.rows == counts[0, 1]
                and row.races == counts[0, 0]
                and row.higher == counts[0, 2]
                and row.lower == counts[0, 3]
            )
            before = scores[row.reference]
            after = scores[row.arm]
            delta = after - before
            lo, hi = np.quantile(delta[1:], [0.025, 0.975], axis=0)
            obs = np.array(
                [
                    [getattr(row, k + "_" + s) for k in audit.METRICS]
                    for s in ("base", "new", "delta", "lo", "hi")
                ]
            )
            err = np.max(
                np.abs(obs - np.array([before[0], after[0], delta[0], lo, hi]))
            )
            assert err < 1e-11
            maxdiff = max(maxdiff, float(err))
    return dict(rows=len(table), max_error=maxdiff, scores=record["score_sha"])


def strengths(source, z):
    proof = read("predictions")
    before = read("interventions")
    assert (
        proof["source"] == before["sha256"]
        and before["replay"] == read("replay")["sha256"]
    )
    assert proof["odds_invariant"] and before["odds_invariant"]
    assert proof["sha"] == c.file_sha(ROOT / "predictions.parquet")
    assert before["sha"] == c.file_sha(ROOT / "interventions.parquet")
    assert proof["code"] == c.file_sha(Path(__file__).with_name("dirt_end5_score.py"))
    assert before["code"] == c.file_sha(
        Path(__file__).with_name("dirt_end5_predict.py")
    )
    saved = pd.read_parquet(ROOT / "interventions.parquet")
    keep = [k for k in saved if k not in cols("v33_joint5")]
    pd.testing.assert_frame_equal(z[keep], saved[keep], check_exact=True)
    np.testing.assert_array_equal(saved[cols("v33_joint5")], source[cols("v33_joint5")])
    old = source[cols("v33_joint5")].to_numpy(float)
    base = z[cols("end5")].to_numpy(float)
    y = z[Y].to_numpy(float)
    bounds = {k: np.ones_like(base) for k in ("ridge500", "ridge2000")}
    residual = 0.0
    assert set(proof["models"]) == HALVES
    for key, m in proof["models"].items():
        day = pd.Timestamp(key)
        start = str((day - pd.DateOffset(years=3)).date())
        stop = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        train = (z.race_date.between(start, stop) & z.field_size.ge(8)).to_numpy(bool)
        target = z.race_date.between(key, end, inclusive="left").to_numpy(bool)
        assert m["races"] == z.race_id[train].nunique()
        assert m["last"] == (z.race_date[train].max() if train.any() else None)
        for name, grid in bounds.items():
            w = np.asarray(m[name])
            grid[target] = w
            if not train.any():
                np.testing.assert_array_equal(w, [0.5] * 3)
                continue
            amount = int(name[len("ridge") :])
            a = old[train]
            shift = base[train] - a
            rates = y[train]
            new = a + w * shift
            hit = rates[:, 0] == 1
            win = shift[hit, 0]
            grad = -(win / new[hit, 0]).sum() + amount * np.mean(
                (win / a[hit, 0]) ** 2
            ) * (w[0] - 0.5)
            scale = np.sum((win / new[hit, 0]) ** 2) + amount * np.mean(
                (win / a[hit, 0]) ** 2
            )
            error = float(abs(w[0] - np.clip(w[0] - grad / scale, 0, 1)))
            assert error < 1e-5, error
            residual = max(residual, error)
            brier = (shift * (new - rates)).sum(0)
            ridge = (shift**2).sum(0) * amount / len(win)
            opt = np.clip(
                w - (brier + ridge * (w - 0.5)) / ((shift**2).sum(0) + ridge), 0, 1
            )
            np.testing.assert_allclose(opt[1:], w[1:], atol=1e-11, rtol=0)
    for idx, head in enumerate(Y):
        for pct in (0, 50):
            w = np.ones(3)
            w[idx] = pct / 100
            bounds[f"scale_{head}_{pct}"] = w
    worst = 0.0
    for arm, w in bounds.items():
        target = old * (1 - w) + w * base
        # At <8 runners, top2 equals place. Preserve identical endpoints
        # before testing the CDF step to avoid artificial 1 ulp crossings.
        small = z.field_size.lt(8).to_numpy(bool)
        np.testing.assert_array_equal(old[small], base[small])
        target[small] = base[small]
        cap = np.column_stack(
            [
                base[:, 0],
                base[:, 1] - base[:, 0],
                base[:, 2] - base[:, 1],
                1 - base[:, 2],
            ]
        )
        trial = np.column_stack(
            [
                target[:, 0],
                target[:, 1] - target[:, 0],
                target[:, 2] - target[:, 1],
                1 - target[:, 2],
            ]
        )
        room = np.divide(
            cap, cap - trial, where=trial < cap, out=np.full_like(cap, np.inf)
        )
        limit = pd.Series(room.min(1)).groupby(z.race_id).transform("min").to_numpy()
        alpha = np.minimum(0.999999 * limit, 1.0)
        assert z.race_id[alpha < 1].nunique() == proof["limited"][arm]
        expected = target * alpha[:, None] + base * (1 - alpha[:, None])
        worst = max(worst, float(abs(expected - z[cols(arm)].to_numpy(float)).max()))
    assert worst < 1e-12
    return dict(arms=len(bounds), max_diff=worst, optimality=residual)


def tables():
    source, info = locked()
    file = ROOT / "predictions.parquet"
    z = pd.read_parquet(file)
    keep = KEY + Y + ["field_size"] + cols("v33")
    pd.testing.assert_frame_equal(
        source[keep], z[keep], check_exact=True, check_dtype=False
    )
    np.testing.assert_allclose(
        source[cols("end5")], z[cols("end5")], atol=1e-12, rtol=0
    )
    arms = sorted(k[:-4] for k in z if k.endswith("_win"))
    with patch.object(audit, "REF", REFS), patch.object(audit, "DEC", DECISIONS):
        assert sorted(audit.verify_predictions(z, z[keep])) == arms
        df = pd.read_csv(DOC)
        evaluation = audit.verify_metrics(z, arms, df)
        chosen = audit.verify_decisions(df, arms)
    card = read("scores")
    assert card["eligible"] == chosen and card["sha"] == c.file_sha(DOC)
    assert card["decisions"] == c.file_sha(DECISIONS)
    return dict(
        coefficient_strength=strengths(source, z),
        source=info,
        predictions=c.file_sha(file),
        scores=c.file_sha(DOC),
        decisions=c.file_sha(DECISIONS),
        metrics=evaluation,
        eligible=chosen,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["anchor", "upper", "replay", "history", "full"],
        default="full",
    )
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    if phase == "anchor":
        result = locked()[1]
    elif phase == "history":
        result = history_check()
    elif phase == "upper":
        result = verify_upper()
    elif phase == "replay":
        result = replay_check()
    else:
        result = tables()
        upper = c.sealed(c.read(OUT / "upper.json"), "audit_sha")
        assert upper["fit"] == read("fit")["sha256"]
        replay = c.sealed(c.read(OUT / "replay.json"), "audit_sha")
        assert replay["prior"] == read("replay")["sha256"]
        result.update(
            upper=upper["audit_sha"],
            replay=replay["audit_sha"],
            history=history_check(),
        )
    result["code"] = c.file_sha(Path(__file__))
    print({k: v for k, v in result.items() if k != "folds"})
    c.write(OUT / (phase + ".json"), c.seal(result, "audit_sha"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

"""Compare marginal specialist signals with production correction directions."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import roles_dirt_fit as fit, refit5_upper as up, refit5_lower as low
from .refit5_lower import prev, prior, w, ri, c, cols, K, EVENTS, V30, V32, masks
from .refit5_root import mid, late
from .gap_fit_dirt import g, d
from .roles_dirt_fit import OUT

PLAN = Path(__file__).with_name("roles_protocol.json")
DATES = [str(t.date()) for t in pd.date_range("2022-01", "2025-07", freq="6MS")]
ARMS = ["standard", "once", "residual", "exclusive"]


def stage(stamp, proofs):
    def load(module, names):
        path = module.OUT / (stamp + ".parquet")
        r = c.sealed(c.read(path.with_suffix(".json")), "stage_sha")
        assert (
            r["sha"] == c.file_sha(path)
            and r["code"] == c.file_sha(module.__file__)
            and r["odds_invariant"]
        )
        assert r["calibration"] <= r["rules"]["results_through"] < stamp
        proofs[str(path)] = r["stage_sha"]
        features = set()
        for name in names:
            file = module.OUT / (stamp + "-" + name + ".txt")
            meta = file.with_suffix(".json")
            assert (
                c.file_sha(file) == r["models"][name]["sha"]
                and c.file_sha(meta) == r["models"][name]["spec"]
            )
            info = c.read(meta)
            features.update(info["numeric"] + info["categorical"])
        return pd.read_parquet(path, columns=K + ["field_size"] + names), features

    key = "four_1" if stamp < "2024" else "locked_1"
    a, x = load(mid if stamp < "2024" else late, [key])
    b, y = load(fit, ["timing_2", "timing_3"])
    z = a.merge(b, on=K + ["field_size"], validate="1:1")
    assert len(z) == len(a) == len(b)
    return z.rename(
        columns={key: "logit1", "timing_2": "logit2", "timing_3": "logit3"}
    ), x | y


def bounded(z, base, change):
    # Use a single factor for the field to preserve each rank total.
    step = np.ones(len(z))
    for _ in range(40):
        p = base + step[:, None] * change
        bad = (p[:, 0] <= 0) | (p[:, 2] >= 1) | (np.diff(p, axis=1) <= 0).any(1)
        if not bad.any():
            return p, int(z.loc[step < 1, "race_id"].nunique())
        step[z.race_id.isin(z.loc[bad, "race_id"]).to_numpy()] *= 0.5
    raise ValueError("infeasible field")


def foundations(proofs):
    root, proofs["roots"] = up.roots()
    features = set()
    parts = []
    for key in DATES:
        logs, names = stage(key, proofs)
        if parts:
            assert features == names
        features = names
        parts.append(logs)
    z = root[K].merge(pd.concat(parts), on=K, validate="1:1")
    sel = root.race_date.ge("2022")
    np.testing.assert_array_equal(z[K], root.loc[sel, K])
    counts = z.groupby("race_id").horse_id.transform("size")
    np.testing.assert_array_equal(z.field_size, counts)
    small = counts.lt(8).to_numpy()
    raw = up.values(root.loc[sel], "control", "raw")
    winfix = up.values(root.loc[sel], "control_conversion", "raw")

    def shift(feed):
        seed = raw.copy()
        seed[:, 0] = w.win(feed)
        joint = w.direct.marginal(feed, seed)
        joint[small] = raw[small]
        return 0.1 * (joint - raw)

    delta = shift(z)
    for v in (1.1, 999.9):
        np.testing.assert_array_equal(delta, shift(prev.parent.probe(z, v)))
    np.testing.assert_allclose(
        raw[:, 0] + delta[:, 0], root.loc[sel, "locked_raw_win"], atol=1e-12, rtol=0
    )
    old = []
    for y in range(2022, 2026):
        path = (mid.OUT if y < 2024 else late.OUT) / f"{y}.parquet"
        rec = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
        assert rec["sha"] == c.file_sha(path) and rec["odds_invariant"]
        proofs[str(path)] = rec["pred_sha"]
        old.append(pd.read_parquet(path, columns=K + cols("control_final")))
    ref = z[K].merge(pd.concat(old), on=K, validate="1:1")
    np.testing.assert_array_equal(z[K], ref[K])
    final = ref[cols("control_final")].to_numpy(float)
    design = np.stack([winfix - raw, final - winfix], axis=2)
    res = delta.copy()
    fits = {}
    for key in DATES[2:]:
        tr, te = masks(z, key)
        use = tr.to_numpy() & ~small
        weights = []
        for i in range(3):
            beta = np.linalg.lstsq(design[use, i, :], delta[use, i], rcond=None)[0]
            weights.append(beta.tolist())
            res[te, i] -= design[te, i, :] @ beta
        fits[key] = dict(
            last=z.race_date[tr].max(),
            first=z.race_date[tr].min(),
            n=int(use.sum()),
            weights=weights,
        )
    res[small] = 0
    stripped, limited = bounded(z, raw, res)
    proofs["residual"] = fits
    proofs["limited"] = limited
    # No residual training history for 2022. Keep incumbent there.
    stripped[z.race_date.lt("2023")] = raw[z.race_date.lt("2023")]
    for name, prob in (("standard", raw + delta), ("residual", stripped)):
        root[cols(name)] = root[cols("control_raw")].to_numpy(float)
        root.loc[sel, cols(name)] = prob
        assert np.diff(prob, axis=1).min() > 0 and prob.min() > 0 and prob.max() < 1
        np.testing.assert_allclose(
            pd.DataFrame(prob).groupby(z.race_id).sum().to_numpy(),
            np.tile([1, 2, 3], (z.race_id.nunique(), 1)),
            atol=1e-9,
            rtol=0,
        )
    return root, features


def corrected(tag, root, material, coeff):
    cards, _, stock, opponent, formal, features = material
    blocks = []
    for year in range(2022, 2026):
        sel = root.race_date.str.startswith(str(year))
        rows = stock.loc[sel].reset_index(drop=True)
        raw = root.loc[sel, cols(tag)].to_numpy(float)
        params = d.fixed(year) if year < 2025 else d.deployed()
        panel = ri.v.frame(rows, rows[d.cols("stock")].to_numpy(float))

        def revise(p):
            mixed = g.replace_global(
                panel, cards, rows[d.cols("old")].to_numpy(float), p
            )
            return d.revised(mixed, params, cards, opponent, formal)

        parts = []
        for stamp in DATES:
            if not stamp.startswith(str(year)):
                continue
            _, te = masks(root, stamp)
            feed = root.loc[te, K + ["age"]].copy()
            feed[ri.H] = root.loc[te, cols(tag)].to_numpy(float)
            model = coeff[stamp]
            assert model["last"] <= str(
                (pd.Timestamp(stamp) - pd.Timedelta(8, "D")).date()
            )
            x = features[te]
            p = ri.cv.predict(feed, x, 3, False, model["fit"])
            for price in (1.1, 999.9):
                np.testing.assert_array_equal(
                    p,
                    ri.cv.predict(
                        prev.parent.probe(feed, price), x, 3, False, model["fit"]
                    ),
                )
            small = feed.groupby("race_id").horse_id.transform("size").lt(8).to_numpy()
            p[small] = feed.loc[small, ri.H]
            parts.append(p)
        a = revise(raw)
        b = revise(np.vstack(parts))
        z = ri.v.projections(rows, a["v13"], b["v13"])
        z["opp_shift"] = b["v12"][:, 0] - b["v9"][:, 0]
        z["opp_top2_shift"] = b["v12"][:, 1] - b["v9"][:, 1]
        z["conversion_shift"] = z.new_win - z.base_win
        blocks.append(z[K + up.FIELDS])
        print(tag, year, flush=True)
    return pd.concat(blocks).sort_values(K).reset_index(drop=True)


def run_lower(tag, block, tape, history, source, features, proofs):
    sel = tape.race_date.ge("2022")
    np.testing.assert_array_equal(tape.loc[sel, K], block[K])
    tape.loc[sel, up.FIELDS] = block[up.FIELDS].to_numpy(float)
    warm = tape.race_date.lt("2024")
    tape.loc[warm, prev.BASE] = tape.loc[warm, ri.BASE].to_numpy(float)
    tape[tape.columns.intersection(["err_win", "err_top2", "err_place"])] = (
        prev.upstream.mistakes(tape)
    )
    out = []
    for key in DATES[4:]:
        tr, te = masks(tape, key)
        old = history["folds"][key]
        assert old["last"] <= str((pd.Timestamp(key) - pd.Timedelta(8, "D")).date())
        test = tape.loc[te].copy()
        feed = prev.prediction(test, old["params"])
        base = feed[prev.BASE].to_numpy(float)
        tape.loc[te, prev.BASE] = base
        current = low.vintage(test, old)
        np.testing.assert_array_equal(current[V30], base)
        if tag == "standard":
            train = tape.loc[tr & tape.field_size.ge(8)].copy()
            train[ri.BASE] = train[prev.BASE].to_numpy(float)
            reference, q = prev.fit_joint(prev.extend(train), feed)
            feed[prev.parent.FULL] = q
            current[cols("retrained")] = prev.parent.adjust(
                feed, prev.parent.ARMS[prev.CURRENT]
            )[0]
            kept = [s for s in prev.old.FORM if s not in features]
            with patch.object(prev.old, "FORM", kept):
                model, p = prev.fit_joint(prev.extend(train), feed)
            feed[prev.parent.FULL] = p
            changed, n = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
            current[cols("exclusive")] = changed
            proofs[key] = dict(
                first=train.race_date.min(),
                last=train.race_date.max(),
                excluded=sorted(features & set(prev.old.FORM)),
                model=model,
                reference=reference,
                limited=n,
            )
        out.append(current)
    joined = pd.concat(out, ignore_index=True)
    np.testing.assert_array_equal(joined[K], source[K])
    return joined


def finish(name, feed, params):
    if name != "once":
        return w.forecast(feed, params)["v33"]
    result = []
    for key in DATES[4:]:
        end = str((pd.Timestamp(key) + pd.DateOffset(months=6)).date())
        x = feed.loc[feed.race_date.between(key, end, inclusive="left"), prior.FEATURES]
        fit = params[key]
        assert fit["last"] <= str((pd.Timestamp(key) - pd.Timedelta(8, "D")).date())

        def infer(frame):
            sel = frame.field_size.ge(8).to_numpy()
            prob = prior.old.predict_second(frame, fit["second"])
            two = prob[sel, 1]
            third = prior.Field(frame[sel]).exact(2, fit["third"], 1 - two)
            prob[sel, 2] += (two + third - prob[sel, 2]) * 0.3
            return prob

        p = infer(x)
        for price in (1.1, 999.9):
            np.testing.assert_array_equal(p, infer(prev.parent.probe(x, price)))
        result.append(p)
    return np.vstack(result)


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def main():
    proofs = {}
    root, features = foundations(proofs)
    cards, leg, stock, opponent, formal = d.load()
    stock = stock[stock.race_date.lt("2026")].reset_index(drop=True)
    np.testing.assert_array_equal(root[K], stock[K])
    src, hist = ri.cv.source()
    src = src[src.race_date.lt("2026")].reset_index(drop=True)
    np.testing.assert_array_equal(src[K], root[K])
    root["age"] = src.age
    material = cards, leg, stock, opponent, formal, ri.cv.features(src, hist).to_numpy()
    rec = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    assert c.file_sha(prev.INPUT) == rec["sha"]
    tape, _, target, reference, archive, last = low.datasets()
    tape = tape[tape.race_date.ge("2021")].reset_index(drop=True)
    result = reference[K + EVENTS + cols("control_raw") + cols("control_final")].copy()
    small = target.field_size.lt(8).to_numpy()
    for tag in ("standard", "residual"):
        block = corrected(tag, root, material, rec["folds"])
        z = run_lower(tag, block, tape.copy(), archive, target, features, proofs)
        fields = root.loc[root.race_date.ge("2024")].sort_values(K)
        np.testing.assert_array_equal(fields[K], target[K])
        raw = fields[cols(tag)].to_numpy(float, copy=True)
        raw[small, 2] = raw[small, 1]
        for arm in (
            ["standard", "once", "exclusive", "retrained"]
            if tag == "standard"
            else ["residual"]
        ):
            f = target.copy()
            f[V30] = z[V30]
            f[V32] = z[
                cols(arm) if arm in ("exclusive", "retrained") else V32
            ].to_numpy(float)
            p = finish(arm, f, last["models"])
            p[small] = target.loc[small, cols("v33")].to_numpy(float)
            result[cols(arm + "_raw")] = raw
            result[cols(arm + "_final")] = p
            print("ready", arm, flush=True)
    path = OUT / "predictions.parquet"
    result.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                code=c.file_sha(__file__),
                protocol=c.file_sha(PLAN),
                odds_invariant=True,
                proofs=proofs,
                history=archive["history_sha"],
                last=last["pred_sha"],
                source=rec["input_sha"],
            ),
            "pred_sha",
        ),
    )


if __name__ == "__main__":
    main()

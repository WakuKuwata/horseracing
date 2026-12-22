"""Use the same calendar-fitted downstream models for all interventions."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_end5_fit import DAYS, K, OUT, OLD, up, ri, c, cols, read, save
from .dirt_end5_replay import RULES
from . import dirt_joint_refit as r

prev = r.prev
EVENTS = r.prior.EVENTS


def source():
    old = c.sealed(c.read(OLD / "predictions.json"), "pred_sha")
    assert old["sha"] == c.file_sha(OLD / "predictions.parquet")
    z = pd.read_parquet(
        OLD / "predictions.parquet",
        columns=K + EVENTS + ["field_size"] + cols("v33") + cols("v33_joint5"),
    )
    base = c.sealed(c.read(OLD / "ablation/predictions.json"), "control_sha")
    assert base["sha"] == c.file_sha(OLD / "ablation/predictions.parquet")
    zero = pd.read_parquet(OLD / "ablation/predictions.parquet")
    np.testing.assert_array_equal(z[K], zero[K])
    z[cols("end5")] = z[cols("v33_joint5")].to_numpy(float) + 0.95 * (
        zero[cols("zero")].to_numpy(float) - z[cols("v33")].to_numpy(float)
    )
    return z, base


def predict(x, model):
    selected = x.field_size.ge(8).to_numpy(bool)
    p = r.prior.old.predict_second(x, model["second"])
    two = p[selected, 1]
    third = r.prior.Field(x[selected]).exact(2, model["third"], 1 - two)
    p[selected, 2] += 0.3 * (two + third - p[selected, 2])
    return p + 0.1 * (r.w.direct.marginal(x, x[r.V32].to_numpy(float)) - p)


def after(test, stock, model):
    feed = prev.prediction(test, model["history"])
    take = feed.field_size.ge(8).to_numpy(bool)
    field = feed.loc[take, K + prev.old.FORM]
    base = feed[prev.BASE].to_numpy(float)
    card = prev.parent.joint.Podium(field.race_id)
    offsets = card.anchor(base[take])
    scores = base.copy()
    scores[take] = prev.old.forecast(field, offsets, model["podium"])
    feed[prev.parent.FULL] = scores
    new, _ = prev.parent.adjust(feed, prev.parent.ARMS[prev.CURRENT])
    x = stock[r.prior.FEATURES + ["logit2", "logit3"]].copy()
    np.testing.assert_array_equal(x[K], feed[K])
    x[r.V30] = base
    x[r.V32] = new
    result = predict(x, model["specialists"])
    for val in (1.1, 999.9):
        np.testing.assert_array_equal(
            scores[take],
            prev.old.forecast(prev.parent.probe(field, val), offsets, model["podium"]),
        )
        np.testing.assert_array_equal(
            result, predict(prev.parent.probe(x, val), model["specialists"])
        )
    return result


def run():
    z, base = source()
    tape = r.prior.replay.prepare(False)
    old = pd.read_parquet(OLD / "ablation/zero.parquet")
    use = tape.race_date.ge("2023")
    np.testing.assert_array_equal(tape.loc[use, K], old[K])
    tape.loc[use, up.FIELDS] = old[up.FIELDS].to_numpy(float)
    small = tape.field_size.lt(8)
    tape.loc[small, ri.BASE] = tape.loc[small, prev.BASE].to_numpy(float)
    active = tape.race_date.ge("2024")
    np.testing.assert_array_equal(tape.loc[active, K], z[K])
    inputs = r.w.source(False)
    np.testing.assert_array_equal(inputs[K], z[K])
    proof = read("replay")
    assert proof["rules"] == read("rules")["sha256"] and read("rules")["rules"] == RULES
    blocks = []
    for key in DAYS:
        path = OUT / (key + ".parquet")
        assert proof["files"][key] == c.file_sha(path)
        blocks.append(pd.read_parquet(path))
    data = pd.concat(blocks, ignore_index=True)
    np.testing.assert_array_equal(data[K], z[K])
    small_eval = z.field_size.lt(8).to_numpy(bool)
    arms = {}
    for arm in RULES:
        tape.loc[active, up.FIELDS] = data[[arm + "_" + k for k in up.FIELDS]].to_numpy(
            float
        )
        tape.loc[small, ri.BASE] = tape.loc[small, prev.BASE].to_numpy(float)
        errors = prev.upstream.mistakes(tape)
        tape[errors.columns] = errors
        pieces = []
        for key in DAYS:
            m = base["folds"][key]
            _, stop, end = up.cuts(key)
            assert m["last"] <= stop and m["specialists"]["last"] <= stop
            test = tape[tape.race_date.between(key, end, inclusive="left")]
            stock = inputs[inputs.race_date.between(key, end, inclusive="left")]
            pieces.append(after(test, stock, m))
        raw = np.vstack(pieces)
        p = z[cols("v33_joint5")].to_numpy(float) + 0.95 * (
            raw - z[cols("v33")].to_numpy(float)
        )
        p[small_eval] = z.loc[small_eval, cols("v33")].to_numpy(float)
        if arm == "control":
            diff = float(abs(p - z[cols("end5")].to_numpy(float)).max())
            assert diff < 1e-12, diff
        else:
            arms[arm] = p
        print(arm, flush=True)
    result = pd.DataFrame(
        {name: p[:, i] for arm, p in arms.items() for i, name in enumerate(cols(arm))}
    )
    path = OUT / "interventions.parquet"
    z.join(result).to_parquet(path, index=False)
    save(
        "interventions",
        dict(
            sha=c.file_sha(path),
            code=c.file_sha(Path(__file__)),
            base=base["control_sha"],
            arms=list(arms),
            odds_invariant=True,
            control_error=diff,
            replay=proof["sha256"],
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

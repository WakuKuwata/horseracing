"""Common-field scoring after every probability is frozen. No re-selection of market groups."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_second as model
from . import hurdle_third_scores as old

s, OUT, c, n, KEYS = old.s, model.OUT, model.c, model.n, old.KEYS
PERIODS = old.PERIODS


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (s.DOCS / ("hurdle-second-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def load():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(model.__file__) and proof["odds_invariant"]
    assert proof["inputs"] == c.file_sha(OUT / "inputs.json")
    inputs = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert inputs["code"] == c.file_sha(model.inp.__file__) and inputs[
        "sha"
    ] == c.file_sha(OUT / "panel.parquet")
    assert inputs["plan"] == model.inp.PLAN == c.read(OUT / "plan.json")
    assert all(
        c.file_sha(OUT / (key + ".parquet")) == sha
        for key, sha in proof["files"].items()
    )
    _, prices, frozen = s.load()
    return proof, prices, frozen


def reference(name):
    return name.split("_")[0] + ("_pair" if name.endswith("_pair") else "")


def summary(d):
    d = d.copy()
    d["passes"] = d[KEYS].lt(-1e-12).all(axis=1)
    d["increment"] = (
        d[["delta_top2", "delta_place", "delta_market_pp"]].lt(-1e-12).all(axis=1)
    )
    v = d.pivot(index="model", columns="period", values="passes")[PERIODS]
    gain = d.pivot(index="model", columns="period", values="increment")[PERIODS]
    v["all_blocks"] = v[list(s.SCOPES)].all(axis=1)
    v["better_each_block"] = gain[list(s.SCOPES)].all(axis=1)
    v["eligible"] = v.all_blocks & v.better_each_block
    return (
        v.join(gain.add_prefix("gain_"))
        .join(
            d.query("period=='2022-25'").set_index("model")[
                KEYS + ["delta_top2", "delta_place", "delta_market_pp"]
            ]
        )
        .reset_index()
    )


@threadpool_limits.wrap(limits=1)
def run():
    proof, prices, frozen = load()
    names = list(proof["files"])
    base = pd.read_parquet(OUT / "fixed.parquet")
    _, y = s.rs.cohorts_for(base, prices, frozen, True)
    groups = (
        base[n.K]
        .merge(y[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one")
        .market_group.fillna("absent")
        .to_numpy()
    )
    arrays = []
    common = n.K + n.EVENTS + ["base_" + k for k in n.EVENTS]
    for name in names:
        a = pd.read_parquet(OUT / (name + ".parquet"))
        pd.testing.assert_frame_equal(a[common], base[common], check_exact=True)
        arrays.append(a[model.NEW].to_numpy(float))
    ctrl = base[["base_" + k for k in n.EVENTS]].to_numpy(float)
    arrays = np.stack([ctrl, *arrays])
    np.testing.assert_array_equal(
        arrays[1:, :, 0], arrays[[1 + names.index(reference(k)) for k in names], :, 0]
    )
    result = []
    records = []
    for period, a in old.prior.periods(base):
        idx = a.index.to_numpy()
        f = arrays[:, idx, :]
        labels = a[n.EVENTS].to_numpy(float)
        wm = labels[:, 0] == 1
        loss = [
            -np.log(f[:, wm, 0]).mean(1),
            *((f[:, :, 1:] - labels[:, 1:]) ** 2).mean(1).T,
        ]
        errors = []
        for label in ["model_higher", "model_lower"]:
            sel = groups[idx] == label
            assert sel.any()
            actual = labels[sel].mean(0)
            means = f[:, sel].mean(1)
            errors.append(abs(means - actual))
            if period in PERIODS:
                for i, name in enumerate(names, 1):
                    for j, k in enumerate(n.EVENTS):
                        records.append(
                            dict(
                                model=name,
                                period=period,
                                group=label,
                                metric=k,
                                rows=sel.sum(),
                                actual=actual[j],
                                base=means[0, j],
                                reference=means[1 + names.index(reference(name)), j],
                                new=means[i, j],
                                delta_pp=100 * (errors[-1][i, j] - errors[-1][0, j]),
                            )
                        )
        loss.append(100 * np.mean(errors, axis=(0, 2)))
        values = np.stack(loss, axis=1)
        mr = a.loc[groups[idx] != "absent", "race_id"].nunique()
        for i, name in enumerate(names, 1):
            ref = reference(name)
            j = names.index(ref) + 1
            row = dict(
                model=name,
                period=period,
                reference=ref,
                races=a.race_id.nunique(),
                rows=len(a),
                market_races=mr,
            )
            for k, q in enumerate(KEYS):
                row[q] = values[i, k] - values[0, k]
                row["delta_" + q] = values[i, k] - values[j, k]
                row[q + "_base"] = values[0, k]
                row[q + "_new"] = values[i, k]
            result.append(row)
    d = pd.DataFrame(result)
    assert d.delta_win.abs().max() < 1e-12
    prev = pd.concat(
        [pd.read_csv(model.third.OUT / (key + ".csv")) for key in ["metrics", "blend"]]
    )
    for key in ["fixed", "agreement", "fixed_pair", "agreement_pair"]:
        expected = prev[prev.model.eq(key.replace("_pair", "_blend"))].set_index(
            "period"
        )
        actual = d[d.model.eq(key)].set_index("period")
        np.testing.assert_allclose(
            expected[KEYS], actual.loc[expected.index, KEYS], rtol=0, atol=1e-12
        )
    verdict = summary(d)
    files = {
        k: save(k, v)
        for k, v in dict(metrics=d, market=records, decisions=verdict).items()
    }
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                files=files,
                training=proof["report_sha"],
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )
    print(
        verdict[
            [
                "all_blocks",
                "better_each_block",
                "eligible",
                "all",
                "main",
                "2022-25",
                "gain_all",
                "gain_main",
                "gain_2022-25",
            ]
        ].sum()
    )
    print(
        verdict[
            verdict.gain_all & verdict.gain_main & verdict["gain_2022-25"]
        ].model.tolist()
    )


if __name__ == "__main__":
    run()

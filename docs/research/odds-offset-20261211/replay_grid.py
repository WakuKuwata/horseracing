"""Replay exactly the prior flat cohorts, with all eight refitted models."""

from pathlib import Path

import evaluate as ev
import numpy as np
import pandas as pd
from fit_grid import GRID, OUT, PREV, PRIOR, YEARS, K, P, abc, m, offset, read, write

ARMS = "ADEFGHIJ"


def extras(plan):
    replay = abc.SRC / "morning-replay"
    nov = replay / "morning-features.parquet"
    info = m._sealed(replay / "morning-inputs.json", "morning_sha")
    assert abc.sha(nov) == info["files"][nov.name]["sha256"]
    cols = K + plan["features"] + plan["categorical"]
    recent = (
        pd.concat(
            [
                pd.read_parquet(f, columns=cols)
                for f in (nov, PREV / "december.parquet")
            ],
            ignore_index=True,
        )
        .sort_values(["race_date", "race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert recent.race_id.nunique() == 196 and not recent.duplicated(K).any()
    return recent


def predict(arm, plan, recent):
    chunks = []
    for year in YEARS:
        root = OUT / str(year) / arm
        run = read(root / "run.json")
        assert (
            run["arm"] == arm
            and run["year"] == year
            and run["coefficient"] == GRID[arm]
        )
        assert run["training_last_day"] < run["calibration_last"] < str(year)
        for name, h in run["hashes"].items():
            assert abc.sha(root / name) == h
        spec = read(root / "model-inputs.json")
        assert spec["reference_offset"] == GRID[arm]
        assert (
            spec["numeric"] == plan["features"]
            and spec["categorical"] == plan["categorical"]
        )
        t = pd.read_parquet(root / "predictions.parquet")
        chunks.append(t[t.race_date.between(*plan["period"])])
    # The final 196 races are scored with the 2026 specification from the loop above.
    assert year == 2026
    bst = m.lgb.Booster(model_file=str(root / "model.txt"))
    assert bst.feature_name() == spec["numeric"] + spec["categorical"]
    raw = bst.predict(m.design_matrix(recent, spec), raw_score=True, num_threads=1)
    sizes = m.odds.sizes_from_ids(recent.race_id.to_numpy())
    extra = recent[K].copy()
    extra[P] = m._marginals(
        raw + offset(recent, spec["reference_offset"]), sizes, spec["temperatures"]
    )
    f = pd.concat(chunks + [extra], ignore_index=True)
    assert len(f) == 214925 and not f.duplicated(K).any()
    assert (
        f[P].ge(0).all().all()
        and f[P].le(1).all().all()
        and (np.diff(f[P].to_numpy(), axis=1) >= -1e-10).all()
    )
    np.testing.assert_allclose(
        f.groupby("race_id")[P].sum().to_numpy(),
        np.tile([1, 2, 3], (15563, 1)),
        atol=1e-8,
        rtol=0,
    )
    return f.rename(columns={p: arm + p[1:] for p in P})


def panels():
    plan = read(OUT / "design.json")
    assert plan["fit_sha"] == abc.sha(Path(__file__).with_name("fit_grid.py"))
    assert GRID == plan["coefficients"] and set(GRID) == set(ARMS)
    for root in (PREV, PRIOR):
        assert abc.sha(root / "results.json") == plan["inputs"][root.name]
        for name, h in read(root / "results.json")["hashes"].items():
            assert abc.sha(root / name) == h
    recent = extras(plan)
    forecasts = None
    for a in ARMS:
        t = predict(a, plan, recent)
        if forecasts is None:
            forecasts = t
        else:
            assert t[K].equals(forecasts[K])
            forecasts = pd.concat([forecasts, t.drop(columns=K)], axis=1)
    result = []
    for name, count in [("all", 214925), ("common", 60205)]:
        old = pd.read_parquet(PRIOR / (name + ".parquet"))
        base = old.drop(columns=[a + p[1:] for a in "ABCD" for p in P])
        f = forecasts.astype(old[K].dtypes.to_dict())
        x = base.merge(f, on=K, how="left", validate="1:1")
        check = old.drop(columns=[a + p[1:] for a in "BC" for p in P])
        pd.testing.assert_frame_equal(x[check.columns], check, check_exact=True)
        assert len(x) == count and x[[a + "_win" for a in ARMS]].notna().all().all()
        x.to_parquet(OUT / (name + ".parquet"), index=False)
        result.append(x)
    full, x = result
    assert full.race_id.isin(x.race_id).sum() == len(x)
    assert x.groupby("race_id")[["source", "decision"]].nunique().eq(1).all().all()
    ev.flags(x, ARMS)
    old = pd.read_parquet(PRIOR / "scored.parquet")
    common = old.columns.intersection(x.columns)
    pd.testing.assert_frame_equal(x[common], old[common], check_exact=True)
    x.to_parquet(OUT / "scored.parquet", index=False)
    return full, x


def main():
    full, x = panels()
    orig = read(PRIOR / "results.json")
    results = {}
    for source, panel in [("broad", full), *x.groupby("source")]:
        results[source] = {}
        for label, part in ev.subsets(panel):
            if not len(part):
                continue
            data = ev.metrics(part, ARMS)
            for a in ["A", "D", "D-A"]:
                assert ev.clean(data["metrics"].get(a)) == orig[source][label][
                    "metrics"
                ].get(a)
            if source != "broad":
                data["bets"] = ev.bets(part, label in ("all", "early", "later"), ARMS)
                for pol, bets in data["bets"].items():
                    for a in "AD":
                        for k, v in orig[source][label]["bets"][pol][a].items():
                            if k not in {"forecast_wins", "fixed_brier"}:
                                assert ev.clean(bets[a][k]) == v
            results[source][label] = data
        print(source, results[source]["all"]["races"], flush=True)
    results["scripts"] = {
        f.name: abc.sha(f)
        for f in [Path(__file__), Path(ev.__file__), Path(abc.__file__)]
    }
    results["hashes"] = {
        str(f.relative_to(OUT)): abc.sha(f)
        for f in sorted(OUT.rglob("*"))
        if f.is_file()
        and f.suffix in {".parquet", ".json", ".txt"}
        and f.name not in {"results.json", "sensitivity.json"}
    }
    write(OUT / "results.json", ev.clean(results))


if __name__ == "__main__":
    main()

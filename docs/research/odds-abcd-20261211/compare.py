"""Join D to frozen A/B/C panels and repeat the same T15 comparisons."""

from pathlib import Path

import evaluate as ev
import numpy as np
import pandas as pd
from fit_d import OUT, PREV, YEARS, abc, m, read, write

K, P = abc.KEY, abc.PROB
ARMS = "ABCD"


def recent():
    replay = abc.SRC / "morning-replay"
    info = m._sealed(replay / "morning-inputs.json", "morning_sha")
    nov = replay / "morning-features.parquet"
    assert abc.sha(nov) == info["files"][nov.name]["sha256"]
    model = OUT / "2026/D"
    spec = read(model / "model-inputs.json")
    cols = spec["numeric"] + spec["categorical"]
    data = pd.concat(
        [
            pd.read_parquet(f, columns=K + cols)
            for f in [nov, PREV / "december.parquet"]
        ],
        ignore_index=True,
    )
    data = data.sort_values(["race_date", "race_id", "horse_number"]).reset_index(
        drop=True
    )
    assert data.race_id.nunique() == 196 and not data.duplicated(K).any()
    booster = m.lgb.Booster(model_file=str(model / "model.txt"))
    assert spec["reference_offset"] == 0 and booster.feature_name() == cols
    raw = booster.predict(m.design_matrix(data, spec), raw_score=True, num_threads=1)
    sizes = m.odds.sizes_from_ids(data.race_id.to_numpy())
    add = data[K].copy()
    add[P] = m._marginals(raw, sizes, spec["temperatures"])
    return add


def attach():
    plan = read(OUT / "design.json")
    assert abc.sha(PREV / "results.json") == plan["previous_results_sha"]
    orig = read(PREV / "results.json")
    for f, pin in orig["hashes"].items():
        assert abc.sha(PREV / f) == pin
    chunks = []
    for year in YEARS:
        folder = OUT / str(year) / "D"
        run = read(folder / "run.json")
        for f, pin in run["hashes"].items():
            assert abc.sha(folder / f) == pin
        if year == 2025:
            check = abc.SRC / "worker-1/attempts/000121/fit/model.txt"
            assert run["hashes"]["model.txt"] == abc.sha(check)
        f = pd.read_parquet(folder / "predictions.parquet")
        old = pd.read_parquet(PREV / str(year) / "A/predictions.parquet", columns=K)
        assert f[K].equals(old)
        chunks.append(f[f.race_date.between(*plan["period"])])
    chunks.append(recent())
    d = pd.concat(chunks, ignore_index=True)
    assert d[P].ge(0).all().all() and d[P].le(1).all().all()
    assert (np.diff(d[P].to_numpy(), axis=1) >= -1e-10).all()
    np.testing.assert_allclose(
        d.groupby("race_id")[P].sum().values,
        np.tile([1, 2, 3], (15563, 1)),
        atol=1e-8,
        rtol=0,
    )
    assert len(d) == 214925
    d = d.rename(columns={c: "D" + c[1:] for c in P})
    panels = []
    for name, count in [("all", 214925), ("common", 60205)]:
        old = pd.read_parquet(PREV / (name + ".parquet"))
        # The old full and T15 panels use different nullable key dtypes.
        typed = d.astype(old[K].dtypes.to_dict())
        x = old.merge(typed, on=K, how="left", validate="1:1")
        assert len(x) == count and x.D_win.notna().all()
        pd.testing.assert_frame_equal(x[old.columns], old)
        x.to_parquet(OUT / (name + ".parquet"), index=False)
        panels.append(x)
    full, x = panels
    assert full.race_id.isin(x.race_id).sum() == len(x)
    assert x.groupby("race_id")[["source", "decision"]].nunique().eq(1).all().all()
    ev.flags(x, ARMS)
    old = pd.read_parquet(PREV / "scored.parquet")
    pd.testing.assert_frame_equal(x[old.columns], old)
    x.to_parquet(OUT / "scored.parquet", index=False)
    return full, x, orig


def main():
    full, x, orig = attach()
    results = {}
    for src, panel in [("broad", full), *x.groupby("source")]:
        results[src] = {}
        for label, t in ev.subsets(panel):
            if not len(t):
                continue
            data = ev.metrics(t, ARMS)
            before = orig[src][label]
            for a in "ABC":
                assert ev.clean(data["metrics"][a]) == before["metrics"][a]
            if src != "broad":
                data["bets"] = ev.bets(t, label in ("all", "early", "later"), ARMS)
                for pol, bets in data["bets"].items():
                    for a in "ABC":
                        for key in ["races", "n", "hits", "refunds", "net", "roi"]:
                            assert ev.clean(bets[a][key]) == before["bets"][pol][a][key]
            results[src][label] = data
        z = results[src]["all"]
        print(src, z["races"], z["metrics"]["D"], flush=True)
        for pol, bets in z.get("bets", {}).items():
            print(
                pol, [(a, bets[a]["n"], bets[a]["hits"], bets[a]["roi"]) for a in ARMS]
            )
    results["hashes"] = {
        str(f.relative_to(OUT)): abc.sha(f)
        for f in sorted(OUT.rglob("*"))
        if f.is_file() and f.name not in {"results.json", "sensitivity.json"}
    }
    results["scripts"] = {
        f.name: abc.sha(f)
        for f in [
            Path(__file__),
            Path(__file__).with_name("fit_d.py"),
            Path(ev.__file__),
            Path(abc.__file__),
        ]
    }
    write(OUT / "results.json", ev.clean(results))


if __name__ == "__main__":
    main()

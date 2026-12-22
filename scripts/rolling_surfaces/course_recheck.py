"""Apply the single fixed course reversion rule to dated and deployed baselines."""

import datetime as dt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import dirt_diagnosis as prior

v, d, g, c = prior.v, prior.d, prior.g, prior.c
ROOT = prior.ROOT.with_name("rolling-recheck-v1")
OUT = ROOT / "course"
PLAN = Path(__file__).with_name("recheck.json")
K = v.KEYS
L = v.EVENTS
TIMES = ("historical", "annual", "deployed")


def controls():
    receipt = c.read(d.out / "replay.json")
    data = []
    for k in ("supplement", "predictions"):
        path = d.out / (k + ".parquet")
        assert c.file_sha(path) == receipt[k]
        data.append(pd.read_parquet(path))
    return pd.concat(data, ignore_index=True)


def confirm(z, ref, control):
    pd.testing.assert_frame_equal(
        z[K + L], ref[K + L].reset_index(drop=True), check_dtype=False, check_exact=True
    )
    np.testing.assert_allclose(
        z[["base_" + h for h in L]],
        ref[[control + "_" + h for h in L]],
        atol=1e-12,
        rtol=0,
    )


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    assert (
        prior.BLOCKS["course"] == [6, 7, 8]
        and g.pooling.base.v12.RECIPE["weight"] == 0.95
    )
    ref = controls()
    witness = prior.OUT / "effects.parquet"
    original = c.sealed(c.read(prior.OUT / "report.json"), "report_sha")
    assert c.file_sha(witness) == original["effects"]
    fixed = pd.read_parquet(witness, columns=K + ["restore_course_" + k for k in L])
    cards, old, base, opponent, formal = d.load()
    raw = d.witness("raw")
    live = d.deployed()
    audit = dict(
        plan=c.file_sha(PLAN),
        code=c.file_sha(__file__),
        folds={},
        files={},
        prior=c.file_sha(witness),
    )
    bankcols = K + d.labels + d.cols("v9")
    banks = {k: [old[bankcols]] for k in ("annual", "deployed")}
    arms = {k: [] for k in TIMES}
    for year in range(2021, 2027):
        root = d.dated(year, base, raw, cards, audit)
        vintage = d.fixed(year)
        rows = root.rows[K + d.labels].copy()
        for mode, baseline in [("annual", vintage), ("deployed", live)]:
            if mode == "deployed" and year < 2025:
                banks[mode].append(banks["annual"][-1])
                continue
            frozen = d.revised(root, baseline, cards, opponent, formal)
            batch = rows.copy()
            batch[d.cols("v9")] = frozen["v9"]
            banks[mode].append(batch)
            if year < 2022:
                continue
            name = "historical" if year < 2025 else mode
            for month in (1, 7):
                anchor = dt.date(year, month, 1)
                past = v.sample(banks[mode], anchor)
                ix = (rows.race_date.str[5:7].lt("07") == (month == 1)).to_numpy()
                part = rows.loc[ix].reset_index(drop=True)
                assert (
                    past.race_date.max()
                    <= str(anchor - dt.timedelta(days=8))
                    < part.race_date.min()
                )
                updated = v.refit(past, cards, opponent, baseline, False)
                b = updated.opponent.copy()
                assert b.shape == (18, 4)
                b[6:9] = baseline.opponent[6:9]
                w = g.Correction(baseline.draw, baseline.pace, b, baseline.incident)
                panel = v.frame(part, root.p[ix])
                changed = d.revised(panel, w, cards, opponent, formal)
                np.testing.assert_array_equal(changed["v9"], frozen["v9"][ix])
                z = v.projections(part, frozen["v13"][ix], changed["v13"])
                arms[name].append(z)
                audit["folds"][name + "_" + str(anchor)] = dict(
                    start=past.race_date.min(),
                    last=past.race_date.max(),
                    training=past.race_id.nunique(),
                    races=part.race_id.nunique(),
                    first_test=part.race_date.min(),
                    last_test=part.race_date.max(),
                    control=baseline.opponent.tolist(),
                    fit=updated.opponent.tolist(),
                    final=b.tolist(),
                )
                print(name, anchor, len(past), len(z), flush=True)
    for name, zs in arms.items():
        z = pd.concat(zs, ignore_index=True)
        is_old = name == "historical"
        assert z.race_id.nunique() == (4752 if is_old else 2838)
        assert not z.duplicated(K).any()
        confirm(
            z,
            ref.loc[ref.race_date.lt("2025") == is_old],
            "live" if name == "deployed" else "base",
        )
        if name == "deployed":
            pd.testing.assert_frame_equal(z[K], fixed[K], check_dtype=False)
            delta = np.abs(
                z[["new_" + k for k in L]].to_numpy()
                - fixed[["restore_course_" + k for k in L]].to_numpy()
            ).max()
            assert delta < 1e-12
            audit["discovery_max_diff"] = float(delta)
        target = OUT / (name + ".parquet")
        z.to_parquet(target, index=False)
        audit["files"][name] = c.file_sha(target)
    audit.update(inputs=d.pins, odds_invariant=True, production_changed=False)
    c.write(OUT / "report.json", c.seal(audit, "report_sha"))


if __name__ == "__main__":
    run()

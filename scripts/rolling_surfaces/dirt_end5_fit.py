"""Fixed out-of-time upstream history for the 4-layer comparison."""

from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_joint_refit_up as up
from .dirt_joint import OUT as OLD, K, c, cols

OUT = OLD.parent / "rolling-dirt-end5-v1"
d, g, ri = up.d, up.g, up.ri
LAYERS = ["draw", "pace", "opponent", "incident"]
DAYS = [str(t.date()) for t in pd.date_range("2024-01", "2026-07", freq="6MS")]
PLAN = dict(
    base="end5 = zero * .95 + independent PL3 * .05",
    window="2024H1..2026H2, Jan/Jul D-8, 8+ only",
    layers=LAYERS,
    arms="reset one layer to vintage; refit layers on 1/2/3 years of same dated upstream scores. All 1/2, each 1/2. Replay downstream and keep dated 3y weights. Check 3y against zero.",
    strength="Mix end5 correction relative to v33_joint5 by head. Clip at CDF crossing by common race step. Fixed omission/halving and prior proper score weights, not market.",
    decision="all,2024,2025,2026,2025+,late,latest_year vs v33 and end5. Strict 3 and lower 10am two-group MAE; late exact2 MAE lower. Reused years.",
    inputs="No same-day odds for learning or inference.",
)


def save(name, value):
    path = OUT / (name + ".json")
    blob = c.seal(value, "sha256")
    if path.exists():
        assert c.read(path) == blob
    else:
        c.write(path, blob)


def read(name):
    return c.sealed(c.read(OUT / (name + ".json")), "sha256")


def prior():
    file = OLD / "ablation/zero.json"
    base = c.sealed(c.read(file), "up_sha")
    assert base["odds_invariant"] and base["sha"] == c.file_sha(
        file.with_suffix(".parquet")
    )
    return base


@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    OUT.mkdir(exist_ok=True)
    base = prior()
    save(
        "plan",
        dict(protocol=PLAN, prior=base["up_sha"], code=c.file_sha(Path(__file__))),
    )
    native, _ = ri.cv.source()
    z = up.source()
    old = z[K].merge(native[K + ri.H], on=K, validate="one_to_one")
    np.testing.assert_array_equal(old[K], z[K])
    z[cols("pl")] = old[ri.H].to_numpy(float)
    cards, legacy, stock, opp, form = d.load()
    part, fits = up.upfit(z, cards, legacy, stock)
    assert fits == base["conversion"]
    file = OUT / "upstream.parquet"
    part.to_parquet(file, index=False)
    history = []
    records = {}
    for stamp in pd.date_range("2021-01", "2026-07", freq="6MS"):
        key = str(stamp.date())
        _, last, end = up.cuts(key)
        rows = part[part.race_date.between(key, end, inclusive="left")].reset_index(
            drop=True
        )
        vintage = d.fixed(stamp.year) if stamp.year < 2025 else d.deployed()
        params = vintage
        if key in DAYS:
            past = pd.concat(history, ignore_index=True)
            record = records[key] = dict(vintage=d.record(vintage), windows={})
            for n in (1, 2, 3):
                start = str((stamp - pd.DateOffset(years=n)).date())
                train = past[past.race_date.between(start, last)].reset_index(drop=True)
                assert (
                    train.race_date.str[:7].nunique() == n * 12
                    and train.race_date.max() <= last < rows.race_date.min()
                )
                params = d.fit(train, cards, opp, form)
                record["windows"][str(n)] = dict(
                    first=train.race_date.min(),
                    last=train.race_date.max(),
                    races=train.race_id.nunique(),
                    coeff=d.record(params),
                )
            assert d.record(params) == base["legacy"][key]["coeff"]
        panel = ri.v.frame(rows, rows[d.cols("v7")].to_numpy(float))
        after = d.revised(panel, params, cards, opp, form)
        for stage in d.STAGES[1:]:
            rows[d.cols(stage)] = after[stage]
        history.append(rows[K + d.labels + sum((d.cols(v) for v in d.STAGES), [])])
        print(key, flush=True)
    save(
        "fit",
        dict(
            plan=read("plan")["sha256"],
            folds=records,
            sha=c.file_sha(file),
            odds_invariant=True,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

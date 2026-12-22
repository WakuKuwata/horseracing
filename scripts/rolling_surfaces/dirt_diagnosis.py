"""Reproduce opp3, then isolate opponent effects without altering other corrections."""

import datetime as dt
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import dirt_variants as v

d, g, c = v.d, v.g, v.c
ROOT = v.ROOT.with_name("rolling-diagnosis-v1")
OUT = ROOT / "dirt"
PLAN = Path(__file__).with_name("diagnosis.json")
BLOCKS = {
    "rating": [0, 1, 3],
    "clock": [2, 4],
    "trend": [5, 17],
    "course": [6, 7, 8],
    "recent": [9, 10, 11],
    "turf": [12, 13],
    "large": [14],
    "prior": [15, 16],
}
# Exploratory joint reversions after examining single-block changes.
PAIRS = {
    "clock_large": BLOCKS["clock"] + BLOCKS["large"],
    "recent_prior": BLOCKS["recent"] + BLOCKS["prior"],
}


def store(block, prefix, values, panel):
    panel.check(values)
    block[prefix + "_win"] = values[:, 0]
    block[prefix + "_top2"] = values[:, 1]
    block[prefix + "_place"] = np.where(
        panel.sizes[panel.races] < 8, values[:, 1], values[:, 2]
    )


def decompose(rows, card, pace, opponent, formal, live, new):
    profile = g.product.research._project(card, opponent)
    design = g.product.research._design(pace, card, profile)[0][
        g.product.RECIPE["family"]
    ]
    assert sorted(sum(BLOCKS.values(), [])) == list(range(design.shape[1]))
    block = card.copy()
    block[v.EVENTS] = rows[v.EVENTS].astype(float)
    block["starts"] = profile[3]
    block["local"] = profile[4]
    block["switch"] = profile[5]
    block["field"] = pace.sizes[pace.races]
    for col, j in zip(
        [
            "long_rating",
            "recent_rating",
            "dirt_clock",
            "form_surprise",
            "clock_surprise",
            "rivals",
        ],
        [0, 1, 2, 9, 10, 11],
        strict=True,
    ):
        block[col] = design[:, j]
    store(block, "pace", pace.p, pace)
    ledger = g.incident.prior._project(pace.rows, formal, 2)

    def apply_final(panel):
        stage = g.incident
        x, flags = stage.increment._matrix(panel, ledger, None)
        return next(
            stage.increment._predict(
                panel, x, flags, {stage.ID: stage.EXPECTED_RULE}, live.incident
            )
        )[1]

    store(block, "bypass", apply_final(pace), pace)
    for name, coeff in [("base", live.opponent), ("new", new.opponent)]:
        panel = g._pool(pace, design, coeff)
        store(block, name + "_v12", panel.p, pace)
        store(block, name, apply_final(panel), pace)
    for name, idx in (BLOCKS | PAIRS).items():
        weights = new.opponent.copy()
        weights[idx] = live.opponent[idx]
        out = apply_final(g._pool(pace, design, weights))
        store(block, "restore_" + name, out, pace)
    return block


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    assert PLAN.read_bytes() == (ROOT / PLAN.name).read_bytes()
    old = c.sealed(c.read(v.OUT / "report.json"), "report_sha")
    path = v.OUT / "opp3.parquet"
    assert old["files"][path.name] == c.file_sha(path)
    previous = pd.read_parquet(path)
    cards, _, base, opponent, formal = d.load()
    raw = d.witness("raw")
    live = d.deployed()
    report = {
        "folds": {},
        "source": c.file_sha(path),
        "plan": c.file_sha(PLAN),
        "code": c.file_sha(__file__),
    }
    bank, blocks = [], []
    for year in range(2022, 2027):
        root = d.dated(year, base, raw, cards, report)
        weights = live if year >= 2025 else d.fixed(year)
        pred = d.revised(root, weights, cards, opponent, formal)
        current = root.rows[v.KEYS + d.labels].copy()
        current[d.cols("v9")] = pred["v9"]
        bank.append(current)
        print("history", year, flush=True)
        if year < 2025:
            continue
        for month in (1, 7):
            anchor = dt.date(year, month, 1)
            history = v.sample(bank, anchor)
            new = v.refit(history, cards, opponent, live, False)
            ref = old["folds"][str(anchor)]["fixed_opp3"]
            np.testing.assert_allclose(
                new.opponent, ref["coefficients"]["opponent"], atol=1e-12, rtol=0
            )
            ix = (current.race_date.str[5:7].lt("07") == (month == 1)).to_numpy()
            rows = current.loc[ix].reset_index(drop=True)
            panel = v.frame(rows, root.p[ix])
            updated = d.revised(panel, new, cards, opponent, formal)
            np.testing.assert_array_equal(updated["v9"], pred["v9"][ix])
            pace = v.frame(rows, updated["v9"])
            card = rows[v.KEYS].merge(
                cards, on=v.KEYS, how="left", validate="one_to_one"
            )
            result = decompose(rows, card, pace, opponent, formal, live, new)
            blocks.append(result)
            report["folds"][str(anchor)] = dict(
                first=history.race_date.min(),
                last=history.race_date.max(),
                races=history.race_id.nunique(),
                matrix=new.opponent.tolist(),
            )
            print("fit", anchor, flush=True)
    frame = pd.concat(blocks, ignore_index=True)
    pd.testing.assert_frame_equal(
        frame[v.KEYS], previous[v.KEYS], check_dtype=False, check_exact=True
    )
    for key in set(previous) - set(v.KEYS):
        np.testing.assert_allclose(
            frame[key].to_numpy(float),
            previous[key].to_numpy(float),
            atol=1e-12,
            rtol=0,
        )
    assert frame.race_id.nunique() == 2838 and not frame.duplicated(v.KEYS).any()
    source = g.p.forecast.dirt.t.HISTORY
    reg = d.flat.production._doc(g.p.INPUT / "report.json", "report_sha", d.pins)
    extras = g.sources._archive(
        source,
        reg["sources"][str(source)],
        d.pins,
        filters=[("track_code", "=", 2), ("race_date", ">=", "2025-01-01")],
        columns=v.KEYS
        + [
            "idm",
            "previous_days_ago",
            "previous_finish_order",
            "idm_vs_field",
            "form_last_distance_gap",
            "form_surface_starts",
            "cyb_workout_index",
            "form_surface_top3_mean3",
        ],
    )
    frame = frame.merge(
        extras, on=v.KEYS, how="left", validate="one_to_one", indicator=True
    )
    assert frame._merge.eq("both").all()
    target = OUT / "effects.parquet"
    frame.drop(columns="_merge").to_parquet(target, index=False)
    report.update(
        inputs=d.pins,
        effects=c.file_sha(target),
        blocks=BLOCKS,
        exploratory_pairs=PAIRS,
        odds_invariant=True,
    )
    c.write(OUT / "report.json", c.seal(report, "report_sha"))


if __name__ == "__main__":
    run()

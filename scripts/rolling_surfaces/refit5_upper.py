"""Walk the dirt correction layers from each dated foundation through v13."""

import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_joint_refit_up import d, g, ri, w, c, K, cuts, FIELDS
from .four_check_inputs import OUT as PAST

OUT = PAST.parent / "refit5-v1/dirt"
PLAN = Path(__file__).with_name("refit5_protocol.json")
ROOT = OUT.parent / "root/roots.parquet"
ROUTES = {
    "full": ("locked", "conversion"),
    "matched": ("control", "control_conversion"),
    "swap": ("locked", "locked"),
    "podium": ("locked", "fixed"),
}


def roots():
    rec = c.sealed(c.read(ROOT.with_suffix(".json")), "root_sha")
    assert rec["sha"] == c.file_sha(ROOT) and rec["odds_invariant"]
    return pd.read_parquet(ROOT), rec["root_sha"]


def values(frame, tag, layer):
    return frame[w.cols(tag + "_" + layer)].to_numpy(float)


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def build(arm):
    OUT.mkdir(parents=True, exist_ok=True)
    part, signature = roots()
    before, after = ROUTES[arm]
    rolling = arm in ("full", "matched")
    cards, legacy, stock, opponent, formal = d.load()
    stock = stock[stock.race_date.lt("2026")].reset_index(drop=True)
    np.testing.assert_array_equal(part[K], stock[K])
    fields = K + d.labels + sum((d.cols(name) for name in d.STAGES), [])
    bank = [legacy[fields]]
    fits = {}
    blocks = []
    for day in pd.date_range("2021-01", "2025-07", freq="6MS" if rolling else "12MS"):
        key = str(day.date())
        start, last, end = cuts(key)
        if not rolling:
            end = str(day.year + 1) + "-01-01"
        mask = part.race_date.between(key, end, inclusive="left")
        q = stock.loc[mask, K + d.labels].reset_index(drop=True)
        if rolling and day.year >= 2022:
            p = pd.concat(bank, ignore_index=True)
            learn = p.loc[p.race_date.between(start, last)].reset_index(drop=True)
            assert (
                learn.race_date.str[:7].nunique() == 36
                and not learn.duplicated(K).any()
            )
            assert learn.race_date.max() <= last < q.race_date.min()
            params = d.fit(learn, cards, opponent, formal)
            fits[key] = dict(
                first=learn.race_date.min(),
                last=learn.race_date.max(),
                races=learn.race_id.nunique(),
                coeff=d.record(params),
            )
        else:
            params = d.fixed(day.year) if day.year < 2025 else d.deployed()

        def revise(tag):
            panel = ri.v.frame(q, values(part.loc[mask], tag, "v7"))
            return d.revised(panel, params, cards, opponent, formal)

        y = revise(after)
        x = y if after == before else revise(before)
        if rolling:
            q[d.cols("v7")] = values(part.loc[mask], after, "v7")
            for stage in d.STAGES[1:]:
                q[d.cols(stage)] = y[stage]
            bank.append(q[fields])
        b = ri.v.projections(q, x["v13"], y["v13"])
        b["opp_shift"] = y["v12"][:, 0] - y["v9"][:, 0]
        b["opp_top2_shift"] = y["v12"][:, 1] - y["v9"][:, 1]
        b["conversion_shift"] = b.new_win - b.base_win
        if arm == "swap":
            assert b.conversion_shift.eq(0).all()
        blocks.append(b[K + FIELDS])
        print(arm, key, len(q), flush=True)
    block = pd.concat(blocks, ignore_index=True).sort_values(K).reset_index(drop=True)
    assert (
        not block.duplicated(K).any()
        and np.isfinite(block[FIELDS].to_numpy(float)).all()
    )
    path = OUT / (arm + "-upper.parquet")
    block.to_parquet(path, index=False)
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                root=signature,
                arm=arm,
                sha=c.file_sha(path),
                odds_invariant=True,
                code=c.file_sha(__file__),
                protocol=c.file_sha(PLAN),
                fits=fits,
            ),
            "upper_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+", choices=list(ROUTES))
    for arm in parser.parse_args().arms:
        build(arm)

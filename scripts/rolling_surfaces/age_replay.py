"""Run paired v24 roots through the same dated specialists and frozen dirt stages."""

from collections import Counter
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import course_recheck as cr

v, d, g, c = cr.v, cr.d, cr.g, cr.c
OUT = cr.ROOT / "age"


def load_year(year, stats):
    blocks = []
    for month in (1, 7):
        stamp = f"{year}-{month:02d}-01"
        path = OUT / (stamp + ".parquet")
        proof = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
        assert proof["sha"] == c.file_sha(path)
        assert proof["odds_probe"] and proof["cutoff_probe"]
        assert proof["latest"] <= proof["bounds"]["results_through"] < proof["forecast"]
        assert proof["bounds"]["anchor"] == stamp and proof["lag"] == 7
        pieces = Counter()
        for kind in ["root", "turn", "exposure"]:
            models = proof["fits"]["age_" + kind]["files"]
            assert len(models) == 2
            for role, meta in models.items():
                model = OUT / stamp / "age" / kind / (role + ".txt")
                assert (
                    c.file_sha(model) == meta["sha"]
                    and c.file_sha(model.with_suffix(".json")) == meta["contract_sha"]
                )
                pieces.update(meta["feature_splits"])
        assert set(pieces) == set(proof["features"])
        stats[stamp] = dict(
            fit=c.file_sha(path.with_suffix(".json")),
            splits=dict(pieces),
            latest=proof["latest"],
        )
        blocks.append(pd.read_parquet(path))
    return pd.concat(blocks, ignore_index=True)


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def run():
    assert cr.PLAN.read_bytes() == (cr.ROOT / cr.PLAN.name).read_bytes()
    ref = cr.controls()
    cards, _, base, opponent, formal = d.load()
    raw = d.witness("raw")
    audit = dict(
        plan=c.file_sha(cr.PLAN), code=c.file_sha(__file__), roots={}, files={}
    )
    files = {}
    for year in [2024, 2025, 2026]:
        forecast = load_year(year, audit["roots"])
        current = d.dated(year, base, raw, cards, audit)
        rows = current.rows.reset_index(drop=True)
        pd.testing.assert_frame_equal(
            rows[cr.K + d.labels],
            forecast[cr.K + d.labels],
            check_dtype=False,
            check_exact=True,
        )
        cont = forecast[d.cols("base")].to_numpy(float)
        new = forecast[d.heads].to_numpy(float)
        stock = base.loc[base.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        pd.testing.assert_frame_equal(stock[cr.K], rows[cr.K], check_dtype=False)
        panel = v.frame(rows, stock[d.cols("stock")].to_numpy(float))
        old = stock[d.cols("old")].to_numpy(float)

        def mix(p):
            return g.replace_global(panel, cards, old, p)

        np.testing.assert_allclose(mix(cont).p, current.p, rtol=0, atol=1e-12)
        candidate = mix(new)
        weights = d.fixed(year) if year == 2024 else d.deployed()
        before = d.revised(current, weights, cards, opponent, formal)
        after = d.revised(candidate, weights, cards, opponent, formal)
        name = "historical" if year == 2024 else "deployed"
        final = v.projections(rows, before["v13"], after["v13"])
        cr.confirm(
            final,
            ref[ref.race_date.str.startswith(str(year))],
            "base" if year == 2024 else "live",
        )
        for suffix, frame in [("_raw", v.projections(rows, cont, new)), ("", final)]:
            files.setdefault(name + suffix, []).append(frame)
        print(
            year,
            final.race_id.nunique(),
            len(rows),
            float(np.abs(cont - new).max()),
            flush=True,
        )
    for name, blocks in files.items():
        path = OUT / (name + ".parquet")
        z = pd.concat(blocks, ignore_index=True)
        assert not z.duplicated(cr.K).any()
        assert z.race_id.nunique() == (1579 if name.startswith("historical") else 2838)
        z.to_parquet(path, index=False)
        audit["files"][name] = c.file_sha(path)
    audit.update(inputs=d.pins, odds_invariant=True, production_changed=False)
    c.write(OUT / "replay.json", c.seal(audit, "report_sha"))


if __name__ == "__main__":
    run()

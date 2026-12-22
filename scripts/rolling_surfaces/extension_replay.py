"""Replay all downstream corrections from the same complete dirt fields."""

import sys
from unittest.mock import patch
from collections import defaultdict

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import dirt_conversion as conv

ar, d, c, v, K, H, ROOT = conv.ar, conv.d, conv.c, conv.v, conv.K, conv.H, conv.ROOT
g = d.g


def year_data(folder, proof, year):
    batches = []
    for month in ("01", "07"):
        stamp = f"{year}-{month}-01"
        path = folder / (stamp + ".parquet")
        assert c.file_sha(path) == proof["files"][stamp]
        batches.append(pd.read_parquet(path))
    return pd.concat(batches, ignore_index=True)


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def replay(kind):
    assert kind in ("conversion", "specialist")
    folder = ROOT / kind
    plan = conv.PLAN
    assert plan.read_bytes() == (ROOT / plan.name).read_bytes()
    trained = c.sealed(c.read(folder / "report.json"), "report_sha")
    if kind == "specialist":
        assert trained["odds_probe"] and all(
            f["max_reference_error"] < 1e-12 for f in trained["folds"].values()
        )
    else:
        assert trained["odds_invariant"] and trained["plan"] == c.file_sha(plan)
    audit = dict(
        plan=c.file_sha(plan),
        training=c.file_sha(folder / "report.json"),
        code=c.file_sha(__file__),
        roots={},
        files={},
    )
    cards, _, stock, opponent, formal = d.load()
    ref = ar.cr.controls()
    base_outputs = c.sealed(c.read(ar.OUT / "replay.json"), "report_sha")
    blocks = defaultdict(list)
    for year in (2024, 2025, 2026):
        scope = "dated" if year == 2024 else "live"
        control = d.fixed(year) if year == 2024 else d.deployed()
        rows = stock.loc[stock.race_date.str.startswith(str(year))].reset_index(
            drop=True
        )
        root = ar.load_year(year, audit["roots"])
        pred = year_data(folder, trained, year)
        pd.testing.assert_frame_equal(
            rows[K + d.labels], root[K + d.labels], check_dtype=False, check_exact=True
        )
        pd.testing.assert_frame_equal(
            rows[K], pred[K], check_dtype=False, check_exact=True
        )
        assert all(base_outputs["roots"][s] == a for s, a in audit["roots"].items())
        base = root[d.cols("base")].to_numpy(float)
        age = root[H].to_numpy(float)
        panel = v.frame(rows, rows[d.cols("stock")].to_numpy(float))
        old = rows[d.cols("old")].to_numpy(float)
        original = g.replace_global(panel, cards, old, base)
        before = d.revised(original, control, cards, opponent, formal)
        final = before["v13"]
        targets = ref.loc[ref.race_date.str.startswith(str(year))]
        ar.cr.confirm(
            v.projections(rows, final, final),
            targets,
            "base" if year == 2024 else "live",
        )

        def put(name, a, b):
            blocks[scope + "_" + name].append(v.projections(rows, a, b))

        if kind == "conversion":
            np.testing.assert_array_equal(pred[H].to_numpy(), base)
            for name in conv.RULES:
                improved = pred[d.cols(name)].to_numpy(float)
                mixed = g.replace_global(panel, cards, old, improved)
                end = d.revised(mixed, control, cards, opponent, formal)["v13"]
                put(name + "_raw", base, improved)
                put(name + "_mix", original.p, mixed.p)
                put(name, final, end)
        else:
            meters = (
                rows[K]
                .merge(cards, on=K, how="left", validate="one_to_one")
                .distance.to_numpy()
            )
            w = np.asarray(g.distance.WEIGHTS)[
                np.searchsorted(g.distance.LIMITS, meters, side="left")
            ][:, None]
            current = pred[d.cols("current")].to_numpy(float)
            plain = pred[d.cols("base")].to_numpy(float)
            added = pred[H].to_numpy(float)
            np.testing.assert_allclose(
                (1 - w) * base + w * current, original.p, rtol=0, atol=1e-12
            )
            put("both_raw", base, age)
            finals = {}
            for name, a, b in (
                ("schedule", base, plain),
                ("special_only", base, added),
                ("both", age, added),
            ):
                mixed = v.frame(rows, (1 - w) * a + w * b)
                end = d.revised(mixed, control, cards, opponent, formal)["v13"]
                put(name + "_mix", original.p, mixed.p)
                put(name, final, end)
                finals[name] = end
            put("same_schedule", finals["schedule"], finals["both"])
        print(kind, year, len(rows), flush=True)
    for name, x in blocks.items():
        z = pd.concat(x, ignore_index=True)
        assert not z.duplicated(K).any() and z.race_id.nunique() == (
            1579 if name.startswith("dated") else 2838
        )
        path = folder / (name + ".parquet")
        z.to_parquet(path, index=False)
        audit["files"][name] = c.file_sha(path)
    audit.update(sources=d.pins, odds_invariant=True, production_changed=False)
    c.write(folder / "replay.json", c.seal(audit, "replay_sha"))


if __name__ == "__main__":
    replay(sys.argv[1])

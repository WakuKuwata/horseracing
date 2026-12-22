"""Paired scoring of conversion and specialist changes, conditional on the same final market cohorts."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from . import recheck_scores as rs
from .extension_replay import ROOT, conv, v, c, d, K, ar


def short_scores(z, y):
    for period, part in rs.slices(z):
        tagged = y.loc[y.race_id.isin(part.race_id)]
        delta = rs.vs.losses(part, "base_", "new_") + [rs.vs.group_loss(tagged)]
        yield dict(
            period=period,
            races=part.race_id.nunique(),
            runners=len(part),
            market_races=tagged.race_id.nunique(),
            **dict(zip(rs.vs.METRICS, delta, strict=True)),
        )


def score(kind):
    folder = ROOT / kind
    file = folder / "replay.json"
    replay = c.sealed(c.read(file), "replay_sha")
    assert c.file_sha(folder / "report.json") == replay["training"]
    assert replay["odds_invariant"] and replay["plan"] == c.file_sha(conv.PLAN)
    prices, groups, price_sha = rs.tables()
    cards = pd.read_parquet(d.out / "cards.parquet", columns=K + ["age"])
    p = v.OUT / "opp3.parquet"
    assert c.file_sha(p) == c.read(ar.cr.prior.OUT / "report.json")["source"]
    flagged = pd.read_parquet(p)
    stages, metrics, windows, segments = [], [], [], []
    details = {}
    for key, digest in replay["files"].items():
        path = folder / (key + ".parquet")
        assert c.file_sha(path) == digest
        z = pd.read_parquet(path)
        live = key.startswith("live_")
        model = key.split("_", 1)[1]
        stage = (
            "raw"
            if model.endswith("_raw")
            else ("mix" if model.endswith("_mix") else "final")
        )
        name = model.removesuffix("_mix").removesuffix("_raw")
        scope = "live" if live else "dated"
        frozen = groups["fixed" if live else "dated"]
        fixed = stage == "final" and name != "same_schedule"
        _, y = rs.cohorts_for(z, prices, frozen, fixed)
        short = pd.DataFrame(short_scores(z, y)).assign(
            model=name, stage=stage, scope=scope
        )
        stages.append(short)
        if stage != "final":
            continue
        stats, table = rs.measure(name, z, prices, frozen, fixed)
        df = pd.DataFrame(table).assign(scope=scope, stage=stage)
        delta = df.pivot(index="period", columns="metric", values="delta")
        np.testing.assert_allclose(
            delta,
            short.set_index("period").loc[delta.index, delta.columns],
            atol=1e-12,
            rtol=0,
        )
        metrics.append(df)
        details[key] = stats
        if live:
            windows.append(pd.DataFrame(rs.vs.sliced(z, y)).assign(model=name))
            segments.append(
                pd.DataFrame(rs.subgroups(z, cards, flagged)).assign(model=name)
            )
    files = {}
    for k, frames in [
        ("stages", stages),
        ("metrics", metrics),
        ("windows", windows),
        ("groups", segments),
    ]:
        target = folder / (k + ".csv")
        pd.concat(frames, ignore_index=True).to_csv(target, index=False)
        files[k] = c.file_sha(target)
    c.write(
        folder / "evaluation.json",
        c.seal(
            dict(
                scores=details,
                files=files,
                training=c.file_sha(file),
                prices=price_sha,
                code=c.file_sha(Path(__file__)),
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    score(sys.argv[1])

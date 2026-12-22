"""Frozen growth-only sensitivity check on 2022-23 historical correction vintages."""

from datetime import timedelta
from unittest.mock import patch
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from . import hurdle_novice as n
from . import hurdle_novice_inputs as i
from . import hurdle_novice_scores as score

OUT = n.OUT / "early"
h, w, c = n.h, n.w, n.c


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    decision = c.sealed(c.read(n.OUT / "evaluation.json"), "evaluation_sha")
    assert decision["files"]["decisions"] == c.file_sha(n.OUT / "decisions.csv")
    rules = pd.read_csv(n.OUT / "decisions.csv")
    assert list(rules.loc[rules.eligible].model) == ["growth"]
    plan = dict(
        model="growth",
        features=n.BLOCKS["growth"],
        penalty=n.L2,
        dates="2022-2023",
        training="3y D-8",
        selection=c.file_sha(n.OUT / "evaluation.json"),
        program=c.file_sha(n.__file__),
        source=c.file_sha(i.__file__),
        control="Signed 2022 vintage on both sides; supplemental check. Reused by other research.",
    )
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", plan)
    assert plan == c.read(OUT / "plan.json")
    pins = {}
    rows, data, receipt = w.hv.load(h.OUT)
    jumps, flat = i.sources(receipt, pins)
    project = h.Projection(rows, data, receipt["bridge"])
    stamps = rows.race_date.map(h.study.prior._anchor)
    parts = []
    with patch.object(h.early.research, "_form", project.form):
        for anchor in h.ANCHORS:
            if anchor.year >= 2024:
                break
            mask = stamps.eq(anchor)
            card = rows.loc[mask].reset_index(drop=True)
            control, _ = h.checked(
                card, data["raw"][mask], h.vintage(anchor.year, pins), project
            )
            card[n.H] = control["v7"]
            parts.append(card)
    z = pd.concat(parts, ignore_index=True)
    z["target"] = n.protect.eligible(z)
    target = z.loc[z.target, n.K + ["jump_starts", "distance", "flat_starts"]]
    # Remove all 2024+ records physically as well as using normal D-7 feature guards.
    features = i.project(
        target,
        jumps.loc[jumps.race_date.lt("2024")],
        flat.loc[flat.race_date.lt("2024") & flat.horse_id.isin(target.horse_id)],
    )
    z = z.join(features)
    stamps = z.race_date.map(h.study.prior._anchor)
    forecasts = []
    folds = {}
    for anchor in h.ANCHORS:
        if anchor.year not in (2022, 2023):
            continue
        lower = str(anchor.replace(year=anchor.year - 3))
        cutoff = str(anchor - timedelta(days=8))
        train = z.loc[z.target & z.race_date.between(lower, cutoff)]
        assert train.race_date.map(h.study.prior._anchor).nunique() == 6
        fit = n.train(train, "growth")
        folds[str(anchor)] = dict(
            learn=len(train),
            wins=int(train.win.sum()),
            first=train.race_date.min(),
            last=train.race_date.max(),
            cutoff=cutoff,
            parameters=fit,
        )
        test = z.loc[stamps.eq(anchor)].reset_index(drop=True)
        feed = test[["race_id", "jump_starts", "idm", *n.H, *n.BLOCKS["growth"]]]
        s = n.matrix(feed.loc[test.target], fit) @ np.array(fit["beta"])

        def predict(card):
            scores = np.zeros((len(card), 4))
            allowed = n.protect.eligible(card)
            scores[allowed] = n.matrix(card.loc[allowed], fit) @ np.array(fit["beta"])
            np.testing.assert_array_equal(scores[allowed], s)
            return n.balance(card[n.H].to_numpy(float), scores, card.race_id)

        candidate = predict(feed)
        np.testing.assert_array_equal(candidate, predict(feed.assign(**h.PROBE)))
        out = test[n.K + n.EVENTS].copy()
        for name, arr in [("base", test[n.H].to_numpy(float)), ("new", candidate)]:
            out[[name + "_" + k for k in n.EVENTS]] = w.hv.paid(test, arr)
        forecasts.append(out)
    path = OUT / "growth.parquet"
    results = pd.concat(forecasts, ignore_index=True)
    results.to_parquet(path, index=False)
    ref = c.sealed(c.read(h.OUT / "scores.json"), "scores_sha")
    assert ref["early"] == c.file_sha(h.OUT / "supplement.parquet")
    old = pd.read_parquet(h.OUT / "supplement.parquet").reset_index(drop=True)
    keys = n.K + n.EVENTS + ["base_" + t for t in n.EVENTS]
    pd.testing.assert_frame_equal(
        results[keys], old[keys], check_dtype=False, check_exact=True
    )
    prices = score.rs.score.OUT / "market/market.parquet"
    assert ref["prices"] == c.file_sha(prices)
    group = h.OUT / "early-groups.parquet"
    detail, records = score.rs.measure(
        "growth", results, pd.read_parquet(prices), pd.read_parquet(group), True
    )
    summary = pd.DataFrame(records)
    cuts = pd.DataFrame(
        score.segments(
            results.join(
                z.loc[z.race_date.ge("2022"), ["jump_starts", "target"]].reset_index(
                    drop=True
                )
            )
        )
    )
    cuts.to_csv(OUT / "groups.csv", index=False)
    summary.to_csv(c.ROOT / "docs/research/hurdle-novice-early.csv", index=False)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(
                plan=plan,
                folds=folds,
                inputs=pins,
                predictions=c.file_sha(path),
                odds_invariant=True,
                code=c.file_sha(__file__),
                scores=detail,
                prices=ref["prices"],
                cohort=c.file_sha(group),
            ),
            "report_sha",
        ),
    )
    print(summary.pivot(index="period", columns="metric", values="delta"))
    print(
        cuts.query("segment=='target' and metric=='win'")[
            ["period", "runners", "actual", "current", "candidate"]
        ]
    )


if __name__ == "__main__":
    run()

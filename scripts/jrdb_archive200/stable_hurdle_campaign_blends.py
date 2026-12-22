"""Compare fixed low-share blends of the obstacle campaign challengers."""

from itertools import combinations
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_hurdle_campaign_hazard_study as study

OUT = study.OUT.with_name("stable-hurdle-campaign-blends-20261203-v1")


def run():
    c, reference = study.common, study.REFERENCE
    read = study.baseline.risk.reference._read
    trust = {str(Path(__file__)): c.file_sha(Path(__file__))}
    report = read(study.OUT / "report.json", "report_sha", trust)
    source = read(study.OUT / "registration.json", "registration_sha", trust)
    c.require(
        report["registration_sha"] == source["registration_sha"]
        and source["same_day_jra_odds_in_input"] is False
        and report["same_day_odds_mutation_invariant"] is True,
        "HURDLE_CAMPAIGN_BLEND_LINEAGE",
    )
    predictions = study.baseline.risk.reference._parquet(
        study.OUT / "predictions.parquet", report["prediction_sha"], trust
    )
    shares = {
        f"{arm}-{weight}": {arm: weight}
        for arm in study.ARMS
        for weight in (0.125, 0.25, 0.50)
    }
    shares.update(
        {f"{a}+{b}": {a: 0.25, b: 0.25} for a, b in combinations(study.ARMS, 2)}
    )
    store = ArtifactStore(OUT)
    registration = c.seal(
        {
            "upstream": trust,
            "parent": report["report_sha"],
            "shares": shares,
            "selection": "fixed common weights ranked on 2024–25 only, separately evaluated 2026 and saved morning",
            "research_phase": "supplemental mixtures of already evaluated stand-alone models",
            "same_day_jra_odds_in_input": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def score(periods):
        rows = predictions.loc[predictions.cohort.isin(periods)]
        columns = study.HEADS
        components = {
            name: rows[[f"{name}_{h}" for h in columns]].to_numpy(float)
            for name in (reference, "production_v7", *study.ARMS)
        }
        base = components[reference]
        for name, weights in shares.items():
            blended = base.copy()
            for arm, weight in weights.items():
                blended += weight * (components[arm] - base)
            np.testing.assert_array_less(-1e-12, blended)
            np.testing.assert_array_less(-1e-12, np.diff(blended, axis=1))
            components[name] = blended
        return study.window._score(
            rows, components, [(name, reference) for name in shares]
        )

    def achieved(result, name):
        return all(
            m["delta"] < 0
            for m in result["paired_policy_deltas"][f"{name}__vs__{reference}"].values()
        )

    development = score(("2024", "2025"))
    shortlist = [name for name in shares if achieved(development, name)]
    selected = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "shortlist": shortlist,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selected)
    periods = {
        period: score((period,)) for period in ("2024", "2025", "2026", "morning")
    }
    confirmed = [
        name
        for name in shortlist
        if all(achieved(periods[k], name) for k in ("2026", "morning"))
    ]
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": selected["selection_sha"],
                "candidate_count": len(shares),
                "additional_fit_count": 0,
                "confirmed": confirmed,
                "development": development,
                "periods": periods,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)

"""Replay the frozen small-tree foundation challenger on the earlier 2023 cohort."""

from datetime import date
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_base_improvement as study


@threadpool_limits.wrap(limits=1)
def run():
    store = ArtifactStore(study.OUT.with_name("stable-flat-base-2023-20261203-v1"))
    c = study.c
    pins = {str(Path(__file__).resolve()): c.file_sha(Path(__file__))}
    report = study.flat.production._doc(study.OUT / "report.json", "report_sha", pins)
    registered = study.flat.production._doc(
        study.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        registered["registration_sha"] == report["registration_sha"]
        and study.ARMS["small_leaves"] == registered["recipes"]["small_leaves"],
        "FLAT_BASE_2023_FIXED_RECIPE",
    )
    rows, morning, numeric, categories, panels, _, _, _ = study._load(pins)
    config = study.production.policy()
    anchors = [
        study.production.period(date(2023, month, 1), config) for month in (1, 7)
    ]
    seal = c.seal(
        {
            "sources": pins,
            "policy": config,
            "anchor_rules": anchors,
            "candidate": "small_leaves",
            "direct_jra_odds": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", seal)
    results = [
        study._fit(
            rows,
            morning,
            rule,
            config,
            numeric,
            categories,
            ["control", "small_leaves"],
            store,
        )
        for rule in anchors
    ]
    forecasts = study._combine([v for v, _ in results])
    hashes = {}
    for name, (values, _) in forecasts.items():
        output = store.write_parquet(f"{name}.parquet", values)
        hashes[output.name] = c.file_sha(output)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": seal["registration_sha"],
                "parents": report["report_sha"],
                "score": study._summaries(study._panels(panels, ("2023",)), forecasts),
                "models": [m for _, m in results],
                "predictions_sha": hashes,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)

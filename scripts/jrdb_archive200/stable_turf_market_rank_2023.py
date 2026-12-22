"""Replay the fixed 2025/2026 candidates on an earlier archived turf season."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import stable_probability_audit as audit
from . import stable_turf_market_dependency as market
from . import stable_turf_rank_mass as rank_mass

q, c, common, lite, pipeline = (
    market.q,
    market.c,
    market.common,
    market.lite,
    market.experiment,
)


def _retained(folder):
    report = c._sealed(folder / "report.json", "report_sha")
    selection = c._sealed(folder / "selection.json", "selection_sha")
    registration = c._sealed(folder / "registration.json", "registration_sha")
    c.REQUIRE(
        report["registration_sha"] == registration["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"],
        "TURF_2023_REPORT_CHANGED",
    )
    success = set.intersection(
        *[
            {t["id"] for t in period["trials"] if max(t["delta"].values()) < 0}
            for period in report["replays"].values()
        ]
    )
    return (
        report["report_sha"],
        registration,
        [t for t in selection["trials"] if t["id"] in success],
    )


def run(market_folder, rank_folder, output):
    cohorts = dict(market=_retained(market_folder), rank=_retained(rank_folder))
    store = pipeline.ArtifactStore(output.resolve())
    summary = {
        name: {"parent_report_sha": value[0], "candidates": value[2]}
        for name, value in cohorts.items()
    }
    if not any(v[2] for v in cohorts.values()):
        return store.write_json("report.json", common.seal(summary, "report_sha"))
    archive = c._sealed(audit.LONG / "report.json", "report_sha")
    axes, _, spec, release_path, release, refs = market.a._read_inputs()
    source = audit._probabilities(release_path, release, archive, refs)[2023]
    year = axes.race_date.str[:4].astype(int)
    columns = list(
        dict.fromkeys(c.KEYS + c.LABELS + spec["numeric"] + spec["categorical"])
    )
    train = axes.loc[year.between(2016, 2021), columns].reset_index(drop=True)
    test = axes.loc[year.eq(2023), columns].reset_index(drop=True)
    c.REQUIRE(test[c.KEYS].equals(source[c.KEYS]), "TURF_2023_FIELD_CHANGED")
    selection = c._sealed(q.PRIOR / "selection.json", "selection_sha")
    anchor = next(t for t in selection["candidates"] if t["id"] == market.ANCHOR)
    labels = pipeline.refine.prev._fast_layout(test)
    sizes = labels[0]
    base = source[list(c.serving.PROBABILITIES)].to_numpy()
    turf = lite._masks(test, sizes)["all_turf"]
    lite._prepare(train, test, spec, 2023)
    fitted, _ = lite._fit(lite._key(anchor), {anchor["trees"]}, None)
    lite.CACHE.clear()
    projected = lite.s._compose("joint", fitted[anchor["trees"]], (), sizes)
    v5 = lite.s._mix(base, projected, turf, sizes, anchor["weight"])
    test, p = pipeline._slice(test, {"production": base, market.ANCHOR: v5})
    market_candidates = cohorts["market"][2]
    if market_candidates:
        train = train.loc[train.track_code.eq(1)].reset_index(drop=True)
        variants = {
            name: market._train(
                train,
                test,
                spec,
                cohorts["market"][1]["configurations"][name],
                trees,
                None,
            )
            for name, trees in pipeline._model_rounds(market_candidates).items()
        }
        summary["market"]["comparison"] = pipeline._evaluate(
            test,
            p,
            variants,
            market_candidates,
            "2023",
            store,
        )
    rank_candidates = cohorts["rank"][2]
    if rank_candidates:
        summary["rank"]["comparison"] = rank_mass._evaluate(
            test,
            p[market.ANCHOR],
            rank_candidates,
            store,
            "2023",
        )
    for path in (
        Path(__file__),
        Path(market.__file__),
        Path(rank_mass.__file__),
        market_folder / "report.json",
        rank_folder / "report.json",
    ):
        refs[str(path)] = common.file_sha(path)
    return store.write_json(
        "report.json",
        common.seal(
            {
                **summary,
                "scope": "Frozen candidates with lower values for all three probability errors in 2025 and 2026.",
                "train_history_through": "2021",
                "source_pins": refs,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--market", type=Path, required=True)
    cli.add_argument("--rank", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.market, args.rank, args.output), flush=True)

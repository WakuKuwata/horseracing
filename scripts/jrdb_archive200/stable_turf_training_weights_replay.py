"""Check fixed turf training proposals against the earlier archived season."""

from __future__ import annotations

import argparse
from pathlib import Path


from . import stable_probability_audit as audit
from . import stable_turf_training_weights as study

ensemble, c, common = study.ensemble, study.c, study.common
YEAR = 2023


def run(previous, output):
    report = c._sealed(previous / "report.json", "report_sha")
    registration = c._sealed(previous / "registration.json", "registration_sha")
    selection = c._sealed(previous / "selection.json", "selection_sha")
    c.REQUIRE(
        report["registration_sha"] == registration["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"]
        and registration["sources"][str(Path(study.__file__))]
        == common.file_sha(Path(study.__file__)),
        "TURF_WEIGHT_REPLAY_RESEARCH_CHANGED",
    )
    retained = set.intersection(
        *[
            {t["id"] for t in year["trials"] if max(t["delta"].values()) < 0}
            for year in report["replays"].values()
        ]
    )
    choices = [t for t in selection["trials"] if t["id"] in retained]
    store = study.ArtifactStore(output.resolve())
    proofs = {
        "parent_report_sha": report["report_sha"],
        "period": YEAR,
        "qualification": "Lower error on all three metrics in both 2025 and 2026 replays.",
        "candidates": choices,
    }
    if not choices:
        return store.write_json("report.json", common.seal(proofs, "report_sha"))

    raw = c._sealed(audit.LONG / "report.json", "report_sha")
    axes, _, native, release_path, active, refs = ensemble.a._read_inputs()
    base_file = audit._probabilities(release_path, active, raw, refs)[YEAR]
    years = axes.race_date.str[:4].astype(int)
    cols = list(
        dict.fromkeys(c.KEYS + c.LABELS + native["numeric"] + native["categorical"])
    )
    train = axes.loc[years.between(2016, YEAR - 2), cols].reset_index(drop=True)
    test = axes.loc[years.eq(YEAR), cols].reset_index(drop=True)
    c.REQUIRE(
        test[c.KEYS].equals(base_file[c.KEYS]), "TURF_WEIGHT_REPLAY_FIELD_CHANGED"
    )

    prior = c._sealed(ensemble.PRIOR / "selection.json", "selection_sha")
    anchor = next(t for t in prior["candidates"] if t["id"] == study.ANCHOR)
    sizes = study.refine.prev._fast_layout(test)[0]
    base = base_file[list(c.serving.PROBABILITIES)].to_numpy()
    study.lite._prepare(train, test, native, YEAR)
    native_scores, _ = study.lite._fit(study.lite._key(anchor), {anchor["trees"]}, None)
    study.lite.CACHE.clear()
    specialist = study.lite.s._compose(
        "joint", native_scores[anchor["trees"]], (), sizes
    )
    probability = study.lite.s._mix(
        base,
        specialist,
        study.lite._masks(test, sizes)["all_turf"],
        sizes,
        anchor["weight"],
    )
    test, probability = study._slice(
        test, {"production": base, study.ANCHOR: probability}
    )
    result = {}
    for name, checkpoints in study._model_rounds(choices).items():
        result[name], _ = study._fit(
            train, test, native, registration["recipes"][name], YEAR, checkpoints, None
        )
    for p in (
        Path(__file__),
        Path(study.__file__),
        previous / "report.json",
        previous / "selection.json",
        previous / "registration.json",
        ensemble.PRIOR / "selection.json",
        audit.LONG / "report.json",
    ):
        refs[str(p)] = common.file_sha(p)
    board = study._evaluate(test, probability, result, choices, str(YEAR), store)
    proofs.update(comparison=board, source_pins=refs, train_history_through=YEAR - 2)
    return store.write_json("report.json", common.seal(proofs, "report_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--previous", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.previous, args.output), flush=True)

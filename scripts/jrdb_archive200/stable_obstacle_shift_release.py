"""Publish the selected v5 correction adjustment for JRDB obstacle forecasts."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_recent_teacher_obstacle as v5

ROOT, src, v1, v2, common, serving = (
    v5.ROOT,
    v5.src,
    v5.v1,
    v5.v2,
    v5.common,
    v5.serving,
)
KEYS, HEADS = list(v5.KEYS), v5.HEADS
MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-form-support-shift65-v6"
RULE = "cceae6e539e594aa"
RECIPE = {
    "family": "v5_change",
    "gate": "bridged",
    "objective": "paid_place",
    "penalty": 0.025,
    "share": 0.65,
}
PARENT_SHA = "3437f01300f4aecff986cb09d1fb26d707662fbc7051c11c167b03a2a52eba68"
STUDY = "stable-v5-obstacle-graph-20261202-v1"
RESEARCH_SHA = "1ce6eb5c64dae5869c98d5de121eef881f594324ae29f1bdd2ccc0bd58ff60e5"
REGISTRATION_SHA = "cd0d99284a454f188aa9bbf7d67a12ba61ea7389260862873e13fe461b55626e"
SELECTION_SHA = "09ea489cb7b4ec4c4b5c8c24c9b3ff2cbbca921f2bb8ce8514390c14ec8bffc5"
AUDIT_SHA = "4dcc3347d87df784401428fa064d919aa36e71135c3b7379794b3874e9dc7d2b"
COEFFICIENTS_SHA = "5a65fda7ab068fefb24d714bfd8647fec8d86abb3a25f4c90b5c2396ac1e860a"
HISTORY_SHA = "014092e4bddea99f20bd400c59181452efb7eb388c13063725b5bef456b640eb"
FILES = ("coefficients.json", "evaluation.json", "morning-predictions.parquet")
FIT_YEARS = ["2018", "2019", "2020", "2021", "2022"]
TEACHER_YEARS = ["2024", "2025"]
GATE_STARTS, GATE_DAYS = 14, 1095
GATE_HALF_LIFE, GATE_DISTANCE_SCALE = 365, 650
CONTRACT = "OBSTACLE_SHIFT_RELEASE_CONTRACT"


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    files = (Path(__file__), Path(v5.__file__), Path(src.__file__), Path(v2.__file__))
    return {
        str(file.resolve().relative_to(ROOT)): common.file_sha(file) for file in files
    }


def _coefficients(raw):
    matrix = np.asarray(raw, dtype=float)
    common.require(
        common.digest(raw) == COEFFICIENTS_SHA
        and matrix.shape == (9, 4)
        and np.isfinite(matrix).all(),
        "OBSTACLE_SHIFT_FROZEN_COEFFICIENTS",
    )
    return matrix


def verify_release(root, release, *, directory=None):
    path = (
        release_path(root)
        if directory is None
        else Path(directory).resolve() / "manifest.json"
    )
    common.require(
        v1._read(path, "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and release["track_code"] == 3
        and release["recipe"] == RULE
        and release["target_market_prices_used"] is False
        and release["history_lag_days"] == src.LAG_DAYS
        and release["bridge_history_sha"] == HISTORY_SHA
        and release["code_sha"] == _code_pins()
        and set(release["files"]) == set(FILES),
        CONTRACT,
    )
    coefficients = _coefficients(
        common.read(v1._manifest_file(path.parent, release, "coefficients.json"))[
            "matrix"
        ]
    )
    evidence = v1._read(
        v1._manifest_file(path.parent, release, "evaluation.json"), "evaluation_sha"
    )
    v1._manifest_file(path.parent, release, "morning-predictions.parquet")
    parent = v1._read(v5.release_path(root), "release_sha")
    common.require(
        parent["release_sha"]
        == release["parent_release_sha"]
        == evidence["parent_release_sha"]
        == PARENT_SHA
        and release["base_release_sha"] == parent["base_release_sha"]
        and release["model_year"] == parent["model_year"]
        and release["training_cutoff"] == parent["training_cutoff"]
        and release["evaluation_sha"] == evidence["evaluation_sha"]
        and evidence["approved"] is True
        and evidence["candidate"] == RULE
        and evidence["research_sha"] == RESEARCH_SHA
        and evidence["registration_sha"] == REGISTRATION_SHA
        and evidence["selection_sha"] == SELECTION_SHA
        and evidence["independent_audit_sha"] == AUDIT_SHA
        and evidence["exact_v5_parent_replay"] is True
        and evidence["exact_v5_fallback"] is True
        and evidence["same_day_odds_invariant"] is True
        and evidence["saved_morning_races"] == 6
        and evidence["saved_morning_runners"] == 65
        and 0 <= evidence["maximum_probability_delta"] <= 1e-12,
        "OBSTACLE_SHIFT_PARENT_OR_EVIDENCE",
    )
    return parent, v5.verify_release(root, parent), coefficients


def _bridge_history(root, day, cutoff, parent, proof):
    path = serving.obstacle_release_path(root)
    base = v1._read(path, "release_sha")
    common.require(
        base["release_sha"] == parent["base_release_sha"]
        and base["files"]["history.parquet"]
        == proof["previous_runs_sha"]
        == HISTORY_SHA,
        "OBSTACLE_SHIFT_BRIDGE_ARCHIVE",
    )
    archive = v1._manifest_file(path.parent, base, "history.parquet")
    field = [*KEYS, "track_code", "venue_code", "distance"]
    history, formal = src.production_history(
        root,
        day,
        cutoff,
        pd.read_parquet(
            archive, columns=src.HISTORY, filters=[("track_code", "==", 3)]
        ),
        archive_ready_at=datetime.fromisoformat(base["archive_ready_at"]),
    )
    common.require(formal == proof["recent_formal_sed"], "OBSTACLE_SHIFT_FORMAL_SED")
    jump = history.loc[history.track_code.eq(3), field]
    bound = (day - timedelta(days=src.LAG_DAYS)).isoformat()
    common.require(
        not jump.empty
        and jump.race_date.le(bound).all()
        and not jump.duplicated(KEYS).any(),
        "OBSTACLE_SHIFT_HISTORY_AVAILABILITY",
    )
    return jump


def _bridged(rows, history, day):
    """Detect long-profile bridge support without computing unused rank-shift features."""
    historical = history.sort_values(
        ["race_date", "race_id", "horse_number"], kind="stable"
    )
    priors = {
        str(horse): starts.tail(GATE_STARTS)
        for horse, starts in historical.groupby("horse_id", sort=False)
    }
    fields = {
        str(rid): {str(horse) for horse in starts.horse_id}
        for rid, starts in historical.groupby("race_id", sort=False)
    }
    result = {}
    for key, runners in rows.groupby("race_id", sort=False):
        rivals = {str(horse) for horse in runners.horse_id}
        first = runners.iloc[0]
        distance, venue = float(first.distance), int(first.venue_code)
        seen = set()
        result[str(key)] = False
        for horse in sorted(rivals):
            starts = priors.get(horse)
            if starts is None:
                continue
            age = (
                np.datetime64(day) - starts.race_date.to_numpy(dtype="datetime64[D]")
            ).astype(int)
            eligible = age <= GATE_DAYS
            similarity = 0.65 + 0.35 * (venue == starts.venue_code.to_numpy(int))
            weight = (
                np.exp2(-age / GATE_HALF_LIFE)
                * np.exp(
                    -abs(distance - starts.distance.to_numpy(float))
                    / GATE_DISTANCE_SCALE
                )
                * similarity
            )
            matches = set()
            for rid in starts.race_id.to_numpy()[eligible & (weight > 0)]:
                matches.update(fields[str(rid)])
            matches.difference_update(rivals)
            if matches & seen:
                result[str(key)] = True
                break
            seen.update(matches)
    return result


def _design(incumbent, preceding):
    count = len(incumbent)
    delta = np.clip((incumbent - preceding) * count, -1, 1)
    strength = np.log(np.maximum(incumbent[:, 0] * count, 1e-8)).clip(-3, 3)
    matrix = np.column_stack([delta, delta * strength[:, None], delta * abs(delta)])
    # The registered research implementation uses a field sum via reduceat.
    return 2 * (matrix - np.add.reduceat(matrix, [0], axis=0) / count)


def _apply(
    rows, incumbent, preceding, coefficients, *, bridged=None, parent_fallback=None
):
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    common.require(
        incumbent.shape == preceding.shape == (len(rows), 3)
        and (sizes >= 3).all()
        and not rows[KEYS].duplicated().any()
        and len(sizes) == rows.race_id.nunique(),
        "OBSTACLE_SHIFT_ROSTER",
    )
    values, fallback, not_bridged = incumbent.copy(), {}, []
    parent_fallback = parent_fallback or {}
    for left, right in pairwise(np.r_[0, sizes.cumsum()]):
        block = slice(left, right)
        rid = str(rows.race_id.iloc[left])
        base, previous = incumbent[block], preceding[block]
        common.require(
            v2._valid_forecast(base) and v2._valid_forecast(previous),
            "OBSTACLE_SHIFT_PARENT_PROBABILITY",
        )
        if rid in parent_fallback:
            fallback[rid] = "OBSTACLE_SHIFT_PARENT_FALLBACK"
            continue
        if bridged is None or rid not in bridged:
            fallback[rid] = "OBSTACLE_SHIFT_HISTORY_UNAVAILABLE"
            continue
        if not bridged[rid]:
            not_bridged.append(rid)
            continue
        alternative = v2._balanced(base, _design(base, previous) @ coefficients)
        if alternative is not None:
            calibrated = base + RECIPE["share"] * (alternative - base)
            if v2._valid_forecast(calibrated):
                values[block] = calibrated
                continue
        fallback[rid] = "OBSTACLE_SHIFT_ADJUSTMENT_INVALID"
    return values, fallback, not_bridged


def _predict(
    root,
    parent,
    parent_inputs,
    coefficients,
    rows,
    day,
    cutoff,
    *,
    on_v1=None,
    on_v2=None,
    on_v3=None,
    on_v4=None,
    on_v5=None,
):
    before = []

    def capture_v4(probabilities, proof):
        before.append(probabilities.copy())
        if on_v4 is not None:
            on_v4(probabilities, proof)

    v4_parent, former, v5_coefficients = parent_inputs
    incumbent, proof = v5._predict(
        root,
        v4_parent,
        former,
        v5_coefficients,
        rows,
        day,
        cutoff,
        on_v1=on_v1,
        on_v2=on_v2,
        on_v3=on_v3,
        on_v4=capture_v4,
    )
    if on_v5 is not None:
        on_v5(incumbent.copy(), proof.copy())
    common.require(len(before) == 1, "OBSTACLE_SHIFT_V4_REFERENCE")
    prior = proof["fallback_races"]
    bridge = None
    if len(prior) != rows.race_id.nunique():
        try:
            history = _bridge_history(root, day, cutoff, parent, proof)
            bridge = _bridged(rows.loc[~rows.race_id.isin(prior)], history, day)
        except (ValueError, OSError, TypeError):
            # Missing authenticated bridge inputs retain the original v5 forecast.
            pass
    values, fallback, not_bridged = _apply(
        rows,
        incumbent,
        before[0],
        coefficients,
        bridged=bridge,
        parent_fallback=prior,
    )
    return values, {
        **proof,
        "parent_release_sha": parent["release_sha"],
        "v4_reference_release_sha": v4_parent["release_sha"],
        "shift_recipe": RULE,
        "bridge_history_sha": HISTORY_SHA,
        "bridge_max_starts": GATE_STARTS,
        "bridge_max_days": GATE_DAYS,
        "parent_fallback_races": prior,
        "fallback_races": fallback,
        "no_bridge_races": not_bridged,
        "adjusted_races": int(rows.race_id.nunique())
        - len(fallback)
        - len(not_bridged),
    }


def predict(
    root,
    release,
    rows,
    day,
    cutoff,
    *,
    directory=None,
    on_v1=None,
    on_v2=None,
    on_v3=None,
    on_v4=None,
    on_v5=None,
):
    """Return the frozen hurdle probabilities and authenticated v5 and bridge input proof."""
    parent, parent_inputs, coefficients = verify_release(
        root, release, directory=directory
    )
    return _predict(
        root,
        parent,
        parent_inputs,
        coefficients,
        rows,
        day,
        cutoff,
        on_v1=on_v1,
        on_v2=on_v2,
        on_v3=on_v3,
        on_v4=on_v4,
        on_v5=on_v5,
    )


def _study(root, parent):
    folder = Path(root) / "artifacts/jrdb-morning-dataset" / STUDY
    report = v1._read(folder / "report.json", "report_sha")
    selection = v1._read(folder / "selection.json", "selection_sha")
    registration = v1._read(folder / "registration.json", "registration_sha")
    audit = v1._read(folder / "independent-audit.json", "audit_sha")
    details = report["candidate_details"][RULE]
    common.require(
        report["report_sha"] == audit["report_sha"] == RESEARCH_SHA
        and audit["audit_sha"] == AUDIT_SHA
        and audit["preselected_candidate"] == RULE
        and audit["identical_saved_baseline_to_deployed_v5"] is True
        and report["v5_release_sha"]
        == registration["v5_release_sha"]
        == parent["release_sha"]
        == PARENT_SHA
        and report["registration_sha"]
        == registration["registration_sha"]
        == selection["registration_sha"]
        == REGISTRATION_SHA
        and selection["selection_sha"] == SELECTION_SHA
        and report["selection_file_sha"] == common.file_sha(folder / "selection.json")
        and {
            registration["same_day_odds_prediction_input"],
            report["same_day_odds_prediction_input"],
        }
        == {False}
        and report["morning_quote_mutation_probability_bitwise_invariant"] is True
        and registration["recipe_catalog"][RULE] == RECIPE
        and common.digest(RECIPE)[:16] == RULE
        and report["preregistered"][RECIPE["family"]]
        == selection["chosen_family_recipes"][RECIPE["family"]]
        == RULE
        and RULE in report["both_improved_2023_selected"]
        and registration["fit"] == FIT_YEARS
        and registration["teacher_eval"] == TEACHER_YEARS
        and registration["selection"] == "2023"
        and registration["historical_lag_days"] == src.LAG_DAYS
        and registration["past_opponent_profiles"][1]
        == [GATE_HALF_LIFE, GATE_DISTANCE_SCALE, False]
        and details["teacher_2024_2025"]["races"] == 235
        and details["morning"]["races"] == 6
        and all(
            max(details[period]["delta"].values()) < 0
            for period in ("teacher_2024_2025", "2024", "2025", "2026", "morning")
        ),
        "OBSTACLE_SHIFT_ACCEPTANCE_EVIDENCE",
    )
    path = folder / "predictions.parquet"
    common.require(
        common.file_sha(path) == report["predictions_sha"],
        "OBSTACLE_SHIFT_STUDY_VECTORS",
    )
    source = pd.read_parquet(path)
    expected = source.loc[source.period.eq("morning")].reset_index(drop=True)
    return selection["coefficients"]["v5_change:paid_place:0.025"], details, expected


def _replay(root, parent, parent_inputs, coefficients, expected):
    researcher = v5.risk.study.adoption
    publisher = researcher.publisher
    dataset = v1._read(v5.risk.ref.DATA / "manifest.json", "manifest_sha")
    original = dataset["original_morning_manifest"]
    path = Path(original["path"])
    common.require(
        common.file_sha(path) == original["sha256"], "OBSTACLE_SHIFT_MORNING_MANIFEST"
    )
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    raw = researcher._morning_raw(manifest, sorted(expected.race_date.unique()))
    folder = v5.release_path(root).parent
    previous = pd.read_parquet(
        v1._manifest_file(folder, parent, "morning-predictions.parquet")
    )
    evidence = v1._read(
        v1._manifest_file(folder, parent, "evaluation.json"), "evaluation_sha"
    )
    captured, receipts = [], {}
    for stamp, group in expected.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = publisher.morning.build_features(day, raw[stamp], cutoff)
        rows = (
            card.loc[card.track_code.eq(3) & card.entry_status.eq("started")]
            .sort_values(["race_date", "race_id", "horse_number"], kind="stable")
            .reset_index(drop=True)
        )
        versions = {}

        def snapshot(version):
            def record(probabilities, proof):
                versions[version] = (probabilities, proof)

            return record

        args = root, parent, parent_inputs, coefficients
        values, proof = _predict(
            *args,
            rows,
            day,
            cutoff,
            **{f"on_v{version}": snapshot(version) for version in range(1, 6)},
        )
        common.require(
            set(versions) == {1, 2, 3, 4, 5}
            and not proof["fallback_races"]
            and not proof["no_bridge_races"]
            and proof["adjusted_races"] == rows.race_id.nunique(),
            "OBSTACLE_SHIFT_SAVED_GATE_OR_CALLBACK",
        )
        reference = previous.loc[previous.race_date.eq(stamp)].reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[KEYS], reference[KEYS], check_exact=True)
        pd.testing.assert_frame_equal(
            rows[KEYS], group[KEYS].reset_index(drop=True), check_exact=True
        )
        for version, label in ((4, "v4"), (5, v5.RULE)):
            expected_parent = reference[[f"{label}_{head}" for head in HEADS]].to_numpy(
                float
            )
            np.testing.assert_array_equal(versions[version][0], expected_parent)
        expected_v5 = group[[f"v5_{head}" for head in HEADS]].to_numpy(float)
        np.testing.assert_array_equal(versions[5][0], expected_v5)

        receipt = {
            "cutoff": cutoff.isoformat(),
            "recent_formal_sed": proof["recent_formal_sed"],
            "races": rows.race_id.nunique(),
            "runners": len(rows),
        }
        common.require(
            receipt == evidence["saved_morning_cutoffs"][stamp],
            "OBSTACLE_SHIFT_SAVED_RECEIPT",
        )
        receipts[stamp] = receipt
        prices = dict(
            win_odds=101.0,
            win_price=501.0,
            odds10_win=5.0,
            place_odds=1.01,
            place_low=99.0,
            place_high=101.0,
            place_price_low=5.0,
            place_price_high=6.0,
            odds10_place_low=13.0,
            odds10_place_high=20.0,
            jra_win_odds=23.0,
            jra_place_odds_low=401.0,
            jra_place_odds_high=902.0,
        )
        changed, _ = _predict(*args, rows.assign(**prices), day, cutoff)
        np.testing.assert_array_equal(changed, values)
        incumbent, preceding = versions[5][0], versions[4][0]
        unavailable, fallback, _ = _apply(rows, incumbent, preceding, coefficients)
        np.testing.assert_array_equal(unavailable, incumbent)
        common.require(
            set(fallback) == set(rows.race_id), "OBSTACLE_SHIFT_WHOLE_FIELD_FALLBACK"
        )
        key = str(rows.race_id.iloc[0])
        bridge = {str(rid): str(rid) != key for rid in rows.race_id.unique()}
        held, failures, no_bridge = _apply(
            rows, incumbent, preceding, coefficients, bridged=bridge
        )
        np.testing.assert_array_equal(
            held[~rows.race_id.eq(key)], values[~rows.race_id.eq(key)]
        )
        np.testing.assert_array_equal(
            held[rows.race_id.eq(key)], incumbent[rows.race_id.eq(key)]
        )
        common.require(
            not failures and no_bridge == [key], "OBSTACLE_SHIFT_ABSENT_BRIDGE_FALLBACK"
        )
        blocked, failures, _ = _apply(
            rows,
            incumbent,
            preceding,
            coefficients,
            bridged=dict.fromkeys(bridge, True),
            parent_fallback={key: "injected"},
        )
        np.testing.assert_array_equal(
            blocked[~rows.race_id.eq(key)], values[~rows.race_id.eq(key)]
        )
        np.testing.assert_array_equal(
            blocked[rows.race_id.eq(key)], incumbent[rows.race_id.eq(key)]
        )
        common.require(set(failures) == {key}, "OBSTACLE_SHIFT_SCOPED_PARENT_FALLBACK")

        out = rows[KEYS].copy()
        for label, matrix in (("v5", incumbent), ("candidate", values)):
            out[[f"{label}_{head}" for head in HEADS]] = matrix
        captured.append(out)

    current = pd.concat(captured, ignore_index=True)
    official = [
        *KEYS,
        "win",
        "top2",
        "top3",
        "place",
        "place_training_eligible",
    ]
    current = current.merge(
        expected[official], on=KEYS, how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(current[KEYS], expected[KEYS], check_exact=True)
    common.require(
        len(current) == 65 and current.race_id.nunique() == 6,
        "OBSTACLE_SHIFT_SAVED_ROSTER",
    )
    got = current[[f"candidate_{head}" for head in HEADS]].to_numpy(float)
    wanted = expected[[f"{RULE}_{head}" for head in HEADS]].to_numpy(float)
    np.testing.assert_allclose(got, wanted, atol=1e-12, rtol=0)
    return current, receipts, float(np.max(np.abs(got - wanted)))


@threadpool_limits.wrap(limits=1)
def prepare(output, *, root=ROOT):
    store = ArtifactStore(Path(output).resolve())
    parent = v1._read(v5.release_path(root), "release_sha")
    now = datetime.now(UTC)
    active = serving.obstacle_support_activation(root, now=now)
    common.require(
        active["release_sha"] == parent["release_sha"] == PARENT_SHA,
        "OBSTACLE_SHIFT_ACTIVE_V5",
    )
    parent_inputs = v5.verify_release(root, parent)
    frozen, details, expected = _study(root, parent)
    values, cutoffs, drift = _replay(
        root, parent, parent_inputs, _coefficients(frozen), expected
    )
    base, revised = (
        v5._paid_losses(
            values, values[[f"{label}_{head}" for head in HEADS]].to_numpy(float)
        )
        for label in ("v5", "candidate")
    )
    deltas = {metric: revised[metric] - base[metric] for metric in base}
    target = {
        **details["morning"]["delta"],
        "runner_win_brier": details["morning"]["runner_win_brier_delta"],
    }
    np.testing.assert_allclose(
        [deltas[key] for key in target], list(target.values()), atol=1e-12, rtol=0
    )
    store.write_json("coefficients.json", {"matrix": frozen})
    store.write_parquet("morning-predictions.parquet", values)
    evidence = common.seal(
        {
            "approved": True,
            "candidate": RULE,
            "parent_release_sha": PARENT_SHA,
            "selection_sha": SELECTION_SHA,
            "registration_sha": REGISTRATION_SHA,
            "research_sha": RESEARCH_SHA,
            "independent_audit_sha": AUDIT_SHA,
            "teacher_years": TEACHER_YEARS,
            "teacher_scores": details["teacher_2024_2025"],
            "saved_morning_races": 6,
            "saved_morning_runners": 65,
            "saved_morning_cutoffs": cutoffs,
            "saved_morning_loss_deltas": deltas,
            "exact_v5_parent_replay": True,
            "exact_v5_fallback": True,
            "same_day_odds_invariant": True,
            "maximum_probability_delta": drift,
        },
        "evaluation_sha",
    )
    store.write_json("evaluation.json", evidence)
    release = common.seal(
        {
            "model": MODEL,
            "model_year": parent["model_year"],
            "source": "jrdb",
            "track_code": 3,
            "parent_release_sha": PARENT_SHA,
            "base_release_sha": parent["base_release_sha"],
            "training_cutoff": parent["training_cutoff"],
            "history_lag_days": src.LAG_DAYS,
            "bridge_history_sha": HISTORY_SHA,
            "target_market_prices_used": False,
            "recipe": RULE,
            "evaluation_sha": evidence["evaluation_sha"],
            "code_sha": _code_pins(),
            "files": {name: common.file_sha(store.root / name) for name in FILES},
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", release)
    verify_release(root, release, directory=store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(prepare(parser.parse_args().output), flush=True)

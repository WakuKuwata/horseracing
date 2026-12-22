"""Serve the teacher-period obstacle support adjustment over signed v4."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_form_release as v4
from . import stable_obstacle_v4_partial_transfer as transfer

v1, v2, src, common, serving, ROOT = (
    v4.v1,
    v4.v2,
    v4.src,
    v4.common,
    v4.serving,
    v4.ROOT,
)
hierarchy, risk = transfer.prior, transfer.risk
KEYS, HEADS = tuple(v1.KEYS), tuple(serving.PROBABILITIES)
MODEL = "jrdb-stable-pl-obstacle-idm-kyi-clock-form-support-v5"
RULE = "support_shrink"
SHARE = 0.35
PARENT_SHA = "5aa3e2f9978cc4b407627c9afd619c89c3d0430337be1e849cfcd5bf9be52f24"
SELECTION_SHA = "d55b8104f1000be12658a96d2d65649bb787828c6856257c20255a370d8c8807"
COEFFICIENTS_SHA = "8a4be15675def127f5528f78413628e23f1e35ea722f5789bbe03cf893f15f0c"
RESEARCH_SHA = "b4015bc3c2f696894f032a026d2e930b9bd74078db24b24f544d52dab34cd481"
TEACHER_REPORT_SHA = "6290d344f16d5a53da639576ba5d9597ded154a3dd5a770cd766d236936b3e76"
DECISION_SHA = "4ef36936f54d3e7614375d1b80c17ed0aaf7908c1af7d3170fd2d94f8aa225dc"
EVALUATION_STUDY = "stable-obstacle-recent-forward-adoption-20261202-v2"
FROZEN_STUDY = "stable-obstacle-v4-partial-transfer-20261202-v1"
TEACHER_STUDY = "stable-v12-v4-recent-teacher-adoption-20261202-v1"
RECIPE = {"family": "rank", "context": "support", "loss": "rank"}
FILES = ("coefficients.json", "evaluation.json", "morning-predictions.parquet")
CARD = [*KEYS, "distance", "venue", "relative_weight", "open_race", "jump_starts"]


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    modules = (transfer, hierarchy, risk, risk.study, src, v2)
    names = (
        Path(name).resolve() for name in (__file__, *(m.__file__ for m in modules))
    )
    return {str(path.relative_to(ROOT)): common.file_sha(path) for path in names}


def _coefficients(payload):
    common.require(
        common.digest(payload) == COEFFICIENTS_SHA, "OBSTACLE_SUPPORT_COEFFICIENT_BYTES"
    )
    support = payload["support"]
    matrix = np.asarray(payload["matrix"], dtype=float)
    width = len(hierarchy.COLUMNS) * (
        1 + len(support["experience_scale"]) + len(support["context_scale"])
    )
    common.require(
        matrix.shape == (width, 4)
        and np.isfinite(matrix).all()
        and hierarchy.PROBABILITY_SHARE == SHARE
        and transfer.RECIPE[RULE] == RECIPE,
        "OBSTACLE_SUPPORT_DESIGN_CHANGED",
    )
    return matrix, support


def verify_release(root, release, *, directory=None):
    path = (
        release_path(root)
        if directory is None
        else Path(directory).resolve() / "manifest.json"
    )
    common.require(
        v1._read(path, "release_sha") == release
        and release["model"] == MODEL
        and release["track_code"] == 3
        and release["source"] == "jrdb"
        and release["recipe"] == RULE
        and release["target_market_prices_used"] is False
        and release["history_lag_days"] == src.LAG_DAYS
        and release["code_sha"] == _code_pins()
        and set(release["files"]) == set(FILES),
        "OBSTACLE_SUPPORT_RELEASE_CONTRACT",
    )
    coeffs = _coefficients(
        common.read(v1._manifest_file(path.parent, release, "coefficients.json"))
    )
    evidence = v1._read(
        v1._manifest_file(path.parent, release, "evaluation.json"), "evaluation_sha"
    )
    v1._manifest_file(path.parent, release, "morning-predictions.parquet")
    parent = v1._read(v4.release_path(root), "release_sha")
    common.require(
        parent["release_sha"]
        == release["parent_release_sha"]
        == evidence["parent_release_sha"]
        == PARENT_SHA
        and release["base_release_sha"] == parent["base_release_sha"]
        and release["idm_release_sha"] == parent["idm_release_sha"]
        and release["clock_release_sha"] == parent["parent_release_sha"]
        and release["training_cutoff"] == parent["training_cutoff"]
        and release["model_year"] == parent["model_year"]
        and release["evaluation_sha"] == evidence["evaluation_sha"]
        and evidence["approved"] is True
        and evidence["teacher_report_sha"] == TEACHER_REPORT_SHA
        and evidence["adoption_summary_sha"] == DECISION_SHA
        and evidence["research_sha"] == RESEARCH_SHA
        and evidence["selection_sha"] == SELECTION_SHA
        and evidence["same_day_odds_invariant"] is True
        and evidence["exact_v4_parent_replay"] is True
        and evidence["exact_v4_fallback"] is True
        and evidence["saved_morning_races"] == 6
        and evidence["saved_morning_runners"] == 65
        and 0 <= evidence["maximum_probability_delta"] <= 1e-12,
        "OBSTACLE_SUPPORT_PARENT_CONTRACT",
    )
    return parent, v4.verify_release(root, parent), coeffs


def _input_rows(root, rows, day, cutoff, parent, parent_proof):
    base_path = serving.obstacle_release_path(root)
    base = v1._read(base_path, "release_sha")
    archive = v1._manifest_file(base_path.parent, base, "history.parquet")
    common.require(
        base["release_sha"] == parent["base_release_sha"]
        and parent_proof["previous_runs_sha"] == base["files"]["history.parquet"],
        "OBSTACLE_SUPPORT_PARENT_HISTORY",
    )
    history, formal = src.production_history(
        root,
        day,
        cutoff,
        pd.read_parquet(archive, columns=src.HISTORY),
        archive_ready_at=datetime.fromisoformat(base["archive_ready_at"]),
    )
    common.require(
        formal == parent_proof["recent_formal_sed"]
        and not history.empty
        and not history.duplicated(list(KEYS)).any(),
        "OBSTACLE_SUPPORT_FORMAL_HISTORY",
    )
    fields = src.project(rows, history)[CARD]
    pd.testing.assert_frame_equal(
        fields[list(KEYS)], rows[list(KEYS)].reset_index(drop=True), check_exact=True
    )
    ledger = risk._ledger(
        history[risk.study.HISTORY_COLUMNS], pd.Index(rows.horse_id.unique())
    )
    return fields, risk._form(ledger, fields)


def _apply(rows, incumbent, coefficients, *, projected=None, parent_fallback=None):
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    common.require(
        incumbent.shape == (len(rows), 3)
        and (sizes >= 3).all()
        and not rows[list(KEYS)].duplicated().any()
        and len(sizes) == rows.race_id.nunique(),
        "OBSTACLE_SUPPORT_ROSTER",
    )
    beta, meta = coefficients
    values, fallback = incumbent.copy(), {}
    parent_fallback = parent_fallback or {}
    for start, stop in pairwise(np.r_[0, sizes.cumsum()]):
        block = slice(start, stop)
        race = str(rows.race_id.iloc[start])
        original = incumbent[block]
        common.require(
            v2._valid_forecast(original), "OBSTACLE_SUPPORT_PARENT_PROBABILITY"
        )
        if race in parent_fallback:
            fallback[race] = "OBSTACLE_SUPPORT_PARENT_FALLBACK"
            continue
        if projected is None:
            fallback[race] = "OBSTACLE_SUPPORT_HISTORY_UNAVAILABLE"
            continue
        fields, history = projected
        panel = SimpleNamespace(
            rows=fields.iloc[block],
            p=original,
            starts=np.array([0]),
            sizes=np.array([stop - start]),
            races=np.zeros(stop - start, dtype=int),
        )
        try:
            design = hierarchy._design(panel, history[block])
            shift = np.asarray(
                transfer._rank_matrix(design, meta, RECIPE["context"]) @ beta
            )
            calibrated = v2._balanced(original, shift)
            adjusted = (
                original + SHARE * (calibrated - original)
                if calibrated is not None
                else None
            )
            if adjusted is not None and v2._valid_forecast(adjusted):
                values[block] = adjusted
                continue
        except (ValueError, FloatingPointError, TypeError):
            pass
        fallback[race] = "OBSTACLE_SUPPORT_ADJUSTMENT_UNAVAILABLE"
    return values, fallback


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
):
    v3_parent, v4_beta, former = parent_inputs
    incumbent, proof = v4._predict(
        root,
        v3_parent,
        former,
        v4_beta,
        rows,
        day,
        cutoff,
        on_v1=on_v1,
        on_v2=on_v2,
        on_v3=on_v3,
    )
    if on_v4 is not None:
        on_v4(incumbent.copy(), proof.copy())
    prior, projected = proof["fallback_races"], None
    if len(prior) != rows.race_id.nunique():
        try:
            projected = _input_rows(root, rows, day, cutoff, parent, proof)
        except (ValueError, OSError, TypeError):
            pass
    values, fallback = _apply(
        rows, incumbent, coefficients, projected=projected, parent_fallback=prior
    )
    return values, {
        **proof,
        "parent_release_sha": parent["release_sha"],
        "support_recipe": RULE,
        "parent_fallback_races": prior,
        "fallback_races": fallback,
        "adjusted_races": int(rows.race_id.nunique()) - len(fallback),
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
):
    """Return the frozen JRDB-only race probabilities and parent source receipts."""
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
    )


def _study(root, parent):
    studies = Path(root) / "artifacts/jrdb-morning-dataset"
    decision = v1._read(studies / TEACHER_STUDY / "summary.json", "summary_sha")
    teacher = v1._read(studies / EVALUATION_STUDY / "report.json", "report_sha")
    frozen = studies / FROZEN_STUDY
    research = v1._read(frozen / "report.json", "report_sha")
    selection = v1._read(frozen / "selection.json", "selection_sha")
    registered = v1._read(frozen / "registration.json", "registration_sha")
    scores = teacher["prior_fixed"]["teacher_2024_2025"][RULE]
    common.require(
        decision["summary_sha"] == DECISION_SHA
        and decision["eligible_candidates"]["obstacle"]["three_losses_improved"] is True
        and decision["analysis"]["obstacle"]["candidate"] == RULE
        and decision["analysis"]["obstacle"]["primary_fixed"] == scores
        and teacher["report_sha"] == TEACHER_REPORT_SHA
        and research["report_sha"] == RESEARCH_SHA
        and research["v4_release_sha"]
        == teacher["v4_release_sha"]
        == parent["release_sha"]
        == PARENT_SHA
        and all(
            item["same_day_odds_used"] is False
            for item in (teacher, research, registered)
        )
        and teacher["decision"]["original_fixed"][RULE]["teacher_pooled_three_improve"]
        is True
        and scores["races"] == 235
        and max(scores["delta"].values()) < 0
        and research["selection_sha"] == selection["selection_sha"] == SELECTION_SHA
        and research["registration_sha"]
        == registered["registration_sha"]
        == selection["registration_sha"]
        and registered["fit_years"] == [2018, 2019, 2020, 2021, 2022]
        and registered["recipes"][RULE] == RECIPE
        and RULE in selection["chosen"],
        "OBSTACLE_SUPPORT_ACCEPTANCE_EVIDENCE",
    )
    vectors = frozen / "morning-predictions.parquet"
    common.require(
        common.file_sha(vectors) == research["morning_predictions_sha"],
        "OBSTACLE_SUPPORT_RESEARCH_VECTORS",
    )
    return (
        {"matrix": selection["coefficients"][RULE], "support": selection["support"]},
        scores,
        pd.read_parquet(vectors),
        research,
    )


def _replay(root, parent, parent_inputs, coefficients, expected):
    researcher = risk.study.adoption
    publisher = researcher.publisher
    data = v1._read(risk.ref.DATA / "manifest.json", "manifest_sha")
    original = data["original_morning_manifest"]
    key = Path(original["path"])
    common.require(
        common.file_sha(key) == original["sha256"],
        "OBSTACLE_SUPPORT_ORIGINAL_MORNING_MANIFEST",
    )
    manifest = publisher.rank._manifest(key, "jrdb-morning-dataset-v1")
    dates = sorted(expected.race_date.unique())
    raw = researcher._morning_raw(manifest, dates)
    v4_evaluation = v1._read(
        v4.release_path(root).with_name("evaluation.json"), "evaluation_sha"
    )
    captured, receipts = [], {}
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        cards = publisher.morning.build_features(day, raw[stamp], cutoff)
        rows = (
            cards.loc[cards.track_code.eq(3) & cards.entry_status.eq("started")]
            .sort_values(["race_date", "race_id", "horse_number"], kind="stable")
            .reset_index(drop=True)
        )
        parents = []
        values, proof = _predict(
            root,
            parent,
            parent_inputs,
            coefficients,
            rows,
            day,
            cutoff,
            on_v4=lambda q, _: parents.append(q),
        )
        common.require(
            not proof["fallback_races"] and len(parents) == 1,
            "OBSTACLE_SUPPORT_SAVED_FALLBACK",
        )
        receipt = {
            "cutoff": cutoff.isoformat(),
            "recent_formal_sed": proof["recent_formal_sed"],
            "races": rows.race_id.nunique(),
            "runners": len(rows),
        }
        common.require(
            receipt == v4_evaluation["saved_morning_cutoffs"][stamp],
            "OBSTACLE_SUPPORT_SAVED_RECEIPTS",
        )
        receipts[stamp] = receipt
        shock = rows.assign(
            win_odds=99.9, place_odds=9.9, place_low=1.01, place_high=901.0
        )
        shocked, _ = _predict(
            root, parent, parent_inputs, coefficients, shock, day, cutoff
        )
        np.testing.assert_array_equal(shocked, values)
        held, fallback = _apply(rows, parents[0], coefficients)
        np.testing.assert_array_equal(held, parents[0])
        common.require(
            set(fallback) == set(rows.race_id), "OBSTACLE_SUPPORT_FALLBACK_SCOPE"
        )
        captured.append(
            rows[list(KEYS)].assign(
                **{
                    f"{label}_{head}": matrix[:, idx]
                    for label, matrix in (("v4", parents[0]), (RULE, values))
                    for idx, head in enumerate(HEADS)
                }
            )
        )
    current = pd.concat(captured, ignore_index=True)
    pd.testing.assert_frame_equal(
        current[list(KEYS)], expected[list(KEYS)], check_exact=True
    )
    common.require(
        len(current) == 65 and current.race_id.nunique() == 6,
        "OBSTACLE_SUPPORT_SAVED_ROSTER",
    )
    base_columns = [f"v4_{head}" for head in HEADS]
    candidate_columns = [f"{RULE}_{head}" for head in HEADS]
    np.testing.assert_array_equal(
        current[base_columns].to_numpy(), expected[base_columns].to_numpy()
    )
    after, wanted = (
        current[candidate_columns].to_numpy(),
        expected[candidate_columns].to_numpy(),
    )
    np.testing.assert_allclose(after, wanted, atol=1e-12, rtol=0)
    return current, receipts, float(np.max(np.abs(after - wanted)))


def _paid_losses(expected, probabilities):
    # Keep settlement apart from serving. The saved official label determines the
    # actual two- or three-place depth independently of the advertised count.
    groups = expected.groupby("race_id", sort=False)
    depth = groups.place.transform("sum").to_numpy(int)
    common.require(
        expected.place_training_eligible.all() and np.isin(depth, (2, 3)).all(),
        "OBSTACLE_SUPPORT_OFFICIAL_PLACE",
    )
    win = expected.win.to_numpy(bool)
    return {
        "winner_nll": float(-np.log(probabilities[win, 0]).sum() / len(groups)),
        "top2_brier": float(
            np.mean((probabilities[:, 1] - expected.top2.to_numpy(bool)) ** 2)
        ),
        "place_brier": float(
            np.mean(
                (
                    probabilities[np.arange(len(expected)), depth - 1]
                    - expected.place.to_numpy(bool)
                )
                ** 2
            )
        ),
        "runner_win_brier": float(np.mean((probabilities[:, 0] - win) ** 2)),
    }


@threadpool_limits.wrap(limits=1)
def prepare(output, *, root=ROOT):
    store = ArtifactStore(Path(output).resolve())
    parent = v1._read(v4.release_path(root), "release_sha")
    parent_inputs = v4.verify_release(root, parent)
    frozen, teacher, expected, research = _study(root, parent)
    coefficients = _coefficients(frozen)
    values, cutoffs, drift = _replay(
        root, parent, parent_inputs, coefficients, expected
    )
    base, current = (
        _paid_losses(
            expected, values[[f"{label}_{head}" for head in HEADS]].to_numpy(float)
        )
        for label in ("v4", RULE)
    )
    deltas = {key: current[key] - base[key] for key in base}
    wanted = research["results"]["morning"][RULE]["v4"]
    np.testing.assert_allclose(
        list(deltas.values()),
        [
            wanted["delta"][key]
            if key != "runner_win_brier"
            else wanted["runner_win_brier_delta"]
            for key in deltas
        ],
        atol=1e-12,
        rtol=0,
    )
    store.write_json("coefficients.json", frozen)
    store.write_parquet("morning-predictions.parquet", values)
    evidence = common.seal(
        {
            "approved": True,
            "parent_release_sha": PARENT_SHA,
            "teacher_report_sha": TEACHER_REPORT_SHA,
            "adoption_summary_sha": DECISION_SHA,
            "research_sha": RESEARCH_SHA,
            "selection_sha": SELECTION_SHA,
            "teacher_years": [2024, 2025],
            "teacher_scores": teacher,
            "same_day_odds_invariant": True,
            "exact_v4_parent_replay": True,
            "exact_v4_fallback": True,
            "maximum_probability_delta": drift,
            "saved_morning_races": 6,
            "saved_morning_runners": 65,
            "saved_morning_cutoffs": cutoffs,
            "saved_morning_loss_deltas": deltas,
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
            "idm_release_sha": parent["idm_release_sha"],
            "clock_release_sha": parent["parent_release_sha"],
            "training_cutoff": parent["training_cutoff"],
            "history_lag_days": src.LAG_DAYS,
            "recipe": RULE,
            "target_market_prices_used": False,
            "evaluation_sha": evidence["evaluation_sha"],
            "code_sha": _code_pins(),
            "files": {name: common.file_sha(store.root / name) for name in FILES},
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", release)
    verify_release(root, release, directory=store.root)
    store.write_json(
        "preflight.json",
        common.seal(
            {
                "release_sha": release["release_sha"],
                "source_evaluation_sha": evidence["evaluation_sha"],
                "parent_release_sha": PARENT_SHA,
                "candidate": RULE,
                "saved_morning_races": 6,
                "saved_morning_runners": 65,
                "same_day_odds_invariant": True,
                "exact_v4_fallback": True,
                "exact_v4_parent_replay": True,
                "maximum_probability_delta": drift,
                "saved_morning_loss_deltas": deltas,
            },
            "preflight_sha",
        ),
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output))

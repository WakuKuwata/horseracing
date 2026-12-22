"""Publish independent follow-up form of past opponents in the JRDB hurdle forecast."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_shift_release as v6
from . import stable_v6_obstacle_collateral_form as study

ROOT, src, v1, v2, common, serving = (
    v6.ROOT,
    v6.src,
    v6.v1,
    v6.v2,
    v6.common,
    v6.serving,
)
KEYS, HEADS = v6.KEYS, v6.HEADS
MODEL = "jrdb-stable-pl-obstacle-collateral-flat20-v7"
PARENT_SHA = "e58cc15ab82cb1ab5f5c21839a36c9412384a41896efe8869a69bda10e357a7d"
RULE = "b580fd891cd21616"
RECIPE = {
    "family": "flat_crossover_confirmation",
    "half_life": 365,
    "objective": "balanced",
    "penalty": 0.12,
    "share": 0.20,
}
STUDY = "stable-v6-obstacle-collateral-form-20261202-v1"
RESEARCH_SHA = "f9900cefa9b31e93563aa310a12acea04d210c47b1cb7097a97d926dce05a835"
REGISTRATION_SHA = "74ffc9197acbd72032bc51c83e58b3fcb1b3857eb5de31320abc5d798aa9cd45"
SELECTION_SHA = "18e26e175889dc8c319506040be4efd9873d89dd48b0b743c7b8777d599342f9"
AUDIT_SHA = "219066b2bbb1a82160099dff2fd153d5cafd7c133a6680d83781a4f86f2654b5"
COEFFICIENTS_SHA = "656858befd94df812787a65a7102350fab2f9ab269480c6c21d07337913c4304"
FILES = ("coefficients.json", "evaluation.json", "morning-predictions.parquet")
LABELS = ["win", "top2", "top3", "place", "place_training_eligible"]
PRICE_MUTATION = {
    "win_odds": 941.0,
    "place_odds": 5.01,
    "place_low": 71.2,
    "place_high": 300.9,
    "odds10_win": 27.0,
    "jra_win_odds": 7.0,
    "jra_place_odds_low": 30.0,
    "jra_place_odds_high": 209.0,
}


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _code_pins():
    paths = (__file__, v6.__file__, v2.__file__, src.__file__, study.__file__)
    return {
        str(Path(path).resolve().relative_to(ROOT)): common.file_sha(Path(path))
        for path in paths
    }


def _coefficients(raw):
    matrix = np.asarray(raw, dtype=float)
    common.require(
        common.digest(raw) == COEFFICIENTS_SHA
        and matrix.shape == (2, 4)
        and np.isfinite(matrix).all(),
        "OBSTACLE_COLLATERAL_COEFFICIENTS",
    )
    return matrix


def verify_release(root, release, *, directory=None):
    folder = (
        release_path(root).parent if directory is None else Path(directory).resolve()
    )
    common.require(
        v1._read(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and release["track_code"] == 3
        and release["recipe"] == RULE
        and release["target_market_prices_used"] is False
        and release["history_lag_days"] == src.LAG_DAYS == study.LAG
        and release["collateral_history_sha"] == v6.HISTORY_SHA
        and release["code_sha"] == _code_pins()
        and set(release["files"]) == set(FILES),
        "OBSTACLE_COLLATERAL_RELEASE_CONTRACT",
    )
    files = {name: v1._manifest_file(folder, release, name) for name in FILES}
    coefficients = _coefficients(common.read(files["coefficients.json"])["matrix"])
    proof = v1._read(files["evaluation.json"], "evaluation_sha")
    parent = v1._read(v6.release_path(root), "release_sha")
    common.require(
        parent["release_sha"] == release["parent_release_sha"] == PARENT_SHA
        and release["base_release_sha"] == parent["base_release_sha"]
        and release["training_cutoff"] == parent["training_cutoff"]
        and release["model_year"] == parent["model_year"]
        and release["evaluation_sha"] == proof["evaluation_sha"]
        and proof["candidate"] == RULE
        and proof["research_sha"] == RESEARCH_SHA
        and proof["registration_sha"] == REGISTRATION_SHA
        and proof["selection_sha"] == SELECTION_SHA
        and proof["independent_audit_sha"] == AUDIT_SHA
        and proof["saved_morning_races"] == 6
        and proof["saved_morning_runners"] == 65
        and 0 <= proof["maximum_probability_delta"] <= 1e-12
        and proof["same_day_odds_invariant"] is True
        and proof["exact_v6_parent_replay"] is True
        and proof["exact_v6_fallback"] is True
        and proof["supplementary_2026"]["delta"]["place_brier"] > 0,
        "OBSTACLE_COLLATERAL_EVIDENCE_BINDING",
    )
    return parent, v6.verify_release(root, parent), coefficients


def _history(root, day, cutoff, parent, proof):
    path = serving.obstacle_release_path(root)
    base = v1._read(path, "release_sha")
    common.require(
        base["release_sha"] == parent["base_release_sha"]
        and base["files"]["history.parquet"]
        == proof["previous_runs_sha"]
        == v6.HISTORY_SHA,
        "OBSTACLE_COLLATERAL_HISTORY_BINDING",
    )
    archive = v1._manifest_file(path.parent, base, "history.parquet")
    first = (day - timedelta(days=3 * study.WINDOW)).isoformat()
    frozen = pd.read_parquet(
        archive, columns=src.HISTORY, filters=[("race_date", ">=", first)]
    )
    history, formal = src.production_history(
        root,
        day,
        cutoff,
        frozen,
        archive_ready_at=datetime.fromisoformat(base["archive_ready_at"]),
    )
    last = (day - timedelta(days=study.LAG)).isoformat()
    common.require(
        formal == proof["recent_formal_sed"]
        and not history.empty
        and history.race_date.between(first, last).all()
        and not history.duplicated(KEYS).any(),
        "OBSTACLE_COLLATERAL_HISTORY_CUTOFF",
    )
    return study.CollateralBook(history)


def _apply(rows, incumbent, coefficients, book=None, *, parent_fallback=None):
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    common.require(
        incumbent.shape == (len(rows), 3)
        and (sizes >= 3).all()
        and not rows[KEYS].duplicated().any()
        and len(sizes) == rows.race_id.nunique(),
        "OBSTACLE_COLLATERAL_ROSTER",
    )
    values, fallback, unsupported = incumbent.copy(), {}, []
    parent_fallback = parent_fallback or {}
    for left, right in pairwise(np.r_[0, sizes.cumsum()]):
        field = slice(left, right)
        current = rows.iloc[field]
        rid = str(current.race_id.iloc[0])
        before = incumbent[field]
        common.require(
            v2._valid_forecast(before), "OBSTACLE_COLLATERAL_PARENT_PROBABILITY"
        )
        if rid in parent_fallback:
            fallback[rid] = "OBSTACLE_COLLATERAL_PARENT_FALLBACK"
            continue
        if book is None:
            fallback[rid] = "OBSTACLE_COLLATERAL_HISTORY_UNAVAILABLE"
            continue
        try:
            card = current.assign(
                venue=pd.to_numeric(current.venue_code, errors="raise")
            )
            common.require(
                card.venue.between(1, 10).all() and card.distance.gt(0).all(),
                "OBSTACLE_COLLATERAL_CARD_UNAVAILABLE",
            )
            projected = book.project(
                SimpleNamespace(rows=card, starts=(0,), sizes=(len(card),))
            )
            marks = projected[:, study.HALF_LIVES.index(RECIPE["half_life"]), [8, 9]]
            if not marks.any():
                unsupported.append(rid)
                continue
            centered = 5 * (marks - np.add.reduceat(marks, [0], axis=0) / len(card))
            alternative = v2._balanced(before, centered @ coefficients)
            if alternative is not None:
                candidate = before + RECIPE["share"] * (alternative - before)
                if v2._valid_forecast(candidate):
                    values[field] = candidate
                    continue
        except (ValueError, KeyError, TypeError, OSError):
            fallback[rid] = "OBSTACLE_COLLATERAL_FIELD_UNAVAILABLE"
            continue
        fallback[rid] = "OBSTACLE_COLLATERAL_ADJUSTMENT_INVALID"
    return values, fallback, unsupported


def _predict(
    root,
    parent,
    loaded,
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
    on_v6=None,
):
    args = root, *loaded, rows, day, cutoff
    incumbent, proof = v6._predict(
        *args,
        on_v1=on_v1,
        on_v2=on_v2,
        on_v3=on_v3,
        on_v4=on_v4,
        on_v5=on_v5,
    )
    if on_v6 is not None:
        on_v6(incumbent.copy(), proof.copy())
    prior = proof["fallback_races"]
    book = None
    if len(prior) != rows.race_id.nunique():
        try:
            book = _history(root, day, cutoff, parent, proof)
        except (ValueError, OSError, TypeError):
            # An unavailable authenticated source keeps all affected fields at v6.
            pass
    values, fallback, unsupported = _apply(
        rows, incumbent, coefficients, book, parent_fallback=prior
    )
    return values, {
        **proof,
        "parent_release_sha": parent["release_sha"],
        "collateral_recipe": RULE,
        "collateral_history_sha": v6.HISTORY_SHA,
        "parent_fallback_races": prior,
        "fallback_races": fallback,
        "no_collateral_races": unsupported,
        "adjusted_races": int(rows.race_id.nunique())
        - len(fallback)
        - len(unsupported),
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
    on_v6=None,
):
    parent, loaded, coefficients = verify_release(root, release, directory=directory)
    return _predict(
        root,
        parent,
        loaded,
        coefficients,
        rows,
        day,
        cutoff,
        on_v1=on_v1,
        on_v2=on_v2,
        on_v3=on_v3,
        on_v4=on_v4,
        on_v5=on_v5,
        on_v6=on_v6,
    )


def _research(root):
    folder = Path(root) / "artifacts/jrdb-morning-dataset" / STUDY
    report = v1._read(folder / "report.json", "report_sha")
    registry = v1._read(folder / "registration.json", "registration_sha")
    selection = v1._read(folder / "selection.json", "selection_sha")
    audit = v1._read(folder / "independent-audit.json", "audit_sha")
    details = report["detailed"][RULE]
    common.require(
        report["report_sha"] == audit["report_sha"] == RESEARCH_SHA
        and report["registration_sha"]
        == registry["registration_sha"]
        == selection["registration_sha"]
        == REGISTRATION_SHA
        and report["selection_sha"] == selection["selection_sha"] == SELECTION_SHA
        and audit["audit_sha"] == AUDIT_SHA
        and report["v6_release_sha"] == registry["v6_release_sha"] == PARENT_SHA
        and registry["rules"][RULE] == RECIPE
        and common.digest(RECIPE)[:16] == RULE
        and registry["selection"] == "2023 H2 only"
        and selection["frozen_before_teacher_and_morning"][RECIPE["family"]] == RULE
        and report["both_frozen"] == [RULE]
        and audit["published_morning_rows_bitwise"] == 65
        and report["same_day_odds_prediction_input"] is False
        and report["odds_mutation_bitwise"] is True
        and details["teacher_2024_2025"]["races"] == 235
        and details["morning"]["races"] == 6
        and all(
            max(details[p]["delta"].values()) < 0
            for p in ("teacher_2024_2025", "2024", "2025", "morning")
        )
        and details["2026"]["delta"]["place_brier"] > 0,
        "OBSTACLE_COLLATERAL_RESEARCH_BINDING",
    )
    path = folder / "predictions.parquet"
    common.require(
        common.file_sha(path) == report["predictions_sha"],
        "OBSTACLE_COLLATERAL_VECTORS",
    )
    expected = pd.read_parquet(path, filters=[("period", "==", "morning")])
    frozen = selection["coefficients"]["flat_crossover_confirmation:365:balanced:0.12"]
    return frozen, details, expected, registry["morning_formal_sed"]


def _replay(root, parent, loaded, coefficients, expected, formal):
    researcher = v6.v5.risk.study.adoption
    publisher = researcher.publisher
    dataset = v1._read(study.ref.DATA / "manifest.json", "manifest_sha")
    original = dataset["original_morning_manifest"]
    path = Path(original["path"])
    common.require(
        common.file_sha(path) == original["sha256"],
        "OBSTACLE_COLLATERAL_MORNING_MANIFEST",
    )
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    raw = researcher._morning_raw(manifest, sorted(expected.race_date.unique()))
    preceding_path = v6.release_path(root).parent
    saved_parent = pd.read_parquet(
        v1._manifest_file(preceding_path, parent, "morning-predictions.parquet")
    )
    receipts, records = {}, []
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

        def capture(version):
            def save(probabilities, proof):
                versions[version] = (probabilities, proof)

            return save

        args = root, parent, loaded, coefficients
        values, proof = _predict(
            *args,
            rows,
            day,
            cutoff,
            **{f"on_v{i}": capture(i) for i in range(1, 7)},
        )
        pd.testing.assert_frame_equal(
            rows[KEYS],
            group[KEYS].reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
        common.require(
            set(versions) == set(range(1, 7))
            and not proof["fallback_races"]
            and proof["recent_formal_sed"] == formal[stamp],
            "OBSTACLE_COLLATERAL_SAVED_RECEIPTS",
        )
        incumbent = versions[6][0]
        official_parent = saved_parent.loc[
            saved_parent.race_date.eq(stamp)
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            rows[KEYS], official_parent[KEYS], check_exact=True, check_dtype=False
        )
        np.testing.assert_array_equal(
            incumbent,
            official_parent[[f"candidate_{head}" for head in HEADS]].to_numpy(float),
        )
        np.testing.assert_array_equal(
            incumbent, group[[f"v6_{head}" for head in HEADS]].to_numpy(float)
        )
        mutated, _ = _predict(*args, rows.assign(**PRICE_MUTATION), day, cutoff)
        np.testing.assert_array_equal(values, mutated)
        unavailable, fallback, _ = _apply(rows, incumbent, coefficients)
        np.testing.assert_array_equal(unavailable, incumbent)
        common.require(
            set(fallback) == set(rows.race_id),
            "OBSTACLE_COLLATERAL_NO_HISTORY_FALLBACK",
        )
        rid = str(rows.race_id.iloc[0])
        book = _history(root, day, cutoff, parent, proof)
        fallback_target, fallback_reasons, _ = _apply(
            rows, incumbent, coefficients, book, parent_fallback={rid: "test"}
        )
        held = rows.race_id.eq(rid)
        np.testing.assert_array_equal(fallback_target[held], incumbent[held])
        np.testing.assert_array_equal(fallback_target[~held], values[~held])
        common.require(
            set(fallback_reasons) == {rid}, "OBSTACLE_COLLATERAL_PER_FIELD_FALLBACK"
        )
        frame = group[[*KEYS, *LABELS]].reset_index(drop=True).copy()
        for label, matrix in (("v6", incumbent), ("candidate", values)):
            frame[[f"{label}_{head}" for head in HEADS]] = matrix
        records.append(frame)
        receipts[stamp] = {
            "cutoff": cutoff.isoformat(),
            "recent_formal_sed": proof["recent_formal_sed"],
            "races": int(rows.race_id.nunique()),
            "adjusted_races": proof["adjusted_races"],
        }
    current = pd.concat(records, ignore_index=True)
    pd.testing.assert_frame_equal(current[KEYS], expected[KEYS], check_exact=True)
    common.require(
        len(current) == 65 and current.race_id.nunique() == 6,
        "OBSTACLE_COLLATERAL_SAVED_ROSTER",
    )
    wanted = expected[[f"{RULE}_{head}" for head in HEADS]].to_numpy(float)
    actual = current[[f"candidate_{head}" for head in HEADS]].to_numpy(float)
    np.testing.assert_allclose(actual, wanted, rtol=0, atol=1e-12)
    return current, receipts, float(np.max(np.abs(actual - wanted)))


@threadpool_limits.wrap(limits=1)
def prepare(output, *, root=ROOT):
    store = ArtifactStore(Path(output).resolve())
    parent = v1._read(v6.release_path(root), "release_sha")
    active = v1._read(serving.obstacle_shift_activation_path(root), "active_sha")
    common.require(
        active["release_sha"] == parent["release_sha"] == PARENT_SHA,
        "OBSTACLE_COLLATERAL_V6_PARENT",
    )
    loaded = v6.verify_release(root, parent)
    frozen, details, expected, formal = _research(root)
    predicted, receipts, drift = _replay(
        root, parent, loaded, _coefficients(frozen), expected, formal
    )
    before, after = (
        v6.v5._paid_losses(
            predicted, predicted[[f"{label}_{head}" for head in HEADS]].to_numpy(float)
        )
        for label in ("v6", "candidate")
    )
    deltas = {metric: after[metric] - before[metric] for metric in before}
    target = {
        **details["morning"]["delta"],
        "runner_win_brier": details["morning"]["runner_win_brier_delta"],
    }
    np.testing.assert_allclose(
        [deltas[key] for key in target], list(target.values()), atol=1e-12, rtol=0
    )
    store.write_json("coefficients.json", {"matrix": frozen})
    store.write_parquet("morning-predictions.parquet", predicted)
    evaluation = common.seal(
        {
            "candidate": RULE,
            "parent_release_sha": PARENT_SHA,
            "research_sha": RESEARCH_SHA,
            "registration_sha": REGISTRATION_SHA,
            "selection_sha": SELECTION_SHA,
            "independent_audit_sha": AUDIT_SHA,
            "teacher_scores": details["teacher_2024_2025"],
            "supplementary_2026": details["2026"],
            "saved_morning_races": 6,
            "saved_morning_runners": 65,
            "saved_morning_cutoffs": receipts,
            "saved_morning_loss_deltas": deltas,
            "exact_v6_parent_replay": True,
            "exact_v6_fallback": True,
            "same_day_odds_invariant": True,
            "maximum_probability_delta": drift,
        },
        "evaluation_sha",
    )
    store.write_json("evaluation.json", evaluation)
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
            "collateral_history_sha": v6.HISTORY_SHA,
            "target_market_prices_used": False,
            "recipe": RULE,
            "evaluation_sha": evaluation["evaluation_sha"],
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

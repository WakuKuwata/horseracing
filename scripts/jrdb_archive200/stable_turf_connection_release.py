"""Publish the verified JRDB turf jockey and trainer residual adjustment."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_idm_release as rank_mass
from . import stable_turf_matchup_amplified_release as amplified
from . import stable_v14_connection_residuals as research

ROOT, common, serving = amplified.ROOT, amplified.common, amplified.serving
KEYS, HEADS = amplified.KEYS, amplified.HEADS
MODEL = "jrdb-stable-pl-600-turf-connection80-dirt-incident35-v15"
ACTIVE_LINK = "turf_matchup_amplified_release_sha"
PARENT_SHA = "eab18eef8c56b8f73401c74482ad254e5a012c6eaa3ec9ce4c694bc60a983d62"
RULE = "a0e3f428fee50e34"
RECIPE = {
    "family": "jockey_and_trainer",
    "half_life": 105,
    "penalty": 0.025,
    "share": 0.8,
}
REPORT_SHA = "2aab3e35f04d3ef8c38fa8298f8adeb48fda47d987d81d860464d676376fa624"
SUMMARY_SHA = "d3ba2742be6e32ed7f559cd114496804ee621af0ef38d89be679d8b9a94365d4"
CUTOFF = "2025-12-31"
GROUPS = ("jockey_effect", "trainer_effect")
CONNECTIONS = ("jockey_id", "trainer_id")
RANK_LABELS = ("win", "top2", "top3")
LEDGER_COLUMNS = [*KEYS, "track_code", *CONNECTIONS, *RANK_LABELS, *HEADS]
LEDGER_FILE = "turf-connection-history.parquet"
PREDICTIONS_FILE = "morning-predictions.parquet"
FILES = ("coefficients.json", "evaluation.json", LEDGER_FILE, PREDICTIONS_FILE)
STUDY = research.ROOT / "stable-v14-connection-residuals-20261202-v3"
REVIEW = research.ROOT / "stable-v14-v6-improvement-review-20261202-v1/summary.json"


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _sealed(path, field):
    return common.sealed(common.read(path), field)


def _code_pins():
    paths = (
        __file__,
        research.__file__,
        research.base.__file__,
        rank_mass.__file__,
        research.scores.__file__,
        research.p.__file__,
        research.base.prior.__file__,
    )
    return {
        str(Path(path).resolve().relative_to(ROOT)): common.file_sha(Path(path))
        for path in paths
    }


def _coefficients(config):
    result = np.asarray(config["coefficients"], dtype=float)
    common.require(
        config["candidate"] == RULE
        and config["history_cutoff"] == CUTOFF
        and config["recipe"] == RECIPE
        and config["connection_groups"] == list(GROUPS)
        and result.shape == (6, 4)
        and np.isfinite(result).all(),
        "TURF_CONNECTION_COEFFICIENTS",
    )
    return result


def verify_release(root, release, *, directory=None):
    folder = release_path(root).parent if directory is None else Path(directory)
    common.require(
        _sealed(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and release["target_market_prices_used"] is False
        and release["enabled_tracks"] == [1, 2]
        and release["rules"] == {"turf": RULE}
        and release["parent_release_sha"] == PARENT_SHA
        and release["history_cutoff"] == CUTOFF
        and release["code_sha"] == _code_pins()
        and set(release["files"]) == set(FILES),
        "TURF_CONNECTION_RELEASE_CONTRACT",
    )
    files = {name: folder / name for name in FILES}
    common.require(
        all(
            common.file_sha(path) == release["files"][name]
            for name, path in files.items()
        ),
        "TURF_CONNECTION_RELEASE_BYTES",
    )
    parent = _sealed(amplified.release_path(root), "release_sha")
    evidence = _sealed(files["evaluation.json"], "evaluation_sha")
    common.require(
        parent["model"] == amplified.MODEL
        and parent["release_sha"] == PARENT_SHA
        and parent["base_release_sha"] == release["base_release_sha"]
        and parent["history_release_sha"] == release["history_release_sha"]
        and parent["model_year"] == release["model_year"]
        and release["evaluation_sha"] == evidence["evaluation_sha"]
        and evidence["research_report_sha"] == REPORT_SHA
        and evidence["research_review_sha"] == SUMMARY_SHA
        and evidence["same_day_odds_invariant"] is True
        and evidence["whole_field_fallback_verified"] is True
        and evidence["saved_morning"]["dirt"]["exact_v14"] is True
        and evidence["saved_morning_win_brier_delta"] > 0
        and evidence["saved_morning"]["turf"]["max_candidate_error"] <= 1e-12,
        "TURF_CONNECTION_APPROVAL_BINDING",
    )
    return files, _coefficients(common.read(files["coefficients.json"])), evidence


def _signals(rows, ledger, half_life):
    days = rows.race_date
    first = np.datetime_as_string(
        np.datetime64(days.min(), "D") - np.timedelta64(research.MONTH_LIMIT, "D")
    )
    window = ledger.loc[ledger.race_date.ge(first) & ledger.race_date.lt(days.max())]
    panel = SimpleNamespace(rows=rows)
    return np.column_stack(
        [
            research._estimate(panel, window, *research.PROPERTIES[group], half_life)[0]
            for group in GROUPS
        ]
    )


def _validate_ledger(ledger, evidence):
    dates = ledger.race_date
    common.require(
        list(ledger.columns) == LEDGER_COLUMNS
        and len(ledger) == evidence["ledger_rows"]
        and len(ledger) > 0
        and dates.notna().all()
        and dates.max() == evidence["history_last_day"] <= CUTOFF
        and ledger.track_code.eq(1).all()
        and not ledger[KEYS].duplicated().any()
        and np.isfinite(ledger[HEADS].to_numpy(float)).all(),
        "TURF_CONNECTION_LEDGER_BINDING",
    )


def apply(rows, sizes, incumbent, ledger, coefficients, *, parent_fallback=None):
    """Apply the selected odds-free layer to complete turf fields."""
    sizes = np.asarray(sizes)
    common.require(
        sizes.ndim == 1
        and sizes.dtype.kind in "iu"
        and (sizes >= 3).all()
        and int(sizes.sum()) == len(rows)
        and incumbent.shape == (len(rows), 3)
        and coefficients.shape == (6, 4)
        and np.isfinite(coefficients).all(),
        "TURF_CONNECTION_FIELD_GEOMETRY",
    )
    if not len(rows):
        return incumbent.copy(), {}, 0
    bounds = np.r_[0, sizes.cumsum()]
    starts = bounds[:-1]
    ids = rows.race_id.to_numpy(dtype=str)
    tracks = pd.to_numeric(rows.track_code, errors="coerce").to_numpy(
        float, na_value=np.nan
    )
    dates = rows.race_date.to_numpy()
    common.require(
        np.array_equal(np.repeat(ids[starts], sizes), ids)
        and np.array_equal(np.repeat(dates[starts], sizes), dates)
        and not rows[KEYS].duplicated().any()
        and len(set(ids[starts])) == len(sizes)
        and amplified.recent.previous.draw._valid(incumbent, starts),
        "TURF_CONNECTION_FIELD_CONTRACT",
    )
    values, held = incumbent.copy(), {}
    eligible = []
    blocked = set(parent_fallback or ())
    for a, b in pairwise(bounds):
        i = ids[a]
        if not (tracks[a:b] == tracks[a]).all() or tracks[a] not in (1, 2):
            held[i] = "TURF_CONNECTION_FIELD_TRACK"
        elif tracks[a] == 1:
            if i in blocked:
                held[i] = "TURF_CONNECTION_PARENT_FALLBACK"
            else:
                eligible.append((a, b))
    if not eligible:
        return values, held, 0

    row_indices = np.concatenate([np.arange(a, b) for a, b in eligible])
    cards = rows.iloc[row_indices][["race_date", "track_code", *CONNECTIONS]]
    signals = np.zeros((len(rows), 6))
    signals[row_indices] = _signals(cards, ledger, RECIPE["half_life"])
    changed = 0
    for a, b in eligible:
        z = signals[a:b]
        if not np.any(z):
            continue
        centered = z - np.add.reduceat(z, [0], axis=0) / (b - a)
        before = incumbent[a:b]
        target = rank_mass._balanced(before, centered @ coefficients)
        if target is None:
            held[ids[a]] = "TURF_CONNECTION_INVALID_PROBABILITIES"
            continue
        after = before + RECIPE["share"] * (target - before)
        if not rank_mass._valid_forecast(after):
            held[ids[a]] = "TURF_CONNECTION_INVALID_PROBABILITIES"
            continue
        values[a:b] = after
        changed += int(np.max(np.abs(after - before)) > 1e-12)
    return values, held, changed


def mix(
    root,
    active,
    parent,
    rows,
    sizes,
    incumbent,
    *,
    parent_fallback=None,
    on_fallback=None,
    on_proof=None,
    directory=None,
):
    folder = release_path(root).parent if directory is None else Path(directory)
    release = _sealed(folder / "manifest.json", "release_sha")
    common.require(
        active["model_version"] == MODEL
        and active["release_sha"] == release["release_sha"]
        and parent["model_version"] == amplified.MODEL
        and active[ACTIVE_LINK]
        == parent["release_sha"]
        == release["parent_release_sha"]
        and active["base_release_sha"]
        == parent["base_release_sha"]
        == release["base_release_sha"],
        "TURF_CONNECTION_ACTIVE_BINDING",
    )
    files, coefficients, evidence = verify_release(root, release, directory=folder)
    ledger = pd.read_parquet(files[LEDGER_FILE])
    _validate_ledger(ledger, evidence)
    values, held, changed = apply(
        rows, sizes, incumbent, ledger, coefficients, parent_fallback=parent_fallback
    )
    if on_fallback is not None:
        on_fallback(held)
    if on_proof is not None:
        on_proof(
            {
                "parent_release_sha": PARENT_SHA,
                "candidate": RULE,
                "history_cutoff": CUTOFF,
                "history_last_day": evidence["history_last_day"],
                "history_sha": release["files"][LEDGER_FILE],
                "changed_fields": {"turf": changed, "dirt": 0},
                "held_at_v14": sorted(held),
            }
        )
    return values


def _frozen_research(pins):
    paths = {
        "report": (STUDY / "report.json", "report_sha"),
        "registration": (STUDY / "registration.json", "registration_sha"),
        "selection": (STUDY / "turf-selection.json", "selection_sha"),
        "review": (REVIEW, "summary_sha"),
    }
    docs = {}
    for name, (path, key) in paths.items():
        docs[name] = _sealed(path, key)
        pins[str(path)] = common.file_sha(path)
    report, reg, selected, review = (docs[key] for key in paths)
    turf = report["results"]["turf"]
    evidence = turf["evaluation"][RULE]
    common.require(
        report["report_sha"] == REPORT_SHA
        and review["summary_sha"] == SUMMARY_SHA
        and report["flat_release_sha"] == reg["flat_release_sha"] == PARENT_SHA
        and report["registration_sha"] == reg["registration_sha"]
        and report["identical_predictions_under_same_day_odds_mutation"] is True
        and reg["target_market_odds_used"] is False
        and turf["selection_sha"] == selected["selection_sha"]
        and selected["selection"] == "2022 H2"
        and RULE in selected["locked"]
        and turf["frozen_pass"] == [RULE]
        and common.digest(RECIPE)[:16] == RULE
        and reg["rules"][RULE] == RECIPE
        and review["candidate"]["id"] == RULE
        and review["candidate"]["rule"] == RECIPE
        and evidence["teacher"]["races"] == 3140
        and evidence["morning"]["races"] == 56
        and all(
            evidence[name]["all_three_improved"]
            for name in ("teacher", "morning", "2023", "2024", "2025", "2026")
        )
        and all(
            max(interval) < 0
            for interval in evidence["teacher"]["paired_day95"].values()
        ),
        "TURF_CONNECTION_FROZEN_EVIDENCE",
    )
    vector_path = STUDY / "turf-frozen-predictions.parquet"
    pins[str(vector_path)] = common.file_sha(vector_path)
    common.require(
        pins[str(vector_path)] == turf["output_sha"], "TURF_CONNECTION_VECTORS_SHA"
    )
    vectors = pd.read_parquet(vector_path, filters=[("cohort", "==", "morning")])
    return (
        vectors,
        evidence,
        review["candidate"]["deltas"]["morning"]["runner_win_brier"],
    )


def _frozen_fit(frames, ledger):
    years = ("2022", "2023", "2024", "2025")
    source = frames.loc[frames.race_date.le(CUTOFF)]
    training = research.p.Panel(source)
    features = []
    for year in years:
        panel = research.p.Panel(source.loc[source.race_date.str.startswith(year)])
        design = _signals(panel.rows, ledger, RECIPE["half_life"])
        features.append(research.base.prior._center(panel, design))
    return research.scores._fit(
        training, np.concatenate(features), "runner_calibrated", RECIPE["penalty"]
    )


def _saved_replay(parent, cards, ledger, coefficients, expected):
    filename = amplified.release_path(ROOT).with_name(PREDICTIONS_FILE)
    candidate_names = [f"candidate_{head}" for head in HEADS]
    original = [f"v14_{head}" for head in HEADS]
    common.require(
        common.file_sha(filename) == parent["files"][filename.name],
        "TURF_CONNECTION_V14_VECTOR_BYTES",
    )
    bundle = research.base._order(pd.read_parquet(filename)).rename(
        columns=dict(zip(candidate_names, original, strict=True))
    )
    ready = bundle.merge(
        cards[[*KEYS, "track_code", *CONNECTIONS]],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    common.require(
        np.array_equal(ready.track_code, ready.surface.map({"turf": 1, "dirt": 2})),
        "TURF_CONNECTION_REPLAY_CARDS",
    )
    sizes = ready.groupby(KEYS[:2], sort=False, observed=True).size().to_numpy()
    before = ready[original].to_numpy(float)
    after, held, changed = apply(ready, sizes, before, ledger, coefficients)
    common.require(not held and changed > 0, "TURF_CONNECTION_REPLAY_COVERAGE")
    turf = ready.surface.eq("turf").to_numpy()
    dirt = ~turf
    want = ready.loc[turf, KEYS].merge(
        expected, on=KEYS, how="left", validate="one_to_one", indicator=True
    )
    common.require(
        want["_merge"].eq("both").all() and len(want) == len(expected),
        "TURF_CONNECTION_REPLAY_KEYS",
    )
    np.testing.assert_array_equal(before[turf], want[HEADS].to_numpy(float))
    signed = want[[f"{RULE}_{head}" for head in HEADS]].to_numpy(float)
    np.testing.assert_allclose(after[turf], signed, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(after[dirt], before[dirt])

    altered = ready.assign(
        win_odds=80.0,
        place_odds=45.0,
        place_low=2.0,
        place_high=58.0,
        odds10_win=69.0,
        market_rank=1,
        japan_racing_win_odds=3.0,
    )
    altered_after, altered_held, _ = apply(altered, sizes, before, ledger, coefficients)
    np.testing.assert_array_equal(after, altered_after)
    common.require(not altered_held, "TURF_CONNECTION_PRICE_PERMUTATION_HELD")
    race = str(ready.loc[turf, "race_id"].iloc[0])
    blocked, fallbacks, _ = apply(
        ready, sizes, before, ledger, coefficients, parent_fallback={race: "test"}
    )
    affected = ready.race_id.eq(race).to_numpy()
    np.testing.assert_array_equal(blocked[affected], before[affected])
    np.testing.assert_array_equal(blocked[~affected], after[~affected])
    common.require(
        fallbacks == {race: "TURF_CONNECTION_PARENT_FALLBACK"},
        "TURF_CONNECTION_REPLAY_FALLBACK",
    )
    bundle[candidate_names] = after
    return bundle, {
        "turf": {
            "races": int(bundle.loc[turf, "race_id"].nunique()),
            "rows": int(turf.sum()),
            "changed_races": changed,
            "max_candidate_error": float(np.max(np.abs(after[turf] - signed))),
        },
        "dirt": {
            "races": int(bundle.loc[dirt, "race_id"].nunique()),
            "rows": int(dirt.sum()),
            "changed_races": 0,
            "max_candidate_error": 0.0,
            "exact_v14": True,
        },
    }


@threadpool_limits.wrap(limits=1)
def prepare(output):
    parent_path = amplified.release_path(ROOT)
    parent = _sealed(parent_path, "release_sha")
    common.require(parent["release_sha"] == PARENT_SHA, "TURF_CONNECTION_STAGE_PARENT")
    amplified.verify_release(ROOT, parent)
    pins = {str(parent_path): common.file_sha(parent_path)}
    expected, result, runner_brier = _frozen_research(pins)
    active, forecasts = research.base._inputs(pins)
    common.require(active["release_sha"] == PARENT_SHA, "TURF_CONNECTION_PARENT_INPUTS")
    archive, cards = research._sources(pins, forecasts)
    turf = research._attach(forecasts["turf"][0], archive, "turf")
    ledger = turf.loc[turf.race_date.le(CUTOFF), LEDGER_COLUMNS].reset_index(drop=True)
    coefficients = _frozen_fit(turf, ledger)
    bundle, saved = _saved_replay(parent, cards, ledger, coefficients, expected)
    common.require(
        [(saved[s]["races"], saved[s]["rows"]) for s in ("turf", "dirt")]
        == [(56, 831), (60, 849)],
        "TURF_CONNECTION_PUBLISH_COVERAGE",
    )
    store = ArtifactStore(Path(output).resolve())
    store.write_parquet(PREDICTIONS_FILE, bundle)
    store.write_parquet(LEDGER_FILE, ledger)
    store.write_json(
        "coefficients.json",
        {
            "candidate": RULE,
            "connection_groups": list(GROUPS),
            "history_cutoff": CUTOFF,
            "recipe": RECIPE,
            "coefficients": coefficients.tolist(),
        },
    )
    evidence = common.seal(
        {
            "research_report_sha": REPORT_SHA,
            "research_review_sha": SUMMARY_SHA,
            "history_last_day": str(ledger.race_date.max()),
            "ledger_rows": len(ledger),
            "same_day_odds_invariant": True,
            "whole_field_fallback_verified": True,
            "turf_teacher": result["teacher"],
            "turf_morning": result["morning"],
            "saved_morning_win_brier_delta": runner_brier,
            "saved_morning": saved,
            "input_sha": pins,
        },
        "evaluation_sha",
    )
    _validate_ledger(ledger, evidence)
    store.write_json("evaluation.json", evidence)
    release = common.seal(
        {
            "model": MODEL,
            "source": "jrdb",
            "target_market_prices_used": False,
            "model_year": parent["model_year"],
            "enabled_tracks": [1, 2],
            "rules": {"turf": RULE},
            "history_cutoff": CUTOFF,
            "parent_release_sha": PARENT_SHA,
            "base_release_sha": parent["base_release_sha"],
            "history_release_sha": parent["history_release_sha"],
            "evaluation_sha": evidence["evaluation_sha"],
            "code_sha": _code_pins(),
            "files": {name: common.file_sha(store.path(name)) for name in FILES},
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", release)
    verify_release(ROOT, release, directory=store.root)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output), flush=True)

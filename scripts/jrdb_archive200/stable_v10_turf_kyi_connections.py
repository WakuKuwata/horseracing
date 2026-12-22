"""Evaluate JRDB preparation, bloodline and connection interactions on the registered turf v10."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_clock_release as live
from . import stable_v9_dirt_kyi_followup as kyi
from . import stable_v9_turf_clock_conditions as history
from .stable_v7_residual_morning_parity import _morning_raw

p, common, root, serving = live.p, live.common, live.ROOT, live.serving
keys, heads, metrics = p.KEYS, p.HEADS, p.METRICS
residual = history.incumbent.previous.residual
bound = history.incumbent._bound
normalize = history.incumbent.previous.form._standardize
PERIODS = ("2025", "2026", "morning")
ID = ("jockey_id", "trainer_id", "sire_line", "damsire_line")
KYI = kyi.KYI
EXTRA = (
    "form_surface_starts", "form_last_same_surface", "form_surface_top3_mean3",
    "form_finish_frac_mean3", "jockey_venue_surface_top3_advantage",
    "jockey_venue_surface_win_advantage", "jockey_venue_surface_support",
    "trainer_age_surface_top3_advantage", "trainer_age_surface_win_advantage",
    "trainer_age_surface_support", "sire_surface_distance_support", "damsire_surface_distance_support",
    "sire_surface_distance_win_advantage", "damsire_surface_distance_win_advantage", *ID,
)
SCOPES = ("all", "short", "middle", "long", "thin_turf", "novice", "kyi_consensus")
FAMILIES = ("kyi_stable", "kyi_training", "kyi_vs_v10", "kyi_vs_workout", "kyi_by_experience",
            "sire_vs_damsire", "bloodline_before_turf", "bloodline_and_workout",
            "rider_trainer_pair", "horse_jockey_pair", "connections_and_preparation",
            "pedigree_and_connections", "combined")
PENALTIES, SHARES = (.025, .1, .35), (.20, .45, .75)


def _sealed(path, key, pins):
    value = live._sealed(path, key)
    pins[str(path)] = common.file_sha(path)
    return value


def _saved(panel, pins):
    path = p.forecast.c.MORNING
    manifest = live.publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    pins[str(path)] = common.file_sha(path)
    stamps = sorted(set(panel.days))
    members = _morning_raw(manifest, stamps)
    parts, proofs = [], {}
    for stamp in stamps:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        rows = live.publisher.morning.build_features(day, members[stamp], cutoff)
        turf = rows.loc[rows.track_code.eq(1) & rows.entry_status.eq("started"), [*keys, *KYI, *ID]]
        parts.append(turf)
        proofs[stamp] = {"cutoff": cutoff.isoformat(),
                         "kyi": live.publisher.morning.reference(members[stamp]["KYI"])}
    source = pd.concat(parts, ignore_index=True).assign(_present=True)
    direct = panel.rows[keys].merge(source, on=keys, how="left", validate="one_to_one")
    common.require(direct._present.notna().all(), "V10_TURF_SAVED_CARD_KEYS")
    return direct.drop(columns="_present"), proofs


def _previous_connections(archive):
    roster = archive.field_size.to_numpy(float, na_value=np.nan)
    prior = archive.form_surface_top3_mean3.to_numpy(float, na_value=np.nan)
    observed = archive.form_surface_starts.to_numpy(float, na_value=np.nan)
    trust = np.where(np.isfinite(prior), np.nan_to_num(observed) / (np.nan_to_num(observed) + 4.), 0.)
    chance = 3. / roster
    expected = chance + .45 * trust * (np.nan_to_num(prior, nan=0.) - chance)
    win_chance = 1. / roster + .1 * trust * (np.nan_to_num(prior, nan=0.) - chance)
    return archive[["race_date", "horse_id", "trainer_id", "jockey_id"]].assign(
        availability=pd.to_datetime(archive.race_date) + pd.Timedelta(days=history.LAG),
        place_residual=archive.top3.to_numpy(float) - expected,
        win_residual=archive.win.to_numpy(float) - win_chance,
    )


def _connection(cards, source, identity, scale_days):
    matching = source.dropna(subset=identity)
    epoch = pd.Timestamp("2007-01-01")
    dates = (matching.availability - epoch).dt.days.to_numpy()
    weights = np.exp(dates / scale_days)
    cols = ("weight", "place", "win")
    daily = (
        matching[["availability", *identity]].assign(
            weight=weights, place=weights * matching.place_residual, win=weights * matching.win_residual,
        ).groupby([*identity, "availability"], as_index=False, sort=False)[list(cols)].sum()
        .sort_values("availability")
    )
    daily[list(cols)] = daily.groupby(identity, sort=False)[list(cols)].cumsum()
    daily = daily.astype(dict.fromkeys(identity, object))
    available = cards[list(identity)].notna().all(axis=1)
    partial = cards.loc[available, identity].assign(date=pd.to_datetime(cards.loc[available, "race_date"]))
    query = partial.astype(dict.fromkeys(identity, object)).sort_values("date", kind="stable")
    value = pd.merge_asof(query, daily, left_on="date", right_on="availability",
                          by=list(identity), direction="backward")
    common.require((value.availability.dropna() <= value.date[value.availability.notna()]).all(),
                   "V10_TURF_CONNECTION_FUTURE")
    decay = np.exp(-(value.date - epoch).dt.days / scale_days).to_numpy()
    support = value.weight.fillna(0).to_numpy() * decay
    output = np.full((len(cards), 3), np.nan)
    output[query.index] = np.column_stack([
        value.win.to_numpy() * decay / (support + 7.),
        value.place.to_numpy() * decay / (support + 7.),
        np.log1p(support),
    ])
    return output


def _structure(panel, card, past_riders):
    def raw(cols):
        return card[list(cols)].to_numpy(float, na_value=np.nan)

    def scale(*cols):
        return normalize(pd.DataFrame(np.column_stack(cols)), panel)

    stable, workout = scale(raw(KYI)).T
    index = raw(KYI)
    known = np.isfinite(index).all(axis=1)
    form = np.nan_to_num(raw(("form_surface_starts",))[:, 0], nan=0.)
    sparse = (form < 3).astype(float)
    prior_switch = np.equal(raw(("form_last_same_surface",))[:, 0], 0).astype(float)
    juvenile = (card.age.to_numpy(float) <= 3).astype(float)
    rest = np.clip((np.nan_to_num(raw(("previous_days_ago",))[:, 0], nan=35.) - 28.) / 90, -.4, 1.8)
    workout2 = scale(raw(("workout_relative_index", "workout_relative_finish", "workout_fresh_index")))
    rating = scale(np.log(np.maximum(panel.p[:, :1], 1e-12)))[:, 0]
    predicted_stamina = scale(panel.p[:, 2] - panel.p[:, 1])[:, 0]
    own = raw(("form_surface_top3_mean3", "form_finish_frac_mean3"))
    own_scale = scale(own)
    father_mother = ("sire_surface_distance_top3_advantage", "damsire_surface_distance_top3_advantage",
                     "sire_surface_distance_win_advantage", "damsire_surface_distance_win_advantage")
    pedigree = scale(raw(father_mother))
    support = raw(("sire_surface_distance_support", "damsire_surface_distance_support"))
    support = np.nan_to_num(support, nan=0.) / (np.nan_to_num(support, nan=0.) + 28.)
    retained = pedigree * support[:, [0, 1, 0, 1]]
    jockey_trainer = _connection(card, past_riders, ["jockey_id", "trainer_id"], 210)
    horse_jockey = _connection(card, past_riders, ["horse_id", "jockey_id"], 350)
    ride = scale(jockey_trainer)
    mount = scale(horse_jockey)
    existing = scale(raw(("jockey_venue_surface_top3_advantage", "jockey_venue_surface_win_advantage",
                          "trainer_age_surface_top3_advantage", "trainer_age_surface_win_advantage")))
    sire = scale(pedigree, retained, retained[:, 0] - retained[:, 1],
                 retained[:, 0] * retained[:, 1], retained[:, 2] - retained[:, 3])
    debut = scale(retained, retained * sparse[:, None], retained[:, :2] * prior_switch[:, None],
                  retained[:, :2] * juvenile[:, None], retained[:, :2] * own_scale[:, :1])
    kyi_rating = scale(stable, workout, stable - workout, stable * rating, workout * predicted_stamina,
                       stable * own_scale[:, 1], workout * own_scale[:, 0])
    kyi_motion = scale(stable, workout, workout - workout2[:, 0], workout * workout2[:, 1],
                       stable * workout2[:, 2], workout * rest)
    join = scale(ride, mount, existing, ride[:, 1] * stable, ride[:, 0] * workout, mount[:, 1] * workout,
                 ride[:, 1] * prior_switch, existing[:, 2] * sparse)
    family = dict(zip(FAMILIES, (
        scale(stable, index[:, 0] / 15.), scale(workout, index[:, 1] / 15.), kyi_rating, kyi_motion,
        scale(stable, workout, stable * sparse, workout * sparse, stable * prior_switch, workout * juvenile),
        sire, debut, scale(sire, retained[:, 0] * workout, retained[:, 1] * stable, retained[:, 1] * workout2[:, 1]),
        scale(ride, existing, ride[:, 1] * rating, ride[:, 0] * existing[:, 0]),
        scale(mount, mount[:, 1] * rating, mount[:, 0] * existing[:, 1]), join,
        scale(debut, ride, retained[:, 0] * ride[:, 1], retained[:, 1] * existing[:, 2]),
        scale(kyi_rating, kyi_motion, sire, debut, join),
    ), strict=True))
    distance = card.distance.to_numpy(float)[panel.starts]
    sparse_share = np.add.reduceat(sparse, panel.starts) / panel.sizes
    consensus = np.add.reduceat(known & (np.abs(stable - workout) <= .6), panel.starts) / panel.sizes
    novice = card.joken_code.str.strip().isin(("A1", "A2", "A3")).to_numpy(dtype=bool)[panel.starts]
    scopes = dict(zip(SCOPES, (
        np.ones(len(distance), bool), distance <= 1400, (distance > 1400) & (distance <= 2000),
        distance > 2000, sparse_share >= .35, novice, consensus >= .75,
    ), strict=True))
    # A sparse field can still use pedigree and partnership inputs even if its KYI is absent.
    return family, scopes, {"kyi_runners": int(known.sum()), "sparse_turf_runners": int(sparse.sum()),
                            "known_rider_trainer_history_runners": int((jockey_trainer[:, 2] > 0).sum()),
                            "known_horse_jockey_history_runners": int((horse_jockey[:, 2] > 0).sum())}


def _forecast(panel, x, gates, fitted, keys_and_rules):
    cached = {}
    for key, rule in keys_and_rules.items():
        selected = gates[rule["scope"]]
        fit = rule["family"], rule["penalty"]
        if fit not in cached:
            cached[fit] = panel._balanced(x[fit[0]] @ fitted[fit]) - panel.p
        revised = np.where(selected[panel.races, None], panel.p + rule["share"] * cached[fit], panel.p)
        panel.check(revised)
        yield key, revised


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    base = live.release_path(root)
    _, pins = residual._feature_inputs()
    deployed = _sealed(serving.turf_clock_activation_path(root), "active_sha", pins)
    now = datetime.now(UTC)
    selected = serving.release_for(root, date.fromisoformat(deployed["effective_date"]), now=now)
    release = _sealed(base, "release_sha", pins)
    common.require(selected == deployed and deployed["release_sha"] == release["release_sha"],
                   "V10_TURF_ACTIVE_DRIFT")
    v10_fit, _, ledger = live.verify_release(root, release)
    evaluation = _sealed(base.with_name("evaluation.json"), "evaluation_sha", pins)
    old = _sealed(p.ROOT / live.STUDY / "report.json", "report_sha", pins)
    common.require(old["report_sha"] == evaluation["research_sha"] and evaluation["holdouts"] == old["results"][live.RULE],
                   "V10_TURF_VINTAGE_EVALUATION")
    parent_archive = serving.artifact_root(root) / "release/form.parquet"
    common.require(datetime.fromisoformat(ledger["archive_ready_at"]) <= min(
        datetime.fromisoformat(detail["cutoff"]) for detail in evaluation["saved_morning_cutoffs"].values()),
        "V10_TURF_RESULT_ARCHIVE_LATE")
    pins.update({str(Path(m.__file__)): common.file_sha(Path(m.__file__)) for m in (live, history, kyi, residual)})
    pins[str(Path(__file__))] = common.file_sha(Path(__file__))
    panels9 = {period: panel for (kind, period), panel in p._prepared() if kind == "turf"}
    fields = list(dict.fromkeys([*history.CARD, *EXTRA]))
    historical_path = p.forecast.dirt.t.HISTORY
    morning_path = p.forecast.c.REPLAY.with_name("morning-features.parquet")
    archived = pd.read_parquet(historical_path, columns=[*keys, *fields, "field_size", "win", "top3"],
                               filters=[("track_code", "==", 1)])
    captured = pd.read_parquet(morning_path, columns=[*keys, *fields], filters=[("track_code", "==", 1)])
    archive_seen = archived.loc[archived.field_size.ge(3)]
    past_riders = _previous_connections(archive_seen)
    released_file = base.with_name("morning-predictions.parquet")
    common.require(common.file_sha(released_file) == release["files"][released_file.name], "V10_TURF_MORNING_BYTES")
    pins[str(released_file)] = release["files"][released_file.name]
    signed_saved = pd.read_parquet(released_file)
    past_clock, _, _ = history._history(pins, (), archived)
    common.require(pins[str(parent_archive)] == release["archive_form_sha"], "V10_TURF_HISTORY_DRIFT")
    indexed = kyi._indexed_cards(pins)
    indexed["morning"], sources = _saved(panels9["morning"], pins)
    ref = panels9["morning"].rows[keys].merge(captured, on=keys, validate="one_to_one", sort=False)
    np.testing.assert_array_equal(ref[list(ID)].fillna("").to_numpy(),
                                  indexed["morning"][list(ID)].fillna("").to_numpy())
    indexed["morning"] = indexed["morning"][[*keys, *KYI]]
    panels, inputs, scopes, coverage = {}, {}, {}, {}
    for period, v9 in panels9.items():
        source = captured if period == "morning" else archived
        card = v9.rows[keys].merge(source[[*keys, *fields]], on=keys, validate="one_to_one", sort=False)
        common.require(len(card) == len(v9.rows) and card.track_code.eq(1).all(), "V10_TURF_FIELD_KEYS")
        if period == "morning":
            exact = v9.rows[keys].merge(signed_saved, on=keys, validate="one_to_one", sort=False)
            common.require(len(exact) == len(card) == 692, "V10_TURF_SAVED_COUNT")
            v10 = exact[[f"candidate_{h}" for h in heads]].to_numpy()
            np.testing.assert_allclose(exact[[f"baseline_{h}" for h in heads]], v9.p, atol=1e-12, rtol=0)
        else:
            old_x, _, _ = history._design(v9, card, past_clock)
            v10 = v9.p + live.RECIPE["share"] * (v9._balanced(old_x[live.RECIPE["family"]] @ v10_fit) - v9.p)
        v9.check(v10)
        if period in PERIODS:
            event = p.accuracy._events(v9.rows, v10, v9.labels)
            for m in metrics:
                loss = (event[m][0] - v9.base[m][0]).sum() / event[m][1].sum()
                common.require(abs(loss - old["results"][live.RULE][period]["delta"][m]) <= 1e-12,
                               f"V10_TURF_VINTAGE_REPLAY_{period}_{m}")
        panel = p.Panel(v9.rows.assign(**dict(zip(heads, v10.T, strict=True))))
        enriched = card.merge(indexed[period].assign(kyi_found=True), on=keys, how="left", validate="one_to_one")
        common.require(enriched.kyi_found.notna().all(), "V10_TURF_KYI_SOURCE_KEYS")
        inputs[period], scopes[period], counts = _structure(panel, enriched, past_riders)
        if period == "morning":
            before, gates, _ = _structure(
                panel, enriched.assign(win_odds=1000., place_odds=9., ref_win=22., ref_place=21.,
                                       kijun_odds=19., popularity=1.), past_riders)
            for family in FAMILIES:
                np.testing.assert_array_equal(before[family], inputs[period][family])
            for scope in SCOPES:
                np.testing.assert_array_equal(gates[scope], scopes[period][scope])
        panels[period] = panel
        coverage[period] = {"races": len(panel.sizes), "runners": len(panel.p), "days": len(set(panel.days)),
                            "scopes": {s: int(mask.sum()) for s, mask in scopes[period].items()}, **counts}
        print("Verified v10", period, coverage[period], flush=True)
    common.require(panels["2026"].days.max() < panels["morning"].days.min(), "V10_TURF_SAVED_OVERLAP")
    space = ({"family": family, "scope": scope, "penalty": pen, "share": share}
             for family, scope, pen, share in product(FAMILIES, SCOPES, PENALTIES, SHARES))
    proposals = {common.digest(rule): rule for rule in space}
    registration = common.seal({"same_day_win_or_place_odds_used": False, "production_release_sha": release["release_sha"],
        "baseline_replay_verified_splits": list(PERIODS), "source_pins": pins, "rules": proposals,
        "fit": "2023", "selection": "2024 only by worst relative loss improvement",
        "holdout": list(PERIODS), "saved_kyi_capture_receipts": sources, "formal_past_lag": history.LAG,
        "partnership": "Decayed result residuals since age of race, 7-day lag, strength shrinkage; prior archived turf only",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    fits = {(f, n): residual._fit(panels["2023"], inputs["2023"][f], n) for f, n in product(FAMILIES, PENALTIES)}
    coefficients = store.write_json("coefficients.json", {f"{f}/{n}": x.tolist() for (f, n), x in fits.items()})
    dev, board = panels["2024"], {}
    for key, revised in _forecast(dev, inputs["2024"], scopes["2024"], fits, proposals):
        m = scopes["2024"][proposals[key]["scope"]]
        current = p.accuracy._events(dev.rows, revised, dev.labels)
        deltas = {metric: float((current[metric][0][m] - dev.base[metric][0][m]).sum()
                                / dev.base[metric][0][m].sum()) for metric in metrics}
        board[key] = deltas
    def order(key):
        return max(board[key].values()), sum(board[key].values()), key

    groups = {key: {name: min((k for k, r in proposals.items() if r[key] == name), key=order) for name in options}
              for key, options in (("family", FAMILIES), ("scope", SCOPES))}
    frozen = {k: proposals[k] for k in sorted(set(groups["family"].values()) | set(groups["scope"].values()))}
    selection = common.seal({"registration_sha": registration["registration_sha"], "coefficients_sha": common.file_sha(coefficients),
                             "best": min(frozen, key=order), "groups": groups, "locked": frozen, "relative_losses": board},
                            "selection_sha")
    store.write_json("selection.json", selection)
    forecasts = {split: dict(_forecast(panels[split], inputs[split], scopes[split], fits, frozen)) for split in PERIODS}
    reports, paired, frames = {}, {}, []
    for key, rule in frozen.items():
        reports[key] = {s: bound({s: panels[s]}, {s: forecasts[s][key]}, rule, scopes, by_morning=s == "morning")
                        for s in PERIODS}
        reports[key]["pooled"] = bound({s: panels[s] for s in PERIODS[:2]},
                                        {s: forecasts[s][key] for s in PERIODS[:2]}, rule, scopes)
        paired[key] = {s: history._day_sums(panels[s], forecasts[s][key], scopes[s][rule["scope"]]) for s in PERIODS}
        saved = panels["morning"]
        values = {f"{tag}_{head}": array[:, i] for tag, array in (("v10", saved.p), ("candidate", forecasts["morning"][key]))
                  for i, head in enumerate(heads)}
        frames.append(saved.rows[keys].assign(candidate=key, applied=scopes["morning"][rule["scope"]][saved.races], **values))
    vectors = store.write_parquet("morning-vectors.parquet", pd.concat(frames, ignore_index=True))
    day_path = store.write_json("paired-days.json", paired)
    passed = [k for k in reports if all(max(reports[k][s]["delta"].values()) < 0 for s in PERIODS)]
    report = common.seal({"production_release_sha": release["release_sha"], "rules_screened": len(proposals),
        "rules_fixed": len(frozen), "same_day_win_or_place_odds_used": False, "market_mutation_invariance": True,
        "registration_sha": registration["registration_sha"], "selection_sha": selection["selection_sha"],
        "coverage": coverage, "rules": frozen, "results": reports, "pass_all_periods": passed,
        "paired_days_sha": common.file_sha(day_path), "morning_predictions_sha": common.file_sha(vectors),
        "limitations": ["Archived KYI as-of availability is unverified; saved KYI re-decoded from original receipts.",
                        "Signed morning cohort reused from previous research; yearly replay does not establish original archive odds-time snapshots.",
                        "7-day lag enforced on connection outcomes even when the immutable archive is available at the target cutoff."],
    }, "report_sha")
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)

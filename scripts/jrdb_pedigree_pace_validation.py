"""Recheck the frozen pedigree pace candidate with saved official T90 inputs."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as R
from scripts import jrdb_dam_phenotype_features as UKC
from scripts import jrdb_expected_payout_forward as payout
from scripts import jrdb_expected_payout_score as scorer
from scripts import jrdb_pedigree_pace_workout as pace
from scripts import jrdb_pedigree_patterns204 as P
from scripts.jrdb_morning184 import history as H
from scripts.jrdb_production191 import relative
from scripts.jrdb_production201 import features as K

C, E = P.C, P.E
OUT = P.OUT / "official-t90-confirmation"
CLOCK_REPLAY = C.ROOT / "artifacts/sk-10am-clock-residual-forward/pre-meeting-replay-flat/report.json"
RELEASE_REPLAY = C.ROOT / "artifacts/source-adoption201/annual15-deployment-20261125/official-replay.json"
CONFIG = C.ROOT / "config/jrdb-morning184.json"
KEYS = P.KEYS


def families(source):
    history = pd.read_parquet(E.verified(source["historical_rows"]),
                              columns=KEYS + ["horse_number", "career_starts", "track_type"])
    earlier = history.loc[history.race_date.lt("2026-01-01")]
    actual = pace.actual_pace(history)
    keys = pd.read_parquet(E.verified(source["dated_sire_keys"]),
                           columns=["race_date", "horse_id", "sire"])
    merged = earlier.merge(actual, on=KEYS, validate="one_to_one").merge(
        keys, on=["race_date", "horse_id"], how="left", validate="many_to_one",
    )
    return merged.loc[merged.career_starts.between(0, 2) & merged.sire.notna(),
                      KEYS + ["career_starts", "track_type", "sire", "front", "late"]]


def dated_identifiers(raw, day):
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.errors import JrdbDecodeError
    from scripts.jrdb_maternal_clock_features import raw197

    records, rejects, _ = split_records(raw, raw197.RECORD["UKC"])
    assert records and not rejects
    values, clashes = {}, set()
    for _, _, row in records:
        stamp = raw197.text(row, 269, 8)
        birth = raw197.text(row, 158, 8)
        if not (len(stamp) == 8 and stamp.isascii() and stamp.isdigit() and "19000101" <= stamp <= day.strftime("%Y%m%d")):
            continue
        try:
            horse_id, birth_date = UKC.horse_identity(raw197.text(row, 1, 8), birth, day.year)
        except (ValueError, JrdbDecodeError):
            continue
        if birth_date > day.isoformat():
            continue
        sire = UKC.name_key(raw197.text(row, 50, 36), raw197.text(row, 166, 4))
        if horse_id in values and values[horse_id] != (sire, birth_date):
            clashes.add(horse_id)
        values[horse_id] = sire, birth_date
    return {horse: sire for horse, (sire, _) in values.items() if horse not in clashes}


def race_inputs(snapshot, day, target, settings, refs):
    entry, bundle = H._entry(settings, snapshot, day)
    members = {f.kind: f for f in bundle.files}
    ukc = members["UKC"]
    assert ukc.sha256 == entry["raw_sha256"]["UKC"] == hashlib.sha256(ukc.raw).hexdigest()
    sires = dated_identifiers(ukc.raw, day)
    registered = snapshot["relative_inputs"][day.isoformat()]
    document = scorer.S.read(registered["manifest_path"], "receipt_sha",
                             expected=registered["file_sha"], refs=refs)
    assert document["receipt_sha"] == registered["receipt_sha"]
    assert document["day"] == day.isoformat()
    times = [scorer.S.aware(document["inputs_durable_at"]), scorer.S.aware(entry["observed_at"])]
    assert max(times) <= min(target.computed_at)
    morning = document["context"]["morning_metadata"]
    inputs, raw_proof = relative._proof(morning)
    refs.update(raw_proof)
    sha = inputs["kyi_member"]["member_sha256"]
    assert sha == entry["raw_sha256"]["KYI"]
    kyi = K.decode_kyi(inputs["blobs"][sha], day).loc[lambda t: t.race_id.isin(target.race_id)]
    assert set(kyi.race_id) == set(target.race_id)
    ref = document["frame"]
    frame = pd.read_parquet(E.verified({"path": ref["path"], "sha256": ref["file_sha"]}),
                            columns=["race_id", "horse_id", "horse_number", pace.PEER_FRONT])
    refs[ref["path"]] = ref["file_sha"]
    history_path = E.verified({"path": snapshot["history_raw_path"], "sha256": snapshot["history_raw_file_sha"]})
    refs[str(history_path)] = snapshot["history_raw_file_sha"]
    history = pd.read_parquet(history_path, columns=["horse_id", "race_date"])
    assert pd.to_datetime(history.race_date).lt(pd.Timestamp(day)).all()
    careers = history.horse_id.value_counts()
    full_size = kyi.groupby("race_id").size()
    kyi[pace.KYI_TEN] = kyi.ten_rank.where(kyi.ten_rank.between(1, 18)) / kyi.race_id.map(full_size)
    output = target.merge(frame, on=["race_id", "horse_id", "horse_number"],
                          validate="one_to_one", sort=False, how="left")
    output = output.merge(kyi[["race_id", "horse_id", "horse_number", pace.KYI_TEN]],
                          on=["race_id", "horse_id", "horse_number"], validate="one_to_one", sort=False, how="left")
    assert output[KEYS].equals(target[KEYS])
    assert output.horse_id.isin(sires).all()
    output = output.assign(
        career_starts=output.horse_id.map(careers).fillna(0),
        track_type=output.track_type.replace({"ダート": "ダ"}), sire=output.horse_id.map(sires), year=day.year,
    )
    return output, kyi, {"UKC": ukc.sha256, "KYI": sha, "entry": snapshot["entry_receipts"][day.isoformat()]}


def recovered_components(receipt, annual):
    """Recover the two frozen blend components from already verified replay outputs."""
    rid = receipt["race_id"]
    audit = receipt["prediction_audit"]["sk_blend"]
    calibration = audit["win_calibration_by_race"][rid]
    base_raw = np.asarray(calibration["pre_calibration_probabilities"])
    old_parent = np.asarray(audit["parentSK_probabilities"])
    old112 = base_raw - R.CONDITIONAL_WEIGHT * old_parent
    assert (old112 >= 0).all()
    probs = annual.annual15.to_numpy(float)
    original_mass = probs.sum()
    uncalibrated = np.power(probs, 1 / R.CALIBRATION_EXPONENT)
    uncalibrated *= original_mass / uncalibrated.sum()
    replay, valid = R.calibrate_win(uncalibrated.tolist(), R.CALIBRATION_EXPONENT)
    assert valid
    np.testing.assert_allclose(replay, probs, rtol=0, atol=1e-12)
    parent = (uncalibrated - old112) / R.CONDITIONAL_WEIGHT
    np.testing.assert_allclose(parent.sum(), 1, rtol=0, atol=1e-12)
    assert (parent > 0).all()
    return old112, parent


def score(rows):
    metrics = {}
    for arm in P.ARMS:
        p = rows[arm]
        q = p / p.groupby(rows.race_id).transform("sum")
        x = p.clip(1e-15, 1-1e-15)
        y = rows.won.astype(float)
        ev = p * rows.odds
        hits = ev.gt(P.D.THRESHOLD)
        b = int(hits.sum())
        returned = int(rows.loc[hits, "official_return"].sum())
        metrics[arm] = {
            "nll": float(-np.log(q.loc[rows.won]).mean()), "logloss": float(-np.mean(y * np.log(x) + (1-y) * np.log1p(-x))),
            "brier": float(np.mean((p-y)**2)), "ece": float(P.ece_equal_mass(p, y, bins=10)["ece"]),
            "bets": b, "profit": returned - b * P.D.STAKE, "roi": (returned / (b * P.D.STAKE)) if b else None,
        }
    return {
        "races": rows.race_id.nunique(), "races_with_eligible": rows.loc[rows.eligible, "race_id"].nunique(),
        "nll_vs_annual": {a: v["nll"] - metrics["annual204"]["nll"] for a, v in metrics.items()},
        "nll_vs_control": metrics["pedigree"]["nll"] - metrics["control"]["nll"], "metrics": metrics,
    }


def run():
    prior = C.sealed(C.read(P.REPORT), "report_sha")
    models = C.sealed(C.read(E.verified(prior["fit"])), "fit_sha")["models"]["pace"]["models"]
    reg = C.sealed(C.read(E.verified(prior["registration"])), "registration_sha")
    source = C.sealed(C.read(E.verified(reg["source"])), "source_sha")
    archived = C.sealed(C.read(CLOCK_REPLAY), "report_sha")
    runtime = C.sealed(C.read(RELEASE_REPLAY), "replay_sha")
    assert runtime["status"] == "PASS" and runtime["replayed_races_by_offset"]["90"] == 39
    expected = pd.DataFrame(C.read(E.verified(archived["paired_predictions"]))["rows"])
    assert expected.race_id.nunique() == 39
    settings = C.sealed(C.read(CONFIG), "settings_sha")
    receipts, input_refs, batches = {}, {}, {}
    registration = payout.registration()
    for (day, rid), rows in expected.groupby(["race_date", "race_id"], sort=True):
        pair_path = payout.BASE / "pairs" / day / f"{rid}-90.json"
        pair, receipt = scorer._validate_pair(pair_path, payout.SERVICE, registration,
                                              dt.datetime.now(dt.UTC), input_refs)
        saved = pd.DataFrame(receipt["predictions"])
        assert saved[["race_id", "horse_id", "horse_number"]].equals(
            rows[["race_id", "horse_id", "horse_number"]].reset_index(drop=True)
        )
        np.testing.assert_array_equal(saved.odds, rows.odds)
        np.testing.assert_array_equal(saved.p_raw, rows.current)
        receipts[rid] = receipt
        snapshots = batches.setdefault((day, receipt["model_config_file_sha"]), [])
        snapshots.append(rows.assign(computed_at=scorer.S.aware(receipt["computed_at"])))
    family = families(source)
    engine = runpy.run_path(str(P.D.RESIDUAL_SOURCE))
    all_rows, member_proofs = [], {}
    for (day, sha), records in batches.items():
        target = pd.concat(records, ignore_index=True)
        example = receipts[target.race_id.iloc[0]]
        snapshot = scorer.S.read(example["model_config_snapshot_path"], "activation_sha", expected=sha, refs=input_refs)
        inputs, raw_kyi, proof = race_inputs(snapshot, dt.date.fromisoformat(day), target, settings, input_refs)
        member_proofs[sha] = proof
        features = pace.pace_pattern(inputs, family.drop(columns=["front", "late"]),
                                     family[KEYS + ["front", "late"]], raw_kyi)
        assert features[KEYS].equals(inputs[KEYS])
        values = inputs.merge(features, on=KEYS, validate="one_to_one", sort=False)
        for rid, rows in values.groupby("race_id", sort=True):
            rows = rows.reset_index(drop=True)
            old112, parent = recovered_components(receipts[rid], rows)
            row = rows.assign(annual204=rows.annual15, c112=old112, p204=parent)
            for arm, model in models.items():
                revised = P.parent(row, model, engine)
                row[arm], _ = R.calibrate_win((old112 + R.CONDITIONAL_WEIGHT * revised).tolist(), R.CALIBRATION_EXPONENT)
            all_rows.append(row[KEYS + ["odds", "won", "official_return", "eligible", *P.ARMS]])
    rows = pd.concat(all_rows, ignore_index=True)
    assert rows.race_id.nunique() == 39 and rows.groupby("race_id").won.sum().eq(1).all()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "paired-predictions.parquet"
    rows.to_parquet(path, index=False)
    evidence = C.seal({
        "source_comparison": E.as_ref(P.REPORT), "source_coefficient": prior["fit"],
        "archives": [E.as_ref(CLOCK_REPLAY), E.as_ref(RELEASE_REPLAY)], "inputs": input_refs,
        "verified_members": member_proofs, "source_code": E.as_ref(Path(__file__).resolve()),
        "scope": "Retrospective official JRA quotes outside the 6249-race cohort; original JRDB entry and relative seals",
        "production_changes": 0, "forecasts": E.as_ref(path),
        "results": {"pooled": score(rows)} | {str(y): score(p) for y, p in rows.groupby("race_date")},
    }, "report_sha")
    print(C.write(OUT / "report.json", evidence, immutable=True))


if __name__ == "__main__":
    run()

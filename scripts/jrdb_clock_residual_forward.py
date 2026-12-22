"""Capture and score the frozen clock correction beside the two T90 controls."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as live204
from horseracing_training.source_exclusive180.production import KEYS, native_frame_sha
from scripts import jrdb_annual15_forward as annual
from scripts import jrdb_clock_residual_model as model
from scripts.jrdb_clr_shadow199 import score
from scripts.jrdb_feature_probe181.evaluate import ece_equal_mass
from scripts.jrdb_kyi_conformation217 import compare_new
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_production201.features import build_features
from scripts.jrdb_production204.model import predict

BASE = model.BASE
REG = BASE / "registration.json"
TRACK_AMENDMENT = BASE / "track-alias-amendment.json"
floor = annual.floor
ARMS = ("current", "annual15", "annual15_clock")
SHARED = KEYS + ["odds", "current", "annual15"]
ERROR_FILE = "clock-residual-shadow-error.json"


def register():
    reference = annual.registration()
    export = C.sealed(C.read(model.EXPORT), "export_sha")
    activation = C.sealed(C.read(floor.CONFIG), "activation_sha")
    now = dt.datetime.now(dt.UTC)
    today = now.astimezone(floor.JST).date().isoformat()
    days = sorted(d for d in activation["official_calendar"]["venues_by_day"]
                  if today < d and reference["first_day"] <= d <= reference["last_day"])
    C.require(
        bool(days) and all(d.startswith("2026-") for d in days)
        and reference["offset_minutes"] == C.EARLY_PREDICTION_OFFSET
        and all(activation[k] == v for k, v in reference["baseline_policies"].items()),
        "CLOCK_FORWARD_SCOPE_INVALID",
    )
    reg = {
        "status": "REGISTERED", "frozen_at": now.isoformat(),
        "first_day": days[0], "last_day": days[-1],
        "registered_days": days, "offset_minutes": C.EARLY_PREDICTION_OFFSET,
        "implementation": model.ref(Path(__file__).resolve()),
        "annual_control": model.ref(annual.REG),
        "clock_export": model.ref(model.EXPORT),
        "quote_source": "jra_official",
        "arms": list(ARMS), "primary_pair": ["annual15_clock", "annual15"],
        "comparison_gate": reference["comparison_gate"],
        "automatic_production_adoption": False,
    }
    load_clock(reg, reference, export)
    C.write(REG, C.seal(reg, "registration_sha"), immutable=True)


def registered_for(day):
    return REG.is_file() and day.isoformat() in C.sealed(C.read(REG), "registration_sha")["registered_days"]


def registration():
    reg = C.sealed(C.read(REG), "registration_sha")
    current = model.ref(Path(__file__).resolve())
    if reg["implementation"] != current:
        amended = C.sealed(C.read(TRACK_AMENDMENT), "amendment_sha")
        C.require(
            amended["change"] == "JRAダートを時計版の学習表記ダに変換"
            and amended["implementation"] == current
            and amended["original_registration"] == model.ref(REG)
            and score.aware(amended["amended_at"]).astimezone(floor.JST).date().isoformat() < reg["first_day"],
            "CLOCK_FORWARD_AMENDMENT_CHANGED",
        )
    C.require(
        reg["annual_control"] == model.ref(annual.REG),
        "CLOCK_FORWARD_REGISTRATION_CHANGED",
    )
    return reg


def load_clock(reg, control, export=None):
    if export is None:
        export = C.sealed(model.load_json(reg["clock_export"]), "export_sha")
    profile = model.load_json(export["feature_spec"])
    replay = export["replay"]
    C.require(
        export["implementation"] == model.ref(Path(model.__file__).resolve())
        and profile["spec"] == model.load_json(control["feature_spec"])
        and replay["races"] > 0
        and max(replay["max_seed_error"], replay["max_clock_error"]) <= model.MAX_CLOCK_ERROR
        and replay["max_win_probability_error"] <= model.MAX_WIN_ERROR
        and export["training_through"] < "2026-01-01"
        and export["coefficient_training_through"] < "2024-01-01",
        "CLOCK_FORWARD_MODEL_CHANGED",
    )
    weights = model.load_weights(export["weights"]["path"], export["weights"]["sha256"])
    return profile, weights, export["parameters"]


def annual_evidence(reg, reference, day, race, pair_ref):
    path = annual.BASE / "pairs" / day / f"{race}.json"
    C.require(str(path) == pair_ref["path"], "CLOCK_CONTROL_PATH_DIFFERS")
    pair = annual.pinned(pair_ref, "pair_sha")
    base = annual.pinned(pair["baseline_pair"], "pair_sha")
    quote = annual.pinned(pair["quote"], "quote_sha")
    post = score.aware(quote["scheduled_post_at"])
    quoted = score.aware(quote["official_at"])
    observed = score.aware(quote["observed_at"])
    annual_at = score.aware(pair["recorded_at"])
    C.require(
        day in reg["registered_days"]
        and pair["registration_sha"] == reference["registration_sha"]
        and base["registration_sha"] == floor.registration()["registration_sha"]
        and pair["race_date"] == base["race_date"] == quote["race_date"] == day
        and pair["race_id"] == base["race_id"] == quote["race_id"] == race
        and pair["quote"] == base["quote"]
        and pair["native_features_sha"] == base["native_features_sha"]
        and score.aware(pair["scheduled_post_at"]) == score.aware(base["scheduled_post_at"]) == post
        and score.aware(pair["official_quote_at"]) == quoted
        and quote["source"] == reg["quote_source"]
        and quote["kind"] == "win_place_odds"
        and quote["nominal_offset_minutes"] == reg["offset_minutes"]
        and score.aware(reg["frozen_at"]) <= quoted <= observed <= score.aware(base["recorded_at"]) <= annual_at
        and (post - annual_at).total_seconds() > live204.THRESHOLD_SECONDS,
        "CLOCK_CONTROL_PROOF_DIFFERS",
    )
    shared = pd.DataFrame(pair["paired"])[SHARED]
    C.require(
        shared[SHARED[:-1]].equals(pd.DataFrame(base["paired"])[SHARED[:-1]]),
        "CLOCK_CONTROL_FIELD_DIFFERS",
    )
    return pair, base, quote, shared


def clock_rows(rows, entry):
    # BAC identifies hurdle races even when an official header names their surface.
    track = {
        value["track_type"] for value in entry["native_rows"]
        if value["race_id"] == rows.race_id.iloc[0]
    }
    C.require(len(track) == 1 and track <= {"芝", "ダ", "ダート"}, "CLOCK_NON_FLAT_RACE")
    return rows.assign(track_type=rows.track_type.replace({"ダート": "ダ"}))


def record(reg, runtime, prediction, result, clock):
    receipt_path = Path(result["receipt_path"])
    receipt = score.read(receipt_path, "receipt_sha", expected=result["receipt_file_sha"])
    day, race = receipt["race_date"], receipt["race_id"]
    dest = BASE / "pairs" / day / f"{race}.json"
    if dest.exists():
        return
    reference = annual.registration()
    annual_path = annual.BASE / "pairs" / day / f"{race}.json"
    C.require(annual_path.is_file(), "CLOCK_ANNUAL_PAIR_MISSING")
    pair_ref = model.ref(annual_path)
    pair, base, quote, shared = annual_evidence(reg, reference, day, race, pair_ref)
    C.require(
        base["baseline"] == model.ref(receipt_path)
        and base["baseline_commit"] == model.ref(Path(result["commit_marker_path"]))
        and all(runtime["config"][k] == v for k, v in reference["baseline_policies"].items()),
        "CLOCK_CURRENT_CONTROL_DIFFERS",
    )
    clr_rows, parent112, _ = prediction.clr_snapshot
    sk = runtime["additions"]["sk"]
    rows, _ = build_features(clr_rows, kyi_rows=sk["kyi_rows"], sed_rows=sk["sed_rows"],
                             source_base=sk["source_base"], day=sk["day"])
    audit = receipt["prediction_audit"]
    mix = audit["sk_blend"]
    lead = mix["market_adjustment_by_race"][race]["model_lead_minutes"]
    C.require(
        native_frame_sha(rows) == pair["native_features_sha"] == audit["native_features_sha"]
        and hashlib.sha256(parent112.astype("<f8").tobytes()).hexdigest() == mix["parent112_probability_sha"]
        and rows[KEYS].equals(shared[KEYS]) and np.array_equal(rows.odds, shared.odds)
        and lead == pair["model_lead_minutes"] and rows.race_id.eq(race).all()
        and rows.track_type.nunique(dropna=False) == rows.race_class_canon.nunique(dropna=False) == 1,
        "CLOCK_SHARED_INPUT_DIFFERS",
    )
    profile, weights, params = load_clock(reg, reference)
    parent = predict(annual.models(reference), runtime["production"].heads[live204.MARKET_HEAD],
                     rows.assign(lead_minutes=lead))
    contribution = (1 - live204.CONDITIONAL_WEIGHT) * parent112
    reproduced, _ = live204.calibrate_win(
        (contribution + live204.CONDITIONAL_WEIGHT * parent).tolist(), live204.CALIBRATION_EXPONENT)
    C.require(
        np.array_equal(reproduced, shared.annual15.to_numpy(float)),
        "CLOCK_ANNUAL_CONTROL_REPLAY_DIFFERS",
    )
    inputs = clock_rows(rows, runtime["entry"])
    clock_values = model.clock_values(inputs, profile, weights).mean(axis=0)
    corrected = model.corrected_parent(inputs, parent, clock_values, params)
    final, _ = live204.calibrate_win(
        (contribution + live204.CONDITIONAL_WEIGHT * corrected).tolist(), live204.CALIBRATION_EXPONENT)
    C.require(
        all(np.isfinite(x) and 0 < x <= 1 for x in final)
        and abs(sum(final) - sum(reproduced)) <= 1e-12,
        "CLOCK_FINAL_PROBABILITY_INVALID",
    )
    now, post = clock(), score.aware(quote["scheduled_post_at"])
    C.require(
        score.aware(pair["recorded_at"]) <= now
        and (post - now).total_seconds() > live204.THRESHOLD_SECONDS,
        "CLOCK_CAPTURE_LATE",
    )
    C.write(dest, C.seal({
        "registration_sha": reg["registration_sha"], "race_date": day, "race_id": race,
        "recorded_at": now.isoformat(), "scheduled_post_at": post.isoformat(),
        "annual_pair": pair_ref, "quote": pair["quote"],
        "official_quote_at": quote["official_at"], "quote_observed_at": quote["observed_at"],
        "seconds_from_quote_to_post": (post - score.aware(quote["official_at"])).total_seconds(),
        "seconds_from_save_to_post": (post - now).total_seconds(),
        "native_features_sha": audit["native_features_sha"],
        "implementation": model.ref(Path(__file__).resolve()),
        "official_track_type": rows.track_type.iloc[0],
        "track_type": inputs.track_type.iloc[0], "race_class": inputs.race_class_canon.iloc[0],
        "paired": shared.assign(annual15_clock=final, relative_clock=clock_values).to_dict("records"),
    }, "pair_sha"), immutable=True)


class ClockCapture:
    def refresh(self, profile, policy_path, policy_sha, runtime, day, race_id, output):
        result = super().refresh(profile, policy_path, policy_sha, runtime, day, race_id, output)
        if result["status"] == "NATIVE_REFRESH_COMMITTED":
            try:
                record(registration(), runtime, self.committed_prediction, result, self.clock)
            except Exception as error:
                try:
                    C.write(Path(output) / ERROR_FILE, {
                        "race_id": race_id, "reason": C.safe_reason(error),
                        "observed_at": self.clock().isoformat(),
                    })
                except (OSError, ValueError):
                    pass
        return result


class ClockRuntime(ClockCapture, annual.Annual15Runtime):
    pass


class ClockPayoutRuntime(ClockCapture, annual.Annual15PayoutRuntime):
    pass


def clock_backend(backend, day):
    if not registered_for(day):
        return backend
    runtimes = {annual.Annual15Runtime: ClockRuntime, annual.Annual15PayoutRuntime: ClockPayoutRuntime}
    C.require(backend in runtimes, "CLOCK_ANNUAL_BACKEND_UNAVAILABLE")
    return runtimes[backend]


def frame_with_result(pair, result):
    field = pd.DataFrame(pair["paired"])
    official = pd.DataFrame(result["labels"])
    official = official.loc[official.result_status.isin(["finished", "stopped", "disqualified"])]
    rows = field.merge(official, on=["horse_id", "horse_number"], validate="one_to_one")
    C.require(len(rows) == len(field) == len(official), "CLOCK_OFFICIAL_STARTERS_CHANGED")
    won = rows.finish_order.eq(1) & rows.result_status.eq("finished")
    C.require(won.sum() == 1, "CLOCK_OFFICIAL_WINNER_AMBIGUOUS")
    return rows.assign(won=won, race_date=pair["race_date"], track_type=pair["track_type"],
                       race_class=pair["race_class"])


def aggregate(rows, gate):
    def compare(candidate, control):
        return compare_new(rows.assign(body=rows[candidate], current=rows[control]), gate)

    return {
        "clock_vs_annual15": compare("annual15_clock", "annual15"),
        "clock_vs_current": compare("annual15_clock", "current"),
        "annual15_vs_current": compare("annual15", "current"),
    }


def favorite_quality(rows):
    favorites = rows.loc[rows.odds.eq(rows.groupby("race_id").odds.transform("min"))]
    won = favorites.won.to_numpy(float)
    values = {"horses": len(favorites), "observed_win_rate": float(won.mean())}
    for arm in ARMS:
        p = favorites[arm].to_numpy(float)
        values[arm] = {
            "mean_win_probability": float(p.mean()),
            "brier": float(np.mean((p - won) ** 2)),
            "ece": float(ece_equal_mass(p, won, bins=10)["ece"]),
        }
    return values


def evaluate(reg, now):
    reference = annual.registration()
    waiting, excluded, results = [], {}, []
    coverage = {}
    for day in reg["registered_days"]:
        if day > now.astimezone(floor.JST).date().isoformat():
            continue
        controls = sorted(p.stem for p in (annual.BASE / "pairs" / day).glob("*.json"))
        saved = sorted((BASE / "pairs" / day).glob("*.json"))
        coverage[day] = {
            "current_t90_saved": len(list((floor.BASE / "pairs" / day).glob("*.json"))),
            "annual15_pairs_saved": len(controls), "triplets_saved": 0, "official_scored_races": 0,
            "annual15_without_clock": sorted(set(controls) - {p.stem for p in saved}),
        }
        for path in saved:
            race = path.stem
            try:
                pair = score.read(path, "pair_sha")
                at = score.aware(pair["recorded_at"])
                source, base, quote, shared = annual_evidence(reg, reference, day, race, pair["annual_pair"])
                post = score.aware(quote["scheduled_post_at"])
                C.require(
                    pair["registration_sha"] == reg["registration_sha"]
                    and (day, race) == (pair["race_date"], pair["race_id"])
                    and pair["quote"] == source["quote"]
                    and pair["native_features_sha"] == source["native_features_sha"]
                    and pair["implementation"] == model.ref(Path(__file__).resolve())
                    and score.aware(pair["scheduled_post_at"]) == post
                    and score.aware(pair["official_quote_at"]) == score.aware(quote["official_at"])
                    and score.aware(source["recorded_at"]) <= at <= now
                    and (post - at).total_seconds() > live204.THRESHOLD_SECONDS
                    and shared.equals(pd.DataFrame(pair["paired"])[SHARED]),
                    "CLOCK_TRIPLET_EVIDENCE_DIFFERS",
                )
                annual.pinned(base["baseline"], "receipt_sha")
                annual.pinned(base["baseline_commit"], "commit_sha")
            except (ValueError, OSError, TypeError, KeyError) as error:
                excluded[race] = C.safe_reason(error)
                continue
            coverage[day]["triplets_saved"] += 1
            markers = sorted((floor.SERVICE / day / "automatic184").glob(
                f"results-{race}-*/settlement-receipt.committed.json"))
            if not markers:
                waiting.append(race)
            for marker in markers:
                try:
                    result = score._settlement(
                        day, race, marker.parent, marker.with_name("settlement-source.json"), marker, now, {},
                    )
                    C.require(at < min(result["observed_at"], result["post"]), "CLOCK_RESULT_PRECEDES_SAVE")
                    frame = frame_with_result(pair, result)
                except (ValueError, OSError, TypeError, KeyError) as error:
                    excluded[race] = C.safe_reason(error)
                else:
                    excluded.pop(race, None)
                    results.append(frame)
                    coverage[day]["official_scored_races"] += 1
                    break
    output = {
        "triplets_saved": sum(c["triplets_saved"] for c in coverage.values()),
        "official_scored_races": len(results), "coverage_by_day": coverage,
        "awaiting_settlement": waiting, "excluded_or_unverified": excluded,
    }
    if results:
        rows = pd.concat(results, ignore_index=True)
        gate = reg["comparison_gate"]
        output["comparison"] = aggregate(rows, gate)
        output["by_day"] = {day: aggregate(field, gate) for day, field in rows.groupby("race_date")}
        output["by_track"] = {track: aggregate(field, gate) for track, field in rows.groupby("track_type")}
        output["by_race_class"] = {cls: aggregate(field, gate) for cls, field in rows.groupby("race_class")}
        output["t90_market_favorite"] = favorite_quality(rows)
    return output


def tick():
    if not REG.is_file():
        return
    reg = registration()
    now = dt.datetime.now(dt.UTC)
    capture_errors = [
        C.read(path) for day in reg["registered_days"]
        for path in sorted((floor.SERVICE / day / "automatic184").glob(f"*/{ERROR_FILE}"))
    ]
    C.write(BASE / "latest.json", {
        "updated_at": now.isoformat(), "registration_sha": reg["registration_sha"],
        "first_day": reg["first_day"], "last_day": reg["last_day"],
        "capture_errors": capture_errors, **evaluate(reg, now),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "tick": tick}
    parser.add_argument("action", choices=tuple(actions))
    actions[parser.parse_args().action]()

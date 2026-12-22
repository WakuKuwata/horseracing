"""Capture and score the frozen KYI body correction on early production 204 races."""

import argparse
from contextlib import closing
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_eval import jrdb_production204 as live204
from scripts import jrdb_kyi_conformation216 as experiment
from scripts.jrdb_archive200 import candidates
from scripts.jrdb_clr_shadow199 import score
from scripts.jrdb_feature_probe181.evaluate import (
    GATE,
    ece_equal_mass,
    race_block_ratio_bootstrap_ci_v1,
)
from scripts.jrdb_morning184 import common as C
from scripts.jrdb_race_probe190 import objective

BASE = C.ROOT / "artifacts/sk-kyi-conformation217"
SERVICE = C.ROOT / "artifacts/source-exclusive180/service"
CONFIG = C.ROOT / "config/source-exclusive-model180.json"
REG = BASE / "registration.json"
KEYS = ["race_id", "horse_id", "horse_number"]
FORWARD_GATE = {**GATE, "minimum_days": 8}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def register():
    activation = C.sealed(C.read(CONFIG), "activation_sha")
    frozen = experiment.base.read(experiment.FROZEN)
    experiment.registration()
    require(
        experiment.base.verify(frozen["registration"]) == experiment.REG,
        "BODY216_FREEZE_CHANGED",
    )
    now = dt.datetime.now(dt.UTC)
    preexisting = [
        p.parent.name for p in SERVICE.glob("*/automatic184/*/compute-receipt.json")
    ]
    require(len(preexisting) == len(set(preexisting)), "BODY217_EVENT_SCOPE_AMBIGUOUS")
    registration = C.seal(
        {
            "status": "REGISTERED",
            "frozen_at": now.isoformat(),
            "first_day": (
                now.astimezone(candidates.JST).date() + dt.timedelta(days=1)
            ).isoformat(),
            "excluded_previous_events": sorted(preexisting),
            "candidate_model": experiment.base.ref(experiment.FROZEN),
            "candidate_registration": experiment.base.ref(experiment.REG),
            "code": experiment.base.ref(Path(__file__).resolve()),
            "baseline204": activation["jrdb_sk_market_adoption"],
            "baseline112": activation["jrdb112_adoption"],
            "calibration": activation["jrdb_sk_market_calibration"],
            "cohort": "first immutable native204 capture per race, same official win prices, both committed before post",
            "comparison_gate": FORWARD_GATE,
            "fitting_after_registration": False,
        },
        "registration_sha",
    )
    C.write(REG, registration, immutable=True)


def apply_body(frame, frozen):
    params = frozen["models"]["body"]
    tokens = experiment.categories(frame)
    for slot, known_codes in params["lexicon"]["body"].items():
        values = tokens["body"][slot]
        tokens["body"][slot] = values.where(values.isin(known_codes))
    value, known, _ = experiment.design(
        frame,
        tokens,
        ("body",),
        lexicon=params["lexicon"],
    )
    sizes = objective.sizes_from_ids(frame.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    original = frame.current.to_numpy(float)
    require(((original > 0) & (original <= 1)).all(), "BODY217_INVALID_BASELINE")
    mutable = known & np.repeat(np.add.reduceat(known.astype(int), starts) > 1, sizes)
    adjustment = experiment.delta(
        value, np.asarray(params["coefficients"]), params["strength"]
    )
    weights = np.where(mutable, original, 0)
    revised = weights * np.exp(adjustment)
    total = np.repeat(np.add.reduceat(weights, starts), sizes)
    denominator = np.repeat(np.add.reduceat(revised, starts), sizes)
    ratio = np.divide(
        total, denominator, out=np.ones_like(total), where=denominator > 0
    )
    revised = np.where(mutable, revised * ratio, original)
    fallback = np.repeat(np.maximum.reduceat(revised, starts) > 1, sizes)
    candidate = np.where(fallback, original, revised)
    require(((candidate > 0) & (candidate <= 1)).all(), "BODY217_INVALID_PROBABILITY")
    np.testing.assert_allclose(
        np.add.reduceat(candidate, starts),
        np.add.reduceat(original, starts),
        rtol=0,
        atol=1e-12,
    )
    return candidate


def capture(path, receipt, reg, model, db, now):
    race = receipt["race_id"]
    day = receipt["race_date"]
    dest = BASE / "pairs" / day / (race + ".json")
    if dest.exists():
        return
    folder = path.parent
    mark = score.read(folder / "compute-receipt.committed.json", "commit_sha")
    score._contract(receipt)
    score._contract(mark)
    require(
        mark["status"] == "COMMITTED"
        and mark["receipt_path"] == str(path)
        and mark["receipt_sha"] == receipt["receipt_sha"]
        and mark["race_id"] == race
        and mark["receipt_file_sha"] == score.sha(path),
        "BODY217_CONTROL_NOT_COMMITTED",
    )
    config_path = folder / "model-config.snapshot.json"
    config = score.read(
        config_path, "activation_sha", expected=receipt["model_config_file_sha"]
    )
    require(
        config["activation_sha"] == receipt["activation_sha"]
        and config["jrdb_sk_market_adoption"] == reg["baseline204"]
        and config["jrdb112_adoption"] == reg["baseline112"]
        and config["jrdb_sk_market_calibration"] == reg["calibration"],
        "BODY217_BASELINE_CHANGED",
    )
    live204.validate_receipt(receipt, config)
    ref = receipt["official_win_place_snapshot"]
    quote_path = folder / "official-win-place-odds.json"
    quote = score.read(quote_path, "quote_sha", expected=ref["file_sha"])
    score._contract(quote)
    post = score.aware(quote["scheduled_post_at"])
    quoted = score.aware(quote["official_at"])
    observed = score.aware(quote["observed_at"])
    computation = score.aware(receipt["computed_at"])
    market = receipt["prediction_audit"]["sk_blend"]
    market_quote = market["market_adjustment_by_race"][race]
    require(
        ref["status"] == "CAPTURED"
        and ref["path"] == str(quote_path)
        and ref["quote_sha"] == quote["quote_sha"]
        and quote["source"] == "jra_official"
        and quote["kind"] == "win_place_odds"
        and quote["nominal_offset_minutes"] == 90
        and quote["race_id"] == race
        and quote["race_date"] == day
        and quote["win_odds_receipt_sha"] == market_quote["quote_receipt_sha"]
        and quote["win_odds_receipt_sha"] in receipt["official_receipt_shas"]
        and score.aware(market_quote["official_quote_at"]) == quoted
        and score.aware(receipt["projection_audit"]["post_times"][race]) == post
        and market["weights"] == {"win112": 1 - 0.648, "winSK": 0.648}
        and market["win_calibration_by_race"][race]["exponent"]
        == experiment.base.CALIBRATION
        and quoted <= observed <= score.aware(ref["available_at"]) <= computation
        and score.aware(reg["frozen_at"]) <= quoted
        and computation <= score.aware(mark["committed_at"]) <= now
        and now < post - dt.timedelta(hours=1),
        "BODY217_EARLY_QUOTE_OR_TIME_DIFFERS",
    )
    entry_meta = config["entry_receipts"][day]
    entry = score.read(entry_meta["path"], expected=entry_meta["file_sha"])
    require(
        score.identity_sha(entry)
        == entry_meta["semantic_sha"]
        == receipt["entry_receipt_sha"]
        and entry["day"] == day,
        "BODY217_ENTRY_CONTEXT_CHANGED",
    )
    raw_sha = entry["raw_sha256"]["KYI"]
    coord = pd.DataFrame(entry["native_rows"])[KEYS + ["track_type", "distance"]]
    body = pd.read_sql_query(
        """
        SELECT r.race_id, r.horse_id, r.horse_number, r.body_type
        FROM rows_KYI r WHERE r.day=? AND r.race_id=? AND r.member_sha=?
        AND EXISTS (
            SELECT 1 FROM sources s WHERE s.kind='KYI' AND s.day=r.day
            AND s.member_sha=r.member_sha AND s.variant='morning' AND s.available_at<=?
        )
    """,
        db,
        params=(day, race, raw_sha, candidates.stamp(observed)),
    )
    prices = pd.DataFrame(
        [
            {
                **{k: row[k] for k in ("horse_id", "horse_number")},
                "quote_odds": row["values"]["win_odds"],
            }
            for row in quote["rows"]
            if row["values"]["entry_status"] == "started"
        ]
    )
    frame = pd.DataFrame(receipt["predictions"])[KEYS + ["odds", "p_raw"]].rename(
        columns={"p_raw": "current"}
    )
    field = pd.DataFrame(receipt["field"])[KEYS + ["odds_used"]]
    frame = (
        frame.merge(field, on=KEYS, validate="one_to_one")
        .merge(prices, on=KEYS[1:], validate="one_to_one")
        .merge(coord, on=KEYS, validate="one_to_one")
        .merge(body, on=KEYS, validate="one_to_one")
        .sort_values("horse_number")
        .reset_index(drop=True)
    )
    require(
        len(frame)
        == len(prices)
        == len(field)
        == len(receipt["predictions"])
        == mark["written"]
        and frame.race_id.eq(race).all()
        and frame.odds.ge(1).all()
        and frame.odds.eq(frame.quote_odds).all()
        and frame.odds.eq(frame.odds_used).all(),
        "BODY217_FULL_FIELD_OR_PRICE_CHANGED",
    )
    frame["hoof_code"] = (
        None  # 216's body design consumes only the positional codes and distance.
    )
    frame["body"] = apply_body(frame, model)
    recorded = dt.datetime.now(dt.UTC)
    require(recorded < post - dt.timedelta(hours=1), "BODY217_EARLY_WINDOW_ELAPSED")
    C.write(
        dest,
        C.seal(
            {
                "registration_sha": reg["registration_sha"],
                "race_id": race,
                "race_date": day,
                "recorded_at": recorded.isoformat(),
                "scheduled_post_at": post.isoformat(),
                "baseline_receipt": experiment.base.ref(path),
                "quote": experiment.base.ref(quote_path),
                "kyi_member_sha": raw_sha,
                "paired": frame[KEYS + ["odds", "current", "body"]].to_dict("records"),
            },
            "pair_sha",
        ),
        immutable=True,
    )


def compare_new(data, gate):
    days = data.groupby("race_id").race_date.first()
    size = data.groupby("race_id").size()
    require(
        not data.duplicated(KEYS).any()
        and data.odds.ge(1).all()
        and size.ge(2).all()
        and data.won.groupby(data.race_id).sum().eq(1).all(),
        "BODY217_SCORE_FIELD_INVALID",
    )
    p, losses = {}, {}
    won = data.won.to_numpy(float)
    for arm in ("current", "body"):
        raw = data[arm].to_numpy(float)
        require(((raw > 0) & (raw <= 1)).all(), "BODY217_SCORE_PROBABILITY_INVALID")
        total = data.groupby("race_id")[arm].transform("sum").to_numpy(float)
        values = raw.clip(1e-15, 1 - 1e-15)
        idx = won.astype(bool)
        losses[arm] = pd.Series(
            -np.log((raw[idx] / total[idx]).clip(1e-15, 1 - 1e-15)),
            index=data.loc[idx, "race_id"],
        )
        p[arm] = {
            "winner_nll": float(losses[arm].mean()),
            "logloss": float(
                (-(won * np.log(values) + (1 - won) * np.log1p(-values))).mean()
            ),
            "brier": float(((raw - won) ** 2).mean()),
            "ece": float(ece_equal_mass(raw, won, bins=10)["ece"]),
            "n_races": int(len(size)),
            "n_days": int(days.nunique()),
            "n_horses": len(data),
        }
    sufficient = (
        len(size) >= gate["minimum_races"] and days.nunique() >= gate["minimum_days"]
    )
    raw_quality = score.raw_gate(p["body"], p["current"])["pass"]
    delta_nll = p["body"]["winner_nll"] - p["current"]["winner_nll"]
    low = high = None
    if sufficient:
        grouped = (
            (losses["body"] - losses["current"])
            .groupby(days)
            .agg(["sum", "size"])
            .sort_index()
        )
        interval = race_block_ratio_bootstrap_ci_v1(
            grouped["sum"].to_numpy(),
            grouped["size"].to_numpy(),
            list(grouped.index),
            b=gate["bootstrap_replicates"],
            seed=gate["bootstrap_seed"],
            alpha=1 - gate["confidence"],
        ).row(0)
        low, high = float(interval.ci_low), float(interval.ci_high)
    return {
        "candidate": p["body"],
        "control": p["current"],
        "delta_nll": delta_nll,
        "ci_low": low,
        "ci_high": high,
        "sufficient_population": bool(sufficient),
        "raw_quality_pass": bool(raw_quality),
        "improvement_supported": bool(
            sufficient and high < -gate["numerical_zero_tolerance"] and raw_quality
        ),
    }


def evaluate(reg, now):
    events, awaiting = [], 0
    for path in sorted((BASE / "pairs").glob("*/*.json")):
        pair = score.read(path, "pair_sha")
        require(
            pair["registration_sha"] == reg["registration_sha"],
            "BODY217_PAIR_REGISTRATION_DIFFERS",
        )
        day, race = pair["race_date"], pair["race_id"]
        settlement = None
        for marker in sorted(
            (SERVICE / day / "automatic184").glob(
                f"results-{race}-*/settlement-receipt.committed.json"
            )
        ):
            try:
                settlement = score._settlement(
                    day,
                    race,
                    marker.parent,
                    marker.with_name("settlement-source.json"),
                    marker,
                    now,
                    {},
                )
                if settlement["post"] <= score.aware(pair["recorded_at"]):
                    settlement = None
                    continue
            except (ValueError, OSError, TypeError, KeyError):
                continue
            break
        if settlement is None:
            awaiting += 1
            continue
        labels = pd.DataFrame(settlement["labels"])
        labels = labels.loc[
            labels.result_status.isin(["finished", "stopped", "disqualified"])
        ].copy()
        f = pd.DataFrame(pair["paired"]).merge(
            labels, on=KEYS[1:], validate="one_to_one"
        )
        if len(f) != len(pair["paired"]) or len(f) != len(labels):
            continue
        f["race_date"] = day
        f["field_size"] = len(f)
        f["won"] = f.finish_order.eq(1) & f.result_status.eq("finished")
        if f.won.sum() == 1:
            events.append(f)
    result = {
        "paired_races": len(list((BASE / "pairs").glob("*/*.json"))),
        "official_scored_races": len(events),
        "awaiting_results": awaiting,
    }
    if events:
        data = pd.concat(events, ignore_index=True)
        result["comparison"] = compare_new(data, reg["comparison_gate"])
        result["by_day"] = {
            day: compare_new(rows, reg["comparison_gate"])
            for day, rows in data.groupby("race_date")
        }
    return result


def tick():
    if not REG.exists():
        return
    reg = score.read(REG, "registration_sha")
    require(
        experiment.base.verify(reg["code"]) == Path(__file__).resolve(),
        "BODY217_CODE_CHANGED",
    )
    model = experiment.base.read(experiment.base.verify(reg["candidate_model"]))
    require(
        experiment.base.verify(reg["candidate_registration"]) == experiment.REG,
        "BODY217_CANDIDATE_REGISTRATION_DIFFERS",
    )
    experiment.registration()
    now = dt.datetime.now(dt.UTC)
    day = now.astimezone(candidates.JST).date().isoformat()
    refused = {}
    if day >= reg["first_day"]:
        with closing(candidates.connect(candidates.BASE)) as db:
            for path in sorted(
                (SERVICE / day / "automatic184").glob(
                    "prediction-*-90/compute-receipt.json"
                )
            ):
                marker = path.with_name("compute-receipt.committed.json")
                if not marker.exists():
                    continue
                receipt = score.read(path, "receipt_sha")
                if receipt["model_version"] != live204.MODEL_VERSION:
                    continue
                try:
                    capture(path, receipt, reg, model, db, now)
                except (ValueError, OSError, TypeError, KeyError) as exc:
                    reason = str(exc)
                    refused[receipt["race_id"]] = (
                        reason if reason.startswith("BODY217_") else type(exc).__name__
                    )
    C.write(
        BASE / "latest.json",
        {
            "updated_at": now.isoformat(),
            "registration_sha": reg["registration_sha"],
            "first_day": reg["first_day"],
            "refused": refused,
            **evaluate(reg, now),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"register": register, "tick": tick}
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()

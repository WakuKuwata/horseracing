"""Fixed 151 and quote scoring for the registered heterogeneous all-seed U mixture."""
# ruff: noqa: E402 -- thread limits and package paths must precede numerical imports.
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _package in ("eval", "training", "features", "db", "probability", "serving"):
    sys.path.insert(0, str(ROOT / _package / "src"))
from horseracing_eval.bootstrap import race_day_cluster_bootstrap_ci_v1  # noqa: E402
from horseracing_eval.metrics import ece_equal_mass  # noqa: E402

KEYS = ["race_id", "horse_id"]
ARMS = ("control", "candidate")
HEADS = ("win", "top2", "top3")
SOURCE151 = ROOT / "artifacts/151-roi-prediction-ablation/comparison"
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
QUOTES = ROOT / "artifacts/pl-top3-judged-replay-20261102/judged.parquet"
PLAN = ROOT / "docs/plan/heterogeneous-mixture-20261105.md"
LINEAGE = ROOT / "artifacts/first3f-mixture-increment-20261103/lineage-source"
HISTORICAL_SOURCE = "scripts/roi_explore/direct_return_model.py"
HISTORICAL_SHA = "caf883581ab5429172a5af5056969b4c614efb9f24ab230fd3335de23f9cb676"
CURRENT_UNUSED_SHA = "5221d6814d13921c7a9a17011a7d93528f3b3184d7db3ccf4fda1a2514cac08e"
CONFIG = {
    "accuracy_primary_years": list(range(2021, 2027)), "regimes": ["preweight", "full"],
    "accuracy_bootstrap": {"b": 4000, "seed": 20261105, "alpha": .0125},
    "roi_bootstrap": {"b": 4000, "seed": 20261105, "alpha": .0125,
                      "draws": "multinomial counts on all common eligible days",
                      "zero_investment": "any undefined replicate makes ROI CI null; profit uses all"},
    "roi_primary": "downstream151/preweight/ev1_flat100cap10",
    "quote151": "same131 fullfields, O_J q and unweighted mev15 raw mean clipped, frozen2026 coefficient",
    "downstream_thresholds": [1., 1.2], "direct_threshold": 1.2,
    "roi_settlement": "closing odds proxy except quote official payout per 100 yen",
    "new_booster_fits_by_scoring": 0, "new_calibrator_fits_by_scoring": 0, "candidate": "136_U_registered_allocation_all_seeds", "can_adopt": False, "eligible_for_verdict": False,
}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        handle.write("\n")


def save_frame(path, frame):
    with Path(path).open("xb") as handle:
        frame.to_parquet(handle, index=False)


def persist_ledger(path, ledger):
    paths = [path]
    save_frame(path, ledger)
    accounts = [f"{a}_{k}_yen" for a in ARMS for k in ("stake", "return")]
    for unit, keys in (("races", ["race_date", "race_id"]), ("days", ["race_date"])):
        account_path = path.with_name(path.stem + f"-{unit}.parquet")
        save_frame(account_path, ledger.groupby(keys, sort=True, dropna=False)[accounts].sum().reset_index())
        paths.append(account_path)
    return paths


def source_paths():
    import horseracing_eval.bootstrap as boot
    import horseracing_eval.metrics as metrics
    return [Path(__file__), Path(boot.__file__), Path(metrics.__file__), PLAN,
            ROOT / "scripts/tests/test_heterogeneous_mixture_score_20261105.py"]


def input_paths():
    return [ROWS, QUOTES, SOURCE151 / "predictions.parquet", SOURCE151 / "summary.json",
            SOURCE151.parent / "protocol.json", SOURCE151.parent / "protocol.sha256",
            ROOT / "specs/151-roi-prediction-ablation/evidence/independent_audit.json",
            ROOT / "artifacts/pl-top3-judged-replay-20261102/prepare-protocol.json",
            ROOT / "artifacts/pl-top3-judged-replay-20261102/parity.json"]


def provenance_paths():
    """Verify and retain original price/settlement and stack input closures."""
    expected151 = read(SOURCE151 / "summary.json")["protocol_sha256"]
    if sha(SOURCE151.parent / "protocol.json") != expected151:
        raise ValueError("151 protocol no longer matches its reviewed result")
    if read(QUOTES.parent / "parity.json")["judged_sha256"] != sha(QUOTES):
        raise ValueError("Judged quote parquet no longer matches its receipt")
    if read(QUOTES.parent / "independent-audit.json")["status"] != "pass":
        raise ValueError("Original quote replay has not passed its independent audit")
    paths = [QUOTES.parent / "independent-audit.json", QUOTES.parent / "output-sha256.json"]
    for protocol in (QUOTES.parent / "prepare-protocol.json", SOURCE151.parent / "protocol.json"):
        original = read(protocol)
        for name, expected in original["inputs_and_source_sha256"].items():
            path = (ROOT / name).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError(f"Original provenance path escapes root: {name}")
            if sha(path) != expected:
                if (name != HISTORICAL_SOURCE or expected != HISTORICAL_SHA
                        or sha(path) != CURRENT_UNUSED_SHA or sha(LINEAGE / "direct_return_model.py") != expected):
                    raise ValueError(f"Original price/stack provenance changed: {name}")
                receipt = read(LINEAGE / "receipt.json")
                if (receipt["status"] != "RECOVERED_EXACT_ORIGINAL_SOURCE"
                        or receipt["expected_original_sha256"] != expected
                        or receipt["current_sha256"] != sha(path) or receipt["executed_or_imported"]):
                    raise ValueError("Historical source recovery receipt differs")
                paths.extend([LINEAGE / "direct_return_model.py", LINEAGE / "receipt.json",
                              LINEAGE.parent / "lineage-precheck.json"])
            paths.append(path)
    return paths


def validate_mixture(frame):
    if frame.empty or frame.duplicated(KEYS).any():
        raise ValueError("Empty or duplicate mixture field")
    for arm in ARMS:
        p = frame[[f"{arm}_p_{h}" for h in HEADS]].to_numpy(float)
        if (not np.isfinite(p).all() or (p < 0).any() or (p > 1 + 1e-10).any()
                or (p[:, 0] <= 0).any() or (np.diff(p, axis=1) < -1e-10).any()):
            raise ValueError("Invalid mixture probability domain/order")
        sums = pd.DataFrame(p).groupby(frame.race_id.to_numpy(), sort=False).sum().to_numpy()
        if not np.allclose(sums, [1., 2., 3.], atol=1e-8, rtol=0):
            raise ValueError("Mixture fields must have sums 1/2/3")
    if not frame.race_date.between("2020-01-01", "2026-08-23").all():
        raise ValueError("Mixture date outside frozen evaluation")
    for flag in ("eligible", "complete_results"):
        if frame.groupby("race_id")[flag].nunique().gt(1).any():
            raise ValueError("Scoring flags vary within race")


def quality(frame, arm):
    complete = frame.loc[frame.complete_results]
    eligible = frame.loc[frame.eligible & frame.y_win.eq(1)]
    if eligible.groupby("race_id").size().ne(1).any():
        raise ValueError("Eligible race is not single-winner")
    result = {"n_valid_races": int(frame.race_id.nunique()), "n_started_rows": len(frame),
              "n_complete_races": int(complete.race_id.nunique()), "n_complete_rows": len(complete),
              "n_eligible_races": len(eligible), "n_eligible_days": int(eligible.race_date.nunique()),
              "winner_nll": float(-np.log(eligible[f"{arm}_p_win"]).mean()), "heads": {}}
    for head in HEADS:
        p, y = complete[f"{arm}_p_{head}"].to_numpy(float), complete[f"y_{head}"].to_numpy(float)
        c = np.clip(p, 1e-15, 1 - 1e-15)
        result["heads"][head] = {"logloss": float(-(y * np.log(c) + (1-y) * np.log1p(-c)).mean()),
                                 "brier": float(np.square(p-y).mean()),
                                 "ece": float(ece_equal_mass(p, y, bins=10)["ece"])}
    return result


def accuracy_pair(frame):
    arms = {arm: quality(frame, arm) for arm in ARMS}
    eligible = frame.loc[frame.eligible & frame.y_win.eq(1)].copy()
    eligible["loss_diff"] = np.log(eligible.control_p_win) - np.log(eligible.candidate_p_win)
    days = {str(day): values.loss_diff.tolist() for day, values in eligible.groupby("race_date", sort=True)}
    ci = asdict(race_day_cluster_bootstrap_ci_v1(days, **CONFIG["accuracy_bootstrap"]))
    differences = {"winner_nll": arms["candidate"]["winner_nll"] - arms["control"]["winner_nll"],
                   "top2_logloss": arms["candidate"]["heads"]["top2"]["logloss"] - arms["control"]["heads"]["top2"]["logloss"],
                   "top3_logloss": arms["candidate"]["heads"]["top3"]["logloss"] - arms["control"]["heads"]["top3"]["logloss"],
                   "win_ece": arms["candidate"]["heads"]["win"]["ece"] - arms["control"]["heads"]["win"]["ece"]}
    return {"arms": arms, "differences": differences, "nll_bootstrap": ci}


def amounts(frame, probabilities, threshold, policy):
    """Outcome-free selection; returned array keeps the full common field."""
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(frame),) or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Invalid purchase probabilities")
    odds = frame.odds.to_numpy(float)
    if not np.isfinite(odds).all() or (odds <= 0).any():
        raise ValueError("Invalid common decision odds")
    if policy not in ("flat100", "flat100cap10", "budget1000"):
        raise ValueError("Unknown fixed policy")
    choices = frame[["race_id", "horse_number", "horse_id"]].reset_index(drop=True).copy()
    choices["ev"] = p * odds
    choices = choices.loc[choices.ev.gt(threshold)].sort_values(
        ["race_id", "ev", "horse_number", "horse_id"], ascending=[True, False, True, True], kind="stable")
    if policy != "flat100":
        choices = choices.groupby("race_id", sort=False).head(10)
    values = np.zeros(len(frame), dtype=np.int64)
    if policy == "budget1000":
        values[choices.index] = 100 * (10 // choices.groupby("race_id").race_id.transform("size")).to_numpy(int)
    else:
        values[choices.index] = 100
    return values


def arm_point(frame, stakes, returned):
    ledger = frame[["race_id", "race_date"]].copy()
    if "post_time" in frame:
        ledger["post_time"] = frame.post_time
    ledger["stake"], ledger["returned"] = stakes, returned
    order = ["race_date", "race_id"] if "post_time" not in frame else ["post_time", "race_id"]
    race = ledger.groupby(order, dropna=False, sort=True)[["stake", "returned"]].sum()
    cum = np.r_[0., (race.returned-race.stake).cumsum().to_numpy()]
    stake, ret = int(stakes.sum()), int(np.rint(returned.sum()))
    return {"n_bets": int((stakes > 0).sum()), "n_hits": int(((stakes > 0) & (returned > 0)).sum()),
            "stake_yen": stake, "return_yen": ret, "profit_yen": ret-stake,
            "roi": ret/stake if stake else None,
            "max_drawdown_yen": int(np.rint((np.maximum.accumulate(cum)-cum).max())),
            "profit_with_top5_returns_zero_yen": ret-stake-int(np.rint(np.sort(returned)[-5:].sum())),
            "winner_nll": float(-np.log(frame.loc[frame.eligible & frame.y_win.eq(1), "_probability"]).mean())}


def roi_pair(frame, probabilities, threshold, policy, *, bootstrap=True):
    """Select before joining settlement; paired days include all no-bet races."""
    frame = frame.reset_index(drop=True)
    stakes = {arm: amounts(frame, probabilities[arm], threshold, policy) for arm in ARMS}
    # No outcome or payout enters amounts(). Only after selection is fixed do we settle.
    payout = frame.payout_yen.to_numpy(float)
    if not np.isfinite(payout).all() or (payout < 0).any():
        raise ValueError("Incomplete settlement")
    returns = {arm: stakes[arm] / 100 * payout for arm in ARMS}
    points = {}
    ledger = frame.copy()
    for arm in ARMS:
        tmp = frame.assign(_probability=probabilities[arm])
        points[arm] = arm_point(tmp, stakes[arm], returns[arm])
        ledger[f"{arm}_roi_p"] = probabilities[arm]
        ledger[f"{arm}_ev"] = np.asarray(probabilities[arm]) * frame.odds.to_numpy(float)
        ledger[f"{arm}_stake_yen"] = stakes[arm]
        ledger[f"{arm}_return_yen"] = returns[arm]
    difference = {"roi": points["candidate"]["roi"]-points["control"]["roi"]
                  if all(points[a]["roi"] is not None for a in ARMS) else None,
                  "profit_yen": points["candidate"]["profit_yen"]-points["control"]["profit_yen"],
                  "roi_ci9875": None, "profit_per_common_race_ci9875": None,
                  "undefined_roi_replicates": None}
    days = sorted(frame.race_date.unique())
    if bootstrap and len(days) >= 2:
        count = np.random.default_rng(CONFIG["roi_bootstrap"]["seed"]).multinomial(len(days), np.full(len(days), 1/len(days)), size=4000)
        races = frame.groupby("race_date").race_id.nunique().reindex(days).to_numpy()
        roi_reps, profit_reps = {}, {}
        for arm in ARMS:
            table = pd.DataFrame({"day": frame.race_date, "stake": stakes[arm], "returned": returns[arm]})
            d = table.groupby("day")[["stake", "returned"]].sum().reindex(days, fill_value=0)
            den, num = count @ d.stake.to_numpy(), count @ d.returned.to_numpy()
            roi_reps[arm] = np.divide(num, den, out=np.full(4000, np.nan), where=den > 0)
            profit_reps[arm] = (num-den)/(count @ races)
        delta = roi_reps["candidate"]-roi_reps["control"]
        finite = np.isfinite(delta)
        difference["undefined_roi_replicates"] = int((~finite).sum())
        if finite.all():
            difference["roi_ci9875"] = np.quantile(delta, [.00625, .99375]).tolist()
        difference["profit_per_common_race_ci9875"] = np.quantile(
            profit_reps["candidate"]-profit_reps["control"], [.00625, .99375]).tolist()
    turnover = {}
    for name, mask in (("added", (stakes["candidate"] > 0) & (stakes["control"] == 0)),
                       ("removed", (stakes["candidate"] == 0) & (stakes["control"] > 0)),
                       ("common", (stakes["candidate"] > 0) & (stakes["control"] > 0))):
        turnover[name] = {"n_bets": int(mask.sum()), "n_hits": int((mask & (payout > 0)).sum())}
    by_year = {}
    for year in sorted(pd.to_datetime(frame.race_date).dt.year.unique()):
        mask = pd.to_datetime(frame.race_date).dt.year.eq(year).to_numpy()
        by_year[str(year)] = {arm: arm_point(frame.loc[mask].assign(_probability=np.asarray(probabilities[arm])[mask]),
                                           stakes[arm][mask], returns[arm][mask]) for arm in ARMS}
    return {"n_races": int(frame.race_id.nunique()), "n_rows": len(frame), "n_days": len(days),
            "from": str(frame.race_date.min()), "through": str(frame.race_date.max()),
            "threshold": threshold, "policy": policy, "arms": points, "candidate_minus_control": difference,
            "turnover": turnover, "by_year": by_year}, ledger


def complete_join(mixture, prices, *, kind):
    """Filter whole races before joining; never shrink a field by inner row join."""
    prices = prices.copy()
    prices["race_date"] = pd.to_datetime(prices.race_date).dt.strftime("%Y-%m-%d")
    if prices.duplicated(KEYS).any():
        raise ValueError("Ambiguous price identity")
    index = {rid: group for rid, group in mixture.groupby("race_id", sort=False)}
    accepted, excluded = [], []
    for rid, p in prices.groupby("race_id", sort=False):
        m = index.get(rid)
        reason = None
        if m is None:
            reason = "outside_frozen_prediction_races"
        elif not m.complete_results.all():
            reason = "incomplete_results"
        elif len(m) != len(p) or set(m.horse_id) != set(p.horse_id):
            reason = "started_field_mismatch"
        else:
            p = p.set_index("horse_id").loc[m.horse_id]
            if not np.array_equal(p.horse_number.to_numpy(), m.horse_number.to_numpy()):
                reason = "horse_number_mismatch"
            elif not np.array_equal(p.race_date.to_numpy(), m.race_date.to_numpy()):
                reason = "race_date_mismatch"
            elif not np.isfinite(p.odds.to_numpy(float)).all() or p.odds.le(0).any():
                reason = "invalid_full_field_price"
            elif kind != "quote" and (not m.eligible.all() or not np.array_equal(p.won.to_numpy(int), m.y_win.to_numpy(int))):
                reason = "winner_or_eligibility_mismatch"
            elif kind == "closing" and (not p.race_ok.all() or p.dead_heat.any() or p.horse_number.duplicated().any()):
                reason = "invalid_closing_market_field"
            elif kind == "quote" and (not np.isfinite(p.payout_yen.to_numpy(float)).all() or p.payout_yen.lt(0).any()):
                reason = "incomplete_official_settlement"
            elif kind == "quote" and not np.array_equal(p.payout_yen.gt(0).to_numpy(int), m.y_win.to_numpy(int)):
                reason = "official_winner_disagrees_with_frozen_results"
        if reason:
            excluded.append({"race_id": str(rid), "reason": reason})
        else:
            accepted.append(rid)
    left = mixture.loc[mixture.race_id.isin(accepted)].copy()
    right = prices.loc[prices.race_id.isin(accepted)].copy()
    overlap = set(left.columns) & set(right.columns) - set(KEYS)
    right = right.drop(columns=list(overlap))
    joined = left.merge(right, on=KEYS, how="left", validate="one_to_one", sort=False)
    if len(joined) != len(left):
        raise ValueError("Whole-field join changed size")
    return joined.reset_index(drop=True), excluded


def transferred_stack(frame, coefficients, regime):
    if regime not in CONFIG["regimes"]:
        raise ValueError("Explicit preweight/full regime required for fixed151 transfer")
    name = "plus_prediction" if regime == "preweight" else "plus_prediction_full"
    feature = "p_pred_preweight" if regime == "preweight" else "p_pred_full"
    probs = {a: np.empty(len(frame)) for a in ARMS}
    for year, positions in frame.groupby("year", sort=True).indices.items():
        record = coefficients[str(year)][name]
        if record["fit_through"] >= f"{year}-01-01" or not record["converged"]:
            raise ValueError("Downstream coefficient has future or failed fit")
        beta = np.array([record["coefficients"][k] for k in ("q", "p_mev", feature)])
        sub = frame.iloc[positions]
        for arm in ARMS:
            x = np.column_stack([sub.q.to_numpy(float), sub.p_mev.to_numpy(float), sub[f"{arm}_p_win"].to_numpy(float)])
            if not np.isfinite(x).all() or (x <= 0).any():
                raise ValueError("Invalid fixed stack inputs")
            scores = np.log(x) @ beta
            local = np.empty(len(sub))
            for group in sub.groupby("race_id", sort=False).indices.values():
                e = np.exp(scores[group]-scores[group].max())
                local[group] = e/e.sum()
            probs[arm][positions] = local
    return probs


def score(out):
    out = Path(out).resolve()
    import protocol as infer
    frozen = infer.verify(out)
    if frozen["config"]["scoring"] != CONFIG:
        raise ValueError("Frozen scoring config differs")
    result = {"config": CONFIG, "accuracy": {}, "roi": {"downstream151": {}, "direct_closing": {}, "quote": {}, "quote151": {}},
              "cohort_exclusions": {}, "baseline151_parity": {}}
    mixture_receipt = read(out / "mixture-complete.json")
    if mixture_receipt["status"] != "PASS" or mixture_receipt["protocol_sha256"] != sha(out / "protocol.json"):
        raise ValueError("Mixture completion identity differs")
    for name, digest in mixture_receipt["hashes"].items():
        if sha(out / name) != digest:
            raise ValueError("Mixture output changed before scoring")
    outputs = []
    p151 = pd.read_parquet(SOURCE151 / "predictions.parquet")
    previous = read(SOURCE151 / "summary.json")
    if sha(SOURCE151.parent / "protocol.json") != (SOURCE151.parent / "protocol.sha256").read_text().strip():
        raise ValueError("Original151 freeze sidecar differs")
    closing = pd.read_parquet(ROWS, columns=[*KEYS, "race_date", "horse_number", "odds", "won", "race_ok", "dead_heat"])
    closing = closing.loc[pd.to_datetime(closing.race_date).between("2021-01-01", "2026-06-26")].copy()
    quotes = pd.read_parquet(QUOTES, columns=[*KEYS, "race_date", "horse_number", "O_J", "payout_yen", "post_time", "source", "hours"])
    quotes = quotes.rename(columns={"O_J": "odds"})
    import quote151
    quote_model = None
    for regime in CONFIG["regimes"]:
        mpath = out / f"mixture-{regime}.parquet"
        mixture = pd.read_parquet(mpath)
        mixture["race_date"] = pd.to_datetime(mixture.race_date).dt.strftime("%Y-%m-%d")
        validate_mixture(mixture)
        result["accuracy"][regime] = {
            "primary": accuracy_pair(mixture.loc[mixture.race_date.ge("2021-01-01")]),
            "all": accuracy_pair(mixture),
            "by_year": {str(y): accuracy_pair(g) for y, g in mixture.groupby(pd.to_datetime(mixture.race_date).dt.year)}}
        outputs.append(mpath)
        downstream, excluded = complete_join(mixture, p151, kind="151")
        if excluded or len(downstream) != 205786 or downstream.race_id.nunique() != 14893:
            raise ValueError(f"151 fixed cohort changed: {excluded[:3]}")
        original = "plus_prediction" if regime == "preweight" else "plus_prediction_full"
        ability = "p_pred_preweight" if regime == "preweight" else "p_pred_full"
        ability_diff = float(np.max(np.abs(downstream.control_p_win-downstream[ability])))
        if ability_diff > 1e-12:
            raise ValueError("151 original ability probability parity failed")
        probs = transferred_stack(downstream, previous["coefficients"], regime)
        stack_diff = float(np.max(np.abs(probs["control"]-downstream[original].to_numpy(float))))
        if stack_diff > 1e-12:
            raise ValueError("151 original stacked probability parity failed")
        downstream["payout_yen"] = np.rint(downstream.odds * downstream.won * 100)
        result["baseline151_parity"][regime] = {"ability_maximum_difference": ability_diff, "stack_maximum_difference": stack_diff}
        result["roi"]["downstream151"][regime] = {}
        for threshold, tag in ((1., "ev1"), (1.2, "ev1_2")):
            record, ledger = roi_pair(downstream, probs, threshold, "flat100cap10")
            old = previous["arms"][f"{original}_{tag}"]["policy"]
            for key, oldkey in (("n_bets", "n_bets"), ("n_hits", "n_hits"), ("stake_yen", "stake_yen"),
                                ("return_yen", "payout_yen"), ("profit_yen", "profit_yen"),
                                ("max_drawdown_yen", "max_drawdown_yen"),
                                ("profit_with_top5_returns_zero_yen", "profit_without_top5_payouts_yen")):
                if record["arms"]["control"][key] != old[oldkey]:
                    raise ValueError(f"151 fixed policy parity failed: {regime}/{tag}/{key}")
            result["roi"]["downstream151"][regime][f"{tag}_flat100cap10"] = record
            path = out / f"ledger-downstream151-{regime}-{tag}.parquet"
            outputs.extend(persist_ledger(path, ledger))
        direct, excluded = complete_join(mixture, closing, kind="closing")
        direct["payout_yen"] = np.rint(direct.odds * direct.won * 100)
        result["cohort_exclusions"][f"direct_closing/{regime}"] = excluded
        quote, excluded = complete_join(mixture, quotes, kind="quote")
        result["cohort_exclusions"][f"quote/{regime}"] = excluded
        for label, data in (("direct_closing", direct), ("quote", quote)):
            result["roi"][label][regime] = {}
            if data.empty:
                result["roi"][label][regime]["status"] = "NO_COVERAGE"
                continue
            probabilities = {arm: data[f"{arm}_p_win"].to_numpy(float) for arm in ARMS}
            for policy in ("budget1000", "flat100"):
                record, ledger = roi_pair(data, probabilities, 1.2, policy)
                result["roi"][label][regime][policy] = record
                path = out / f"ledger-{label}-{regime}-{policy}.parquet"
                outputs.extend(persist_ledger(path, ledger))
        if quote_model is None:
            quote_model, quote_audit = quote151.predict_quote_rows(set(quote.race_id))
            save_frame(out / "quote151-input.parquet", quote_model)
            write(out / "quote151-parity.json", quote_audit)
            outputs += [out / "quote151-input.parquet", out / "quote151-parity.json"]
        q151 = quote.merge(quote_model[KEYS+["q", "p_mev"]], on=KEYS, validate="one_to_one", sort=False)
        if len(q151) != 1761 or q151.race_id.nunique() != 131:
            raise ValueError("Quote151 field population differs")
        q151["year"] = pd.to_datetime(q151.race_date).dt.year
        probabilities = transferred_stack(q151, previous["coefficients"], regime)
        result["roi"]["quote151"][regime] = {}
        for threshold, tag in ((1., "ev1"), (1.2, "ev1_2")):
            record, ledger = roi_pair(q151, probabilities, threshold, "flat100cap10")
            result["roi"]["quote151"][regime][f"{tag}_flat100cap10"] = record
            path = out / f"ledger-quote151-{regime}-{tag}.parquet"
            outputs.extend(persist_ledger(path, ledger))
        print(f"scored {regime}: full mixture, fixed151, closing and quote diagnostics", flush=True)
    main = result["accuracy"]["preweight"]["primary"]
    diff = main["differences"]
    # Canonical bootstrap returns its interval under ci_low/ci_high (see eval bootstrap contract).
    ci = main["nll_bootstrap"]
    quality_pass = diff["top2_logloss"] <= .0005 and diff["top3_logloss"] <= .0005 and diff["win_ece"] <= .001
    roi = result["roi"]["downstream151"]["preweight"]["ev1_flat100cap10"]["candidate_minus_control"]
    quoted = result["roi"]["quote"]["preweight"]["flat100"]
    continuation = {
        "nll_negative": diff["winner_nll"] < 0,
        "accuracy_quality_guards": quality_pass,
        "primary_151_roi_positive": roi["roi"] is not None and roi["roi"] > 0,
        "primary_151_profit_positive": roi["profit_yen"] > 0,
        "quote_direct_profit_nonnegative": quoted["candidate_minus_control"]["profit_yen"] >= 0,
        "quote_direct_nonzero_bets": quoted["arms"]["candidate"]["n_bets"] > 0,
        "fixed_mixture_integrity": all(v["baseline_parity"] and v["original_components_preserved"] for v in mixture_receipt["parity"].values()),
    }
    result["decision"] = {
        "accuracy_quality_guards_pass": quality_pass,
        "accuracy_increment_supported": diff["winner_nll"] < 0 and ci["ci_high"] < 0 and quality_pass,
        "historical_roi_point_improvement": roi["roi"] is not None and roi["roi"] > 0 and roi["profit_yen"] > 0,
        "historical_roi_increment_supported": roi["roi_ci9875"] is not None and roi["roi_ci9875"][0] > 0
            and roi["profit_per_common_race_ci9875"][0] > 0,
        "continuation_conditions": continuation,
        "continuation_points_pass": all(continuation.values()),
        "can_adopt": False, "eligible_for_verdict": False,
        "scope": "reused annual OOS development data; canonical136 U with fixed allocation .75F+.125meanA+.125meanB; annual predictions-only caches, native bodies unavailable; historical ROI proxy; independent audit required"}
    infer.verify(out)
    for name, digest in mixture_receipt["hashes"].items():
        if sha(out / name) != digest:
            raise ValueError("Mixture output changed during scoring")
    result["input_output_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in [out / "protocol.json", out / "mixture-complete.json", *outputs]}
    write(out / "score-report.json", result)
    write(out / "score-output-sha256.json", {p.name: sha(p) for p in [*outputs, out / "score-report.json"]})
    print(json.dumps(result["decision"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    score(parser.parse_args().out)

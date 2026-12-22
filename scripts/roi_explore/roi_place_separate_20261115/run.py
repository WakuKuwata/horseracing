"""Independent cumulative binary heads; frozen winner artifacts never updated."""
# Thread limits must precede numerical imports.
# ruff: noqa: E402
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/roi-place-separate-20261115"
AUX_SOURCE = HERE.parent / "roi_aux_labels_20261115/run.py"
_spec = importlib.util.spec_from_file_location("separate_heads_aux_helpers", AUX_SOURCE)
aux = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = aux
_spec.loader.exec_module(aux)
base, sha, write = aux.base, aux.sha, aux.write
ROWS, INCUMBENT = aux.ROWS, aux.INCUMBENT
PLAN = ROOT / "docs/plan/roi-place-separate-20261115.md"
FACT_DIR = ROOT / "artifacts/highhit-pdf-qualified-labels-20261108/coordinator-private/retry01"
PDF_FACTS = FACT_DIR / "qualified-started.parquet"
LEGACY_FACTS = ROOT / "artifacts/highhit-win-place-20261107/place_official.parquet"
QUOTES = ROOT / "artifacts/odds-change-check-v1-20261102/decision-quotes.json"
NEARPOST = ROOT / "artifacts/pl-top3-nearpost-20261102/predictions.parquet"
KEYS = ["race_id", "horse_id"]
YEARS, SEEDS = tuple(range(2019, 2027)), (1, 2, 3)
HEADS = ("top2", "top3")
COHORTS = ("qualified_pdf", "legacy_partial", "nearpost21")
META = KEYS + ["horse_number", "race_date", "year", "field_size", "won", "y_top2", "y_top3", "odds"]
CONFIG = {"experiment": "independent-top2-top3-binary-v1", "years": YEARS, "seeds": SEEDS,
          "heads": HEADS, "features": base.FEATURES, "params": base.BASE_PARAMS, "rounds": 300,
          "train_from": "2007-01-01", "historical_through": "2026-08-23", "train_cutoff": "previous calendar year",
          "categorical_maps": "train-only", "winner_new_fits": 0, "max_fits": 48, "max_workers": 2,
          "postprocess": "none; raw independent probabilities", "benchmark": "frozen v5 win15 -> normalized copy -> Harville, stage weights1",
          "place_k": "n_started>=8 guarantees k3; other fields excluded from ROI without sales-start evidence",
          "policies": {"qualified_pdf": "p_place>=.5", "legacy_partial": "p_place>=.5",
                       "nearpost21": "p_place*saved_place_low>1.0"}, "stake_yen": 100,
          "bootstrap": {"b": 4000, "seed": 20261115, "quantiles": [.0125, .9875], "family_metrics": 2},
          "can_adopt": False, "untouched_holdout": False}


def win_artifacts():
    return sorted([*INCUMBENT.glob("seed_*/model_*.txt"), *INCUMBENT.glob("seed_*/model.spec.json"),
                   *INCUMBENT.glob("ensemble*.json")])


def slim(frame):
    return frame[META + [c for c in ("place_return_yen", "saved_place_low", "saved_place_high") if c in frame]].rename(
        columns={"field_size": "n", "won": "y_win"}).copy()


def harville(win):
    """Exact top2/top3 marginals under the fixed no-discount sequential model."""
    p = np.asarray(win, float).copy()
    if len(p) < 4 or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Harville requires a complete positive field")
    p /= p.sum()
    p2, p3 = p.copy(), p.copy()
    for first in range(len(p)):
        second = p[first] * p / (1 - p[first])
        second[first] = 0
        p2 += second
        p3 += second
        for runner in range(len(p)):
            if runner == first:
                continue
            third = second[runner] * p / (1 - p[first] - p[runner])
            third[[first, runner]] = 0
            p3 += third
    return p2, p3


def attach_benchmark(frame):
    parts = []
    for _, group in frame.groupby("race_id", sort=False):
        group = group.copy()
        group["baseline_top2"], group["baseline_top3"] = harville(group.p_win.to_numpy())
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def align_facts(universe, facts, paid_column, qualified=False):
    groups = {rid: g for rid, g in universe.groupby("race_id", sort=False)}
    aligned, excluded = [], []
    for rid, fact in facts.groupby("race_id", sort=True):
        frame = groups.get(rid)
        reason = None
        if frame is None or len(frame) != len(fact):
            reason = "whole_field_absent_or_size_mismatch"
        elif frame.field_size.iloc[0] < 8:
            reason = "sales_start_k_not_proven_for_small_field"
        elif (fact.duplicated(KEYS).any() or
              set(map(tuple, fact[KEYS + ["horse_number"]].to_numpy())) !=
              set(map(tuple, frame[KEYS + ["horse_number"]].to_numpy()))):
            reason = "whole_field_identity_mismatch"
        elif not fact.race_date.astype(str).eq(str(frame.race_date.iloc[0])).all():
            reason = "date_mismatch"
        elif qualified and not (fact.settlement_fact_qualified & fact.official_amount_image_QA).all():
            reason = "unqualified_pdf_fact"
        if reason:
            excluded.append({"race_id": rid, "reason": reason})
            continue
        merged = frame.merge(fact[KEYS + [paid_column]], on=KEYS, how="left", validate="one_to_one")
        paid = pd.to_numeric(merged[paid_column], errors="coerce").to_numpy(float)
        if (not np.isfinite(paid).all() or (paid < 0).any() or (paid != np.floor(paid)).any()
                or not np.array_equal(paid > 0, merged.y_top3.astype(bool).to_numpy())):
            excluded.append({"race_id": rid, "reason": "payout_missing_or_label_mismatch"})
            continue
        merged["place_return_yen"] = paid
        if paid_column != "place_return_yen":
            merged = merged.drop(columns=paid_column)
        aligned.append(merged)
    if not aligned:
        raise ValueError("No aligned place settlement")
    return pd.concat(aligned, ignore_index=True), {"kept_races": len(aligned), "excluded": excluded,
                                                   "input_races": int(facts.race_id.nunique())}


def snapshot_place(ids):
    import psycopg
    from psycopg.rows import dict_row
    url = os.environ.get("DATABASE_URL", "postgresql://aiuma:aiuma@localhost:15432/horseracing").replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url, connect_timeout=5, row_factory=dict_row) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        clock = conn.execute("SELECT clock_timestamp() AS observed_at,current_setting('transaction_read_only') AS read_only").fetchone()
        rows = conn.execute("SELECT race_id,selection,odds,source,coverage_scope,updated_at FROM exotic_odds "
                            "WHERE race_id=ANY(%s) AND bet_type='place' ORDER BY race_id,selection", (ids,)).fetchall()
    return {"clock": clock, "payouts": rows, "basis": "current netkeiba/partial DB internal consistency; no public completeness certification"}


def freeze():
    OUT.mkdir(parents=True, exist_ok=False)
    raw = pd.read_parquet(ROWS)
    history, inventory = aux.population(raw.loc[raw.race_date.between("2007-01-01", CONFIG["historical_through"])])
    history.to_parquet(OUT / "prepared-history.parquet", index=False)
    pdf, pdf_inventory = align_facts(history, pd.read_parquet(PDF_FACTS), "place_return_yen_per100", True)
    legacy, legacy_inventory = align_facts(history, pd.read_parquet(LEGACY_FACTS), "place_return_yen")
    pdf.to_parquet(OUT / "prepared-qualified_pdf.parquet", index=False)
    legacy.to_parquet(OUT / "prepared-legacy_partial.parquet", index=False)
    # Labels in the earlier frozen replay were joined only after that morning input was saved.
    near = pd.read_parquet(aux.OUT / "prepared-nearpost21.parquet")
    quotes = json.loads(QUOTES.read_text())
    qmap = {(str(q["race_id"]), int(h["horse_number"])): h for q in quotes for h in q["field"]}
    near["saved_place_low"] = [float(qmap[(str(r), int(h))]["place_low"]) for r, h in zip(near.race_id, near.horse_number)]
    near["saved_place_high"] = [float(qmap[(str(r), int(h))]["place_high"]) for r, h in zip(near.race_id, near.horse_number)]
    if not (near.saved_place_low.ge(1) & near.saved_place_high.ge(near.saved_place_low)).all():
        raise ValueError("Missing/invalid saved place quote")
    snapshot = snapshot_place(near.race_id.unique().tolist())
    write(OUT / "place-payout-snapshot.json", snapshot)
    for row in snapshot["payouts"]:
        amount = row["odds"] * 100
        if len(row["selection"]) != 1 or amount < 100 or amount != amount.to_integral_value():
            raise ValueError("Invalid saved positive place dividend")
    paymap = {(p["race_id"], int(p["selection"][0])): int(p["odds"] * 100) for p in snapshot["payouts"]}
    completed, pending = [], []
    for rid, frame in near.groupby("race_id", sort=False):
        positive = {h for r, h in paymap if r == rid}
        expected = set(frame.loc[frame.y_top3.eq(1), "horse_number"].astype(int))
        if frame.field_size.iloc[0] < 8 or positive != expected:
            pending.append(rid)
            continue
        frame = frame.copy()
        frame["place_return_yen"] = [paymap.get((str(rid), int(h)), 0) for h in frame.horse_number]
        completed.append(frame)
    near = pd.concat(completed, ignore_index=True)
    near.to_parquet(OUT / "prepared-nearpost21.parquet", index=False)
    p3, p15 = aux.incumbent_replay(near)
    before = near[KEYS].copy()
    before["p_win"] = p15
    before.to_parquet(OUT / "winner-before.parquet", index=False)
    artifacts = {str(p.relative_to(ROOT)): sha(p) for p in win_artifacts()}
    write(OUT / "winner-before-sha256.json", {"artifacts": artifacts,
          "predictions_sha256": sha(OUT / "winner-before.parquet")})
    paths = [Path(__file__), HERE / "test_run.py", HERE / "independent_audit.py", PLAN, AUX_SOURCE,
             aux.BASE_PATH, Path(base.legacy.__file__), ROWS, PDF_FACTS, LEGACY_FACTS, QUOTES, NEARPOST,
             aux.OUT / "prepared-nearpost21.parquet", *win_artifacts()]
    paths += [FACT_DIR / n for n in ("files-sha256.json", "aggregate.json", "settlement-provenance.json")]
    paths += [aux.seed_path(s) for s in range(1, 16)]
    from horseracing_training import market_ev
    paths.append(Path(market_ev.__file__))
    paths += list(OUT.glob("*.parquet")) + list(OUT.glob("winner-*.json")) + [OUT / "place-payout-snapshot.json"]
    write(OUT / "protocol.json", {"config": CONFIG, "inputs_and_source_sha256": {
        str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
        "inventory": {"historical": inventory, "qualified_pdf": pdf_inventory, "legacy_partial": legacy_inventory,
                      "nearpost21_pending": pending},
        "runtime": {"python": sys.version, "lightgbm": lgb.__version__, "numpy": np.__version__,
                    "pandas": pd.__version__, "lightgbm_native_sha256": sha(lgb.basic._LIB._name)}})
    write(OUT / "protocol-sha256.json", {"sha256": sha(OUT / "protocol.json")})
    print(json.dumps({"status": "frozen", "qualified_pdf": pdf_inventory, "legacy_partial": legacy_inventory,
                      "nearpost21_races": int(near.race_id.nunique()), "nearpost21_pending": pending}), flush=True)


def verify():
    if sha(OUT / "protocol.json") != json.loads((OUT / "protocol-sha256.json").read_text())["sha256"]:
        raise ValueError("Protocol sidecar mismatch")
    protocol = json.loads((OUT / "protocol.json").read_text())
    if aux.canonical(protocol["config"]) != aux.canonical(CONFIG):
        raise ValueError("Config changed")
    for name, digest in protocol["inputs_and_source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen source/input changed: {name}")
    return protocol


def fit_year(year):
    d = pd.read_parquet(OUT / "prepared-history.parquet")
    train, target = d.loc[d.year.lt(year)], d.loc[d.year.eq(year)]
    if train.empty or target.empty or not train.race_date.lt(f"{year}-01-01").all():
        raise ValueError("Non-past training split")
    maps = base.category_maps(train)
    x, xt = aux.matrix(train, maps), aux.matrix(target, maps)
    replays = {"quality": target}
    if year == 2026:
        replays["nearpost21"] = pd.read_parquet(OUT / "prepared-nearpost21.parquet")
    receipts = []
    for seed in SEEDS:
        for head in HEADS:
            started = time.monotonic()
            folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}" / head
            folder.mkdir(parents=True, exist_ok=False)
            params = dict(base.BASE_PARAMS, objective="binary", metric="None", seed=seed)
            data = lgb.Dataset(x, label=train["y_" + head].to_numpy(float), feature_name=base.FEATURES,
                               categorical_feature=list(range(len(base.NUM), len(base.FEATURES))))
            model = lgb.train(params, data, num_boost_round=300)
            model.save_model(str(folder / "model.txt"))
            write(folder / "feature_spec.json", {"head": head, "cat_maps": maps, "features": base.FEATURES,
                  "seed": seed, "year": year, "training_cutoff": str(train.race_date.max())})
            reloaded = lgb.Booster(model_file=str(folder / "model.txt"))
            direct = model.predict(xt, num_threads=1)
            check = reloaded.predict(xt, num_threads=1)
            delta = float(np.max(np.abs(direct - check)))
            if delta > 1e-12:
                raise ValueError("Save/reload prediction mismatch")
            for name, frame in replays.items():
                pred = slim(frame)
                pred["p"] = direct if name == "quality" else reloaded.predict(aux.matrix(frame, maps), num_threads=1)
                pred.to_parquet(folder / f"{name}-predictions.parquet", index=False)
            receipt = {"head": head, "year": year, "seed": seed, "training_cutoff": str(train.race_date.max()),
                       "train_rows": len(train), "label_positive": float(train["y_" + head].sum()),
                       "rounds": model.num_trees(), "elapsed_s": time.monotonic() - started,
                       "roundtrip_max_abs_difference": delta,
                       "hashes": {p.name: sha(p) for p in folder.iterdir() if p.is_file()}}
            write(folder / "receipt.json", receipt)
            receipts.append(receipt)
            print(f"year={year} seed={seed} head={head} elapsed={receipt['elapsed_s']:.1f}s", flush=True)
            del model, reloaded, data
    return receipts


def fit_all():
    verify()
    started = time.monotonic()
    receipts = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(fit_year, y) for y in YEARS]):
            receipts.extend(future.result())
    if len(receipts) != 48:
        raise ValueError("Unexpected fit count")
    write(OUT / "fit-summary.json", {"fits": receipts, "elapsed_s": time.monotonic() - started})


def ensemble(cohort):
    source = "history" if cohort == "quality" else cohort
    full = pd.read_parquet(OUT / f"prepared-{source}.parquet")
    full = full.loc[full.year.isin(YEARS)].reset_index(drop=True)
    result = slim(full)
    for head in HEADS:
        yearly = []
        for year in (YEARS if cohort == "quality" else (2026,)):
            members = []
            for seed in SEEDS:
                folder = OUT / "fits" / f"year_{year}" / f"seed_{seed:02}" / head
                receipt = json.loads((folder / "receipt.json").read_text())
                for name, digest in receipt["hashes"].items():
                    if sha(folder / name) != digest:
                        raise ValueError("Saved fit artifact changed")
                members.append(pd.read_parquet(folder / f"{cohort}-predictions.parquet"))
            item = members[0][KEYS].copy()
            if not all(m[KEYS].equals(item[KEYS]) for m in members):
                raise ValueError("Seed keys differ")
            item["candidate_" + head] = np.mean([m.p.to_numpy() for m in members], axis=0)
            yearly.append(item)
        result = result.merge(pd.concat(yearly, ignore_index=True), on=KEYS, how="left", validate="one_to_one")
    _, result["p_win"] = aux.incumbent_history(full) if cohort == "quality" else aux.incumbent_replay(full)
    return attach_benchmark(result)


def quality(frame, arm):
    values = {}
    for head in HEADS:
        p, y = frame[arm + "_" + head].to_numpy(), frame["y_" + head].to_numpy(float)
        values[head + "_binary_logloss"] = aux.bce(y, p)
        values[head + "_brier"] = float(np.mean((p - y) ** 2))
        values[head + "_ece"] = base.expected_calibration_error(y, p)
        values[head + "_sum_mean"] = float(frame.groupby("race_id")[arm + "_" + head].sum().mean())
    values["top2_above_top3_rows"] = int(frame[arm + "_top2"].gt(frame[arm + "_top3"]).sum())
    values["win_above_top2_rows"] = int(frame.p_win.gt(frame[arm + "_top2"]).sum())
    return values


def selected(frame, arm, cohort):
    p = frame[arm + "_top3"].to_numpy(float)
    return p * frame.saved_place_low.to_numpy(float) > 1 if cohort == "nearpost21" else p >= .5


def roi_statistics(frame, arm, cohort):
    take = selected(frame, arm, cohort)
    work = frame.assign(n_bets=take.astype(int), n_hits=(take & frame.place_return_yen.gt(0)).astype(int),
                        stake_yen=100 * take, return_yen=take * frame.place_return_yen)
    daily = work.groupby("race_date").agg(n_races=("race_id", "nunique"), n_bets=("n_bets", "sum"),
        n_hits=("n_hits", "sum"), stake_yen=("stake_yen", "sum"), return_yen=("return_yen", "sum"))
    daily["profit_yen"] = daily.return_yen - daily.stake_yen
    daily["arm"] = arm
    totals = {c: float(daily[c].sum()) for c in ("n_bets", "n_hits", "stake_yen", "return_yen", "profit_yen")}
    totals["roi"] = totals["return_yen"] / totals["stake_yen"] if totals["stake_yen"] else None
    return totals, daily.reset_index()


def compare(frame, cohort, bootstrap=True):
    arms, daily = {}, {}
    for arm in ("baseline", "candidate"):
        arms[arm], daily[arm] = roi_statistics(frame, arm, cohort)
    c, b = arms["candidate"], arms["baseline"]
    contrast = {"roi_difference": c["roi"] - b["roi"] if c["roi"] is not None and b["roi"] is not None else None,
                "profit_difference_yen": c["profit_yen"] - b["profit_yen"],
                "profit_per_race_difference": (c["profit_yen"] - b["profit_yen"]) / frame.race_id.nunique(),
                "roi_difference_interval": None, "profit_per_race_difference_interval": None}
    if bootstrap and frame.race_date.nunique() > 1:
        n = len(daily["baseline"])
        counts = np.random.default_rng(20261115).multinomial(n, np.full(n, 1 / n), size=4000)
        reps = {}
        for arm in arms:
            tab = daily[arm]
            den = counts @ tab.stake_yen.to_numpy()
            reps[arm] = np.divide(counts @ tab.return_yen.to_numpy(), den, out=np.full(4000, np.nan), where=den > 0)
        delta = reps["candidate"] - reps["baseline"]
        contrast["roi_difference_interval"] = np.quantile(delta[np.isfinite(delta)], [.0125, .9875]).tolist() if np.isfinite(delta).any() else None
        profit = counts @ (daily["candidate"].profit_yen.to_numpy() - daily["baseline"].profit_yen.to_numpy())
        contrast["profit_per_race_difference_interval"] = np.quantile(profit / (counts @ daily["baseline"].n_races.to_numpy()), [.0125, .9875]).tolist()
    contrast["improvement_supported"] = all(contrast[k] is not None and contrast[k][0] > 0 for k in
        ("roi_difference_interval", "profit_per_race_difference_interval"))
    return {"n_races": int(frame.race_id.nunique()), "n_horses": len(frame), "n_days": int(frame.race_date.nunique()),
            "arms": arms, "contrasts": {"candidate_minus_baseline": contrast}}, pd.concat(daily.values(), ignore_index=True)


def score():
    verify()
    data = ensemble("quality")
    data.to_parquet(OUT / "quality-predictions.parquet", index=False)
    report = {"config": CONFIG, "quality": {a: quality(data, a) for a in ("baseline", "candidate")},
              "quality_by_year": {str(y): {a: quality(g, a) for a in ("baseline", "candidate")} for y, g in data.groupby("year")},
              "quality_small_field_5_7": {a: quality(data.loc[data.n.between(5, 7)], a) for a in ("baseline", "candidate")}, "cohorts": {}}
    for cohort in COHORTS:
        prepared = pd.read_parquet(OUT / f"prepared-{cohort}.parquet")
        if cohort == "nearpost21":
            frame = ensemble(cohort)
        else:
            preds = data[KEYS + ["p_win", "baseline_top2", "baseline_top3", "candidate_top2", "candidate_top3"]]
            frame = slim(prepared).merge(preds, on=KEYS, how="left", validate="one_to_one")
        if frame[["candidate_top3", "baseline_top3"]].isna().any().any() or frame.n.lt(8).any():
            raise ValueError("ROI probability coverage/known k failed")
        frame.to_parquet(OUT / f"{cohort}-predictions.parquet", index=False)
        summary, daily = compare(frame, cohort)
        summary["by_year"] = {str(y): compare(g, cohort, False)[0] for y, g in frame.groupby("year")}
        report["cohorts"][cohort] = summary
        daily.to_parquet(OUT / f"{cohort}-daily.parquet", index=False)
    before = pd.read_parquet(OUT / "winner-before.parquet")
    near = pd.read_parquet(OUT / "prepared-nearpost21.parquet")
    _, after = aux.incumbent_replay(near)
    unchanged = np.array_equal(before.p_win.to_numpy(), after)
    record = json.loads((OUT / "winner-before-sha256.json").read_text())
    artifacts_unchanged = all(sha(ROOT / n) == digest for n, digest in record["artifacts"].items())
    if not unchanged or not artifacts_unchanged:
        raise ValueError("Frozen single-win model changed")
    report["winner_invariance"] = {"artifact_files": len(record["artifacts"]), "artifact_sha_unchanged": True,
        "fixed_input_predictions_bit_identical": True, "max_abs_difference": float(np.max(np.abs(before.p_win.to_numpy() - after))),
        "single_win_new_fits": 0}
    report["decision"] = {"can_adopt": False, "untouched_holdout": False, "status": "separate_models_screen_completed",
        "supported_cohorts": [k for k, v in report["cohorts"].items() if v["contrasts"]["candidate_minus_baseline"]["improvement_supported"]]}
    report["settlement_basis"] = {
        "qualified_pdf": "qualified original-image settlement facts; probability-only policy; no historical executable place price",
        "legacy_partial": "netkeiba/partial DB internal-consistency exploration; public completeness not certified",
        "nearpost21": "saved pre-race place quotes, current netkeiba/partial settlement; one-day diagnostic",
        "forecast_k_asof_known_promoted": False, "formal_adoption_eligible": False}
    write(OUT / "report.json", report)
    print(json.dumps({k: v["contrasts"] for k, v in report["cohorts"].items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", "score"))
    args = parser.parse_args()
    {"freeze": freeze, "fit": fit_all, "score": score}[args.action]()

"""Explore 500 pre-registered, accuracy-only annual winner corrections."""

from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from itertools import combinations

from scripts import jrdb_10am_anchored_search as base
from scripts import jrdb_10am_1000_extension as older


C = base.C
OUT = base.OUT.with_name("sk-10am-accuracy-500-20261128")
BLOCKS = {
    "pace": ("jrdb197_k_start_index", "jrdb197_k_deokure_rate", "rival_pressure"),
    "workout": ("jrdb179_workout_index", "jrdb179_finish_index", "workout_vs_form"),
    "form": ("prev_finish_pct", "jrdb197_s_mean3_idm", "jrdb197_s_max5_idm"),
    "market": ("current_market_top3_gap", "payout_market_gap", "odds_gap12"),
    "class": ("age", "career_starts", "class_change", "dist_change"),
}
SCHEDULES = ((0, .013, .33), (0, .032, .58), (0, .075, .82), (4, .065, .73), (6, .042, .65))


def proposals():
    pairs = list(combinations(BLOCKS, 2))
    result = []
    for left, right in pairs:
        raw = (*base.OWN, *BLOCKS[left], *BLOCKS[right])
        columns = list(dict.fromkeys([*base.CORE, *raw]))
        for schedule, (window, penalty, strength) in enumerate(SCHEDULES):
            for mode_index in range(5):
                for family in ("roles", "mixtures"):
                    mode = (base.roles if family == "roles" else base.mixture).MODES[mode_index]
                    profile = ({"mode": mode, "l2": penalty, "strength": strength, "maxiter": 100} if family == "roles" else
                               {"mode": mode, "l2": penalty, "tilt_l2": penalty * 1.1, "gate_l2": penalty * 1.6,
                                "maxiter": 130, "gate_columns": [0, 1, 2, len(columns) - 1]})
                    candidate = {"family": family, "mode": mode, "schedule": schedule, "history": window,
                                 "profile": profile, "pack": left + "+" + right, "columns": columns}
                    result.append({"round": len(result) + 1, "id": C.digest(candidate), **candidate})
    assert len(result) == len({r["id"] for r in result}) == 500
    return result


def select(results):
    """Rank strictly on development winner NLL, with family and output diversity."""
    selected = []
    for family in ("roles", "mixtures"):
        seen, count = set(), 0
        for entry in sorted((r for r in results if r["family"] == family),
                            key=lambda r: (r["score"]["overall"]["delta_nll"], r["round"])):
            signature = C.digest(entry["score"])
            if signature in seen:
                continue
            selected.append(entry)
            seen.add(signature)
            count += 1
            if count == 8:
                break
        assert count == 8
    return selected


def run():
    prior = base.register(base.OUT)
    old = C.sealed(C.read(older.OUT / "registration.json"), "registration_sha")
    trials = proposals()
    old_ids = {v["id"] for v in old["trials"]} | {v["id"] for v in prior["trials"]}
    assert not old_ids.intersection(v["id"] for v in trials)
    path = OUT / "registration.json"
    created = C.read(path)["created_at"] if path.exists() else datetime.now(UTC).isoformat()
    reg = C.seal({"created_at": created, "trials": trials, "sources": prior["sources"], "rule": prior["rule"],
                  "code": [base.winner.ref(p) for p in (__file__, base.__file__, base.roles.__file__, base.mixture.__file__)],
                  "prior_registration": base.winner.ref(older.OUT / "registration.json"),
                  "selection": "Eight distinct development-only NLL winners per family; all comparisons preserve observed race probability mass.",
                  "period": "Evaluation 2021–2023 development and 2024–2026 through November 1 confirmation, each trained through prior calendar year, available current forecasts from 2019.",
                  "limitations": "Confirmation years and November 79 were used in previous research. JRDB 10am designated odds are retrospective and do not certify actual JRA 10am snapshots.",
                  "bootstrap": {"seed": 50020261128, "draws": 10000}}, "registration_sha")
    C.write(path, reg, immutable=True)
    for ref in [*reg["code"], *reg["sources"].values(), reg["prior_registration"]]:
        base.winner.verified(ref)
    with ProcessPoolExecutor(max_workers=2, initializer=base.init,
                             initargs=(reg["sources"]["annual_panel"], reg["rule"])) as pool:
        jobs = [pool.submit(base.trial_run, trial, "development", OUT, reg["registration_sha"]) for trial in trials]
        dev = []
        for future in jobs:
            dev.append(future.result())
            if len(dev) % 50 == 0:
                print(f"development {len(dev)}/500", flush=True)
        chosen = select(dev)
        frozen = C.seal({"registration": reg["registration_sha"], "development": [r["result_sha"] for r in dev],
                         "rounds": [r["round"] for r in chosen]}, "finalists_sha")
        C.write(OUT / "finalists.json", frozen, immutable=True)
        jobs = [pool.submit(base.trial_run, trial, "confirmation", OUT, reg["registration_sha"]) for trial in chosen]
        final = []
        for future in jobs:
            final.append(future.result())
            print(f"confirmation {len(final)}/{len(jobs)}", flush=True)
    base.init(reg["sources"]["annual_panel"], reg["rule"])
    baseline, arms, _ = base.historical(final, [], reg["bootstrap"]["seed"], reg["bootstrap"]["draws"])
    late = base.recent(final, reg)
    late_file = C.write(OUT / "november-replay.json", C.seal({"registration": reg["registration_sha"], **late}, "replay_sha"), immutable=True)
    report = C.seal({"status": "COMPLETE", "registration": reg["registration_sha"], "trials": len(dev),
                     "development_fits": sum(len(r["folds"]) for r in dev), "confirmation_fits": sum(len(r["folds"]) for r in final),
                     "baseline": baseline, "confirmation": arms, "november": base.winner.ref(late_file),
                     "production_changes": 0, "limitations": reg["limitations"]}, "report_sha")
    print(C.write(OUT / "report.json", report, immutable=True), flush=True)


if __name__ == "__main__":
    with C.lock(OUT / "run.lock"):
        run()

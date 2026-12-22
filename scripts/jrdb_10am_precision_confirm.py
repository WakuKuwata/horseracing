"""Confirm every 10am precision candidate that clears the development NLL target."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import jrdb_10am_precision_search as search


C, E = search.C, search.E
OUT = search.OUT.with_name(search.OUT.name + "-multi-confirm")


def register(source, output):
    audit = search.registration(source)
    original = C.sealed(C.read(source / "report.json"), "report_sha")
    finalist = C.sealed(C.read(source / "finalist.json"), "finalist_sha")
    assert original["state"] == "COMPLETED" and original["registration_sha"] == audit["registration_sha"]
    assert original["id"] == finalist["id"] and finalist["development_receipts"] == original["development_receipts"]
    floor = audit["target"]["delta_nll_max_inclusive"]
    candidates = []
    for number, digest in enumerate(finalist["development_receipts"], 1):
        result = C.sealed(C.read(source / "rounds" / f"{number:03d}" / "result.json"), "result_sha")
        assert result["result_sha"] == digest and result["round"] == number
        candidates.extend({"round": number, "id": result["id"], "recipe": result["recipe"],
                           "development": variant} for variant in result["variants"] if variant["delta_nll"] <= floor)
    assert len({(c["id"], c["development"]["projection"]) for c in candidates}) == len(candidates)
    plan = {"source_report": E.as_ref(source / "report.json"), "source_registration": E.as_ref(source / "registration.json"),
            "confirmation_code": E.as_ref(__file__), "candidates": candidates, "cohort": audit["confirm"],
            "target": audit["target"], "bootstrap": {**audit["bootstrap"], "samples": 20000},
            "selection": "all development variants meeting the NLL improvement floor",
            "multiplicity": "simultaneous upper 95% bounds using the maximum centered error over candidates in a common day-block bootstrap",
            "deployment_preference": "for overlapping passing candidates use development rank; approval applies to each evaluated candidate, not their combination",
            "historical_confirmation_previously_used": True}
    path = output / "registration.json"
    if not path.exists():
        C.write(path, C.seal({**plan, "registered_at": datetime.now(UTC).isoformat()}, "registration_sha"), immutable=True)
    reg = C.sealed(C.read(path), "registration_sha")
    assert all(reg[key] == value for key, value in plan.items())
    return reg, audit, original


def confirm_candidates(output, reg, audit, original):
    panel = search.Panel(search.read_panel(audit, reg["cohort"]["years"][-1]))
    first, last = reg["cohort"]["years"]
    expected = panel.frame.loc[panel.frame.year.between(first, last), [*search.META, "current"]].reset_index(drop=True)
    results, daily = [], []
    for trial in reg["candidates"]:
        projection = trial["development"]["projection"]
        if (trial["id"], projection) == (original["id"], original["projection"]):
            fits, refs = original["confirmation_fits"], original["confirmation_forecasts"]
            reused = True
        else:
            folder = output / "jobs" / f"{trial['round']:03d}-{projection}"
            fits, refs = search.run_folds(panel, trial, range(first, last + 1), folder,
                                         {**audit, "registration_sha": reg["registration_sha"]},
                                         selected=projection)
            reused = False
        frame = pd.concat([pd.read_parquet(E.verified(ref)) for ref in refs], ignore_index=True)
        pd.testing.assert_frame_equal(frame[expected.columns], expected, check_exact=True)
        assert frame.won.sum() == reg["cohort"]["races"]
        score = search.report_quality(frame, projection, reg["bootstrap"])
        current, candidate = [search.prior.review.race_normalized_probability(frame, name)[frame.won] for name in ("current", projection)]
        losses = frame.loc[frame.won, ["race_date"]].assign(gap=np.log(current / candidate))
        daily.append(losses.groupby("race_date").gap.agg(["sum", "size"]))
        results.append({**trial, "confirmation": score, "fits": fits, "forecasts": refs, "reused": reused})
    panel.fold.cache_clear()
    return results, daily


def simultaneous_upper(results, daily, bootstrap):
    reference = daily[0]["size"]
    for sample in daily:
        pd.testing.assert_series_equal(sample["size"], reference, check_exact=True)
    counts = reference.to_numpy()
    gaps = np.column_stack([sample["sum"] for sample in daily])
    center = gaps.sum(axis=0) / counts.sum()
    np.testing.assert_allclose(center, [r["confirmation"]["delta_nll"] for r in results], rtol=0, atol=1e-12)
    rng = np.random.default_rng(bootstrap["seed"])
    maximum = []
    for start in range(0, bootstrap["samples"], 250):
        idx = rng.integers(len(counts), size=(min(250, bootstrap["samples"] - start), len(counts)))
        resampled = gaps[idx].sum(axis=1) / counts[idx].sum(axis=1, keepdims=True)
        maximum.append((center - resampled).max(axis=1))
    return center + np.quantile(np.concatenate(maximum), bootstrap["interval"])


def run(source, output):
    with C.lock(output / ".loop.lock"):
        reg, audit, original = register(source, output)
        report = output / "report.json"
        if report.exists():
            saved = C.sealed(C.read(report), "report_sha")
            assert saved["registration_sha"] == reg["registration_sha"]
            return report
        results, daily = confirm_candidates(output, reg, audit, original) if reg["candidates"] else ([], [])
        upper = simultaneous_upper(results, daily, reg["bootstrap"]) if results else []
        for result, bound in zip(results, upper, strict=True):
            point = result["confirmation"]["delta_nll"]
            result["upper_95_simultaneous_nll"] = float(bound)
            result["passes"] = bool(search.prior.review.reaches_target(point, bound, reg["target"]))
        approved = sorted((r for r in results if r["passes"]), key=lambda r: search.rank(r["development"], r["id"]))
        body = {"registration_sha": reg["registration_sha"], "tested": len(results), "eligible_rounds": [r["round"] for r in approved],
                "overlapping_candidate_preference": approved[0]["round"] if approved else None,
                "new_fits": sum(len(r["fits"]) for r in results if not r["reused"]), "results": results}
        return C.write(report, C.seal(body, "report_sha"), immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=search.OUT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    print(run(args.source.resolve(), args.output.resolve()), flush=True)


if __name__ == "__main__":
    main()

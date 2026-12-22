"""Supplement the 500-trial comparison where development portfolios tied exactly."""

from concurrent.futures import ProcessPoolExecutor

from scripts import jrdb_10am_dual_search as search


def main():
    root, C = search.OUT, search.C
    directory = root / "unique-confirmation"
    with C.lock(directory / "run.lock"):
        reg = search.register(root)
        report_path = root / "report.json"
        original = C.sealed(C.read(report_path), "report_sha")
        history = [C.sealed(C.read(path), "result_sha") for path in sorted(root.glob("rounds/*/development/result.json"))]
        assert len(history) == len({r["id"] for r in history}) == 500
        accuracy, ordered_roi = search.choose(history, {"accuracy_finalists": 10, "roi_finalists": 250})
        unique = {}
        for trial in ordered_roi:
            unique.setdefault(C.digest(trial["score"]), trial)
            if len(unique) == 10:
                break
        roi = list(unique.values())
        existing = original["confirmation_receipts"]
        raced = {row["round"] for row in existing}
        added = [r for r in roi if r["round"] not in raced]
        plan = C.seal({"implementation": search.winner.ref(__file__), "prior_report": search.winner.ref(report_path),
                       "method": "Use development ranking, keep first per exact development score profile, take ten.",
                       "development_receipts": [r["result_sha"] for r in history],
                       "distinct_roi_candidates": [r["round"] for r in roi], "additional": [r["round"] for r in added]}, "plan_sha")
        C.write(directory / "plan.json", plan, immutable=True)
        panel = search.input_panel(root, reg)
        with ProcessPoolExecutor(max_workers=search.WORKERS, initializer=search.start_worker, initargs=(panel, reg["rule"])) as pool:
            pending = [pool.submit(search.trial_run, trial, "confirmation", directory, reg["registration_sha"]) for trial in added]
            new = [job.result() for job in pending]
        baseline, comparisons = search.comparison(search.Panel(panel, reg["rule"]), "confirmation", [*existing, *new],
                                                   (accuracy, roi), reg["bootstrap"])
        result = C.seal({"plan_sha": plan["plan_sha"], "additional_fits": sum(len(row["folds"]) for row in new),
                         "original_confirmed": len(existing), "additional_confirmed": len(new), "additional_receipts": new,
                         "baseline": baseline, "comparisons": comparisons, "production_changes": 0}, "report_sha")
        print(C.write(directory / "report.json", result, immutable=True), flush=True)


if __name__ == "__main__":
    main()

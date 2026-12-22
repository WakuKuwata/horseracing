"""Audit historical turf evaluation coverage before the roles study.

Use only race/runner keys, prior report counts and ledger metadata. A confirmation
counts as previous use even when there were no selection studies in that period.
"""

import pandas as pd
from scripts import validation_ledger as ledger
from .gap_fit_turf import K, c, e, study

OUT = study.AR / "roles-v1" / "inventory.json"
# Existing scored runs covering the long-history cohort. 2012 occurs twice.
RUNS = {
    "stable-base1999/confirm-2007-2010": "sub_trees240",
    "stable-base2007/stage1/confirm-recipe-2011-2012-v1": "bag5_trees400",
    "stable-base2007/second-stage/confirm-2012-2018-v1": "",
    "stable-base2007/develop/runs/jrdb_sk-v1": "",
}


def counts(rows):
    return dict(
        runners=len(rows),
        races=rows.race_id.nunique(),
        days=rows.race_date.nunique(),
        first=rows.race_date.min() if len(rows) else None,
        last=rows.race_date.max() if len(rows) else None,
    )


def scored_keys(turf, entries, folder, variant):
    root = c.ROOT / "artifacts" / folder
    [record] = [x for x in entries if x["source"] == str(root.relative_to(c.ROOT))]
    assert record["family"] == "stable-flat" and "turf" in record["surfaces"]
    assert (
        record["role"] in ("selection", "confirmation", "decision") and record["result"]
    )
    report = c.sealed(c.read(root / "report.json"), "report_sha")
    anchors = report.get("scored_halves") or report["anchors"]
    paths = [root / "predictions" / variant / (key + ".parquet") for key in anchors]
    prior = pd.concat([pd.read_parquet(p, columns=K) for p in paths], ignore_index=True)
    known = turf.merge(prior, on=K, validate="1:1")
    summary = counts(known)
    totals = report["result"]["turf"]
    assert summary["races"] == totals["winner_nll"]["units"]
    assert summary["runners"] == totals["top2_bce"]["units"]
    assert summary["days"] == totals["winner_nll"]["days"]
    [period] = record["periods"]
    assert period["from"] <= summary["first"] <= summary["last"] < period["until"]
    return known, dict(
        **summary,
        role=record["role"],
        id=record["id"],
        record_sha=ledger.digest(record),
        report_sha=report["report_sha"],
        files={str(p.relative_to(root)): c.file_sha(p) for p in paths},
    )


def main():
    entries = ledger.read()["entries"]
    path = e.long.OUT / "long-rival-training.parquet"
    source = c.sealed(c.read(path.with_name("inputs.json")), "input_sha")
    assert source["files"][path.name] == c.file_sha(path)
    turf = pd.read_parquet(path, columns=K, filters=[("track_code", "=", 1)])
    assert not turf.duplicated(K).any() and not turf[K].isna().any().any()
    prior = []
    reports = {}
    for folder, variant in RUNS.items():
        rows, reports[folder] = scored_keys(turf, entries, folder, variant)
        prior.append(rows)
    seen = pd.concat(prior, ignore_index=True).drop_duplicates(K)
    rows = turf.merge(seen, on=K, how="left", validate="1:1", indicator=True)
    unmatched = rows[rows._merge.eq("left_only")]
    assert len(rows) == len(turf)
    # Establish what was new to candidate 5 itself, separately from global use.
    recent = turf[turf.race_date.ge("2026-01-01")]
    previous = {}
    for year in range(2022, 2026):
        p = study.AR / "refit5-v1/turf" / f"{year}.parquet"
        receipt = c.sealed(c.read(p.with_suffix(".json")), "pred_sha")
        assert receipt["sha"] == c.file_sha(p)
        z = pd.read_parquet(p, columns=K)
        pd.testing.assert_frame_equal(
            z.sort_values(K).reset_index(drop=True),
            turf[turf.race_date.str.startswith(str(year))]
            .sort_values(K)
            .reset_index(drop=True),
            check_dtype=False,
        )
        assert set(z.race_id).isdisjoint(recent.race_id)
        previous[str(year)] = dict(**counts(z), pred_sha=receipt["pred_sha"])
    half = rows.race_date.str[:4] + rows.race_date.str[5:7].lt("07").map(
        {True: "H1", False: "H2"}
    )
    summary = dict(
        code=c.file_sha(__file__),
        input_sha=source["input_sha"],
        reports=reports,
        prior_joint=previous,
        cohort=counts(turf),
        previously_evaluated=counts(seen),
        unmatched=counts(unmatched),
        candidate_only_followup=counts(recent),
        halves={
            k: dict(**counts(x), unmatched_runners=int(x._merge.eq("left_only").sum()))
            for k, x in rows.groupby(half)
        },
    )
    c.write(OUT, c.seal(summary, "inventory_sha"))
    print(summary["cohort"], summary["unmatched"], summary["candidate_only_followup"])


if __name__ == "__main__":
    main()

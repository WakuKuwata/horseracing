"""Supplementary direct check of the saved daily ledger; no bootstrap or new scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-out", type=Path, required=True)
    args = parser.parse_args()
    out = audit.OUT
    primary = args.primary_out.resolve()
    paths = [Path(__file__), Path(audit.__file__), audit.INPUT, audit.DATABASE,
             primary/"policy-days.parquet", out/"audit.json", out/"protocol.json"]
    bindings = {str(p.relative_to(audit.ROOT)): audit.digest(p) for p in paths}
    audit.write(out/"daily-protocol.json", {"inputs_and_source_sha256": bindings, "new_bootstrap": 0})
    data = audit.reconstruct()
    days = sorted(data.race_date.unique())
    frames = []
    for p in (.2, .3, .4):
        for e in (1., 1.1, 1.2):
            selected = data.loc[data.p_win.ge(p) & data.expected_return.ge(e)].copy()
            selected["count"] = 1.
            selected["hit"] = selected.y_win
            selected["p_sum"] = selected.p_win
            selected["gap_sum"] = selected.y_win-selected.p_win
            selected["return_yen"] = selected.win_return_yen
            cols = ["count", "hit", "p_sum", "gap_sum", "return_yen"]
            daily = selected.groupby("race_date")[cols].sum().reindex(days, fill_value=0).reset_index()
            daily["policy"] = f"win_ge_{round(p*100):03d}__ev_ge_{round(e*100):03d}"
            frames.append(daily)
    expected = audit.pd.concat(frames, ignore_index=True)
    actual = audit.pd.read_parquet(primary/"policy-days.parquet")
    order = ["policy", "race_date"]
    expected = expected.sort_values(order).reset_index(drop=True)[actual.columns]
    actual = actual.sort_values(order).reset_index(drop=True)
    audit.pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    assert all(audit.digest(audit.ROOT/name) == sha for name, sha in bindings.items())
    proof = {"status": "PASS", "daily_rows": len(actual), "policies": actual.policy.nunique(),
             "days": actual.race_date.nunique(), "source_sha256": audit.digest(Path(__file__)),
             "protocol_sha256": audit.digest(out/"daily-protocol.json"), "bindings_unchanged": True,
             "new_bootstrap": 0, "new_fits": 0}
    audit.write(out/"daily-audit.json", proof)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()

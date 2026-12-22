"""Post hoc checks: compare selections at similar scale and cross-model agreement."""

import json

import numpy as np
import pandas as pd
from evaluate import D, ci, clean, tickets, weights

x = pd.read_parquet(D / "scored.parquet")
x = x[x.source == "JRDB"].copy()
early = x[x.race_date < "2024"]
later = x[x.race_date >= "2024"]
result = {}


def summary(s, mask, w):
    t = s[mask]
    days = sorted(s.race_date.unique())
    daily = t.groupby("race_date").paid.agg(["sum", "size"]).reindex(days, fill_value=0)
    paid, n = (w @ daily.to_numpy(dtype=float)).T
    roi = np.divide(paid, n, out=np.full_like(n, np.nan), where=n > 0)
    return dict(**tickets(t), roi_ci=ci(roi)), roi


for k, block in [("all", x), ("early", early), ("later", later)]:
    w = weights(block.race_date.nunique())
    records = {}
    for pol in ["current", "mid", "high", "extreme"]:
        base = block["A_" + pol]
        ref, draw = summary(block, base, w)
        tests = {"A": ref}
        for key, mask in [
            ("A_and_B", base & block["B_" + pol]),
            ("A_and_C", base & block["C_" + pol]),
            ("A_only_vs_C", base & ~block["C_" + pol]),
            ("C_only_vs_A", block["C_" + pol] & ~base),
        ]:
            entry, other = summary(block, mask, w)
            entry["delta_from_A_ci"] = ci(other - draw)
            tests[key] = entry
        records[pol] = tests
    for name, mask in [
        ("C_extreme_added_to_A_current", block.C_extreme & ~block.A_current),
        ("A_current_union_C_extreme", block.A_current | block.C_extreme),
        (
            "C_extreme_neither_A_nor_B_extreme",
            block.C_extreme & ~block.A_extreme & ~block.B_extreme,
        ),
    ]:
        records[name], _ = summary(block, mask, w)
    result[k] = records
# Match early counts via the EV order statistic; the return columns are never consulted for calibration.
result["volume"] = {}
for pol, threshold in [("current", 1.20), ("high", 2.0)]:
    count = int(early["A_" + pol].sum())
    panel = {}
    for arm in "ABC":

        def elig(z):
            return z[arm + "_rank"].le(3) & z[arm + "_gap"].ge(3)

        ev = early.loc[elig(early), arm + "_ev"].nlargest(count + 1).to_numpy()
        cutoff = threshold if arm == "A" else float((ev[count - 1] + ev[count]) / 2)
        assert (elig(early) & early[arm + "_ev"].gt(cutoff)).sum() == count
        panel[arm] = dict(
            cutoff=cutoff,
            early_n=count,
            late=tickets(later[elig(later) & later[arm + "_ev"].gt(cutoff)]),
        )
    result["volume"][pol] = panel
result["market_nll"] = -np.log(x.loc[x.win, "market"]).mean()
result["forecast_ev"] = {
    p: {a: x.loc[x[a + "_" + p], a + "_ev"].mean() * 100 for a in "ABC"}
    for p in ["current", "mid", "high", "extreme"]
}
(D / "sensitivity.json").write_text(
    json.dumps(clean(result), indent=2, allow_nan=False) + "\n"
)

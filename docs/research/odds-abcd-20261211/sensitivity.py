"""Exploratory sensitivity checks on the frozen JRDB subset."""

from pathlib import Path

import evaluate as ev
import pandas as pd
from compare import ARMS
from fit_d import OUT, abc, read, write


def report(t):
    w = ev.weights(t.race_date.nunique())
    days = sorted(t.race_date.unique())

    def measure(mask):
        u = t[mask]
        stats = ev.tickets(u, ARMS)
        daily = (
            u.groupby("race_date").paid.agg(["sum", "size"]).reindex(days, fill_value=0)
        )
        paid, n = (w @ daily.to_numpy(dtype=float)).T
        draws = ev.ratios(paid, n)
        stats["roi_ci"] = ev.ci(draws)
        return stats, draws

    result = {}
    # A large rank difference does not imply high displayed expected return.
    result["rank_gap_5"] = {}
    for arm in ARMS:
        mask = t[arm + "_rank"].le(3) & t[arm + "_gap"].ge(5)
        result["rank_gap_5"][arm] = {
            "all": measure(mask)[0],
            "at_most_200": measure(mask & t[arm + "_ev"].le(2))[0],
        }
    result["crossing"] = {}
    for tag, mask, other in [
        ("added", t.D_high & ~t.A_high, "A"),
        ("removed", t.A_high & ~t.D_high, "D"),
    ]:
        top = t[other + "_rank"].le(3)
        gap = t[other + "_gap"].ge(3)
        result["crossing"][tag] = {
            "outside_top3": measure(mask & ~top)[0],
            "gap_too_small": measure(mask & top & ~gap)[0],
            "ev_too_low": measure(mask & top & gap)[0],
        }
        assert sum(i["n"] for i in result["crossing"][tag].values()) == mask.sum()
    _, current = measure(t.A_current)
    for policy in ev.policies:
        a = t["A_" + policy]
        d = t["D_" + policy]
        ref, ra = measure(a)
        selected, rd = measure(d)
        selected["display_mean"] = 100 * t.loc[d, "D_ev"].mean()
        tests = {"A": ref, "D": selected}
        for key, mask in {
            "both": a & d,
            "only_A": a & ~d,
            "only_D": d & ~a,
            "D_outside_A_current": d & ~t.A_current,
            "A_current_plus_D": t.A_current | d,
            "D_outside_A_current_same_race": d
            & ~t.A_current
            & t.race_id.isin(t.loc[t.A_current, "race_id"]),
            "D_outside_A_current_new_race": d
            & ~t.race_id.isin(t.loc[t.A_current, "race_id"]),
        }.items():
            info, r = measure(mask)
            info["delta_from_A_ci"] = ev.ci(r - ra)
            info["delta_from_D_ci"] = ev.ci(r - rd)
            info["delta_from_A_current_ci"] = ev.ci(r - current)
            tests[key] = info
        result[policy] = tests
    return result


def volume(early, later):
    result = {}
    for pol, threshold in [("current", 1.2), ("high", 2.0)]:
        count = int(early["A_" + pol].sum())
        result[pol] = {}
        for a in ARMS:

            def elig(t):
                return t[a + "_rank"].le(3) & t[a + "_gap"].ge(3)

            evs = early.loc[elig(early), a + "_ev"].nlargest(count + 1).to_numpy()
            cutoff = threshold if a == "A" else (evs[count - 1] + evs[count]) / 2
            assert (elig(early) & early[a + "_ev"].gt(cutoff)).sum() == count
            mask = elig(later) & later[a + "_ev"].gt(cutoff)
            result[pol][a] = dict(
                cutoff=cutoff, early_n=count, late=ev.tickets(later[mask], ARMS)
            )
    return result


if __name__ == "__main__":
    assert (
        abc.sha(OUT / "scored.parquet")
        == read(OUT / "results.json")["hashes"]["scored.parquet"]
    )
    x = pd.read_parquet(OUT / "scored.parquet").query("source=='JRDB'")
    early, later = x[x.race_date < "2024"], x[x.race_date >= "2024"]
    result = {
        key: report(t) for key, t in [("all", x), ("early", early), ("later", later)]
    }
    result["volume"] = volume(early, later)
    result["sha"] = abc.sha(Path(__file__))
    result["results_sha"] = abc.sha(OUT / "results.json")
    write(OUT / "sensitivity.json", ev.clean(result))

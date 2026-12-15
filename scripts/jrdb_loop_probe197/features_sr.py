"""197 SR: where a horse's past-run JRDB figures stand among the *declared* field (KYI roster).

Fixed before fitting (cycle 4):
- signals: prev / mean3 / max5 IDM and mean3 上がり・テン・ペース指数, built exactly like S
  (sources = base rows joined to the formal SED, at least 7 days old) but for every horse declared
  in the target race's KYI, including horses that later scratched;
- per signal: percentile among the *other* declared horses with a value
  ((others below + 0.5 x others equal) / others with a value) and the gap to the best other
  (self - max of the others); NaN when the horse has no value or no other horse has one;
- one coverage column: share of the other declared horses that have a mean3 IDM;
- no final start / scratch / result information decides who is a peer.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import common as C
from . import features_s as S

SIGNALS = ("prev_idm", "mean3_idm", "max5_idm", "mean3_agari_index", "mean3_ten_index", "mean3_pace_index")
PREFIX = "jrdb197_sr_"
FEATURES = tuple(
    [f"{PREFIX}{s}_{kind}" for s in SIGNALS for kind in ("peer_percentile", "minus_best_other")]
    + [f"{PREFIX}idm_peer_coverage"]
)
_METRICS = ("idm", "agari_index", "ten_index", "pace_index")


def roster_signals(base, sed, roster):
    """S-style lag-7 values for every declared (race_id, horse_id) of ``roster``."""
    facts = base[C.KEYS + ["race_date"]].merge(sed[C.KEYS + list(_METRICS)], on=C.KEYS, how="left", indicator=True)
    sources = facts.loc[facts.pop("_merge").eq("both")].assign(_day=lambda f: C.days(f.race_date))
    sources = sources.sort_values(["horse_id", "_day", "race_id"])
    groups = {hid: part for hid, part in sources.groupby("horse_id", sort=False)}
    race_day = base.drop_duplicates("race_id").set_index("race_id").race_date
    target = roster.loc[roster.race_id.isin(race_day.index), C.KEYS].reset_index(drop=True)
    target["_day"] = C.days(target.race_id.map(race_day))
    values = np.full((len(target), len(SIGNALS)), np.nan)
    for hid, part in target.assign(_row=np.arange(len(target))).groupby("horse_id", sort=False):
        history = groups.get(hid)
        if history is None:
            continue
        dates = history._day.to_numpy()
        prior = np.searchsorted(dates, part._day.to_numpy() - np.timedelta64(C.LAG_DAYS, "D"), side="right") - 1
        found = prior >= 0
        if not found.any():
            continue
        loc, off = part._row.to_numpy()[found], prior[found]
        frame = pd.DataFrame(history[list(_METRICS)].to_numpy(float), columns=_METRICS)
        mean3 = frame.rolling(3, min_periods=1).mean()
        values[loc, 0] = frame.idm.to_numpy()[off]
        values[loc, 1] = mean3.idm.to_numpy()[off]
        values[loc, 2] = frame.idm.rolling(5, min_periods=1).max().to_numpy()[off]
        values[loc, 3] = mean3.agari_index.to_numpy()[off]
        values[loc, 4] = mean3.ten_index.to_numpy()[off]
        values[loc, 5] = mean3.pace_index.to_numpy()[off]
    target[list(SIGNALS)] = values
    return target.drop(columns="_day")


def relatives(signals):
    out = signals[C.KEYS].copy()
    group = signals.groupby("race_id", sort=False)
    declared = group.horse_id.transform("size")
    for name in SIGNALS:
        x = signals[name]
        known = group[name].transform("count")  # horses with a value, self included
        others = known - x.notna().astype(int)
        below = group[name].rank(method="min") - 1
        equal = group[name].rank(method="max") - group[name].rank(method="min")
        out[f"{PREFIX}{name}_peer_percentile"] = ((below + 0.5 * equal) / others).where(x.notna() & others.ge(1))
        top = group[name].transform("max")
        second = x.where(x.lt(top)).groupby(signals.race_id).transform("max")
        ties_at_top = x.eq(top).groupby(signals.race_id).transform("sum")
        best_other = top.where(x.lt(top) | ties_at_top.ge(2), second)
        out[f"{PREFIX}{name}_minus_best_other"] = (x - best_other).where(x.notna() & others.ge(1))
    has = signals.mean3_idm.notna().astype(int)
    out[f"{PREFIX}idm_peer_coverage"] = ((group.mean3_idm.transform("count") - has) / (declared - 1)).where(declared.ge(2))
    return out


def build(base, sed, roster, s_reference=None):
    signals = roster_signals(base, sed, roster)
    C.require(not signals.duplicated(C.KEYS).any(), "SR_ROSTER_KEYS_AMBIGUOUS")
    rel = relatives(signals)
    out = base[C.KEYS].merge(rel, on=C.KEYS, how="left", validate="one_to_one", indicator=True)
    C.require(out[C.KEYS].equals(base[C.KEYS].reset_index(drop=True)), "SR_JOIN_CHANGED_BASE")
    joined = out.pop("_merge").eq("both")
    audit = {
        "rows": len(out),
        "roster_rows": len(signals),
        "roster_not_in_base": int(len(signals) - joined.sum()),
        "base_not_in_roster": int((~joined).sum()),
        "coverage": {name: float(out[name].notna().mean()) for name in FEATURES},
    }
    if s_reference is not None:  # for base horses the roster-built signals must be the sealed S values
        mine = base[C.KEYS].merge(signals, on=C.KEYS, how="left")
        worst = 0.0
        for name in SIGNALS:
            a, b = mine[name].to_numpy(float), s_reference[S.PREFIX + name].to_numpy(float)
            C.require((np.isnan(a) == np.isnan(b)).all(), f"SR_SIGNAL_MISSINGNESS_DIFFERS:{name}")
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
        C.require(worst <= 1e-12, "SR_SIGNAL_DIFFERS_FROM_S")
        audit["max_abs_diff_vs_S"] = worst
    return out[C.KEYS + list(FEATURES)], audit


def main():
    base = C.load_base(C.KEYS + ["race_date"])
    roster = pd.read_parquet(C.ART / "features/kyi_raw.parquet", columns=C.KEYS)
    s_reference = pd.read_parquet(C.ART / "features/S.parquet")
    C.require(s_reference[C.KEYS].equals(base[C.KEYS]), "S_REFERENCE_KEYS_DIFFER")
    out, audit = build(base, S.read_sed(), roster, s_reference)
    out.to_parquet(C.ART / "features/SR.parquet", index=False)
    (C.ART / "features/SR.audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "coverage"}))


if __name__ == "__main__":
    main()

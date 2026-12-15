"""197 B2: pedigree as condition aptitude with hierarchical shrinkage (sire -> line -> 0), lag 7, self excluded.

Definitions fixed before fitting (after the second Codex review):
- shrinkage weights are run counts (K_ENTITY, K_LINE); the distinct progeny count is only a feature;
- the line prior is computed from the line's runs *excluding* the sire's own progeny;
- ``*_surface_pref`` = rate on the target surface minus rate on the other surface;
  ``sire_dist_pref`` = rate in the target surface x distance band minus rate on the whole target
  surface (not a direct comparison with other bands; differing sample sizes shrink differently);
- ``own_log1p_n_*`` counts only eligible source runs at least 7 days old, so ``nohist_surface`` is a
  proxy for "no usable history on this surface", not a true first-time-on-surface flag.

Fixed before the first-cycle B result was read. Differences from B: conditional rates borrow from
the sire line instead of from zero, distinct progeny counts, surface / distance *preference*
(difference between conditions) and explicit interactions with first-time-on-surface and low career.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from horseracing_training.source_exclusive180.runner import _eligible

from . import common as C

K_ENTITY, K_LINE = 100.0, 500.0  # fixed a-priori shrinkage strengths (rows)
YOUNG_STARTS = 2  # source runs made with at most this many prior starts
PREFIX = "jrdb197_b2_"
FEATURES = tuple(
    PREFIX + n
    for n in (
        "sire_progeny_log1p",
        "sire_exc_h",
        "sire_exc_surface_h",
        "sire_exc_distband_h",
        "sire_surface_pref",
        "sire_dist_pref",
        "sire_young_exc_h",
        "damsire_progeny_log1p",
        "damsire_exc_h",
        "damsire_exc_surface_h",
        "damsire_exc_distband_h",
        "damsire_surface_pref",
        "own_log1p_n_surface",
        "own_log1p_n_distband",
        "nohist_surface_x_sire_pref",
        "lowcareer_x_sire_exc_distband",
    )
)
BASE_COLUMNS = C.KEYS + [
    "race_date", "track_type", "dist_band", "career_starts", "won", "q", "result_status", "sire_line",
    "damsire_line", "horse_number", "finish_order", "field_size", "race_ok", "complete_results",
]
VALUES = ["_n", "_w", "_q", "_first"]


def _keyed(source, target, column, cond_s, cond_t, mask, *, entity):
    ks, kt = source[column].astype("string"), target[column].astype("string")
    if cond_s is not None:
        ks, kt = ks + "\x1f" + cond_s.astype("string"), kt + "\x1f" + cond_t.astype("string")
    ks, kt = ks.where(source[entity].notna()), kt.where(target[entity].notna())
    codes, _ = pd.factorize(pd.concat([ks, kt], ignore_index=True))
    cs, ct = codes[: len(ks)], codes[len(ks) :]
    src = source.assign(_key=cs.astype(float))
    src = src.loc[(src._key >= 0) & (mask if mask is not None else True)]
    return C.asof_sums(src, target.assign(_key=np.where(ct >= 0, ct, np.nan)), "_key", VALUES)


def sums(source, target, entity, cond_s=None, cond_t=None, mask=None):
    """(n, wins, sum q, distinct horses) of the entity's *other* progeny, source day <= target day - 7."""
    total = _keyed(source, target, entity, cond_s, cond_t, mask, entity=entity)
    own = _keyed(source, target, "horse_id", cond_s, cond_t, mask, entity=entity)
    out = total - own
    C.require((out > -1e-9).all(), "B2_SELF_EXCLUSION_NEGATIVE")
    out[target[entity].isna().to_numpy()] = np.nan
    return out


def hierarchical(entity_sums, line_sums):
    """Entity excess rate shrunk to its line's rate, which is shrunk to zero. NaN when both are unknown."""
    ln, lw, lq = line_sums[:, 0], line_sums[:, 1], line_sums[:, 2]
    line = np.where(np.nan_to_num(ln) > 0.5, (lw - lq) / (ln + K_LINE), np.nan)
    n, w, q = entity_sums[:, 0], entity_sums[:, 1], entity_sums[:, 2]
    prior = np.nan_to_num(line)  # an unknown line contributes no prior information
    value = (np.nan_to_num(w) - np.nan_to_num(q) + K_ENTITY * prior) / (np.nan_to_num(n) + K_ENTITY)
    known = (np.nan_to_num(n) > 0.5) | np.isfinite(line)
    return np.where(known & np.isfinite(n), value, np.nan)


def build(base, ukc):
    frame = base[BASE_COLUMNS].merge(ukc[["horse_id", "sire", "damsire"]], on="horse_id", how="left", validate="many_to_one")
    C.require(frame[C.KEYS].equals(base[C.KEYS].reset_index(drop=True)), "B2_JOIN_CHANGED_BASE")
    frame["_day"] = C.days(frame.race_date)
    valid = set(map(tuple, _eligible(base[BASE_COLUMNS])[C.KEYS].to_numpy()))
    ok = pd.Series([k in valid for k in map(tuple, frame[C.KEYS].to_numpy())], index=frame.index)
    ok &= np.isfinite(frame.q.to_numpy(float))
    frame["_n"], frame["_w"], frame["_q"] = 1.0, frame.won.fillna(False).astype(float), frame.q.astype(float)
    first = frame.loc[ok].sort_values(["horse_id", "_day"]).drop_duplicates("horse_id").index
    frame["_first"] = 0.0
    frame.loc[first, "_first"] = 1.0
    surface = frame.track_type.astype("string")
    other = surface.map({"芝": "ダ", "ダ": "芝"})
    distband = surface + "|" + frame.dist_band.astype("string")
    young = frame.career_starts.le(YOUNG_STARTS)
    source = frame.loc[ok]
    cs = lambda s: s.loc[ok]  # noqa: E731
    out = base[C.KEYS].reset_index(drop=True).copy()
    put = lambda name, v: out.__setitem__(PREFIX + name, v)  # noqa: E731
    store = {}
    for entity, line in (("sire", "sire_line"), ("damsire", "damsire_line")):
        def rate(cond_s=None, cond_t=None, mask=None):
            own = sums(source, frame, entity, cond_s, cond_t, mask)
            # the line prior excludes this sire's own progeny, so the same runs are not used at both levels
            rest = np.maximum(sums(source, frame, line, cond_s, cond_t, mask) - np.nan_to_num(own), 0.0)
            return hierarchical(own, rest)

        put(f"{entity}_progeny_log1p", np.log1p(sums(source, frame, entity)[:, 3]))
        put(f"{entity}_exc_h", rate())
        on, off = rate(cs(surface), surface), rate(cs(surface), other)
        band = rate(cs(distband), distband)
        put(f"{entity}_exc_surface_h", on)
        put(f"{entity}_exc_distband_h", band)
        put(f"{entity}_surface_pref", on - off)
        if entity == "sire":
            put("sire_dist_pref", band - on)
            put("sire_young_exc_h", rate(mask=cs(young).to_numpy()))
            store["pref"], store["band"] = on - off, band
    own = frame.assign(_o=frame.horse_id.astype("string") + "\x1f" + surface)
    codes, _ = pd.factorize(own._o)
    own["_key"] = codes.astype(float)
    n_surface = C.asof_sums(own.loc[ok], own, "_key", ["_n"])[:, 0]
    own["_key"] = pd.factorize(frame.horse_id.astype("string") + "\x1f" + distband)[0].astype(float)
    n_distband = C.asof_sums(own.loc[ok], own, "_key", ["_n"])[:, 0]
    put("own_log1p_n_surface", np.log1p(n_surface))
    put("own_log1p_n_distband", np.log1p(n_distband))
    put("nohist_surface_x_sire_pref", np.where(np.isfinite(store["pref"]), np.where(n_surface < 0.5, store["pref"], 0.0), np.nan))
    low = frame.career_starts.le(YOUNG_STARTS).to_numpy()
    put("lowcareer_x_sire_exc_distband", np.where(np.isfinite(store["band"]), np.where(low, store["band"], 0.0), np.nan))
    out = out[C.KEYS + list(FEATURES)]
    return out, {
        "rows": len(out),
        "source_rows": int(ok.sum()),
        "coverage": {name: float(out[name].notna().mean()) for name in FEATURES},
    }


def main():
    base = C.load_base(BASE_COLUMNS)
    ukc = pd.read_parquet(C.ART / "features/ukc_pedigree.parquet")
    out, audit = build(base, ukc)
    out.to_parquet(C.ART / "features/B2.parquet", index=False)
    (C.ART / "features/B2.audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in audit.items() if k != "coverage"}))


if __name__ == "__main__":
    main()

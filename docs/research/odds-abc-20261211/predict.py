"""Bind annual predictions, verified late features, result labels and the fixed T15 tape."""

import datetime as dt
import json

import numpy as np
import pandas as pd
from train import KEY, OUT, PROB, SRC, D, m, sha

from scripts.jrdb_archive200 import candidate_layout, candidate_sources
from scripts.jrdb_archive200 import stable_slot_roi as roi

REF = D / "five-year-purchase-replay-20261205-v1"
TAPE = D / "single-win-expansion100-round2-20261211-v1"
meta = json.loads((TAPE / "report.json").read_text())
cutoff = dt.datetime.fromisoformat(meta["cutoff"])
dates = ["2021-12-12", "2026-12-11"]


def tape(name):
    path = TAPE / name
    assert sha(path) == meta["result_evidence_sha256"][name]
    return pd.read_parquet(path).rename(columns={"day": "race_date"})


def extra_truth(rows):
    need = set(rows.race_date)
    targets = {}
    pins = {}
    columns = [
        "race_id",
        "horse_number",
        "horse_id",
        "line",
        *(f.name for f in candidate_layout.FIELDS["SED"]),
    ]
    for receipt, members in candidate_sources.archive_members(
        m.ROOT,
        {"SED"},
        lambda _: False,
        include=lambda r: (
            r["kind"] == "SED"
            and r["variant"] == "daily"
            and r["day"] in need
            and dt.datetime.fromisoformat(r["observed_at"]) <= cutoff
        ),
    ):
        for member in members:
            day = member.day.isoformat()
            if day not in need:
                continue
            decoded, rejected, _, _ = candidate_layout.decode_member(
                "SED", member.day, member.raw
            )
            if rejected:
                continue
            for rec in decoded:
                row = dict(zip(columns, rec, strict=True))
                k = (day, row["race_id"], row["horse_id"], row["horse_number"])
                val = (row["finish_order"], row["abnormal_code"] in (1, 2))
                assert k not in targets or targets[k] == val
                targets[k] = val
            pins[receipt] = member.raw_sha256
    labels = []
    proofs = {}
    for (day, rid), field in rows.groupby(KEY[:2]):
        outcome = roi._outcome(day, rid, cutoff)
        if outcome:
            proof = outcome[0]
            lookup = {
                (day, rid, v["horse_id"], v["horse_number"]): (
                    v["finish_order"],
                    v["result_status"] in roi.NONSTARTERS,
                )
                for v in proof["labels"]
            }
            proofs[rid] = proof["label_sha"]
        else:
            lookup = {k: v for k, v in targets.items() if k[:2] == (day, rid)}
            proofs[rid] = "SED"
        for k in field[KEY].itertuples(index=False, name=None):
            assert k in lookup, k
            order, void = lookup[k]
            if k in targets and not void and order in (1, 2, 3):
                assert order == targets[k][0], k
            labels.append([*k, order, void])
        assert {k for k, v in lookup.items() if not v[1]} <= set(
            field[KEY].itertuples(index=False, name=None)
        )
    (OUT / "truth.json").write_text(
        json.dumps(dict(official_or_sed=proofs, sed_receipts=pins), indent=2)
    )
    result = pd.DataFrame(labels, columns=KEY + ["finish_order", "void"])
    for i, col in enumerate(["win", "top2", "top3"], 1):
        result[col] = result.finish_order.between(1, i) & ~result.void
    return result


def project(features, year, arm):
    folder = OUT / str(year) / arm
    spec = json.loads((folder / "model-inputs.json").read_text())
    bst = m.lgb.Booster(model_file=str(folder / "model.txt"))
    assert bst.feature_name() == spec["numeric"] + spec["categorical"]
    mat = m.design_matrix(features, spec)
    raw = bst.predict(mat, raw_score=True, num_threads=1)
    if arm == "A":
        raw += m._offset(features)
    else:
        omit = m.prev.MARKET["K"] + (m.prev.MARKET["H"] if arm == "C" else [])
        frozen = features.copy()
        frozen[omit] = 9999.0
        np.testing.assert_array_equal(mat, m.design_matrix(frozen, spec))
    sizes = m.odds.sizes_from_ids(features.race_id.to_numpy())
    return m._marginals(raw, sizes, spec["temperatures"])


def build():
    archived = json.loads((REF / "forecast-evidence.json").read_text())["fits"]
    assert (
        sha(SRC / "features.parquet")
        == json.loads((OUT / "design.json").read_text())["source_sha"]
    )
    population = tape("population.parquet")
    assert population.race_id.is_unique and len(population) == 17271
    raw = tape("paired-runner-evidence.parquet")
    assert raw.slot.eq("t15").all()
    raw = raw[raw.surface == "flat"].copy()
    assert raw.race_id.nunique() == 4066
    replay = SRC / "morning-replay"
    info = m._sealed(replay / "morning-inputs.json", "morning_sha")
    assert (
        sha(replay / "morning-features.parquet")
        == info["files"]["morning-features.parquet"]["sha256"]
    )
    nov = pd.read_parquet(replay / "morning-features.parquet")
    dec = pd.read_parquet(OUT / "december.parquet")
    cols = (
        KEY
        + json.loads((OUT / "design.json").read_text())["features"]["A"]
        + m.CATEGORIES
    )
    recent = (
        pd.concat([nov[cols], dec[cols]], ignore_index=True)
        .sort_values(["race_date", "race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert recent.race_id.nunique() == 196 and not recent.duplicated(KEY).any()
    tt = extra_truth(recent)
    hist = pd.read_parquet(
        SRC / "features.parquet", columns=KEY + ["win", "top2", "top3", "finish_order"]
    )
    hist = hist[hist.race_date.between(*dates)].copy()
    hist["void"] = False
    scores = pd.concat([hist, tt], ignore_index=True)
    assert scores.race_id.isin(population.race_id).all()
    assert scores.groupby("race_id").win.sum().eq(1).all()
    assert not scores.duplicated(KEY).any()
    exact = {}
    for arm in "ABC":
        chunks = []
        for year in range(2021, 2027):
            folder = OUT / str(year) / arm
            receipt = json.loads((folder / "run.json").read_text())
            assert (
                receipt["training_last_day"] < receipt["calibration_last"] < str(year)
            )
            for name, pin in receipt["hashes"].items():
                assert sha(folder / name) == pin
            f = pd.read_parquet(folder / "predictions.parquet")
            if arm == "A":
                assert (
                    receipt["hashes"]["model.txt"] == archived[str(year)]["model_sha"]
                )
                assert (
                    sha(REF / f"flat-{year}.parquet")
                    == archived[str(year)]["prediction_sha"]
                )
                orig = pd.read_parquet(REF / f"flat-{year}.parquet")
                assert orig[KEY].equals(f[KEY])
                np.testing.assert_array_equal(orig.iloc[:, -3:].values, f[PROB].values)
                exact[year] = len(f)
            chunks.append(f[f.race_date.between(*dates)])
        add = recent[KEY].copy()
        add[PROB] = project(recent, 2026, arm)
        chunks.append(add)
        forecast = pd.concat(chunks, ignore_index=True)
        assert len(forecast) == len(scores)
        np.testing.assert_allclose(
            forecast.groupby("race_id")[PROB].sum().values,
            np.tile([1, 2, 3], (scores.race_id.nunique(), 1)),
            atol=1e-8,
            rtol=0,
        )
        scores = scores.merge(
            forecast.rename(columns={p: arm + p[1:] for p in PROB}),
            on=KEY,
            validate="1:1",
        )
    assert len(scores) == len(hist) + len(tt)
    joined = raw.merge(scores, on=KEY, how="left", validate="1:1")
    assert joined.A_win.notna().all()
    assert scores.race_id.isin(raw.race_id).sum() == len(raw)
    assert np.array_equal(joined.win, (joined.paid > 0) & ~joined.refund)
    assert np.array_equal(joined.void, joined.refund)
    error = np.abs(
        joined[PROB].to_numpy() - joined[["A_win", "A_top2", "A_top3"]].to_numpy()
    )
    print(
        "A maximum absolute deviation",
        error.max(),
        joined.loc[error.max(axis=1) > 1e-12, "race_date"].value_counts(),
    )
    assert error.max() < 1e-12
    assert joined.groupby("race_id")[["source", "decision"]].nunique().eq(1).all().all()
    print(
        "Races",
        scores.race_id.nunique(),
        joined.race_id.nunique(),
        len(scores),
        len(joined),
    )
    print(joined.groupby("source")[["win", "top2", "top3", "void"]].sum())
    scores.to_parquet(OUT / "all.parquet", index=False)
    joined.to_parquet(OUT / "common.parquet", index=False)
    audit = dict(
        exact=exact,
        max_diff=float(error.max()),
        equal_rows=int((error == 0).all(axis=1).sum()),
        rows=len(joined),
        coverage=meta["coverage"],
        cutoff=meta["cutoff"],
        source_hashes=meta["result_evidence_sha256"],
    )
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    build()

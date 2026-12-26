"""race_net2 の材料の前に、1999〜2006 年のレースを足す(2026-12-25・研究用)。当日のオッズは入力に使わない。

2007 年以降の行は race_net2 の材料と 1 バイトも変えない(本番の入力と同じまま)。違いは「学ぶ年」だけになる。
- 1999〜2006 年の行は 1999 年からの表(stable_base1999 の rows-v1 と S・K)で作る。式・尺度・0/1 の列の値は race_net2 の材料と同じ。
- 過去走の表は 1999 年から。2007 年より前の SED は原本から、本番と同じ読み方(sk_serving.archived_sed)で作る。
- run_pool の runs・tensors は 2007 年の固定と尺度の 2 か所だけを、計算の間だけ差し替える。
- 確かめ:同じ道具で CHECK 年の行を作り直すと、race_net2 の材料と一致する。
- その時代に無いもの(調教 CHA・CYB の指数・10 時オッズ・土台の予測との差)は欠けのまま(今の 2007〜10 年の行と同じ扱い)。

    live/.venv/bin/python -m scripts.stable_base2007.race_net_early sed
    live/.venv/bin/python -m scripts.stable_base2007.race_net_early check
    live/.venv/bin/python -m scripts.stable_base2007.race_net_early build
    live/.venv/bin/python -m scripts.stable_base2007.race_net_early try --name s2000 --year 2021 --seed 1 --set '{"since": 2000}'   # 2021 年まで
"""

from __future__ import annotations

import argparse
import datetime as dt
import inspect
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.jrdb_morning184.common import file_sha
from scripts.stable_base1999 import develop_history as H9
from scripts.validation_ledger import ROOT

from . import ability as A
from . import develop
from . import place_stage as P
from . import race_net as N
from . import race_net2 as N2
from . import run_deep as D
from . import run_pool as RP
from . import sk_serving
from .build import require

HOME, NOW = ROOT / "artifacts/stable-base2007/race-net2-1999", N2.HOME
SED = HOME / "sed-1999.parquet"
YEARS, CHECK = range(1999, 2007), 2013
KEY = N.KEY


# ---------------------------------------------------------------- the past runs since 1999
def _sed(year):
    return sk_serving.archived_sed(dt.date(year, 1, 1), dt.date(year, 12, 31))


def sed():
    require(not SED.exists(), "EARLY_SED_EXISTS")
    HOME.mkdir(parents=True, exist_ok=True)
    now = pd.read_parquet(RP.SED)
    with ProcessPoolExecutor(4) as pool:
        early = list(pool.map(_sed, YEARS))
        again = pool.submit(_sed, 2007).result()  # the same reading gives the present table
    old = now.loc[now.race_date.str[:4].eq("2007")].reset_index(drop=True)
    require(list(again) == list(now) and again.sort_values(KEY).reset_index(drop=True).equals(old.sort_values(KEY).reset_index(drop=True).astype(again.dtypes)), "EARLY_SED_2007")
    out = pd.concat([*early, now], ignore_index=True)
    require(not out.duplicated(KEY).any(), "EARLY_SED_KEYS")
    out.to_parquet(SED, index=False)
    return {str(k): int(v) for k, v in out.race_date.str[:4].value_counts().sort_index().items() if k < "2009"}


def changed(function, old, new, **names):
    """The function of run_pool with one expression of its text replaced."""
    text = inspect.getsource(function)
    require(text.count(old) == 1, "EARLY_TEXT")
    space = dict(vars(RP)) | names
    exec(compile(text.replace(old, new), RP.__file__, "exec"), space)  # noqa: S102 - our own source
    return space[function.__name__]


def tables(data):
    """(the past runs since 1999, run_pool.tensors on the scale of the runs since 2007)."""
    runs = changed(RP.runs, '"2007-01-01"', '"1999-01-01"', SED=SED)
    with patch.object(RP, "runs", runs):
        r = D.table(data)
    scale = {"idm": 10, "soten": 10, "ten": 10, "agari": 10, "pace": 10}
    late = r.loc[r.race_date.astype(str).ge("2007-01-01")]
    raw = np.stack([(late[i].to_numpy(float) - (45 if i in ("idm",) else 0)) / scale.get(i, 1) for i in RP.ITEMS], axis=1)
    return r, changed(RP.tensors, "(raw - np.nanmean(raw, 0)) / np.nanstd(raw, 0)", "(raw - SCALE[0]) / SCALE[1]", SCALE=(np.nanmean(raw, 0), np.nanstd(raw, 0)), RUNS=N2.RUNS)


# ---------------------------------------------------------------- the rows
def material(m, r, tensors):
    """({part: array}, rows) of the runners, exactly as race_net2.build makes them."""
    note = json.loads((NOW / "material.json").read_text())
    with patch.object(RP, "RUNS", N2.RUNS):
        value, _, context, there = tensors(m, r)
        i, seen = D.at(m, r)
        require(np.array_equal(seen, there > 0), "EARLY_RUNS")
        raw = np.concatenate([r[D.OWN].to_numpy(float)[i], D.rivals(r, i, seen, A.days(m.race_date) - D.K.LAG_DAYS)], axis=2)
    level, own = N2.levels(m, r, i, seen, A.runs(since="1999-01-01"))
    raw = np.concatenate([raw, level], axis=2)
    raw[~seen] = np.nan
    mean, width = (np.asarray(v) for v in note["scale"])
    scaled = np.clip((raw - mean) / width, -4, 4)
    new, k = np.where(np.isfinite(scaled) & seen[..., None], scaled, 0), len(D.NEW)
    require(note["columns"] == [*N.numbers(), "ability"], "EARLY_COLUMNS")
    out = {"r": np.concatenate([value, new[..., :k], context, N.today(m, r.distance.to_numpy(float)[i], seen), new[..., k:]], axis=2).astype("float16"),
           "t": there, "x": np.column_stack([N.table(m), own.astype("float32")]), "c": N.flags(m, dict(note["kinds"]))}
    rows = pd.concat([m[["race_date", *KEY, "horse_number", "finish_order", "win", "top3"]].astype({"race_date": str}), N2.answers(m)], axis=1)
    return out, rows


def early():
    rows, _ = develop._load(H9.TABLES["1999"])
    m = H9._with_sk(rows.loc[rows.race_date.astype(str).lt("2007-01-01")].reset_index(drop=True), "1999")[0]
    return m.assign(race_id=m.race_id.astype(str), horse_id=m.horse_id.astype(str)).sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)


def check():
    """The rows of one present year made again by these tools, against the present material."""
    data, _ = P.frame()
    m = N.rows()
    on = m.race_date.astype(str).str[:4].eq(str(CHECK)).to_numpy()
    made, rows = material(m[on].reset_index(drop=True), *tables(data))
    at = np.flatnonzero(on)
    require((np.diff(at) == 1).all(), "EARLY_CHECK_ROWS")
    out = {}
    for p in N2.PARTS:
        a, b = np.load(NOW / f"{p}.npy", mmap_mode="r")[at[0]:at[-1] + 1].astype(float), made[p].astype(float)
        d = np.abs(np.nan_to_num(a, nan=-99) - np.nan_to_num(b, nan=-99))
        out[p] = {"differ": float((d > 0).mean()), "most": float(d.max())}
        if p == "r":
            out["r_items_differ"] = [round(float(v), 5) for v in (d > 1e-3).mean((0, 1))]
    old = pd.read_parquet(NOW / "rows.parquet").iloc[at].reset_index(drop=True)
    return out | {"rows_equal": bool(old.equals(rows))}


def build():
    require(SED.exists() and not (HOME / "material.json").exists(), "EARLY_EXISTS")
    data, _ = P.frame()
    m = early()
    made, rows = material(m, *tables(data))
    for p in N2.PARTS:
        now = np.load(NOW / f"{p}.npy", mmap_mode="r")
        require(now.shape[1:] == made[p].shape[1:], f"EARLY_SHAPE_{p}")
        out = np.lib.format.open_memmap(HOME / f"{p}.npy", "w+", now.dtype, (len(m) + len(now), *now.shape[1:]))
        out[:len(m)], out[len(m):] = made[p], now
        out.flush()
    late = pd.read_parquet(NOW / "rows.parquet")
    pd.concat([rows.astype(late.dtypes), late], ignore_index=True).to_parquet(HOME / "rows.parquet", index=False)
    old = json.loads((NOW / "material.json").read_text())
    x, seen = made["x"], made["t"] > 0
    year = rows.race_date.str[:4].to_numpy()
    note = {**{k: old[k] for k in ("columns", "kinds", "scale")}, "rows": len(m) + len(late), "early_rows": len(m), "early_races": int(m.race_id.nunique()),
            "early_missing": {y: round(float(np.isnan(x[year == y]).mean()), 4) for y in sorted(set(year))}, "early_runs": {y: round(float(seen[year == y][:, :8].sum(1).mean()), 2) for y in sorted(set(year))},
            "present": file_sha(NOW / "material.json"), "sed": file_sha(SED), "files": {p: file_sha(HOME / f"{p}.npy") for p in N2.PARTS} | {"rows": file_sha(HOME / "rows.parquet")}}
    (HOME / "material.json").write_text(json.dumps(note, ensure_ascii=False, indent=1))
    return {k: note[k] for k in ("rows", "early_rows", "early_races", "early_missing", "early_runs")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for k in ("sed", "check", "build"):
        sub.add_parser(k)
    f = sub.add_parser("try")
    f.add_argument("--name", required=True)
    f.add_argument("--year", type=int, required=True)
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--set", type=json.loads, default={})
    a = p.parse_args(argv)
    if a.command != "try":
        print(json.dumps({"sed": sed, "check": check, "build": build}[a.command](), indent=1))
        return
    require(a.year <= 2021, "EARLY_LATER_YEARS_ARE_NOT_TRIED")
    print(json.dumps(N2.fit(a.name, a.year, a.seed, {"level": 1, "ability": 1, **a.set}, home=HOME)), flush=True)


if __name__ == "__main__":
    main()

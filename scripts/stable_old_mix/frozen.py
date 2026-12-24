"""旧モデルの材料のうち、固定しておく部分(2026-12-20 まで)。1 回だけ作り、封をして使う。

    live/.venv/bin/python -m scripts.stable_old_mix.frozen dump --output <どこか>       # DB から読むだけ(2026-11-08 まで)
    live/.venv/bin/python -m scripts.stable_old_mix.frozen build --tables <同じ> --output artifacts/stable-old-mix/frozen-v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
from horseracing_features.loader import Frames

from scripts.jrdb_morning184 import common as c

from . import frames as F

ROOT = c.ROOT
THROUGH = dt.date(2026, 12, 20)  # the last race day inside the frozen part
SCHEMA = "stable-old-mix-frozen-v1"
RELEASES = ROOT / "artifacts/source-exclusive180/stable-forecast/releases"
FILES = {*(f"{n}.parquet" for n in F.TABLES), "maps.json"}


def dump(output):
    """The four tables of the database through 2026-11-08, read only."""
    import sqlalchemy as sa
    from horseracing_features.loader import load_frames
    from sqlalchemy.orm import Session

    url = next(line.split("=", 1)[1].strip().strip('"') for line in (ROOT / "scripts/stack.sh").read_text().splitlines() if line.startswith("DB_URL="))
    output.mkdir(parents=True)
    with Session(sa.create_engine(url)) as session:
        session.execute(sa.text("set transaction read only"))
        found = load_frames(session, end_date=F.BASE_THROUGH)
    runners = set(found.race_horses.horse_id)
    for name in F.TABLES:
        t = getattr(found, name)
        (t.loc[t.horse_id.isin(runners)] if name == "horses" else t).to_parquet(output / f"{name}.parquet", index=False)


def codes(frames, runs, trainers):
    """{"jockey", "trainer"}: {the supplier's code: the id the models learned}, from the runs that both know; the latest year decides."""
    day, out = frames.races.set_index("race_id").race_date, {}
    for kind, theirs in (("jockey", runs), ("trainer", trainers)):
        own = f"{kind}_id"
        t = frames.race_horses[["race_id", "horse_id", own]].merge(theirs[["race_id", "horse_id", own]].rename(columns={own: "code"}), on=["race_id", "horse_id"]).dropna()
        t = t.assign(code=t.code.str.rsplit(":", n=1).str[1], recent=t.race_id.map(day).ge("2026-01-01"))
        n = t.groupby(["recent", "code", own]).size().rename("n").reset_index().sort_values(["recent", "n"])
        c.require(n.groupby(["recent", "code"]).n.max().sum() / len(t) > .999, "OLD_MIX_CODES")
        out[kind] = n.drop_duplicates("code", keep="last").set_index("code")[own].to_dict()
    return out


def build(tables, output, *, now=None, through=THROUGH):
    now = now or dt.datetime.now(dt.UTC)
    base = F.one_row_each(Frames(**{n: pd.read_parquet(tables / f"{n}.parquet") for n in F.TABLES}))
    v42, v50 = (next(RELEASES.glob(p)) for p in ("jrdb-stable-pl-flat-run-reading-v42/2026-07-01/runs.parquet", "jrdb-stable-pl-flat-people-v50/2026-07-01/trainers.parquet"))
    people = codes(base, pd.read_parquet(v42, columns=["race_id", "horse_id", "jockey_id"]), pd.read_parquet(v50))
    files, both = F.saved(ROOT, F.BASE_THROUGH, through, now), []
    described = base.horses.set_index("horse_id")
    for day, found in files.items():
        for horse, h in F.master(found["UKC"].raw, day).items():
            if horse in described.index:
                both += [(k, getattr(h, k), described.at[horse, k]) for k in F.NAMES]
    names = F.spellings(base.horses, both)
    known, before, parts = set(base.horses.horse_id), set(base.race_horses.horse_id[base.race_horses.entry_status.eq("started")]), []
    for day, found in files.items():
        parts.append(F.past_day(found, day, names, people, known, before))
        known |= set(parts[-1][3].horse_id) if len(parts[-1][3]) else set()
        before |= set(parts[-1][1].horse_id[parts[-1][1].entry_status.eq("started")])
    whole = F.added(base, parts)
    output.mkdir(parents=True)
    for name in F.TABLES:
        getattr(whole, name).to_parquet(output / f"{name}.parquet", index=False)
    (output / "maps.json").write_text(json.dumps({"people": people, "names": names[0], "lines": names[1]}, ensure_ascii=False, sort_keys=True))
    record = c.seal({"schema": SCHEMA, "through": through.isoformat(), "database_through": F.BASE_THROUGH.isoformat(), "days": [d.isoformat() for d in files],
                     "files": {n: c.file_sha(output / n) for n in sorted(FILES)}}, "frozen_sha")
    (output / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    return record


def load(folder):
    """(record, frames, names, people); every file is checked."""
    record = c.sealed(c.read(Path(folder) / "manifest.json"), "frozen_sha")
    c.require(record["schema"] == SCHEMA and set(record["files"]) == FILES and all(c.file_sha(Path(folder) / n) == v for n, v in record["files"].items()), "OLD_MIX_FROZEN")
    maps = json.loads((Path(folder) / "maps.json").read_text())
    tables = {n: pd.read_parquet(Path(folder) / f"{n}.parquet") for n in F.TABLES}
    corners = tables["race_results"].corner_orders  # the feature code only reads lists
    tables["race_results"]["corner_orders"] = pd.Series([v if v is None else list(v) for v in corners], index=corners.index, dtype=object)
    return record, Frames(**tables), (maps["names"], maps["lines"]), maps["people"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("dump").add_argument("--output", type=Path, required=True)
    b = sub.add_parser("build")
    b.add_argument("--tables", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--through", type=dt.date.fromisoformat, default=THROUGH)
    a = p.parse_args(argv)
    if a.command == "dump":
        dump(a.output)
    else:
        r = build(a.tables, a.output, through=a.through)
        print(r["frozen_sha"], r["days"])


if __name__ == "__main__":
    main()

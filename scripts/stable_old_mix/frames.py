"""旧モデルの材料(4 つの表)。DB は本番では読まない。

- 2026-11-08 までは、DB から 1 回だけ書き出した表(`base`)。それより後は、常駐の保存(jrdb-archive200)の BAC・KYI・UKC・SED・KAB から作る。
  11 月の供給元の切り替え後の DB は、騎手・調教師・人気・脚質が空で、クラス・馬場・コースの書き方も違うので使わない。
- 馬の ID は、netkeiba の仮の ID(`nk:` + 正規の 10 桁)を正規の ID に直してそろえる。騎手と調教師は、旧モデルが学んだときの ID に直す。
- 当日の馬場と天候は、KAB の予想(前日 19 時ごろ)。馬体重は「まだ分からない」として扱う。当日のオッズは読まない。
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
from horseracing_features.loader import Frames
from horseracing_scrape.jrdb import normalize as nz
from horseracing_scrape.jrdb import vocab
from horseracing_scrape.jrdb.decode import decode_file
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout import layout_for
from horseracing_scrape.jrdb.models import JrdbFileMeta

from scripts.jrdb_archive200 import candidate_sources, morning_dataset
from scripts.jrdb_morning184.common import ROOT, file_sha, read, require

BASE_THROUGH = dt.date(2026, 11, 8)
TABLES = ("races", "race_horses", "race_results", "horses")
KINDS = ("BAC", "KYI", "UKC", "SED", "KAB")
CARDS = ("BAC", "KYI", "UKC")  # what a race day cannot do without
BEFORE = (*CARDS, "KAB")  # what is read of the day to forecast; the forecast of the going only comes on Saturday evenings
NIGHT = ROOT / "artifacts/roi_loop/timed-v1/live"  # the cards that specs/211 freezes at 23:30 of the evening before
CLASS = {"A1": "新馬", "A2": "未出走", "A3": "未勝利", "04": "1勝", "05": "1勝", "08": "2勝", "09": "2勝", "10": "2勝", "15": "3勝", "16": "3勝", "OP": "オープン"}
STATUS = {0: "finished", 3: "stopped", 4: "disqualified", 5: "finished", 6: "finished"}
SCRATCHED = {1: "cancelled", 2: "excluded"}
KAB_LENGTH = 70
NAMES = ("sire_name", "dam_name", "damsire_name", "owner_name", "breeder_name")


# ---------------------------------------------------------------- the frozen part
def canonical(ids):
    """`nk:` + ten digits is the registered number itself."""
    text = ids.astype(object)
    return text.where(~ids.astype(str).str.fullmatch(r"nk:\d{10}"), ids.astype(str).str[3:]).astype(ids.dtype)


def one_row_each(frames):
    """The same four tables with one row per horse and race, all under the registered number."""
    rh, rr, h = (t.assign(horse_id=canonical(t.horse_id)) for t in (frames.race_horses, frames.race_results, frames.horses))
    key = ["race_id", "horse_id"]
    h = h.groupby("horse_id", sort=False).first().reset_index()  # the first known value of each column
    for c in ("sire_line", "damsire_line"):  # raw supplier codes came in with the change of supplier; the models never saw them
        h[c] = h[c].where(h[c].isin(vocab.LINE_FAMILIES))
    return Frames(races=frames.races.reset_index(drop=True), race_horses=rh.drop_duplicates(key).reset_index(drop=True),
                  race_results=rr.drop_duplicates(key).reset_index(drop=True), horses=h[list(frames.horses)])


def plain(name):
    """A name without the country in brackets, width or blanks: how the two suppliers' spellings meet."""
    return None if name is None or name != name else re.sub(r"\(.*?\)|\s", "", unicodedata.normalize("NFKC", str(name)))


def spellings(horses, both=()):
    """{column: {plain name: the spelling that most horses of the frozen part have}} and the line of each sire's name.
    `both`: (column, the supplier's name, the frozen part's name) of horses that both know: foreign sires are written in another script."""
    out = {}
    for c in NAMES:
        seen = horses[c].dropna().value_counts()
        out[c] = seen.rename_axis("name").reset_index(name="n").assign(plain=lambda t: t.name.map(plain)).drop_duplicates("plain").set_index("plain").name.to_dict()
    pairs = pd.DataFrame(both, columns=["column", "theirs", "ours"]).dropna()
    pairs = pairs.assign(theirs=pairs.theirs.map(plain)).value_counts().reset_index().drop_duplicates(["column", "theirs"])
    for c, t in pairs.groupby("column"):
        out[c] |= dict(zip(t.theirs, t.ours, strict=True))
    lines = {}
    for name, line in (("sire_name", "sire_line"), ("damsire_name", "damsire_line")):
        t = horses[[name, line]].dropna().value_counts().reset_index().drop_duplicates(name)
        lines[line] = t.set_index(name)[line].to_dict()
    return out, lines


# ---------------------------------------------------------------- one saved day
def decoded(kind, raw, day):
    layout = layout_for(kind, None)
    meta = JrdbFileMeta(kind=kind, version=None, data_date=day, variant="daily", sha256="", size=len(raw), record_length=layout.record_length)
    found = decode_file(raw, meta, profile="jrdb_canonical")
    require(found.rows and not found.rejected_rows, f"OLD_MIX_{kind}")
    return found.rows


def _race(key, day):
    race = race_id_from_key(key, file_year=day.year)
    require(race is not None, "OLD_MIX_RACE_ID")
    return race


def _number(v):
    return np.nan if v is None else float(v)


def forecast_going(raw, day):
    """{meeting (ten digits): (weather, turf, dirt)} as forecast the evening before; a blank stays unknown."""
    out = {}
    for line in raw.split(b"\r\n"):
        if not line.strip():
            continue
        require(len(line) == KAB_LENGTH and line[6:14].decode() == f"{day:%Y%m%d}", "OLD_MIX_KAB")
        key = line[:6].decode()
        meeting = f"{day.year}{key[:2]}{int(key[4]):02d}{int(key[5], 16):02d}"
        code = [line[a:b].decode().strip() for a, b in ((21, 22), (22, 24), (42, 44))]
        out[meeting] = (nz.weather_from_code(int(code[0] or 0)), *(GOING.get(c) for c in code[1:]))
    return out


GOING = {"1": "良", "2": "稍", "3": "重", "4": "不", **{f"{a}{b}": g for a, g in enumerate("良稍重不", 1) for b in "012"}}


def program(raw, day):
    """races of one day from BAC, without going and weather."""
    rows = [{"race_id": _race(p.key, day), "race_date": pd.Timestamp(p.race_date), "venue_code": p.key.venue, "distance": p.distance,
             "track_type": nz.track_from_code(p.track_code), "going": None, "weather": None, "race_class": CLASS.get(p.joken_code or ""),
             "race_number": p.key.r, "prize_money": _number(p.prizes_man[0])} for p in decoded("BAC", raw, day) if p.race_date == day]
    require(rows, "OLD_MIX_BAC_DAY")
    return pd.DataFrame(rows)


def cards(raw, horses, people, day):
    """race_horses of one day from KYI. `horses`: UKC's {id: record}; `people`: the ids that the models learned."""
    rows = []
    for e in decoded("KYI", raw, day):
        horse = horse_id_from_blood_no(e.blood_reg_no, race_year=day.year)
        birth = horses[horse].birth_date.year if horse in horses and horses[horse].birth_date else int(horse[:4])
        rows.append({"race_id": _race(e.key, day), "horse_id": horse, "age": day.year - birth, "sex": nz.sex_from_code(e.sex_code), "frame": e.frame,
                     "horse_number": e.horse_number, "jockey_id": people["jockey"].get(e.jockey_code), "trainer_id": people["trainer"].get(e.trainer_code),
                     "weight": np.nan, "weight_diff": np.nan, "jockey_weight": _number(e.carried_weight), "entry_status": "cancelled" if e.cancelled else "started",
                     "running_style": None, "popularity": np.nan, "odds": np.nan})
    return pd.DataFrame(rows)


def master(raw, day):
    return {horse_id_from_blood_no(h.blood_reg_no, race_year=day.year, birth_date=h.birth_date): h for h in decoded("UKC", raw, day)}


def new_horses(found, known, names, lines):
    """horses that the frozen part does not have, in its spellings."""
    out, translate = [], vocab.load_translator()
    for horse, h in found.items():
        if horse in known:
            continue
        row = {"horse_id": horse, "sire_id": None, "dam_id": None, "damsire_id": None, **{c: names[c].get(plain(getattr(h, c)), getattr(h, c)) for c in NAMES}}
        codes = h.line_codes or (None, None)
        for (line, name), code in zip((("sire_line", "sire_name"), ("damsire_line", "damsire_name")), codes, strict=True):
            row[line] = lines[line].get(row[name]) or translate.line_family(code)
        out.append(row)
    return pd.DataFrame(out)


def finished(raw, races, rows, people, day, before):
    """(races, race_horses, race_results) of a day whose results are in. SED tells who really ran, rode and at what weight.
    `before`: the horses that had run before the day (an empty change of weight is no change for them, unknown for a first run)."""
    found, translate = defaultdict(list), vocab.load_translator()
    for r in decoded("SED", raw, day):
        found[_race(r.key, day)].append((horse_id_from_blood_no(r.blood_reg_no, race_year=day.year), r))
    lacking = [{"race_id": race, "race_date": pd.Timestamp(day), "venue_code": r.key.venue, "distance": r.distance, "track_type": nz.track_from_code(r.track_code), "going": None,
                "weather": None, "race_class": CLASS.get(r.joken_code or ""), "race_number": r.key.r, "prize_money": np.nan}
               for race, ((_, r), *_) in found.items() if race not in set(races.race_id)]  # a program file saved before it was complete
    races = pd.concat([races, pd.DataFrame(lacking)], ignore_index=True) if lacking else races
    races, rows, results = races.set_index("race_id"), rows.set_index(["race_id", "horse_id"]), []
    for race, runners in found.items():
        for column, values in (("going", [nz.going_from_code(r.going_code) for _, r in runners]), ("weather", [nz.weather_from_code(r.weather_code) for _, r in runners])):
            seen = pd.Series(values, dtype=object).dropna().value_counts()
            races.loc[race, column] = min(seen.index, key=lambda v: (-seen[v], v)) if len(seen) else None
        ran = [(h, r) for h, r in runners if (r.abnormal_code or 0) not in SCRATCHED]
        best = min((r.finish_time for _, r in ran if r.finish_time and r.finish_order == 1), default=None)
        second = min((r.finish_time for _, r in ran if r.finish_time and (r.finish_order or 0) > 1), default=None)
        short = races.loc[race, "distance"] == 1200 and races.loc[race, "track_type"] in ("芝", "ダ")
        for horse, r in runners:
            at, code = (race, horse), r.abnormal_code or 0
            require(at in rows.index, "OLD_MIX_SED_RUNNER")
            rows.loc[at, "entry_status"] = SCRATCHED.get(code, "started")
            if code in SCRATCHED:
                continue
            change = 0 if r.weight_diff is None and r.weight and horse in before else r.weight_diff
            rows.loc[at, ["weight", "weight_diff", "jockey_weight", "popularity", "odds"]] = [
                _number(v) for v in (r.weight, change, r.jockey_weight, r.final_win_popularity, r.final_win_odds)]
            if (rider := people["jockey"].get(r.jockey_code)) is not None:
                rows.loc[at, "jockey_id"] = rider
            style, corners = r.style_inputs
            rows.loc[at, "running_style"] = translate.style_label(style, corners, r.finish_order or None, len(ran))
            time, gap = r.finish_time or None, None
            if time is not None and best is not None:
                gap = time - best if r.finish_order != 1 else (best - second if second is not None else None)
            last = r.last_3f or None
            results.append({"race_id": race, "horse_id": horse, "finish_order": _number(r.finish_order or None), "last_3f": _number(last), "result_status": STATUS[code],
                            "finish_time": time, "finish_time_diff": gap, "corner_orders": [str(c) for c in corners] or None,
                            "first_3f": round(time.total_seconds() - float(last), 1) if short and time is not None and last is not None else np.nan})
    return races.reset_index(), rows.reset_index(), pd.DataFrame(results)


# ---------------------------------------------------------------- the saved files
def saved(root, after, until, cutoff):
    """{day: {kind: the newest version that had arrived by `cutoff`}} for the days in (after, until]."""
    def include(record):
        day = record.get("day")
        return record["kind"] in {*KINDS, "PACI"} and record["variant"] == "daily" and day is not None and after.isoformat() < day <= until.isoformat()

    versions, out = defaultdict(list), defaultdict(dict)
    for _, members in candidate_sources.archive_members(root, set(KINDS), lambda _: False, include=include):
        for m in members:
            versions[m.day, m.kind].append(m)
    for (day, kind), group in versions.items():
        newest = morning_dataset.latest_before(group, cutoff)
        if newest is not None:
            out[day][kind] = newest
    out[until] = {**out[until], **night(until, cutoff)}
    return {day: found for day, found in sorted(out.items()) if found}


def night(day, cutoff):
    """{kind: the cards of `day` that specs/211 froze the evening before}; empty when it did not."""
    path = NIGHT / day.isoformat() / "day.json"
    if not path.is_file():
        return {}
    out = {}
    for kind, f in read(path)["bundle"]["files"].items():
        file, at = path.parent / f["file"], dt.datetime.fromisoformat(f["received_at"])
        if kind in CARDS and at <= cutoff:
            require(file_sha(file) == f["sha256"], "OLD_MIX_NIGHT_CARDS")
            out[kind] = candidate_sources.Member(kind=kind, day=day, raw=file.read_bytes(), source_id=f"timed-v1/{day}/{f['file']}", variant="daily",
                                                 acquired_at=at.isoformat(), available_at=at.isoformat(), raw_sha256=f["sha256"])
    return out


# ---------------------------------------------------------------- the frozen part and the days after it, together
def _settled(t, like):
    """The dtypes of the frozen table, so that a day's rows never change them."""
    for c in like:
        if str(like[c].dtype).startswith(("datetime", "timedelta")):
            t[c] = t[c].astype(like[c].dtype)
        elif like[c].dtype.kind in "fi":
            t[c] = t[c].astype(float)
        elif like[c].dtype != object:
            t[c] = t[c].astype(like[c].dtype)
    return t[list(like)]


def added(frames, parts):
    """`frames` with more days; parts: [(races, race_horses, race_results or None, new horses)]."""
    out = {}
    for name, i in (("races", 0), ("race_horses", 1), ("race_results", 2), ("horses", 3)):
        have = getattr(frames, name)
        more = [p[i] for p in parts if p[i] is not None and len(p[i])]
        out[name] = pd.concat([have, *(_settled(m.copy(), have) for m in more)], ignore_index=True) if more else have
    out["horses"] = out["horses"].drop_duplicates("horse_id").reset_index(drop=True)
    return Frames(**out)


def past_day(files, day, names, people, known, before):
    """The parts of a finished day. `known`: horses already described; `before`: horses that had run."""
    found = master(files["UKC"].raw, day)
    races, rows, results = finished(files["SED"].raw, program(files["BAC"].raw, day), cards(files["KYI"].raw, found, people, day), people, day, before)
    return races, rows, results, new_horses(found, known, *names)


def race_day(files, day, names, people, known):
    """The parts of the day to forecast: the program, the cards and the forecast of the going. No price, no weight, no result."""
    found, races, going = master(files["UKC"].raw, day), program(files["BAC"].raw, day), forecast_going(files["KAB"].raw, day) if "KAB" in files else {}
    said = [going.get(r[:10], (None, None, None)) for r in races.race_id]
    races["weather"] = pd.Series([g[0] for g in said], dtype=object)
    races["going"] = pd.Series([g[2] if t == "ダ" else g[1] for g, t in zip(said, races.track_type, strict=True)], dtype=object)
    return races, cards(files["KYI"].raw, found, people, day), None, new_horses(found, known, *names)


def through(frames, names, people, root, day, cutoff, after):
    """(the frames of `day`'s forecast, {day: what is lacking}, the files read). Raises when the day itself cannot be described."""
    files, missing, read = saved(root, after, day, cutoff), {}, []
    require(set(CARDS) <= set(files.get(day, {})), "OLD_MIX_DAY_FILES")
    known, before, parts = set(frames.horses.horse_id), set(frames.race_horses.horse_id[frames.race_horses.entry_status.eq("started")]), []
    for d, found in files.items():
        if d < day and not {"BAC", "KYI", "UKC", "SED"} <= set(found):
            missing[d] = "OLD_MIX_FILES_MISSING"
            continue
        part = past_day(found, d, names, people, known, before) if d < day else race_day(found, d, names, people, known)
        parts.append(part)
        known |= set(part[3].horse_id) if len(part[3]) else set()
        before |= set(part[1].horse_id[part[1].entry_status.eq("started")])
        read += [morning_dataset.reference(found[k]) for k in sorted(found) if d < day or k in BEFORE]
    return added(frames, parts), missing, read

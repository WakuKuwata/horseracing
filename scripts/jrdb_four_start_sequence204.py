"""Compare averaged and chronological representations of the same four prior starts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.decode import decode_field
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.layout.sed import LAYOUT
from scripts import jrdb_204_error_attribution as attribution
from scripts import jrdb_pedigree_profile_retrain as prior
from scripts.jrdb_loop_probe197 import common as sed
from horseracing_training.jrdb_feature_cycle179.records import identity_sha

C, E, O, BASE, W = prior.C, prior.E, prior.O, prior.BASE, prior.W
HISTORY = C.ROOT / "artifacts/sk-race-set210"
OUT = C.ROOT / "artifacts/sk-10am-four-start-sequence204-20261126"
REG, SELECTION, REPORT, PREP = (OUT / name for name in ("registration.json", "selection.json", "report.json", "inputs.json"))
ATR = attribution.OUT / "ten-am.json"
CLOCK = C.ROOT / "artifacts/sk-10am-clock-pretrain-20261124/clock-evidence.json"
CANON = C.ROOT / "artifacts/source-exclusive180/dataset-base"
SLOTS = (4, 3, 2, 1)
ARMS = ("unordered", "chronological")
SEEDS = (1, 2, 3)
INNER, OUTER = (2022, 2023), (2024, 2025, 2026)
EPOCHS = (1, 2, 4, 8)
WORKERS = 4
HIDDEN = 16
MAX_HORSES = 18
BATCH = 128
BOUND = .30
PENALTY = .02
CONTEXT = ("distance", "is_turf", "log_market", "log_base")
KEYS = ["race_id", "horse_id", "race_date"]

sys.path.insert(0, str(HISTORY / "runtime"))
import torch
from torch import nn
from torch.nn import functional as F


def clock_sources(reg):
    evidence = C.read(E.verified(reg["clock_evidence"]))
    earlier = pd.read_parquet(E.verified(evidence["clock_labels"]), columns=KEYS + ["finish_seconds", "reference_last_day"])
    assert earlier.reference_last_day.lt(earlier.race_date).all()
    earlier = earlier.drop(columns=["reference_last_day"])
    watermark = C.read(E.verified(reg["raw_provenance"]))
    assert watermark["canonical_raw_watermark_sha"] == identity_sha(watermark["canonical_raw_watermark"])
    allowed = {m["data_date"]: m["sha256"] for m in watermark["canonical_raw_watermark"]
               if m["kind"] == "SED" and m["source"] == "jrdb" and m["bytes_verified"] is True}
    files = []
    outcomes = []
    time_field = next(f for f in LAYOUT.fields if f.name == "finish_time")
    for item in E.read(E.verified(reg["selected_files"])):
        rec = item["receipt"]
        stamp = rec["data_date"]
        if not ("2026-01-01" <= stamp <= "2026-11-01"):
            continue
        assert (rec["kind"], rec["source"], rec["edition"]) == ("SED", "jrdb", "formal")
        assert rec["selected"] and item["receipt_sha"] == identity_sha(rec)
        assert allowed[stamp] == rec["sha256"]
        path = E.verified({"path": item["path"], "sha256": rec["sha256"]})
        files.append({"day": stamp, "sha256": rec["sha256"], "path": str(path)})
        day = dt.date.fromisoformat(stamp)
        for line, data in enumerate(sed.records("SED", path), 1):
            race_id, horse_id = sed.race_and_horse(data, day)
            number, position, abnormal, distance = (sed.number(data, offset, width) for offset, width in ((9, 2), (141, 2), (143, 1), (63, 4)))
            if (race_id is None or horse_id is None or data[18:26] != day.strftime("%Y%m%d").encode()
                    or not np.isfinite([number, position, distance]).all() or position <= 0
                    or np.isfinite(abnormal) and abnormal not in (0, 5, 6)):
                continue
            try:
                finish = decode_field(data, time_field, line)
            except JrdbDecodeError:
                continue
            if finish is not None and finish.total_seconds() > 0:
                outcomes.append((race_id, horse_id, stamp, int(number), int(position), int(distance), finish.total_seconds()))
    raw = pd.DataFrame(outcomes, columns=KEYS + ["horse_number", "finish_order", "distance", "finish_seconds"])
    verified = pd.read_parquet(E.verified(evidence["canonical_results"]),
                               columns=KEYS + ["horse_number", "finish_order", "distance", "result_status"],
                               filters=[("race_date", ">=", "2026-01-01"), ("race_date", "<=", "2026-11-01")])
    paired = raw.merge(verified, on=KEYS + ["horse_number", "finish_order", "distance"], validate="one_to_one")
    usable = paired.result_status.eq("finished") & paired.distance.div(paired.finish_seconds).between(8, 24)
    clock = pd.concat([earlier, paired.loc[usable, KEYS + ["finish_seconds"]]], ignore_index=True)
    assert not clock.duplicated(["horse_id", "race_date"]).any()
    assert files and len({r["day"] for r in files}) == len(files) and usable.sum() > 10000
    return clock.set_index(["horse_id", "race_date"]).finish_seconds, {"raw_2026": files, "validated_2026_clock_rows": int(usable.sum())}


def register():
    hist = C.read(HISTORY / "registration.json")
    markets = C.sealed(C.read(ATR), "report_sha")
    E.verified(hist["history_code"])
    E.verified(markets["stage_predictions"])
    old_fields = [s.removeprefix("past_1_") for s in hist["features"] if s.startswith("past_1_")]
    measured = [s for s in old_fields if s not in ("official_grade", "official_win")] + ["clock_sec_per_km"]
    assert len(measured) == 13 and all(f"past_{slot}_{field}" in hist["features"] for slot in SLOTS for field in measured[:-1])
    torch_path = Path(torch.__file__).resolve()
    assert torch_path.is_relative_to(HISTORY / "runtime")
    C.write(REG, C.seal({
        "status": "REGISTERED_BEFORE_FITS", "at": dt.datetime.now(dt.UTC).isoformat(),
        "code": E.as_ref(__file__), "history_registration": E.as_ref(HISTORY / "registration.json"),
        "history_sources": hist["data"], "annual_attribution": E.as_ref(ATR),
        "clock_evidence": E.as_ref(CLOCK), "raw_provenance": E.as_ref(CANON / "provenance.json"),
        "selected_files": E.as_ref(CANON / "selected-files.json"),
        "torch": {"version": str(torch.__version__), "source": E.as_ref(torch_path), "device": "cpu"},
        "raw_per_start_columns": measured, "context_columns": list(CONTEXT),
        "scope": "same six thousand two hundred forty-nine 10:00 races; JRDB results min seven days before each target",
        "arms": list(ARMS), "matched_parameter_count": True,
        "source_omitted": "two JRA retrospective graded-race fields lack point-in-time byte evidence",
        "years_selection": list(INNER), "years_evaluation": list(OUTER), "seeds": list(SEEDS),
        "checkpoints": list(EPOCHS), "selection_rule": "min pooled winner NLL of the two candidates averaged equally, same stopping epoch for both, seed 1",
        "head": "learn raw logit residual over archived annual winner/112/market blend, preserve race mass, retain same final calibration",
        "hyperparameters": {"hidden": HIDDEN, "batch": BATCH, "bound": BOUND, "l2": PENALTY,
                             "learning_rate": .002, "adamw_weight_decay": .008},
        "historical_evaluation_previously_used": True,
    }, "registration_sha"), immutable=True)


def registration():
    r = C.sealed(C.read(REG), "registration_sha")
    for key in ("history_registration", "annual_attribution"):
        E.verified(r[key])
    assert r["code"]["path"] == str(Path(__file__).resolve())
    if r["code"]["sha256"] != E.sha(__file__):
        E.verified({**r["code"], "path": str(OUT / "registered-runner.py")})
    return r


def prepare(reg):
    pages = reg["history_sources"]
    training, evaluation = (pd.read_parquet(E.verified(pages[key])) for key in ("train", "evaluation"))
    stage = C.sealed(C.read(E.verified(reg["annual_attribution"])), "report_sha")
    actual = pd.read_parquet(E.verified(stage["stage_predictions"]))
    assert evaluation[E.FIELDS].equals(actual[E.FIELDS])
    np.testing.assert_array_equal(evaluation.q, actual.odds_only)
    earlier = attribution.read_earlier()
    used = training.race_date.str[:4].ge("2022")
    assert training.loc[used, E.FIELDS].reset_index(drop=True).equals(earlier[E.FIELDS])
    blended_2021 = .352 * training.p112.to_numpy(float) + .648 * training.p204.to_numpy(float)
    training["base_blend"] = blended_2021
    training.loc[used, "base_blend"] = earlier.blended.to_numpy(float)
    evaluation["base_blend"] = actual.blended
    training["annual204"] = training.base_blend
    evaluation["annual204"] = actual.annual204
    earlier_index = training.race_date.str[:4].lt("2022")
    assert earlier_index.any() and training.loc[earlier_index].race_date.str[:4].eq("2021").all()
    assert source_2021_check(reg, training.loc[earlier_index])
    frame = pd.concat([training, evaluation], ignore_index=True)
    frame["year"] = frame.race_date.str[:4].astype(int)
    frame["log_base"] = np.log(frame.base_blend)
    fields = reg["raw_per_start_columns"]
    clock, proof = clock_sources(reg)
    day = pd.to_datetime(frame.race_date)
    frame_age = frame[[f"past_{slot}_age_days" for slot in SLOTS]].to_numpy(float)
    valid = np.isfinite(frame_age)
    age = np.where(valid, np.rint(np.expm1(frame_age)), -1).astype(int)
    assert (age[valid] >= 7).all() and np.allclose(np.log1p(age[valid]), frame_age[valid], atol=1e-6, rtol=0)
    assert not (valid[:, :-1] & ~valid[:, 1:]).any()
    assert (np.diff(age, axis=1)[valid[:, :-1] & valid[:, 1:]] < 0).all()
    for col, slot in enumerate(SLOTS):
        use = valid[:, col]
        starts = (day[use] - pd.to_timedelta(age[use, col], unit="D")).dt.strftime("%Y-%m-%d")
        hi = pd.MultiIndex.from_arrays([frame.loc[use, "horse_id"], starts])
        previous_dist = frame.loc[use, "distance"] - frame.loc[use, f"past_{slot}_distance_change"]
        assert previous_dist.gt(0).all()
        frame.loc[use, f"past_{slot}_clock_sec_per_km"] = clock.reindex(hi).to_numpy() * 1000 / previous_dist.to_numpy()
    frame["history_count"] = valid.sum(1)
    stored = frame[E.FIELDS + ["q", "year", "base_blend", "annual204", "history_count"] + [*CONTEXT] +
                   [f"past_{s}_{n}" for s in SLOTS for n in fields]]
    path = OUT / "history-inputs.parquet"
    assert not path.exists()
    stored.to_parquet(path, index=False)
    counts = {str(y): {"races": g.race_id.nunique(), "rows": len(g),
                        "past2_or_more": int(g.history_count.ge(2).sum()),
                        "clocks_observed": {str(i): int(g[f"past_{i}_clock_sec_per_km"].notna().sum()) for i in SLOTS}}
              for y, g in stored.groupby("year")}
    note = C.seal({"registration_sha": reg["registration_sha"], "features": E.as_ref(path),
                   "minimum_elapsed_days": int(age[valid].min()), "history_not_available_exact_delivery": True,
                   "coverage_by_year": counts, "clock": proof}, "input_sha")
    C.write(PREP, note, immutable=True)
    W["emit"]("four_start_data_ready", counts=counts)


def source_2021_check(reg, rows):
    proof = C.read(E.verified(reg["history_registration"]))
    upstream = C.read(E.verified(proof["upstream_209"]))
    oof = C.read(E.verified(upstream["gate"]))
    older = pd.read_parquet(E.verified(oof["oof"]))
    older = older.loc[older.race_date.str[:4].eq("2021")].reset_index(drop=True)
    keys = E.FIELDS + ["q", "p112", "p204"]
    assert older[keys].equals(rows[keys].reset_index(drop=True))
    return True


class FourStarts(nn.Module):
    def __init__(self, fields, context, chronological):
        super().__init__()
        self.chronological = chronological
        self.encoder = nn.Linear(fields, HIDDEN)
        self.combine = nn.GRUCell(HIDDEN, HIDDEN)
        self.head = nn.Sequential(nn.Linear(HIDDEN + context, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def history_embedding(self, inputs, mask):
        encoded = self.encoder(inputs).tanh()
        observed = mask.unsqueeze(-1)
        count = observed.sum(1).clamp(min=1)
        initial = (encoded * observed).sum(1) / count
        if self.chronological:
            hidden = initial
            accumulated = torch.zeros_like(hidden)
            for step in range(len(SLOTS)):
                gate = observed[:, step]
                hidden = torch.where(gate, self.combine(encoded[:, step], hidden), hidden)
                accumulated = accumulated + hidden * gate
            return accumulated / count
        tiles = initial[:, None, :].expand_as(encoded)
        updates = self.combine(encoded.reshape(-1, HIDDEN), tiles.reshape(-1, HIDDEN)).reshape_as(encoded)
        return (updates * observed).sum(1) / count

    def forward(self, inputs, mask, context):
        base_dims = inputs.shape[:2]
        values = self.history_embedding(inputs.flatten(0, 1), mask.flatten(0, 1))
        log_adjustment = self.head(torch.cat((values, context.flatten(0, 1)), dim=1))
        scores = BOUND * log_adjustment.squeeze(-1).tanh()
        return scores.reshape(base_dims).masked_fill(~mask.any(dim=-1), 0)


def objective_checks():
    torch.manual_seed(12)
    unordered = FourStarts(5, 4, False)
    ordered = FourStarts(5, 4, True)
    ordered.load_state_dict(unordered.state_dict())
    values = torch.randn(8, 4, 5)
    mask = torch.ones(8, 4, dtype=torch.bool)
    swap = torch.tensor([1, 3, 2, 0])
    torch.testing.assert_close(unordered.history_embedding(values, mask), unordered.history_embedding(values[:, swap], mask[:, swap]))
    assert not torch.allclose(ordered.history_embedding(values, mask), ordered.history_embedding(values[:, swap], mask[:, swap]))
    assert torch.count_nonzero(ordered(values.reshape(2, 4, 4, 5), mask.new_zeros((2, 4, 4)), torch.zeros(2, 4, 4))) == 0
    assert sum(p.numel() for p in unordered.parameters()) == sum(p.numel() for p in ordered.parameters())


def input_values(rows, reg, stats=None):
    columns = [f"past_{s}_{metric}" for s in SLOTS for metric in reg["raw_per_start_columns"]]
    values = rows[columns].to_numpy(dtype=np.float32).reshape(len(rows), len(SLOTS), -1)
    age = reg["raw_per_start_columns"].index("age_days")
    slot = np.isfinite(values[:, :, age])
    assert np.array_equal(slot.sum(1), rows.history_count.to_numpy())
    valid = np.isfinite(values) & slot[:, :, None]
    context = rows[list(CONTEXT)].to_numpy(dtype=np.float32)
    assert np.isfinite(context).all()
    if stats is None:
        usable = np.where(valid, values, np.nan)
        stats = {"mean": np.nanmean(usable, axis=(0, 1)).tolist(), "scale": np.nanstd(usable, axis=(0, 1)).clip(1e-6).tolist(),
                 "context_mean": context.mean(0).tolist(), "context_scale": context.std(0).clip(1e-6).tolist()}
        assert np.isfinite(stats["mean"]).all() and np.isfinite(stats["scale"]).all()
    transformed = np.where(valid, (values - stats["mean"]) / stats["scale"], 0).clip(-8, 8)
    matrix = np.concatenate((transformed, valid), axis=2).astype(np.float32)
    cx = ((context - stats["context_mean"]) / stats["context_scale"]).clip(-8, 8).astype(np.float32)
    return matrix, slot, cx, stats


def padded(rows, reg, stats=None):
    x, mask, context, stats = input_values(rows, reg, stats)
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    assert sizes.max() <= MAX_HORSES and rows.base_blend.gt(0).all()
    r = np.repeat(np.arange(len(sizes)), sizes)
    h = np.arange(len(rows)) - np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    values = np.zeros((len(sizes), MAX_HORSES, len(SLOTS), x.shape[-1]), dtype=np.float32)
    slot = np.zeros(values.shape[:-1], dtype=bool)
    ctx = np.zeros((len(sizes), MAX_HORSES, context.shape[-1]), dtype=np.float32)
    logits = np.full((len(sizes), MAX_HORSES), -np.inf, dtype=np.float32)
    values[r, h], slot[r, h], ctx[r, h] = x, mask, context
    logits[r, h] = np.log(rows.base_blend.to_numpy())
    won = rows.won.to_numpy(bool)
    assert np.array_equal(r[won], np.arange(len(sizes)))
    return tuple(map(torch.from_numpy, (values, slot, ctx, logits, h[won]))), (r, h), stats


@lru_cache(maxsize=1)
def history_path():
    note = C.sealed(C.read(PREP), "input_sha")
    assert note["registration_sha"] == registration()["registration_sha"]
    return E.verified(note["features"])


def fit_dir(year, arm, seed):
    return OUT / "fits" / str(year) / arm / f"{seed:02d}"


def scores(model, tensors, indices):
    x, slot, ctx, _, _ = tensors
    model.eval()
    with torch.no_grad():
        chunks = [model(x[c:c+BATCH], slot[c:c+BATCH], ctx[c:c+BATCH]).numpy()
                  for c in range(0, len(x), BATCH)]
    result = np.concatenate(chunks, axis=0)[indices]
    assert np.isfinite(result).all()
    return result


def fit_group(task):
    year, arm, seeds, epochs = task
    reg = registration()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if all((fit_dir(year, arm, s) / "fit.json").exists() for s in seeds):
        return
    train = pd.read_parquet(history_path(), filters=[("year", "<", year)])
    held = pd.read_parquet(history_path(), filters=[("year", "==", year)])
    assert train.race_date.max() < held.race_date.min() and set(train.race_id).isdisjoint(held.race_id)
    a, _, stats = padded(train, reg)
    t, test_indices, _ = padded(held, reg, stats)
    held_fields = held[E.FIELDS]
    trace = {"registration_sha": reg["registration_sha"], "train_last": train.race_date.max(),
             "train_first": train.race_date.min(), "train_races": len(a[0]), "train_rows": len(train),
             "validation_races": len(t[0]), "year": year, "arm": arm, "checkpoints": list(epochs)}
    folder = fit_dir(year, arm, 1).parent
    norm = C.write(folder / "scaler.json", C.seal(stats, "scaler_sha"), immutable=True)
    del train, held
    for seed in seeds:
        destination = fit_dir(year, arm, seed)
        if (destination / "fit.json").exists():
            continue
        W["emit"]("four_start_fit_started", year=year, arm=arm, seed=seed, epochs=max(epochs))
        start = monotonic()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = FourStarts(a[0].shape[-1], a[2].shape[-1], arm == ARMS[1])
        optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.008)
        with TemporaryDirectory(dir=folder, prefix=f"fit-{seed}-") as scratch:
            stage = Path(scratch) / "complete"
            stage.mkdir()
            files, prediction = {}, {}
            for epoch in range(1, max(epochs) + 1):
                model.train()
                order = rng.permutation(len(a[0]))
                for start_batch in range(0, len(order), BATCH):
                    ix = order[start_batch:start_batch+BATCH]
                    x, slot, context, logits, winner = (value[ix] for value in a)
                    delta = model(x, slot, context)
                    penalty = delta.square().sum() / torch.isfinite(logits).sum()
                    loss = F.cross_entropy(logits + delta, winner) + PENALTY * penalty
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    optim.step()
                if epoch not in epochs:
                    continue
                name = f"epoch-{epoch}.pt"
                path = stage / name
                torch.save(model.state_dict(), path)
                replay = FourStarts(a[0].shape[-1], a[2].shape[-1], arm == ARMS[1])
                replay.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                prediction[f"epoch_{epoch}"] = scores(replay, t, test_indices)
                np.testing.assert_array_equal(prediction[f"epoch_{epoch}"], scores(model, t, test_indices))
                files[str(epoch)] = {"path": str(destination / name), "sha256": E.sha(path)}
            p = stage / "predictions.parquet"
            held_fields.assign(**prediction).to_parquet(p, index=False)
            C.write(stage / "fit.json", C.seal({**trace, "seed": seed, "scaler": E.as_ref(norm), "models": files,
                                               "predictions": {"path": str(destination / p.name), "sha256": E.sha(p)},
                                               "parameters": sum(v.numel() for v in model.parameters()),
                                               "native_replay_equal": True, "seconds": monotonic() - start}, "fit_sha"), immutable=True)
            stage.rename(destination)
        W["emit"]("four_start_fit_finished", year=year, arm=arm, seed=seed, seconds=round(monotonic() - start, 2))


def run_jobs(tasks):
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(fit_group, tasks))


def member(reg, year, arm, seed, held):
    path = fit_dir(year, arm, seed) / "fit.json"
    fit = C.sealed(C.read(path), "fit_sha")
    assert (fit["year"], fit["arm"], fit["seed"]) == (year, arm, seed) and fit["native_replay_equal"]
    assert fit["registration_sha"] == reg["registration_sha"] and fit["train_last"] < held.race_date.min()
    E.verified(fit["scaler"])
    for spec in fit["models"].values():
        E.verified(spec)
    frame = pd.read_parquet(E.verified(fit["predictions"]))
    assert frame[E.FIELDS].equals(held[E.FIELDS])
    return frame, E.as_ref(path)


def replay(rows, adjustment, *, calibrate):
    raw = rows.base_blend.to_numpy(float)
    adjustment = np.asarray(adjustment, dtype=float)
    assert adjustment.shape == raw.shape and np.isfinite(adjustment).all()
    sizes = O.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    mass = np.add.reduceat(raw, starts)
    p = O.probabilities(np.log(raw) + adjustment, sizes) * np.repeat(mass, sizes)
    fallback = (np.maximum.reduceat(p, starts) > 1)
    untouched = np.maximum.reduceat(np.abs(adjustment), starts) == 0
    out = np.where(np.repeat(fallback | untouched, sizes), raw, p)
    np.testing.assert_allclose(np.add.reduceat(out, starts), mass, rtol=0, atol=1e-12)
    return BASE["calibrate"](rows, out)[0] if calibrate else out


def tune(reg):
    folds = {}
    for year in INNER:
        held = pd.read_parquet(history_path(), filters=[("year", "==", year)])
        results = {}
        for arm in ARMS:
            predictions, fit = member(reg, year, arm, 1, held)
            losses = {str(n): float(prior.EARLY["race_losses"](held, replay(held, predictions[f"epoch_{n}"], calibrate=False)).sum())
                      for n in EPOCHS}
            results[arm] = {"fit": fit, "nll_sum": losses}
        folds[str(year)] = {"races": held.race_id.nunique(), "results": results,
                            "control_nll_sum": float(prior.EARLY["race_losses"](held, held.base_blend.to_numpy(float)).sum())}
    best = min(EPOCHS, key=lambda n: (sum(f["results"][a]["nll_sum"][str(n)] for f in folds.values() for a in ARMS), n))
    C.write(SELECTION, C.seal({"registration_sha": reg["registration_sha"], "epoch": best, "folds": folds,
                              "scoring_code": E.as_ref(__file__)}, "selection_sha"), immutable=True)
    W["emit"]("four_start_epoch_selected", epoch=best)


def summary(group):
    views = {n: group[E.FIELDS].assign(p_raw=group[n]) for n in ("annual204", *ARMS)}
    compare = {f"{a}_vs_{b}": E.compare_pair(views[a], views[b])
               for a, b in ((ARMS[0], "annual204"), (ARMS[1], "annual204"), (ARMS[1], ARMS[0]))}
    return {"races": group.race_id.nunique(), "quality": compare,
            "tickets": prior.ticket_report(group, ("annual204", *ARMS))}


def evaluate(reg, epoch):
    ref = C.sealed(C.read(E.verified(reg["annual_attribution"])), "report_sha")
    source = pd.read_parquet(E.verified(ref["stage_predictions"]))
    held = pd.read_parquet(history_path(), filters=[("year", ">=", 2024)])
    assert held[E.FIELDS].equals(source[E.FIELDS]) and held.race_id.nunique() == 6249
    held["gross"] = source.gross
    held["lead_minutes"] = source.lead_minutes
    np.testing.assert_array_equal(replay(held, np.zeros(len(held)), calibrate=True), held.annual204)
    groups, refs = [], {}
    for year, slice_ in held.groupby("year"):
        panel = slice_.reset_index(drop=True)
        refs[str(year)] = {}
        for arm in ARMS:
            fitted = [member(reg, year, arm, seed, panel) for seed in SEEDS]
            deltas = [f[f"epoch_{epoch}"].to_numpy(float) for f, _ in fitted]
            for score in deltas:
                assert (score[panel.history_count.eq(0)] == 0).all()
            panel[arm] = replay(panel, np.mean(deltas, axis=0), calibrate=True)
            refs[str(year)][arm] = [p for _, p in fitted]
        groups.append(panel[E.FIELDS + ["year", "annual204", "gross", "lead_minutes", "history_count", *ARMS]])
    rows = pd.concat(groups, ignore_index=True)
    assert rows[E.FIELDS].equals(held[E.FIELDS])
    no_history = rows.groupby("race_id").history_count.transform("max").eq(0)
    assert rows.loc[no_history, "race_id"].nunique() == 621
    for arm in ARMS:
        np.testing.assert_array_equal(rows.loc[no_history, arm], rows.loc[no_history, "annual204"])
    path = OUT / "paired-predictions.parquet"
    rows.to_parquet(path, index=False)
    scopes = {"all": rows, "two_or_more_starts_in_field": rows.loc[rows.groupby("race_id").history_count.transform("max").ge(2)],
              "10am_90_150": rows.loc[rows.lead_minutes.between(90, 150)]}
    result = {n: {str(k): summary(g) for k, g in [("pooled", part), *part.groupby("year")]} for n, part in scopes.items()}
    C.write(REPORT, C.seal({"registration": E.as_ref(REG), "inputs": E.as_ref(PREP), "selection": E.as_ref(SELECTION),
                             "scoring_code": E.as_ref(__file__),
                             "status": "COMPLETED", "epoch": epoch, "predictions": E.as_ref(path),
                             "results": result, "fit_receipts": refs, "new_fits": 2 * len(INNER) + 2 * len(OUTER) * len(SEEDS),
                             "no_history_AA_races": 621, "production_changes": 0,
                             "span": [rows.race_date.min(), rows.race_date.max()]}, "report_sha"), immutable=True)
    print(REPORT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "prepare", "run"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    objective_checks()
    if args.action == "check":
        return
    if not REG.exists():
        register()
    reg = registration()
    if not PREP.exists():
        prepare(reg)
    if args.action == "prepare":
        return
    if not SELECTION.exists():
        run_jobs([(year, arm, (1,), EPOCHS) for year in INNER for arm in ARMS])
        tune(reg)
    selection = C.sealed(C.read(SELECTION), "selection_sha")
    assert selection["registration_sha"] == reg["registration_sha"]
    epoch = selection["epoch"]
    if not REPORT.exists():
        run_jobs([(year, arm, SEEDS, (epoch,)) for year in OUTER for arm in ARMS])
        evaluate(reg, epoch)


if __name__ == "__main__":
    main()

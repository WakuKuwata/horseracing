"""Test v7 probability redistribution without contemporaneous odds inputs."""

from __future__ import annotations

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import no_current_odds_search as scores
from . import stable_accuracy_search as accuracy
from . import stable_turf_rank_mass as rank_mass
from . import stable_v7_roi as roi
from . import stable_v7_roi_forecasts as forecast

common, KEYS, HEADS = roi.common, roi.KEYS, forecast.PREDICTIONS
ROOT = common.ROOT / "artifacts/jrdb-morning-dataset"
INPUT = ROOT / "stable-v7-roi-forecasts-20261202-v1"
PRICE = ROOT / "stable-v7-roi-prices-20261202-v1"
TICKETS = ROOT / "stable-v7-win-place-roi-20261202-v1"
SPLITS = ("2023", "2024", "2025", "2026", "morning")
SURFACES = {"turf": 1, "dirt": 2}
METRICS = ("winner_nll", "top2_brier", "place_brier")
GATES = ("all", "small", "large", "close", "clear", "diffuse", "concentrated")
PROFILES = {"order": (1.0, 0.5, 0.1, -0.5), "place": (0.1, 1.0, 0.8, -0.5)}
CELLS = {"rank": 0, "rank_size": 1, "rank_margin": 2, "rank_size_margin": 3}


def _rules():
    rows = [
        dict(family="temperature", power=p, gate=g, share=a)
        for p, g, a in product((0.85, 0.925, 0.97, 1.03, 1.075, 1.15), GATES, (0.33, 0.67, 1.0))
    ]
    rows.extend(dict(family="uniform", gate=g, share=a) for g, a in product(GATES, (0.01, 0.025, 0.05, 0.1)))
    rows.extend(
        dict(family="tilt", signal=s, profile=p, value=v, gate=g, share=1.0)
        for s, p, v, g in product(
            ("win_rank", "place_disagreement"), PROFILES,
            (-0.10, -0.04, 0.04, 0.10), ("all", "small", "large", "close", "clear"),
        )
    )
    rows.extend(
        dict(family="rank_residual", cell=c, prior=p, share=a, gate="all")
        for c, p, a in product(CELLS, (20, 100, 400, 1000), (0.25, 0.5, 1.0))
    )
    return [{**r, "id": common.digest(r)} for r in rows]


class Panel:
    def __init__(self, rows):
        self.rows = rows.sort_values(KEYS[:2] + ["horse_number"], kind="stable").reset_index(drop=True)
        common.require(not self.rows.duplicated(KEYS).any(), "V7_PROBE_KEY_DUPLICATED")
        self.p = self.rows[HEADS].to_numpy(float)
        self.labels = scores._fast_layout(self.rows)
        self.sizes, win, top2, _, _, _ = self.labels
        self.starts = np.r_[0, self.sizes.cumsum()[:-1]]
        self.days = self.rows.race_date.to_numpy()[self.starts]
        self.races = np.repeat(np.arange(len(self.sizes)), self.sizes)
        self.rows_by_size = {
            size: self.starts[self.sizes == size, None] + np.arange(size)
            for size in np.unique(self.sizes)
        }
        self.uniform = np.arange(1, 4) / self.sizes[self.races, None]
        self.mass = np.diff(np.column_stack([np.zeros(len(self.p)), self.p, np.ones(len(self.p))]), axis=1)
        observed = np.column_stack([win, top2, self.rows.top3.to_numpy(bool)])
        self.outcomes = np.diff(
            np.column_stack([np.zeros(len(self.p)), observed, np.ones(len(self.p))]), axis=1
        )
        ordered = np.lexsort((self.rows.horse_number, -self.p[:, 0], self.races))
        position = np.empty(len(self.p), dtype=int)
        position[ordered] = np.arange(len(self.p)) - self.starts[self.races]
        gap = self.p[ordered[self.starts], 0] - self.p[ordered[self.starts + 1], 0]
        entropy = -np.add.reduceat(self.p[:, 0] * np.log(np.maximum(self.p[:, 0], 1e-14)), self.starts)
        entropy /= np.log(self.sizes)
        self.gates = {
            "all": np.ones(len(self.sizes), dtype=bool), "small": self.sizes <= 11,
            "large": self.sizes >= 15, "close": gap <= 0.035, "clear": gap >= 0.10,
            "diffuse": entropy >= 0.86, "concentrated": entropy <= 0.76,
        }
        size_bin = np.digitize(self.sizes, (12, 15))[self.races]
        margin_bin = np.digitize(gap, (0.035, 0.10))[self.races]
        rank = np.digitize(position, (1, 2, 3, 4, 5, 8, 12))
        self.cells = dict(zip(CELLS, (rank, 8 * size_bin + rank, 8 * margin_bin + rank,
                                     8 * (3 * size_bin + margin_bin) + rank), strict=True))
        self.signals = {
            "win_rank": 1 - 2 * position / np.maximum(self.sizes[self.races] - 1, 1),
            "place_disagreement": np.clip(2 * (self.p[:, 2] - 3 * self.p[:, 0]), -1, 1),
        }
        self.base = accuracy._events(self.rows, self.p, self.labels)
        self.memo = {}
        self.diagnostic = {}
        self.check(self.p)

    def check(self, values):
        common.require(
            np.isfinite(values).all() and values.min() >= -1e-12 and values.max() <= 1 + 1e-12
            and (np.diff(values, axis=1) >= -1e-12).all()
            and np.allclose(np.add.reduceat(values, self.starts, axis=0), [1, 2, 3], rtol=0, atol=1e-9),
            "V7_PROBE_INVALID_PROBABILITIES",
        )

    def _balanced(self, shifts):
        result = np.empty_like(self.p)
        for size, keys in self.rows_by_size.items():
            n = 3 if size == 3 else 4
            needed = np.array([1, 1, 1, size - 3])[:n]
            mass = np.maximum(self.mass[keys, :n], 1e-14) * np.exp(shifts[keys, :n])
            for _ in range(200):
                mass /= mass.sum(axis=2, keepdims=True)
                mass *= needed[None, None, :] / mass.sum(axis=1, keepdims=True)
                if np.max(np.abs(mass.sum(axis=2) - 1)) < 1e-12:
                    break
            common.require(np.max(np.abs(mass.sum(axis=2) - 1)) < 1e-10, "V7_PROBE_MASS_DID_NOT_CONVERGE")
            result[keys] = np.cumsum(mass, axis=2)[:, :, :3].clip(0, 1)
        return result

    def apply(self, rule, trained):
        family = rule["family"]
        if family == "uniform":
            adjusted = self.uniform
        elif family == "rank_residual":
            cell, prior = rule["cell"], rule["prior"]
            key = family, cell, prior
            if key not in self.memo:
                actual, expected = trained[cell]
                offset = np.log((actual + prior) / (expected + prior))
                self.memo[key] = self._balanced(offset[self.cells[cell]])
            adjusted = self.memo[key]
        else:
            key = family, rule.get("power"), rule.get("signal"), rule.get("profile"), rule.get("value")
            if key not in self.memo:
                self.memo[key] = rank_mass._reweight(
                    self.p, self.sizes, power=rule.get("power", 1.0),
                    signal=self.signals.get(rule.get("signal")), magnitude=rule.get("value", 0.0),
                    profile=np.asarray(PROFILES[rule.get("profile", "order")]),
                )
            adjusted = self.memo[key]
        gate = self.gates[rule["gate"]][self.races]
        values = np.where(gate[:, None], self.p + rule["share"] * (adjusted - self.p), self.p)
        self.check(values)
        return values

    def readouts(self, values):
        output = {}
        for name, (idx, market, labels, settled) in self.diagnostic.items():
            p = values[idx, 0 if market == "win" else 2]
            output[name] = {
                "tickets": len(idx), "hits": int(labels.sum()), "p_sum": float(p.sum()),
                "calibration_gap": float(p.mean() - labels.mean()) if len(idx) else None,
                "brier": float(np.square(p - labels).mean()) if len(idx) else None,
                "settled_roi_fixed_tickets": float(settled.sum() / (100 * len(idx))) if len(idx) else None,
            }
        return output


def _training(panel):
    return {
        name: tuple(
            np.column_stack([np.bincount(group, weights=mass[:, j], minlength=72) for j in range(4)])
            for mass in (panel.outcomes, panel.mass)
        )
        for name, group in panel.cells.items()
    }


def _prepared():
    report = roi._sealed(INPUT / "report.json", "report_sha")
    history = forecast.dirt.t.HISTORY
    common.require(common.file_sha(history) == report["sources"][str(history)], "V7_PROBE_HISTORY_CHANGED")
    metadata = pd.read_parquet(history, columns=[*KEYS, "track_code"])
    study = forecast.live.STUDY
    turf_report = roi._sealed(study / "report.json", "report_sha")
    turf_file = roi._pinned(study, turf_report, f"saved_morning/predictions/{forecast.live.RULE}.parquet")
    common.require(common.file_sha(turf_file) == report["sources"][str(turf_file)], "V7_PROBE_ROUTE_CHANGED")
    turf = pd.read_parquet(turf_file, columns=KEYS).assign(track_code=1)
    for split in SPLITS:
        rows = pd.read_parquet(roi._pinned(INPUT, report, f"{split}/forecasts.parquet"))
        rows = rows.merge(turf if split == "morning" else metadata, on=KEYS, how="left", validate="one_to_one")
        if split == "morning":
            rows["track_code"] = rows.track_code.fillna(2)
        common.require(rows.track_code.isin(SURFACES.values()).all(), "V7_PROBE_MISSING_ROUTE")
        for surface, code in SURFACES.items():
            selected = rows.loc[rows.track_code.eq(code)]
            common.require(
                selected.race_id.nunique() == report["periods"][split][surface + "_races"],
                "V7_PROBE_ROUTE_FIELD_COUNT",
            )
            yield (surface, split), Panel(selected)


def _attach_tickets(panels):
    price_report = roi._sealed(PRICE / "report.json", "report_sha")
    selection_report = roi._sealed(TICKETS / "report.json", "report_sha")
    library = common.read(roi._pinned(TICKETS, selection_report, "rules.json"))
    catalog = pd.read_parquet(roi._pinned(PRICE, price_report, "prices.parquet"))
    for (_, split), panel in panels.items():
        official = split == "morning"
        slots = roi.SLOTS
        source = "official" if official else "archive_proxy"
        quote = catalog.loc[catalog.source_book.eq(source) & catalog.slot.isin(slots)]
        quote = quote.loc[quote.race_id.isin(panel.rows.race_id)]
        frame, missing = roi._join(quote, panel.rows.copy())
        common.require(not missing, "V7_PROBE_TICKET_ROSTER_CHANGED")
        for (slot, market), group in frame.groupby(["slot", "market"], sort=False):
            book = roi.Book(group, market, slot)
            rules = {
                "existing": roi._reference(book),
                "fixed_roi_rule": next(
                    r for r in library[market]
                    if r["id"] == (
                        selection_report["per_slot_selection"][market][slot].get("overall")
                        if (market, slot) in {("win", "ten_am"), ("place", "t30")}
                        else selection_report["portable_selection"][market]["overall"]
                    )
                ),
            }
            group = group.sort_values(KEYS[:2] + ["horse_number"], kind="stable")
            active = book.active
            group = group.assign(model_rank=book.p_rank[active])
            indexed = panel.rows[KEYS].assign(idx=np.arange(len(panel.rows)))
            for label, rule in rules.items():
                bought = group.loc[book.pick(rule)[active], [*KEYS, "payout_yen", "refunded", "price_low", "model_rank"]]
                bought = bought.merge(indexed, on=KEYS, how="left", validate="one_to_one")
                common.require(bought.idx.notna().all(), "V7_PROBE_TICKET_ALIGNMENT_CHANGED")
                bought = bought.loc[~bought.refunded]
                groups = {"": bought}
                if not official and slot == "ten_am":
                    thresholds = (5, 10, 20) if market == "win" else (2, 3, 5)
                    prices = np.digitize(bought.price_low, thresholds)
                    ranks = np.digitize(bought.model_rank, (2, 4))
                    groups.update({f"/price_band_{i}": bought.loc[prices == i] for i in range(4)})
                    groups.update({f"/model_rank_band_{i}": bought.loc[ranks == i] for i in range(3)})
                for suffix, selections in groups.items():
                    panel.diagnostic[f"{source}/{slot}/{market}/{label}{suffix}"] = (
                        selections.idx.to_numpy(int), market, selections.payout_yen.to_numpy() > 0,
                        selections.payout_yen.to_numpy(),
                    )
    return {"price_sha": price_report["report_sha"], "ticket_rules_sha": selection_report["selection_sha"]}


def _score_values(panel, rule, values, detail=False):
    events = accuracy._events(panel.rows, values, panel.labels)
    result = accuracy._summarize(events)
    delta = {k: result[k] - base for k, base in accuracy._summarize(panel.base).items()}
    output = {
        "id": rule["id"], "family": rule["family"], "metrics": result, "delta": delta,
        "affected_races": int(np.add.reduceat(np.any(np.abs(values - panel.p) > 1e-12, axis=1), panel.starts).astype(bool).sum()),
        "prediction_sha": hashlib.sha256(values.round(12).tobytes()).hexdigest(),
    }
    if detail:
        output["day95"] = accuracy._day_bounds(events, panel.base, panel.days)
        output["fixed_ticket_diagnostics"] = panel.readouts(values)
    return output


def _score(panel, rule, trained, detail=False):
    return _score_values(panel, rule, panel.apply(rule, trained), detail=detail)


def _order(item):
    scaled = [item["delta"][k] / item["metrics"][k] for k in METRICS]
    return max(scaled), sum(scaled), item["id"]


def run(output):
    store = ArtifactStore(output.resolve())
    forecast_report = roi._sealed(INPUT / "report.json", "report_sha")
    candidates = _rules()
    lookup = {r["id"]: r for r in candidates}
    common.require(len(lookup) == len(candidates), "V7_PROBE_DUPLICATE_RULE")
    protocol = common.seal({
        "v7_forecast_sha": forecast_report["report_sha"],
        "model_version": forecast_report["model_version"], "fit": "2023", "initial_screen": "2024",
        "selection": "Top three different forecasts per family in 2024. Finalize one per family using the worst relative change across the three proper losses in 2025. Carry all four finalists, including negative controls, to both late evaluations.",
        "evaluation": ["2026 archived reconstruction", "2026 saved morning, original predictions simulated"],
        "market_policy": "Odds and payouts used only to define fixed evaluation tickets, never in transforms or model selection.",
        "diagnostics": {
            "price_bands": {"win": [5, 10, 20], "place": [2, 3, 5]},
            "model_rank_bands": [2, 4],
            "fixed_roi_rule": "Slot-specific historical win 10am and place T30. Portable rule elsewhere.",
        },
        "score": list(METRICS), "code_sha": {Path(p).name: common.file_sha(Path(p)) for p in (__file__, rank_mass.__file__, accuracy.__file__, scores.__file__, roi.__file__)},
    }, "protocol_sha")
    store.write_json("protocol.json", protocol)
    store.write_json("rules.json", candidates)
    panels = dict(_prepared())
    final = {}
    for surface in SURFACES:
        trained = _training(panels[surface, "2023"])
        ranks = {}
        print(surface, "screen", len(candidates), flush=True)
        year_2024 = panels[surface, "2024"]
        board = [_score(year_2024, rule, trained) for rule in candidates]
        store.write_json(f"{surface}/2024-board.json", board)
        year_2025 = panels[surface, "2025"]
        for family in dict.fromkeys(r["family"] for r in candidates):
            distinct = {}
            for item in sorted((s for s in board if s["family"] == family and s["affected_races"]), key=_order):
                distinct.setdefault(item["prediction_sha"], item)
            top = list(distinct.values())[:3]
            validation = [_score(year_2025, lookup[s["id"]], trained) for s in top]
            winning = min(validation, key=_order)
            ranks[family] = {"id": winning["id"], "2024": top, "2025": validation}
        final[surface] = {
            "unique_2024_predictions": len({s["prediction_sha"] for s in board}),
            "selection": ranks,
        }
    frozen = common.seal({
        "protocol_sha": protocol["protocol_sha"],
        "finalists": {surface: {family: data["id"] for family, data in contents["selection"].items()}
                      for surface, contents in final.items()},
    }, "selection_sha")
    store.write_json("selection.json", frozen)
    tickets = _attach_tickets(panels)
    for surface, contents in final.items():
        trained = _training(panels[surface, "2023"])
        contents["periods"] = {}
        for split in ("2025", "2026", "morning"):
            panel = panels[surface, split]
            results = [_score(panel, lookup[id_], trained, detail=True) for id_ in frozen["finalists"][surface].values()]
            contents["periods"][split] = {
                "races": len(panel.sizes), "baseline": accuracy._summarize(panel.base), "days": len(set(panel.days)),
                "fixed_ticket_baseline": panel.readouts(panel.p), "finalists": results,
            }
        print(surface, "complete", flush=True)
    return store.write_json("report.json", common.seal({
        "protocol_sha": protocol["protocol_sha"], "selection_sha": frozen["selection_sha"],
        "n_candidates_per_surface": len(candidates), "source_pins": tickets,
        "true_future_holdout": False, "surfaces": final,
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))

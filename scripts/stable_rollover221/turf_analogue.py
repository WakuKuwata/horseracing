"""221 J1 案 C: 芝の上の層を半年据え置く案(A)を、過去の起点で確かめる(本番には触らない)。

固定した手順は `turf_analogue_protocol.json`(sha を PROTOCOL_SHA に固定)。
使う部品は `turf_analogue_components.json`(手順に sha を書く)で起点ごとに固定する。
起点 t ごとに、次の 3 つを作る。
- X = 木 T_t + 上の層 L_(t-6m) + 埋め込み E_t(A を t でやった形)
- I = すべて t-6m の版(何も学び直さない)
- M = すべて t の版(同じ時期に登録された層)
それぞれを、次の起点までのレースで採点する。
最終 = 0.75 × v4 + 0.25 × 埋め込み(`stable_turf_annual_adopted_runtime._forecasts` と同じ式)。

    live/.venv/bin/python -m scripts.stable_rollover221.turf_analogue components   # 部品の一覧を書く(点数は出さない)
    live/.venv/bin/python -m scripts.stable_rollover221.turf_analogue run --output <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_goal_turf_long_graph_train as graph
from scripts.jrdb_archive200 import stable_goal_turf_long_rival_shadow as shadow
from scripts.jrdb_archive200 import stable_goal_turf_rival_graph_embedding as embedding
from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as runtime
from scripts.jrdb_morning184.common import file_sha

c, flat, v2, native = graph.c, graph.flat, graph.v2, graph.native
KEYS, HEADS = graph.KEYS, graph.HEADS
ROOT = Path(__file__).resolve().parents[2]
LONG = graph.OUT
HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "turf_analogue_protocol.json"
COMPONENTS = HERE / "turf_analogue_components.json"
PROTOCOL_SHA = "52b6eb91d8b85fde8df1776f613e63483e4a255ff28ef24e936168bc6064d9fd"  # protocol v2, frozen 2026-12-16 before any X or I score was computed
ANCHORS = ("2023-07-01", "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01")
SCORED = ANCHORS[1:]
JANUARY = ("2024-01-01", "2025-01-01", "2026-01-01")
LAST_NEXT = "2027-01-01"
SEED, DRAWS = 20261216, 4000
EPS = 1e-12
STAGES = ("v2", "v3", "v4", "pl", "final")
METRICS = ("winner_nll", "top2_bce", "top3_bce")
ARMS = ("X_held_layers", "I_incumbent", "M_matched")


def recipe(arm, anchor):
    """Component vintages of an arm scored on the semester starting at `anchor`."""
    prev = ANCHORS[ANCHORS.index(anchor) - 1]
    return {
        "X_held_layers": {"trunk": anchor, "layers": prev, "embedding": anchor},
        "I_incumbent": {"trunk": prev, "layers": prev, "embedding": prev},
        "M_matched": {"trunk": anchor, "layers": anchor, "embedding": anchor},
    }[arm]


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def components(pins):
    """Per-anchor component list from the sealed provenance (paths, sha, contracts, fit boundaries)."""
    read = flat.production._doc
    inputs = read(LONG / "inputs.json", "input_sha", pins)
    raw_report = read(LONG / "raw-report.json", "report_sha", pins)
    vintages = c.read(flat._checked_file(LONG / "registered-vintages.json",
                                         inputs["files"]["registered-vintages.json"], pins))
    emb_report = read(embedding.OUT / "raw-report.json", "report_sha", pins)
    out = {
        "rows": {"path": str((LONG / "turf-archive-paired-inputs.parquet").relative_to(ROOT)),
                 "sha256": inputs["files"]["turf-archive-paired-inputs.parquet"]},
        "matched_witness": {"path": str((LONG / "raw-predictions.parquet").relative_to(ROOT)),
                            "sha256": raw_report["files"]["raw-predictions.parquet"]},
        "embedding_features": list(graph.projection.rivals.ARMS[v2.MAIN]),
        "composition": {"v4_graph": 0.75, "category_pl": 0.25},
        "anchors": {},
    }
    for anchor in ANCHORS:
        fold = read(LONG / f"folds/{anchor}/receipt.json", "fold_sha", pins)
        c.require(raw_report["folio"][anchor] == fold["fold_sha"], f"TURF221_ANALOGUE_FOLD {anchor}")
        trunk = {}
        for stream in v2.STREAMS:
            files = {name: {"path": str((LONG / rec["path"]).relative_to(ROOT)), "sha256": rec["sha256"]}
                     for name, rec in fold["files"][stream].items()}
            spec = c.read(flat._checked_file(LONG / fold["files"][stream]["model-inputs.json"]["path"],
                                             fold["files"][stream]["model-inputs.json"]["sha256"], pins))
            trunk[stream] = {"files": files, "numeric": spec["numeric"], "categorical": spec["categorical"],
                             "reference_offset": spec["reference_offset"], "temperatures": spec["temperatures"]}
        fit = emb_report["fits"][anchor]
        out["anchors"][anchor] = {
            "trunk": trunk,
            "trunk_training_last": fold["training_last"],
            "trunk_calibration_last": fold["calibration_last"],
            "layers": {"v3_sha": _canonical(vintages["v3"][anchor]), "v4_sha": _canonical(vintages["v4"][anchor]),
                       "v3_trained_through": [x["trained_through"] for x in vintages["v3"][anchor]],
                       "v4_fit_through": [x["fit"]["through"] for x in vintages["v4"][anchor]],
                       "v4_rounds": [x["round"] for x in vintages["v4"][anchor]]},
            "embedding": {"path": str((embedding.OUT / f"fits/{anchor}.json").relative_to(ROOT)),
                          "sha256": fit["model_sha"], "key": "rival_and_categories",
                          "training_through": fit["training_through"],
                          "calibration_through": fit["calibration_through"]},
        }
    return out


def _load(manifest, pins):
    """Load every component through the frozen manifest; any mismatch fails."""
    c.require(components({}) == manifest, "TURF221_ANALOGUE_COMPONENTS_DRIFT")
    rows = flat.production._table(ROOT / manifest["rows"]["path"], manifest["rows"]["sha256"], pins)
    witness = flat.production._table(ROOT / manifest["matched_witness"]["path"],
                                     manifest["matched_witness"]["sha256"], pins)
    inputs = flat.production._doc(LONG / "inputs.json", "input_sha", pins)
    vintages = c.read(flat._checked_file(LONG / "registered-vintages.json",
                                         inputs["files"]["registered-vintages.json"], pins))
    parts = {}
    for anchor, entry in manifest["anchors"].items():
        trees = {}
        for stream, item in entry["trunk"].items():
            files = {n: flat._checked_file(ROOT / r["path"], r["sha256"], pins) for n, r in item["files"].items()}
            spec = c.read(files["model-inputs.json"])
            tree = lgb.Booster(model_file=str(files["model.txt"]))
            c.require(spec["reference_offset"] == 0.65
                      and tree.feature_name() == spec["numeric"] + spec["categorical"]
                      and spec["numeric"] == item["numeric"] and spec["categorical"] == item["categorical"],
                      f"TURF221_ANALOGUE_TREE_CONTRACT {anchor} {stream}")
            trees[stream] = (tree, spec)
        layers = (vintages["v3"][anchor], vintages["v4"][anchor])
        c.require(_canonical(layers[0]) == entry["layers"]["v3_sha"] and _canonical(layers[1]) == entry["layers"]["v4_sha"],
                  f"TURF221_ANALOGUE_LAYERS {anchor}")
        network = c.read(flat._checked_file(ROOT / entry["embedding"]["path"], entry["embedding"]["sha256"], pins))
        parts[anchor] = {"trunk": trees, "layers": layers, "embedding": network[entry["embedding"]["key"]]}
        # Every component of an anchor is fitted before that anchor's first race.
        boundaries = [entry["trunk_training_last"], entry["trunk_calibration_last"], *entry["layers"]["v3_trained_through"],
                      *entry["layers"]["v4_fit_through"], entry["embedding"]["training_through"],
                      entry["embedding"]["calibration_through"]]
        c.require(max(boundaries) < anchor, f"TURF221_ANALOGUE_AS_OF {anchor}")
    return rows, witness, parts


def _deployed_checks(parts, pins):
    """The 2026-07-01 components are the deployed turf foundation."""
    deployed = c.read(flat._checked_file(shadow.OUT / runtime.CAT_FILE, runtime.MODEL_PINS[runtime.CAT_FILE], pins))
    c.require(parts["2026-07-01"]["embedding"] == deployed["fit"]
              and deployed["features"] == list(graph.projection.rivals.ARMS[v2.MAIN]),
              "TURF221_ANALOGUE_DEPLOYED_EMBEDDING")
    stack = c.read(flat._checked_file(shadow.OUT / runtime.LAYER_FILE, runtime.MODEL_PINS[runtime.LAYER_FILE], pins))
    c.require([stack["v3"], stack["v4"]] == list(parts["2026-07-01"]["layers"]), "TURF221_ANALOGUE_DEPLOYED_LAYERS")
    fold = flat.production._doc(LONG / "folds/2026-07-01/receipt.json", "fold_sha", pins)
    for stream in v2.STREAMS:
        for name, rec in fold["files"][stream].items():
            c.require(runtime.MODEL_PINS[f"{graph.CANDIDATE}/{stream}/{name}"] == rec["sha256"],
                      f"TURF221_ANALOGUE_DEPLOYED_TRUNK {stream}/{name}")
    return deployed["features"]


def _arm(rows, part_trunk, part_layers, part_embedding, features):
    stages = graph._graph(rows, part_trunk["trunk"], part_layers["layers"][0], part_layers["layers"][1])
    network = part_embedding["embedding"]
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    data = embedding._design(rows, features, network["encoding"])
    weights = [np.asarray(v) for v in network["weights"]]
    utility = embedding.model._embedding(data, sizes, weights, True)[3]
    pl = flat.refinement._marginals(utility + flat.refinement._offset(rows), sizes, network["temperatures"])
    final = 0.75 * stages["v4"] + 0.25 * pl
    native.Field(rows, stages["v4"]).check(final)
    out = {**stages, "pl": pl, "final": final}
    c.require(all(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() for p in out.values()),
              "TURF221_ANALOGUE_PROBABILITY_RANGE")
    return out


class Losses:
    """Per-race winner NLL and per-runner raw BCE of top2/top3.

    Winner NLL = -log(sum of the win probabilities of the winners); 10 dead-heat races have 2 winners.
    BCE uses the labels top2 / top3 (never the official place depth).
    """

    def __init__(self, rows):
        self.sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
        self.starts = np.r_[0, self.sizes.cumsum()[:-1]]
        c.require(rows.race_id.nunique() == len(self.sizes) and not rows.duplicated(KEYS).any(),
                  "TURF221_ANALOGUE_FIELDS")
        self.labels = {k: rows[k].to_numpy(dtype=float) for k in ("win", "top2", "top3")}
        c.require((np.add.reduceat(self.labels["win"], self.starts) >= 1).all(), "TURF221_ANALOGUE_NO_WINNER")
        race_day = rows.race_date.to_numpy()[self.starts]
        self.days, self.race_day = np.unique(race_day, return_inverse=True)
        self.runner_day = np.repeat(self.race_day, self.sizes)

    def units(self, p):
        winner = np.add.reduceat(p[:, 0] * self.labels["win"], self.starts).clip(EPS, 1)
        out = {"winner_nll": (-np.log(winner), self.race_day)}
        for i, k in ((1, "top2"), (2, "top3")):
            q, y = p[:, i].clip(EPS, 1 - EPS), self.labels[k]
            out[f"{k}_bce"] = (-(y * np.log(q) + (1 - y) * np.log(1 - q)), self.runner_day)
        return out


def draws(strata, seed=SEED):
    """Day indices resampled with replacement within each stratum (semester); one matrix shared by all metrics."""
    columns = []
    rng = np.random.default_rng(seed)
    for value in sorted(set(strata)):
        index = np.flatnonzero(strata == value)
        columns.append(index[rng.integers(len(index), size=(DRAWS, len(index)))])
    return np.concatenate(columns, axis=1)


def difference(losses, a, b, days, strata):
    """Pooled b - a over the selected days (negative = b better), with the shared stratified day bootstrap.

    The pooled value is the sum of unit-level loss differences divided by the number of units
    (races for winner NLL, runners for BCE) on those days.
    """
    out = {}
    ua, ub = losses.units(a), losses.units(b)
    n = len(losses.days)
    pick = draws(strata[days])
    for m in METRICS:
        (la, day), (lb, _) = ua[m], ub[m]
        delta = np.bincount(day, weights=lb - la, minlength=n)[days]
        count = np.bincount(day, minlength=n).astype(float)[days]
        base = np.bincount(day, weights=la, minlength=n)[days]
        sample = delta[pick].sum(axis=1) / count[pick].sum(axis=1)
        lo, hi = np.quantile(sample, (0.025, 0.975)).tolist()
        out[m] = {"baseline": float(base.sum() / count.sum()), "delta": float(delta.sum() / count.sum()),
                  "ci95": [lo, hi], "units": int(count.sum()), "days": int(len(days))}
    return out


def verdict(primary):
    """IMPROVES: all three upper bounds < 0. HARM: any lower bound > 0 (unadjusted). Otherwise INCONCLUSIVE."""
    if all(primary[m]["ci95"][1] < 0 for m in METRICS):
        return "IMPROVES"
    if any(primary[m]["ci95"][0] > 0 for m in METRICS):
        return "HARM"
    return "INCONCLUSIVE"


@threadpool_limits.wrap(limits=1)
def run(output):
    protocol_sha = file_sha(PROTOCOL)
    c.require(PROTOCOL_SHA is not None and protocol_sha == PROTOCOL_SHA, "TURF221_ANALOGUE_PROTOCOL_NOT_FROZEN")
    protocol = c.read(PROTOCOL)
    c.require(file_sha(COMPONENTS) == protocol["components_sha256"], "TURF221_ANALOGUE_COMPONENTS_NOT_FROZEN")
    pins = {}
    rows, witness, parts = _load(c.read(COMPONENTS), pins)
    features = _deployed_checks(parts, pins)
    blocks, integrity = [], {}
    for anchor in SCORED:
        nxt = ANCHORS[ANCHORS.index(anchor) + 1] if anchor != ANCHORS[-1] else LAST_NEXT
        target = rows.loc[rows.race_date.ge(anchor) & rows.race_date.lt(nxt)].reset_index(drop=True)
        arms = {}
        for arm in ARMS:
            r = recipe(arm, anchor)
            arms[arm] = _arm(target, parts[r["trunk"]], parts[r["layers"]], parts[r["embedding"]], features)
        saved = flat._join(target[KEYS], witness, [f"{s}_{graph.CANDIDATE}_{h}" for s in ("v2", "v3", "v4") for h in HEADS])
        for s in ("v2", "v3", "v4"):
            want = saved[[f"{s}_{graph.CANDIDATE}_{h}" for h in HEADS]].to_numpy(float)
            c.require(np.array_equal(arms["M_matched"][s], want), f"TURF221_ANALOGUE_MATCHED_{s} {anchor}")
        record = {"races": int(target.race_id.nunique()), "rows": len(target), "matched_graph_bitwise": True,
                  "recipes": {arm: recipe(arm, anchor) for arm in ARMS}}
        if anchor == "2026-07-01":
            # The matched arm of the deployed vintage is the production turf foundation, bit for bit.
            paths = {name: shadow.OUT / name for name in runtime.MODEL_PINS}
            sizes = flat.refinement.odds.sizes_from_ids(target.race_id.to_numpy())
            production = runtime._forecasts(target, sizes, paths)
            c.require(np.array_equal(production, arms["M_matched"]["final"]), "TURF221_ANALOGUE_PRODUCTION_PARITY")
            record["production_blend_bitwise"] = True
        integrity[anchor] = record
        frame = target[[*KEYS, "win", "top2", "top3", "source", "field_size"]].copy()
        for arm, stages in arms.items():
            for s in STAGES:
                for i, h in enumerate(HEADS):
                    frame[f"{arm}__{s}__{h}"] = stages[s][:, i]
        frame["semester"] = anchor
        blocks.append(frame)
        print(anchor, "three arms built", len(target), flush=True)
    table = pd.concat(blocks, ignore_index=True)
    store = ArtifactStore(Path(output).resolve())
    saved = store.write_parquet("analogue-predictions.parquet", table)
    result = score(table)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "schema": "stable-rollover221-turf-analogue-v2",
                "protocol_sha": protocol_sha,
                "components_sha": protocol["components_sha256"],
                "integrity": integrity,
                "result": result,
                "inputs": pins,
                "code": {str(Path(p).resolve().relative_to(ROOT)): file_sha(Path(p))
                         for p in (__file__, graph.__file__, runtime.__file__, embedding.__file__)},
                "files": {saved.name: file_sha(saved)},
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


def score(table):
    losses = Losses(table)
    strata = table.groupby("race_date").semester.first().reindex(losses.days).to_numpy()

    def probs(arm, stage="final"):
        return table[[f"{arm}__{stage}__{h}" for h in HEADS]].to_numpy(float)

    def days_of(semesters):
        return np.flatnonzero(np.isin(strata, semesters))

    def diff(a, b, semesters, stage="final"):
        return difference(losses, probs(a, stage), probs(b, stage), days_of(semesters), strata)

    primary = diff("I_incumbent", "X_held_layers", JANUARY)
    result = {"verdict": verdict(primary), "primary_X_minus_I_january": primary}
    result["supporting"] = {
        "X_minus_I_six_semesters": diff("I_incumbent", "X_held_layers", SCORED),
        "X_minus_I_per_semester": {a: diff("I_incumbent", "X_held_layers", [a]) for a in SCORED},
        "X_minus_I_january_leave_one_out": {
            a: diff("I_incumbent", "X_held_layers", [b for b in JANUARY if b != a]) for a in JANUARY},
        "X_minus_M_january": diff("M_matched", "X_held_layers", JANUARY),
        "X_minus_M_six_semesters": diff("M_matched", "X_held_layers", SCORED),
        "X_minus_M_per_semester": {a: diff("M_matched", "X_held_layers", [a]) for a in SCORED},
        "M_minus_I_january": diff("I_incumbent", "M_matched", JANUARY),
        "stages_X_minus_I_january": {s: diff("I_incumbent", "X_held_layers", JANUARY, s) for s in STAGES},
        "stages_X_minus_M_january": {s: diff("M_matched", "X_held_layers", JANUARY, s) for s in STAGES},
        "slices_X_minus_I_january": _slices(table),
    }
    return result


def _slices(table):
    out = {}
    jan = table.semester.isin(JANUARY)
    for name, labels in {
        "source": table.source.astype(str),
        "field_size": pd.cut(table.field_size, [0, 10, 14, 99], labels=["<=10", "11-14", ">=15"]).astype(str),
    }.items():
        out[name] = {}
        # source and field size are the same for every runner of a race
        for value in sorted(labels[jan].unique()):
            take = (jan & labels.eq(value)).to_numpy()
            sub = table.loc[take].reset_index(drop=True)
            losses = Losses(sub)
            sub_strata = sub.groupby("race_date").semester.first().reindex(losses.days).to_numpy()
            a = sub[[f"I_incumbent__final__{h}" for h in HEADS]].to_numpy(float)
            b = sub[[f"X_held_layers__final__{h}" for h in HEADS]].to_numpy(float)
            out[name][value] = difference(losses, a, b, np.arange(len(losses.days)), sub_strata)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("components")
    r = sub.add_parser("run")
    r.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "components":
        COMPONENTS.write_text(json.dumps(components({}), indent=1, ensure_ascii=False) + "\n")
        print(COMPONENTS, file_sha(COMPONENTS))
    else:
        print(run(a.output))


if __name__ == "__main__":
    main()

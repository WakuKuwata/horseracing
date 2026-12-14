"""Noise, screening and confirmation of place-head arms under the frozen ``protocol.json``.

    live/.venv/bin/python -m scripts.place_accuracy218.run noise
    live/.venv/bin/python -m scripts.place_accuracy218.run screen
    live/.venv/bin/python -m scripts.place_accuracy218.run confirm --head top2 --arm C3
    live/.venv/bin/python -m scripts.place_accuracy218.run n2
    live/.venv/bin/python -m scripts.place_accuracy218.run confirm --head top2 --arm C3 --amendment v2

Each command writes one JSON under ``artifacts/.../evaluation`` and prints it. Nothing is fitted here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics

import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1

from . import evaluate as E
from . import fit as F

P = E.PROTOCOL
HEADS = ("top2", "top3")
CANDIDATES = tuple(P["candidates"])
ALPHA = 2 * P["confirmation"]["one_sided_alpha"]
WIN = F.ROOT / "artifacts/source-exclusive180/quality/predictions/win100"


def save(name, value, once=False):
    """``once``: a submission. The same inputs may rewrite the same bytes; anything else is refused."""
    out = F.ART / "evaluation" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "protocol_sha": (E.HERE / "protocol.hash.txt").read_text().strip(),
        **value,
    }
    text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    if once and out.exists():
        F.require(out.read_text() == text, "SUBMISSION_RESULT_DIFFERS")
    out.write_text(text)
    print(text, end="")


def bundles(arm, head, window):
    return [E.bundle(arm, head, E.years_of(window), seeds) for seeds in E.BUNDLES]


def noise(_args):
    """What the judging design can see: spread of 'BASE vs BASE with other seeds' (true effect 0)."""
    z = statistics.NormalDist().inv_cdf(1 - P["confirmation"]["one_sided_alpha"])
    t = E._t_quantile(1 - P["confirmation"]["one_sided_alpha"], len(E.BUNDLES) - 1)
    out = {}
    for head in HEADS:
        for window in E.WINDOWS:
            row = E.null_noise(head, window)
            k = len(E.BUNDLES)
            row["design_seed_se"] = row["pair_retraining_sd"] / k**0.5
            row["design_se_total"] = float(
                np.hypot(row["pair_sampling_se"], row["design_seed_se"])
            )
            needed = float(
                np.hypot(z * row["pair_sampling_se"], t * row["design_seed_se"])
            )
            row["point_needed_to_confirm"] = -needed
            row["effect_for_80pct_power"] = -(needed + 0.8416 * row["design_se_total"])
            out[f"{head}/{window}"] = row
    save(
        "noise",
        {
            "kind": "null_noise",
            "note": "a lower bound for real candidates",
            "rows": out,
        },
    )


def _single(candidate, baseline, mask=None):
    F.require(candidate[E.KEYS].equals(baseline[E.KEYS]), "PAIRED_ROWS_DIFFER")
    keep = np.ones(len(candidate), bool) if mask is None else mask(candidate)
    diff = (E.bce(candidate.p, candidate.y) - E.bce(baseline.p, baseline.y))[keep]
    days, num, den = E.by_day(candidate.loc[keep], diff)
    boot = race_block_ratio_bootstrap_ci_v1(
        num, den, days, alpha=0.05, **E.BOOTSTRAP
    ).row(0)
    return {"point": boot.point, "low": boot.ci_low, "high": boot.ci_high}


def screen(_args):
    """Development window, registered seeds only. Decides what may be submitted; confirms nothing."""
    rule, seeds, years = (
        P["screening"],
        tuple(P["screening"]["seeds"]),
        E.years_of("dev"),
    )
    out = {"kind": "screening", "window": years, "seeds": seeds, "heads": {}}
    for head in HEADS:
        base = E.bundle("BASE", head, years, seeds)
        rows = {}
        for arm in CANDIDATES:
            cand = E.bundle(arm, head, years, seeds)
            pooled = _single(cand, base)
            yearly = {
                str(y): _single(cand, base, E.year_mask(y))["point"] for y in years
            }
            negative = sum(v < 0 for v in yearly.values())
            rows[arm] = {
                "pooled": pooled,
                "by_year": yearly,
                "years_negative": negative,
                "eligible": bool(pooled["point"] < 0 and negative >= 4),
                "bce": float(E.bce(cand.p, cand.y).mean()),
                "ece": E.ece(cand),
            }
        eligible = {a: r["pooled"]["point"] for a, r in rows.items() if r["eligible"]}
        out["heads"][head] = {
            "baseline_bce": float(E.bce(base.p, base.y).mean()),
            "baseline_ece": E.ece(base),
            "arms": rows,
            "submit": min(eligible, key=eligible.get) if eligible else None,
        }
    out["rule"] = rule["rule"]
    save("screening", out)


def _win(years):
    return pd.concat(
        [pd.read_parquet(WIN / f"{y}.parquet") for y in years], ignore_index=True
    )


def _pinned(files):
    """Every archived file the amendment names must still be the bytes that were fixed."""
    for path, sha in files.items():
        F.require(
            hashlib.sha256((F.ROOT / path).read_bytes()).hexdigest() == sha,
            "AMENDMENT_INPUT_CHANGED",
        )


def _win_adopted_files(spec, years):
    """Repo-relative paths of what ``_win_adopted`` reads (receipts and predictions)."""
    from scripts.jrdb_loop_probe197 import evaluate as E197

    base = F.ROOT / "artifacts/jrdb-feature-probe182/training"
    out = []
    for year in years:
        for seed in spec["seeds"]:
            receipt = base / f"completed/C112/year={year}/seed={seed}.json"
            done = json.loads(receipt.read_text())
            out += [
                receipt,
                base / done["output"] / "predictions.parquet",
                E197.out_dir(spec["arm"], year, seed) / "predictions.parquet",
            ]
    return sorted(str(path.relative_to(F.ROOT)) for path in out)


def _win_adopted(spec, years):
    """Yearly past predictions of the win recipe adopted in 201: 0.5 x saved 112-column binary
    + 0.5 x S+K conditional per seed, then the mean over the seeds. Final-odds input, never
    renormalised within a race, none of the later decision-time stages."""
    from scripts.jrdb_clr_probe192.evaluate import weighted_raw
    from scripts.jrdb_feature_probe181.evaluate import ensemble
    from scripts.jrdb_loop_probe197 import evaluate as E197

    seeds = list(spec["seeds"])
    F.require(spec["weights"] == E197.HALF, "AMENDMENT_WEIGHTS_DIFFER")
    parts = []
    for year in years:
        blended = []
        for seed in seeds:
            pair = {
                "native112": E197.native112(year, seed),
                "parent": pd.read_parquet(
                    E197.out_dir(spec["arm"], year, seed) / "predictions.parquet"
                ),
            }
            for frame in pair.values():
                F.require(
                    "seed" not in frame or bool(frame.seed.eq(seed).all()),
                    "WIN_SEED_IDENTITY_DIFFERS",
                )
            blended.append(weighted_raw(pair, E197.HALF))
        parts.append(ensemble(blended, seeds))
    return pd.concat(parts, ignore_index=True)


def _guards(cand, base, other_cand, other_base, head, win):
    out = {
        "recent": E.three_way(E.paired(cand, base, E.year_mask(E.WINDOWS["recent"][0])))
    }
    for name in E.SIZES:
        out[f"field {name}"] = E.three_way(E.paired(cand, base, E.size_mask(name)))
    ece_c, ece_b = (
        float(np.mean([E.ece(f) for f in frames])) for frames in (cand, base)
    )
    out["ece"] = {
        "candidate": ece_c,
        "baseline": ece_b,
        "state": "PASS" if ece_c - ece_b <= 0.001 and ece_c < 0.05 else "FAIL",
    }
    pair = (lambda a, b: (a, b)) if head == "top2" else (lambda a, b: (b, a))
    rate_c = float(
        np.mean(
            [
                E.order_rate(*pair(c, o), win)
                for c, o in zip(cand, other_cand, strict=True)
            ]
        )
    )
    rate_b = float(
        np.mean(
            [
                E.order_rate(*pair(b, o), win)
                for b, o in zip(base, other_base, strict=True)
            ]
        )
    )
    out["order"] = {
        "candidate": rate_c,
        "baseline": rate_b,
        "state": "PASS" if rate_c >= rate_b - 0.005 else "FAIL",
    }
    return out


def confirm(args):
    """One submission: primary window, 5 bundles on both arms, the frozen interval and guards."""
    screening = json.loads((F.ART / "evaluation/screening.json").read_text())
    F.require(
        screening["heads"][args.head]["submit"] == args.arm,
        "ARM_NOT_SELECTED_BY_SCREENING",
    )
    years, other = E.years_of("primary"), "top3" if args.head == "top2" else "top2"
    amend = E.amendment(args.amendment) if args.amendment else None
    if amend:
        spec = amend["guards"]["order"]["win"]
        F.require(
            amend["arms"] == {h: screening["heads"][h]["submit"] for h in HEADS},
            "AMENDMENT_ARMS_DIFFER",
        )
        F.require(
            sorted(spec["files"]) == _win_adopted_files(spec, years),
            "AMENDMENT_INPUT_SET",
        )
        _pinned(spec["files"])
        win = _win_adopted(spec, years)
    else:
        win = _win(years)
    cand, base = (
        bundles(args.arm, args.head, "primary"),
        bundles("BASE", args.head, "primary"),
    )
    other_base = bundles("BASE", other, "primary")
    same_arm = screening["heads"][other]["submit"] == args.arm
    other_cand = bundles(args.arm, other, "primary") if same_arm else other_base
    primary = E.paired(cand, base, alpha=ALPHA)
    total = E.total_interval(primary)
    guards = _guards(cand, base, other_cand, other_base, args.head, win)
    vetoes = ["recent", "field 5-7", "field 8+", "ece", "order"]
    failed = [name for name in vetoes if guards[name]["state"] == "FAIL"]
    open_ = [name for name in vetoes if guards[name]["state"] == "INCONCLUSIVE"]
    by_year = {str(y): E.paired(cand, base, E.year_mask(y))["point"] for y in years}
    result = {
        "kind": "confirmation",
        "head": args.head,
        "arm": args.arm,
        "window": years,
        "one_sided_alpha": P["confirmation"]["one_sided_alpha"],
        "primary": {**primary, **total},
        "registered_seeds_only": _single(cand[0], base[0]),
        "by_year": by_year,
        "baseline_bce": float(np.mean([E.bce(f.p, f.y).mean() for f in base])),
        "candidate_bce": float(np.mean([E.bce(f.p, f.y).mean() for f in cand])),
        "guards": guards,
        "guards_failed": failed,
        "guards_inconclusive": open_,
        "verdict": "CONFIRMED" if total["high"] < 0 and not failed else "NOT_CONFIRMED",
    }
    name = f"confirm-{args.head}-{args.arm}"
    if not amend:
        return save(name, result, once=True)
    before = json.loads((F.ART / f"evaluation/{name}.json").read_text())
    F.require(
        json.loads(json.dumps(_outside_order(result))) == _outside_order(before),
        "AMENDMENT_CHANGED_MORE_THAN_ORDER",
    )
    pair = (lambda a, b: (a, b)) if args.head == "top2" else (lambda a, b: (b, a))
    save(
        f"confirm-{args.amendment}-{args.head}-{args.arm}",
        {
            **result,
            "amendment": args.amendment,
            "amendment_sha": (E.HERE / f"amendment-{args.amendment}.hash.txt")
            .read_text()
            .strip(),
            "decided_after_prior_verdict": True,
            "prior_verdict": before["verdict"],
            "same_as_prior_outside_order": True,
            "submission": amend["submissions"]["this_amendment"][args.head],
            "order_scope": "both place heads from the same arm, shown together",
            "order_report_only": {
                "candidate": [
                    E.order_breakdown(*pair(c, o), win)
                    for c, o in zip(cand, other_cand, strict=True)
                ],
                "baseline": [
                    E.order_breakdown(*pair(b, o), win)
                    for b, o in zip(base, other_base, strict=True)
                ],
            },
        },
        once=True,
    )


def _outside_order(result):
    """Everything an amendment of the order guard must leave exactly as it was."""
    keep = {
        k: v
        for k, v in result.items()
        if k not in ("guards", "guards_failed", "verdict", "protocol_sha")
    }
    keep["guards"] = {k: v for k, v in result["guards"].items() if k != "order"}
    keep["failed_outside_order"] = [g for g in result["guards_failed"] if g != "order"]
    return keep


def n2(_args):
    """Exploratory only: top2 rescaled to sum to 2 per race, against the same bundle unscaled."""
    out = {"kind": "exploratory_n2", "submitted": False, "windows": {}}
    for window in ("dev", "primary"):
        base = bundles("BASE", "top2", window)
        cand = [E.normalise(f, 2.0) for f in base]
        result = E.paired(cand, base)
        out["windows"][window] = {
            **result,
            **E.total_interval(result),
            "by_year": {
                str(y): E.paired(cand, base, E.year_mask(y))["point"]
                for y in E.years_of(window)
            },
            "ece_candidate": float(np.mean([E.ece(f) for f in cand])),
            "ece_baseline": float(np.mean([E.ece(f) for f in base])),
        }
    save("n2", out)


def order_diagnosis(_args):
    """After the verdict, not part of the rule: which inequality breaks, against which win model."""
    years, seeds, keys = E.years_of("primary"), E.BUNDLES[0], ["race_id", "horse_id"]
    sk_root = F.ROOT / "artifacts/jrdb-loop-probe197/fits/S+K"
    sk = []
    for year in years:
        frames = [
            pd.read_parquet(sk_root / f"year={year}/seed={seed}/predictions.parquet")
            for seed in seeds
        ]
        sk.append(
            frames[0][keys].assign(
                p_raw=np.mean([f.p_raw.to_numpy(float) for f in frames], axis=0)
            )
        )
    wins = {
        "registered win100 (no S/K)": _win(years),
        "197 conditional S+K": pd.concat(sk, ignore_index=True),
    }
    heads = {
        (arm, head): E.bundle(arm, head, years, seeds)
        for arm in ("BASE", "C3")
        for head in HEADS
    }
    rows = {}
    for win_name, win in wins.items():
        for label, a2, a3 in (
            ("BASE", "BASE", "BASE"),
            ("C3", "C3", "C3"),
            ("C3 top2 + BASE top3", "C3", "BASE"),
        ):
            table = heads[a2, "top2"][keys + ["p"]].merge(
                heads[a3, "top3"][keys + ["p"]], on=keys, suffixes=("2", "3")
            )
            table = table.merge(win[keys + ["p_raw"]], on=keys, validate="one_to_one")
            first, second = table.p_raw > table.p2, table.p2 > table.p3
            rows[f"{label} | {win_name}"] = {
                "races": int(table.race_id.nunique()),
                "races_win_above_top2": float(
                    first.groupby(table.race_id).any().mean()
                ),
                "races_top2_above_top3": float(
                    second.groupby(table.race_id).any().mean()
                ),
                "races_any": float(
                    (first | second).groupby(table.race_id).any().mean()
                ),
                "median_gap_win_minus_top2": float(
                    (table.p_raw - table.p2)[first].median()
                )
                if first.any()
                else None,
                "median_win_of_those_horses": float(table.p_raw[first].median())
                if first.any()
                else None,
            }
    save(
        "order-diagnosis",
        {
            "kind": "diagnosis_after_verdict",
            "changes_verdict": False,
            "seeds": seeds,
            "rows": rows,
        },
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    for name, action in (
        ("noise", noise),
        ("screen", screen),
        ("n2", n2),
        ("order", order_diagnosis),
    ):
        sub.add_parser(name).set_defaults(action=action)
    c = sub.add_parser("confirm")
    c.add_argument("--head", required=True, choices=HEADS)
    c.add_argument("--arm", required=True, choices=CANDIDATES)
    c.add_argument("--amendment", choices=["v2"])
    c.set_defaults(action=confirm)
    args = p.parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()

"""222 の期待値を早い時点(10 時)のオッズで計算し直しても、帯ごとの過去の回収率が保たれるか(2026-12-19・説明の確認で採否ではない)。

  training/.venv/bin/python scripts/roi_loop/winplace/liveroi_early.py
"""
import sys, json
sys.path.insert(0, "scripts/roi_loop/winplace")
import numpy as np, pandas as pd
import liveroi as LR
o = LR.table()
h = pd.read_parquet("artifacts/roi_loop/winplace/panel.parquet", columns=["race_id","horse_number","t10_win","t10_lead"])
o = o.merge(h, on=["race_id","horse_number"], how="left", validate="one_to_one")
ok = o.t10_win.gt(0).groupby(o.race_id).transform("all")
ef = np.exp(o.f)
def ev_at(col, d):
    e = np.exp(d.f)
    return e / (e / d[col]).groupby(d.race_id).transform("sum")
out = {"races_all": int(o.race_id.nunique()), "races_with_t10": int(o[ok].race_id.nunique())}
s = o[ok].copy()
s["ev_tyb"] = s.ev
s["ev_t10"] = ev_at("t10_win", s)
s["ev_fin"] = ev_at("odds", s)
for name in ("ev_tyb", "ev_t10", "ev_fin"):
    b = pd.cut(s[name], LR.EV, right=False)
    out[name] = {str(k): LR.roi(g.assign(ev=g[name])) | {"since2019": LR.roi(g[g.year >= 2019].assign(ev=g[name])).get("roi")} for k, g in s.groupby(b, observed=True)}
    ge = s[s[name] >= 1.0]
    out[name]["ge_1.0"] = LR.roi(ge.assign(ev=ge[name])) | {"since2019": LR.roi(ge[ge.year >= 2019].assign(ev=ge[name])).get("roi")}
bt, b10 = pd.cut(s.ev_tyb, LR.EV, right=False), pd.cut(s.ev_t10, LR.EV, right=False)
out["t10_vs_tyb_same_band_among_t10_ge_1"] = float((bt == b10)[s.ev_t10 >= 1].mean())
out["t10_ge1_also_tyb_ge1"] = float((s.ev_tyb >= 1)[s.ev_t10 >= 1].mean())
out["t10_lead_median_min"] = float(s.drop_duplicates("race_id").t10_lead.median())
json.dump(out, open("docs/roi-loop-20261211/live-roi-early-odds-20261219.json","w"), ensure_ascii=False, indent=1, default=float)
for name in ("ev_tyb","ev_t10","ev_fin"):
    print(name)
    for k, x in out[name].items():
        print(f"  {k:14s} {x['bets']:7d} 見込み {x.get('expected',0):.2f} 実際 {x['roi']:.3f} 下限 {x['lower95']:.3f} 2019+ {x['since2019']:.3f}")
print({k: v for k, v in out.items() if not k.startswith("ev_")})

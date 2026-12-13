"""資料 win-market-odds-20261211 への意見の裏づけ(記述のみ・台帳には書かない)。"""
import sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "scripts/roi_loop")
import core

h, _, _ = core.load_panel(timed=True)
elig = core.eligible_races(h, ["prev", "t10", "tyb", "final"])
h = h[h.race_id.isin(elig) & h.track_type.ne("障")].copy()
h = h[h.race_date >= "2023-01-01"].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
y = (h.win_payout > 0).to_numpy()
ok = pd.Series(y).groupby(h.race_id.to_numpy()).sum()
h = h[h.race_id.isin(ok[ok == 1].index)].reset_index(drop=True)
y = (h.win_payout > 0).to_numpy()
start = np.flatnonzero(~h.race_id.duplicated().to_numpy())
race = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(h)]))
late = (h.race_date >= core.V_START).to_numpy()[start]
days = h.race_date.to_numpy()[start]
print("races", len(start), "dev(2023-01..11-08)", (~late).sum(), "V", late.sum())

def norm(v):
    return v / np.add.reduceat(v, start)[race]

def loss(prob):
    return -np.log(prob[y])

def fit(F):
    def prob(w):
        z = F @ w
        return norm(np.exp(z - np.maximum.reduceat(z, start)[race]))
    def obj(w):
        v = prob(w)
        return loss(v)[~late].mean(), (v - y)[~late[race]] @ F[~late[race]] / (~late).sum()
    r = minimize(obj, np.ones(F.shape[1]) / F.shape[1], jac=True, method="BFGS", tol=1e-8)
    return r.x, prob(r.x)

def boot(delta):
    d = pd.DataFrame({"d": delta[late], "n": 1}).groupby(days[late]).sum().to_numpy()
    w = np.random.default_rng(11).multinomial(len(d), np.full(len(d), 1 / len(d)), 4000)
    t, c = (w @ d).T
    return delta[late].mean(), np.quantile(t / c, [.025, .975])

q = {k: norm(1 / h[c].to_numpy()) for k, c in [("prev", "k_kijun_odds"), ("t10", "odds_t10"), ("tyb", "odds_tyb"), ("final", "odds")]}
print("\n[1] 市場の対数損失(V・時点別。指数は開発期間で補正)")
adj = {}
for k, v in q.items():
    w, adj[k] = fit(np.log(v)[:, None])
    print(f"  {k:5s} raw {loss(v)[late].mean():.5f}  補正後 {loss(adj[k])[late].mean():.5f}  指数 {w[0]:.3f}")
for a, b in [("prev", "t10"), ("t10", "tyb"), ("tyb", "final")]:
    m, ci = boot(loss(adj[b]) - loss(adj[a]))
    print(f"  {a}→{b}: {m:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]")

print("\n[2] 17 分前の市場に、前日モデル(JRDB 基準オッズを含む・投票プールのオッズは見ない)を足す(開発期間で指数を決めて V で比較)")
p = norm(h.p_pre.to_numpy())
print(f"  p_pre 単独 {loss(p)[late].mean():.5f}")
w, both = fit(np.log(np.column_stack([q["tyb"], p])))
m, ci = boot(loss(both) - loss(adj["tyb"]))
print(f"  q_tyb^{w[0]:.3f} × p_pre^{w[1]:.3f}: {loss(both)[late].mean():.5f}  差 {m:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]")
w3, both3 = fit(np.log(np.column_stack([q["tyb"], q["prev"]])))
m, ci = boot(loss(both3) - loss(adj["tyb"]))
print(f"  q_tyb^{w3[0]:.3f} × 基準オッズ^{w3[1]:.3f}: 差 {m:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]")
v5 = norm(h.p_v5_tyb.to_numpy())
m, ci = boot(loss(v5) - loss(adj["tyb"]))
print(f"  v5(17 分前オッズ入り): {loss(v5)[late].mean():.5f}  差 {m:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]")
ev = both * h.odds_tyb.to_numpy()
print(f"  組合せ確率×17分前オッズ: 最大 {ev[late[race]].max():.3f}  >1.2 {int((ev[late[race]]>1.2).sum())}  >1.0 {int((ev[late[race]]>1.0).sum())}")

print("\n[3] 現行条件を前日モデルで模した候補(p×O>1.2・モデル 3 位以内・人気−モデル順位≥3)・V")
g = h.groupby("race_id", sort=False)
prank = g.p_pre.rank(method="min", ascending=False).to_numpy()
orank = g.odds_tyb.rank(method="min").to_numpy()
sel = (p * h.odds_tyb.to_numpy() > 1.2) & (prank <= 3) & (orank - prank >= 3) & late[race]
o_t, o_f, pay = h.odds_tyb.to_numpy(), h.odds.to_numpy(), h.win_payout.to_numpy() / 100
n = sel.sum()
print(f"  点数 {n} レース {np.unique(race[sel]).size} 的中 {y[sel].sum()}  予測勝数 {p[sel].sum():.1f}  市場(17分前) {q['tyb'][sel].sum():.1f}  市場(確定) {q['final'][sel].sum():.1f}")
print(f"  p×O {100*(p*o_t)[sel].mean():.1f}%  勝ち馬×17分前オッズ {100*(y*o_t)[sel].mean():.1f}%  確定払戻 {100*pay[sel].mean():.1f}%")
r = np.log(o_f / o_t)
print(f"  確定/17分前オッズ(幾何平均): 候補全体 {np.exp(r[sel].mean()):.3f}  うち的中 {np.exp(r[sel & y].mean()):.3f}  全馬 {np.exp(r[late[race]].mean()):.3f}  全勝ち馬 {np.exp(r[late[race] & y].mean()):.3f}")
print(f"  候補のうち確定で 17 分前より下がった割合 {100*(r[sel]<0).mean():.0f}%")

print("\n[4] 同じモデル勝率帯の中で、市場の評価が違うと実勝率はどう変わるか(V・全頭)")
ratio = np.log(q["tyb"] / p)
pb = pd.cut(p, [0, .03, .06, .10, .16, .25, 1], labels=["<3%", "3-6%", "6-10%", "10-16%", "16-25%", "25%+"])
rb = pd.cut(ratio, [-9, -0.5, -0.15, 0.15, 0.5, 9], labels=["市場がかなり低い", "やや低い", "同程度", "やや高い", "かなり高い"])
t = pd.DataFrame({"pb": pb, "rb": rb, "p": p, "q": q["tyb"], "y": y})[late[race]]
out = t.groupby(["pb", "rb"], observed=True).agg(n=("y", "size"), model=("p", "mean"), market=("q", "mean"), actual=("y", "mean"))
out[["model", "market", "actual"]] = (out[["model", "market", "actual"]] * 100).round(1)
print(out.to_string())

print("\n[5] 前日モデルは確定の市場にも情報を足すか")
w, bf = fit(np.log(np.column_stack([q["final"], p])))
m, ci = boot(loss(bf) - loss(adj["final"]))
print(f"  q_final^{w[0]:.3f} × p_pre^{w[1]:.3f}: 差 {m:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}]")
print("[6] 組合せ確率(17 分前の市場×前日モデル)で選び直した場合・V")
for th in (1.0, 1.1, 1.2):
    s = (ev > th) & late[race]
    print(f"  >{th}: 点数 {s.sum()} レース {np.unique(race[s]).size} 的中 {y[s].sum()}  予測 {100*ev[s].mean():.1f}%  17分前オッズのまま {100*(y*o_t)[s].mean():.1f}%  確定払戻 {100*pay[s].mean():.1f}%  確定/17分前 {np.exp(r[s].mean()):.3f}")
print("[7] 17 分前→確定のオッズ変化を、17 分前に分かる量で説明できるか(全馬・V の相関)")
lr = np.log(q["tyb"] / p)
l10 = np.log(h.odds_tyb.to_numpy() / h.odds_t10.to_numpy())
m_ = late[race] & np.isfinite(l10)
for name, v in [("log(市場17分前/前日モデル)", lr), ("10時→17分前の変化", l10), ("log 17分前オッズ", np.log(o_t))]:
    print(f"  {name}: 相関 {np.corrcoef(v[m_], r[m_])[0,1]:+.3f}")

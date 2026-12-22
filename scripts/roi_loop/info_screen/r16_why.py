"""第 16 回の開発の後の点検(記述だけ・判定には使わない): 作り直し版の疑いがある調教分析の指数を抜いた「流れ + 文章」では、どこまで残るか。

  live/.venv/bin/python scripts/roi_loop/info_screen/r16_why.py
"""
from __future__ import annotations

import r15
import r16
import yardstick as Y

R = Y.R
f = Y.with_text(r16.trees(Y.with_text(Y.corrections(), "base", "text_base", "text")), "tree", "text_bundle", "bundle")
g = r15.with_text(Y.LAST)[0].set_index(Y.KEYS).f_new
f = f.set_index(Y.KEYS)
f["flow_text"] = g.reindex(f.index).fillna(f.flow)
f = f.reset_index()
y = Y.Yardstick(f, (*Y.ARMS, "bundle", "flow_text", "tree"))
full = y.judge(y.y)
rep = {"flow_text_vs_flow": Y.compare(y, "flow_text", "flow", 1.96, full), "bundle_vs_flow_text": Y.compare(y, "bundle", "flow_text", 1.96, full),
       "bundle_vs_tree(文章の分)": Y.compare(y, "bundle", "tree", 1.96, full), "level": {c: Y.level(y, c, full[0]) for c in ("flow", "flow_text", "tree", "bundle")}}
p, m = full[0], y.year[y.dev]
rep["by_year_same_count"] = {int(k): {c: [round(float((p * y.odds)[y.pick[c] & (m == k)].mean()), 3), round(float(y.pay[y.pick[c] & (m == k)].mean()), 3)]
                                      for c in ("base", "flow", "bundle")} for k in Y.DEV}
R.dump(R.DOC / "r16-why.json", rep)

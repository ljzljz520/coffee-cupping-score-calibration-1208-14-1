import sys
sys.path.insert(0, "/workspace")
from coffee_cupping import data as D, engine as E

ds = D.new_dataset()
truth, judges, order = ds["truth"], ds["judges"], ds["order"]
print("cups:", len(truth), "anchors:", len(D.ANCHOR_IDS))
print("J4 scales:", [D.flavor_scale("J4", r, False) for r in range(6)])
print("J2 scales:", [D.flavor_scale("J2", r, False) for r in range(6)])

bals = D.generate_ballots(truth, judges, order, sessions=4, seed=7, bridged=False)
print("ballots(4 sessions, unbridged):", len(bals))
anch = {c: truth[c]["flavor"] for c in D.ANCHOR_IDS}
fit = E.fit(bals, anch)
for pair in D.ISLAND_PAIRS:
    print(pair, "->", E.contrast_status(fit, *pair))
print("C01 vs C02:", E.contrast_status(fit, "C01", "C02"))
print("rank tail:", E.ranking(fit)[-3:])

bals_b = D.generate_ballots(truth, judges, order, sessions=4, seed=7, bridged=True)
fit_b = E.fit(bals_b, anch)
for pair in D.ISLAND_PAIRS:
    print("bridged", pair, "->", E.contrast_status(fit_b, *pair),
          "q:", round(fit_b["cups"][pair[0]]["q"], 3),
          round(fit_b["cups"][pair[1]]["q"], 3))
errs = [abs(fit_b["cups"][c]["q"] - truth[c]["flavor"]) for c in D.MAIN_CUPS]
print("max flavor err main comp (4 sessions):", round(max(errs), 4))
print("bitter slope control C37 judge J1:",
      fit_b["judge_bitterness_slopes"].get("C37", {}).get("J1"))

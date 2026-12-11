import sys
import time

sys.path.insert(0, "/workspace")
from coffee_cupping import data as D, engine as E, replay as R

ds = D.new_dataset()
SESSIONS = 975          # 975 campaigns -> ~1.99M tickets (>= 1.8M target)
t0 = time.perf_counter()
rep = R.replay(ds, sessions=SESSIONS, bridged=False, workers=2)
print("ballots:", rep["ballots"])
print("wall: %.3fs  (gen %.3fs / merge %.3fs / fit %.3fs)" % (
    rep["wall"], rep["gen_s"], rep["merge_s"], rep["fit_s"]))
fit = rep["fit"]
truth = ds["truth"]
errs = {c: abs(fit["cups"][c]["q"] - truth[c]["flavor"]) for c in D.MAIN_CUPS}
print("max flavor error vs blind calibration:", round(max(errs.values()), 4))
order_est = sorted(D.MAIN_CUPS, key=lambda c: -fit["cups"][c]["q"])
order_true = sorted(D.MAIN_CUPS, key=lambda c: -truth[c]["flavor"])
print("ranking identical to truth:", order_est == order_true)
if order_est != order_true:
    for a, b in zip(order_est, order_true):
        if a != b:
            print("first swap: got", a, "expected", b)
            break
for pair in D.ISLAND_PAIRS:
    print(pair, "->", E.contrast_status(fit, *pair))
print("control bitterness slopes:")
for c in D.CONTROL_IDS:
    print(" ", c, round(fit["bitterness_slopes"][c], 3),
          "drift truth", truth[c]["bitter_drift"])

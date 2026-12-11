"""Acceptance tests for the cupping scoring bench.

Run:  python3 -I accept_test.py
Every check maps to a clause in the task statement; the process exits
non-zero on the first failure.
"""
import sys
import time

sys.path.insert(0, "/workspace")
from coffee_cupping import data as D, engine as E, replay as R
import random

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("[PASS] " if cond else "[FAIL] ") + name + (("  -- " + detail) if detail else ""))


def main():
    ds = D.new_dataset()
    truth, judges, order = ds["truth"], ds["judges"], ds["order"]
    anchors = {c: truth[c]["flavor"] for c in D.ANCHOR_IDS}

    # ------------------------------------------------------------ 1. ruler equivalence
    bals = D.generate_ballots(truth, judges, order, sessions=40, seed=11, bridged=False)
    fit = E.fit(bals, anchors)
    errs = {c: abs(fit["cups"][c]["q"] - truth[c]["flavor"]) for c in D.MAIN_CUPS}
    check("1a 两套尺折五分制后估值在盲杯标定值0.05内",
          max(errs.values()) < 0.05,
          "max err = %.4f" % max(errs.values()))

    est_order = sorted(D.MAIN_CUPS, key=lambda c: -fit["cups"][c]["q"])
    true_order = sorted(D.MAIN_CUPS, key=lambda c: -truth[c]["flavor"])
    check("1b 入围次序逐杯与真值一致、不串位", est_order == true_order)

    # per-round batch ordering consistency: rank any round's cup subset by
    # the same pooled estimates and confirm no inversions vs truth
    inversion = False
    for rnd in range(D.ROUNDS):
        seq = [c for c in order[rnd] if c in D.MAIN_CUPS]
        sub_est = sorted(seq, key=lambda c: -fit["cups"][c]["q"])
        sub_true = sorted(seq, key=lambda c: -truth[c]["flavor"])
        inversion |= sub_est != sub_true
    check("1c 每批先后顺序与风味估值一致", not inversion)

    # ------------------------------------------------------------ 2. generous judge final-round switch
    sched_j4 = [D.flavor_scale("J4", r, False) for r in range(D.ROUNDS)]
    check("2a 爱给高分评委前5轮五分制、仅末轮换百分制",
          sched_j4[:-1] == [D.S5] * 5 and sched_j4[-1] == D.S100, str(sched_j4))
    # J4 ballots must exist on s100 only in the final round
    j4_rounds = {}
    for b in bals:
        if b["judge"] == "J4":
            j4_rounds.setdefault(b["rnd"], set()).add(b["scale"])
    check("2b J4原始选票保留换尺痕迹",
          all(j4_rounds[r] == {D.S5} for r in range(5))
          and j4_rounds[5] == {D.S100})

    # ------------------------------------------------------------ 3. bitterness direction per judge
    jslopes = fit["judge_bitterness_slopes"]
    main_judges = [f"J{i}" for i in range(1, D.MAIN_JUDGES + 1)]
    bad = []
    for c in D.CONTROL_IDS:
        for j in main_judges:
            slope = jslopes[c].get(j)
            if slope is None or not slope > 0:
                bad.append((c, j, None if slope is None else round(slope, 4)))
    check("3a 6杯真变苦：每位主评委苦味斜率保持正向", not bad, str(bad[:4]))
    stable_bad = []
    for c in D.STABLE_IDS:
        for j in main_judges:
            slope = jslopes[c].get(j)
            if slope is not None and abs(slope) > 0.05:
                stable_bad.append((c, j, round(slope, 4)))
    check("3b 36杯等味样无苦味漂移", not stable_bad, str(stable_bad[:4]))

    # mid-campaign switcher J2 must also preserve direction despite ruler change
    j2_ok = all(jslopes[c]["J2"] > 0 for c in D.CONTROL_IDS)
    check("3c 中段换尺评委J2苦味方向仍为正", j2_ok)

    # ------------------------------------------------------------ 4. disconnected evidence stays undetermined
    und = all(E.contrast_status(fit, *p).startswith("undetermined")
              for p in D.ISLAND_PAIRS)
    check("4a 无共同标定杯的跨尺对名次保持未定", und)
    floating = [r for r in E.ranking(fit) if r["status"].startswith("undetermined")]
    floating_cups = {c for r in floating for c in r.get("cups", [])}
    check("4b 未定杯不产出伪造点估计/区间",
          all(fit["cups"][c]["q"] is None and fit["cups"][c]["se"] is None
              for c in floating_cups))
    # main component contrasts must remain fully determined
    check("4c 主连通分量内部对比全部可识别",
          all(E.contrast_status(fit, a, b) == "determined"
              for a in D.ANCHOR_IDS[:3] for b in D.ANCHOR_IDS[3:6]))

    # ------------------------------------------------------------ 5. bridge retest restores ordering
    bals_b = D.generate_ballots(truth, judges, order, sessions=40, seed=11, bridged=True)
    fit_b = E.fit(bals_b, anchors)
    det = all(E.contrast_status(fit_b, *p) == "determined"
              for p in D.ISLAND_PAIRS)
    check("5a 补测桥接杯后跨尺排序变为可识别", det)
    # ordering of the bridged pairs must match physical truth
    pair_ok = True
    for a, b in D.ISLAND_PAIRS:
        if truth[a]["flavor"] > truth[b]["flavor"]:
            pair_ok &= fit_b["cups"][a]["q"] > fit_b["cups"][b]["q"]
        else:
            pair_ok &= fit_b["cups"][a]["q"] < fit_b["cups"][b]["q"]
    check("5b 桥接后跨尺排序与真实等味样一致", pair_ok)
    err_b = max(abs(fit_b["cups"][c]["q"] - truth[c]["flavor"])
                for c in D.CUPS_ALL)
    check("5c 桥接后全量%d杯估值在0.05误差内" % D.CUPS, err_b < 0.05,
          "max err = %.4f" % err_b)
    # bitterness direction survives bridging
    jsl_b = fit_b["judge_bitterness_slopes"]
    check("5d 桥接后真变苦杯方向仍为正",
          all(jsl_b[c][j] > 0 for c in D.CONTROL_IDS for j in main_judges))
    # final promotion table is a single strict ordering
    rows = E.ranking(fit_b)
    check("5e 最终晋级表全部名次确定",
          all(r["status"] == "determined" for r in rows) and len(rows) == D.CUPS)

    # ------------------------------------------------------------ 7. counterfactual ruler equivalence
    # coffee physically untouched; regenerate the SAME campaign with every
    # main judge forced onto one ruler, then the other. Batch estimates must
    # agree within 0.05 and the shortlist order must not move.
    def gen_forced(force_scale, seed):
        rng = random.Random(seed)
        out = []
        def emit(jid, cid, rnd, scale):
            jb = judges[jid]
            lf = truth[cid]["flavor"] + jb["flavor_bias"] + rng.gauss(0, D.FLAVOR_NOISE)
            lb = D.bitterness_truth(truth, cid, rnd) + jb["bitter_bias"] + rng.gauss(0, D.BITTER_NOISE)
            out.append({"rnd": rnd, "judge": jid, "cup": cid, "scale": scale,
                        "flavor_tick": D.to_raw_tick(lf, scale),
                        "bitter_tick": D.to_raw_tick(lb, scale)})
        for _ in range(30):
            for rnd in range(D.ROUNDS):
                for jid in D.JUDGES_ALL[:D.MAIN_JUDGES]:
                    for cid in D.MAIN_CUPS:
                        emit(jid, cid, rnd, force_scale)
                for jid in D.JUDGES_ALL[D.MAIN_JUDGES:]:
                    for cid, sc in D.island_schedule(jid).items():
                        emit(jid, cid, rnd, sc)
        return out

    f5 = E.fit(gen_forced(D.S5, 5), anchors)
    f100 = E.fit(gen_forced(D.S100, 5), anchors)
    swap_err = max(abs(f5["cups"][c]["q"] - f100["cups"][c]["q"])
                   for c in D.MAIN_CUPS)
    check("7a 咖啡不动、整队换尺后批次估值差<0.05", swap_err < 0.05,
          "max diff = %.4f" % swap_err)
    check("7b 整队换尺前后入围次序一致",
          sorted(D.MAIN_CUPS, key=lambda c: -f5["cups"][c]["q"])
          == sorted(D.MAIN_CUPS, key=lambda c: -f100["cups"][c]["q"]))

    # ------------------------------------------------------------ 6. two-core replay performance
    t0 = time.perf_counter()
    rep = R.replay(ds, sessions=975, bridged=False, workers=2)
    wall = time.perf_counter() - t0
    check("6a 双核重放票数>=180万", rep["ballots"] >= 1_800_000,
          "%d tickets" % rep["ballots"])
    check("6b 重放总耗时<2秒", wall < 2.0, "%.3fs" % wall)
    rf = rep["fit"]
    rerr = max(abs(rf["cups"][c]["q"] - truth[c]["flavor"]) for c in D.MAIN_CUPS)
    check("6c 重放估值0.05误差内", rerr < 0.05, "%.4f" % rerr)
    r_order = sorted(D.MAIN_CUPS, key=lambda c: -rf["cups"][c]["q"])
    check("6d 重放入围次序不串位", r_order == true_order)
    check("6e 重放中孤岛对比仍为未定",
          all(E.contrast_status(rf, *p).startswith("undetermined")
              for p in D.ISLAND_PAIRS))

    print("\n%d passed, %d failed" % (len(PASS), len(FAIL)))
    if FAIL:
        sys.exit(1)


if __name__ == "__main__":
    main()

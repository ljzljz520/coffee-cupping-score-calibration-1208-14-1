"""Two-core replay benchmark.

The hot path never builds ballot dicts: each worker streams integer-tick
observations straight into packed-key sufficient-statistics dicts, then the
main process merges them and hands them to the exact same engine used by the
interactive dataset. Wall time includes generation, aggregation, merge and
the full flavor/bitterness fit.
"""
from __future__ import annotations

import multiprocessing as mp
import random
import time
from collections import defaultdict

from . import data as D
from . import engine as E

POOL_SIZE = 1 << 17


def _precompute(rng):
    pool = [rng.gauss(0.0, 1.0) for _ in range(POOL_SIZE)]
    return pool


def _worker(cfg):
    (s_lo, s_hi, seed, bridged, truth_flavor, bitter_base, bitter_drift,
     fbias, bbias, sched, island_sched, island_cups, order_cups) = cfg

    rng = random.Random(seed)
    gauss = _precompute(rng)
    gi = 0
    rounds = D.ROUNDS + 1 if bridged else D.ROUNDS

    # packed-key dicts (see key layouts in merge_stats)
    f_cnt, f_sum = {}, {}
    b_cnt, b_sum = {}, {}
    contexts, edges = {}, set()
    n_ballots = 0

    def gauss_next():
        nonlocal gi
        z = gauss[gi]
        gi = (gi + 1) & (POOL_SIZE - 1)
        return z

    for _s in range(s_lo, s_hi):
        for rnd in range(rounds):
            # ---- main judges
            for j in range(D.MAIN_JUDGES):
                jid = j + 1
                if rnd >= D.ROUNDS and not bridged:
                    continue
                if rnd == D.ROUNDS:
                    scale = D.flavor_scale(f"J{jid}", D.ROUNDS - 1, bridged)
                    cups = order_cups
                else:
                    scale = sched[jid][rnd]
                    cups = order_cups
                for ci in cups:
                    cid = ci + 1
                    if cid in island_cups:
                        continue
                    lat_f = (truth_flavor[ci] + fbias[j]
                             + D.FLAVOR_NOISE * gauss_next())
                    lat_b = (bitter_base[ci] + bitter_drift[ci] * min(rnd, D.ROUNDS - 1)
                             + bbias[j] + D.BITTER_NOISE * gauss_next())
                    ft = D.to_raw_tick(lat_f, scale)
                    bt = D.to_raw_tick(lat_b, scale)
                    sflag = 0 if scale == D.S5 else 1
                    fk = (jid << 8) | (cid << 1) | sflag
                    f_cnt[fk] = f_cnt.get(fk, 0) + 1
                    f_sum[fk] = f_sum.get(fk, 0) + ft
                    bk = (((jid << 7) | cid) << 4 | rnd) << 1 | sflag
                    b_cnt[bk] = b_cnt.get(bk, 0) + 1
                    b_sum[bk] = b_sum.get(bk, 0) + bt
                    ctx = (jid << 4) | sflag
                    s = contexts.get(ctx)
                    if s is None:
                        contexts[ctx] = {cid}
                    else:
                        s.add(cid)
                    edges.add((jid, cid))
                    n_ballots += 1
            # ---- island judges (J9=idx8, J10=idx9)
            for j in (D.MAIN_JUDGES, D.MAIN_JUDGES + 1):
                jid = j + 1
                if rnd >= D.ROUNDS:
                    if not bridged:
                        continue
                    pair = D.ISLAND_JUDGE_OF[f"J{jid}"]
                    tasks = [(c, island_sched[jid][c]) for c in pair]
                    for c in D.ANCHOR_IDS[:2]:
                        tasks.append((c, D.S5))
                        tasks.append((c, D.S100))
                else:
                    pair = D.ISLAND_JUDGE_OF[f"J{jid}"]
                    tasks = [(c, island_sched[jid][c]) for c in pair]
                for cstr, scale in tasks:
                    ci = int(cstr[1:]) - 1
                    cid = ci + 1
                    lat_f = (truth_flavor[ci] + fbias[j]
                             + D.FLAVOR_NOISE * gauss_next())
                    lat_b = (bitter_base[ci] + bitter_drift[ci] * min(rnd, D.ROUNDS - 1)
                             + bbias[j] + D.BITTER_NOISE * gauss_next())
                    ft = D.to_raw_tick(lat_f, scale)
                    bt = D.to_raw_tick(lat_b, scale)
                    sflag = 0 if scale == D.S5 else 1
                    fk = (jid << 8) | (cid << 1) | sflag
                    f_cnt[fk] = f_cnt.get(fk, 0) + 1
                    f_sum[fk] = f_sum.get(fk, 0) + ft
                    bk = (((jid << 7) | cid) << 4 | rnd) << 1 | sflag
                    b_cnt[bk] = b_cnt.get(bk, 0) + 1
                    b_sum[bk] = b_sum.get(bk, 0) + bt
                    ctx = (jid << 4) | sflag
                    s = contexts.get(ctx)
                    if s is None:
                        contexts[ctx] = {cid}
                    else:
                        s.add(cid)
                    edges.add((jid, cid))
                    n_ballots += 1

    return f_cnt, f_sum, b_cnt, b_sum, contexts, edges, n_ballots


def merge_stats(parts):
    f_cnt, f_sum, b_cnt, b_sum = {}, {}, {}, {}
    contexts, edges = {}, set()
    total = 0
    for fc, fs, bc, bs, ctx, ed, n in parts:
        for k, v in fc.items():
            f_cnt[k] = f_cnt.get(k, 0) + v
        for k, v in fs.items():
            f_sum[k] = f_sum.get(k, 0) + v
        for k, v in bc.items():
            b_cnt[k] = b_cnt.get(k, 0) + v
        for k, v in bs.items():
            b_sum[k] = b_sum.get(k, 0) + v
        for k, v in ctx.items():
            contexts.setdefault(k, set()).update(v)
        edges.update(ed)
        total += n

    def unpack_f(k):
        sflag = k & 1
        cid = (k >> 1) & 0x7F
        jid = k >> 8
        return f"J{jid}", f"C{cid:02d}", D.S5 if sflag == 0 else D.S100

    def unpack_b(k):
        sflag = k & 1
        rnd = (k >> 1) & 0xF
        cid = (k >> 5) & 0x7F
        jid = k >> 12
        return f"J{jid}", f"C{cid:02d}", D.S5 if sflag == 0 else D.S100, rnd
    agg = {
        "f_cnt": {unpack_f(k): v for k, v in f_cnt.items()},
        "f_sum": {unpack_f(k): float(v) for k, v in f_sum.items()},
        "b_cnt": {unpack_b(k): v for k, v in b_cnt.items()},
        "b_sum": {unpack_b(k): float(v) for k, v in b_sum.items()},
        "context": {(f"J{(k >> 4)}", D.S5 if (k & 1) == 0 else D.S100):
                    {f"C{c:02d}" for c in v} for k, v in contexts.items()},
        "edges": {(f"J{j}", f"C{c:02d}") for j, c in edges},
    }
    return agg, total


def _bitterness_from_agg(agg, comp_judges, slope, offset):
    grp = defaultdict(lambda: [0.0, 0])
    jgrp = defaultdict(lambda: [0.0, 0])
    for (j, c, s, r), n in agg["b_cnt"].items():
        if r >= D.ROUNDS or j not in comp_judges:
            continue
        raw_sum = agg["b_sum"][(j, c, s, r)]
        if s not in slope or (j, s) not in offset:
            x_sum = n * D.raw_tick_to_canonical(raw_sum / n, s)
        else:
            x_sum = n * ((raw_sum / n - offset[(j, s)]) / slope[s])
        grp[(c, r)][0] += x_sum
        grp[(c, r)][1] += n
        jgrp[(j, c, r)][0] += x_sum
        jgrp[(j, c, r)][1] += n
    cup_rounds = {k: v[0] / v[1] for k, v in grp.items()}
    judge_rounds = {k: v[0] / v[1] for k, v in jgrp.items()}
    slopes, judge_slopes = {}, defaultdict(dict)
    for c in {k[0] for k in cup_rounds}:
        xs = [r for r in range(D.ROUNDS) if (c, r) in cup_rounds]
        if len(xs) >= 2:
            slopes[c] = E._ols_slope(xs, [cup_rounds[(c, r)] for r in xs])
    pairs = defaultdict(list)
    for (j, c, r), v in judge_rounds.items():
        pairs[(j, c)].append((r, v))
    for (j, c), pts in pairs.items():
        pts.sort()
        if len(pts) >= 2:
            judge_slopes[c][j] = E._ols_slope(
                [p[0] for p in pts], [p[1] for p in pts])
    return cup_rounds, slopes, dict(judge_slopes)


def _fit_from_agg(agg, anchor_values):
    """Mirror engine.fit but skip re-aggregation of the packed replay stream."""
    comps = E.components(agg)
    id_dsu = E.identifiable_cup_graph(agg)
    result = {
        "cups": {}, "anchored_components": set(),
        "component_of": {}, "identifiable_root": id_dsu,
        "ruler": {}, "sigma2": {},
    }
    cup_rounds, slopes, jslopes = {}, {}, {}
    for comp in comps:
        slope, offset, anchored = E.calibrate_component(comp, agg, anchor_values)
        root = comp["cups"][0]
        for c in comp["cups"]:
            result["component_of"][c] = root
            if anchored:
                result["anchored_components"].add(root)
        if anchored:
            obs = E.convert_flavor(agg, slope, offset,
                                   set(comp["judges"]), set(comp["cups"]))
            q_hat, se, _b, sigma2 = E.fit_flavor_component(
                comp, obs, anchor_values, True)
            result["ruler"][root] = {"slope": slope, "offset": offset}
            result["sigma2"][root] = sigma2
            for c, q in q_hat.items():
                result["cups"][c] = {"q": q, "se": se.get(c, 0.0),
                                     "anchored": True}
        else:
            for c in comp["cups"]:
                result["cups"][c] = {"q": None, "se": None,
                                     "anchored": False}
        cr, sl, jsl = _bitterness_from_agg(
            agg, set(comp["judges"]), slope if anchored else {},
            offset if anchored else {})
        cup_rounds.update(cr)
        slopes.update(sl)
        for c, d in jsl.items():
            jslopes.setdefault(c, {}).update(d)
    result["bitterness_rounds"] = cup_rounds
    result["bitterness_slopes"] = slopes
    result["judge_bitterness_slopes"] = jslopes
    result["agg"] = agg
    return result


def replay(dataset, sessions, bridged=False, workers=2):
    """Stream `sessions` full campaigns on two cores; return fit + timings."""
    truth = dataset["truth"]
    judges = dataset["judges"]
    t_start = time.perf_counter()

    truth_flavor = [truth[f"C{i+1:02d}"]["flavor"] for i in range(D.CUPS)]
    bitter_base = [truth[f"C{i+1:02d}"]["bitter_base"] for i in range(D.CUPS)]
    bitter_drift = [truth[f"C{i+1:02d}"]["bitter_drift"] for i in range(D.CUPS)]
    fbias = [judges[f"J{j+1}"]["flavor_bias"] for j in range(D.JUDGE_COUNT)]
    bbias = [judges[f"J{j+1}"]["bitter_bias"] for j in range(D.JUDGE_COUNT)]
    sched = {j: [D.flavor_scale(f"J{j}", r, bridged) for r in range(D.ROUNDS)]
             for j in range(1, D.MAIN_JUDGES + 1)}
    island_sched = {j: D.island_schedule(f"J{j}")
                    for j in (D.MAIN_JUDGES + 1, D.MAIN_JUDGES + 2)}
    island_cups = {int(c[1:]) for c in D.ISLAND_CUPS}
    order_cups = [int(c[1:]) - 1 for c in dataset["order"][0]]

    chunk = sessions // workers
    spans = [(i * chunk, (i + 1) * chunk if i < workers - 1 else sessions)
             for i in range(workers)]
    cfgs = [(lo, hi, dataset["seed"] + 100 + i, bridged,
             truth_flavor, bitter_base, bitter_drift, fbias, bbias,
             sched, island_sched, island_cups, order_cups)
            for i, (lo, hi) in enumerate(spans)]

    t0 = time.perf_counter()
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        parts = pool.map(_worker, cfgs)
    t_gen = time.perf_counter() - t0

    t0 = time.perf_counter()
    agg, total = merge_stats(parts)
    t_merge = time.perf_counter() - t0

    anchor_values = {c: truth[c]["flavor"] for c in D.ANCHOR_IDS}
    t0 = time.perf_counter()
    fit = _fit_from_agg(agg, anchor_values)
    t_fit = time.perf_counter() - t0

    return {
        "fit": fit,
        "ballots": total,
        "wall": time.perf_counter() - t_start,
        "gen_s": t_gen, "merge_s": t_merge, "fit_s": t_fit,
        "workers": workers,
    }

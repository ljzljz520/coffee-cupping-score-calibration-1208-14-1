"""Estimation engine: ruler calibration, connected-evidence model, identifiability.

Two-stage model on each connected component of the judge-cup ballot graph:

Stage 1 (ruler calibration, only where anchor cups exist):
    raw_tick = a_s * latent + g_{j,s} + noise
with anchor latent values known from independent blind calibration. The slope
a_s is found by within-judge centered OLS; g_{j,s} is a judge x ruler offset.

Stage 2 (canonical additive model):
    converted = q_cup + b_judge + noise
Anchor cups have q hard-pinned to their blind-calibration value; everything
else is solved from the normal equations of the component.

Contrasts whose evidence is not connected (no shared judge-ruler context, or
no anchor in the component) are returned as undetermined with no fabricated
point estimate or confidence interval.
"""
from __future__ import annotations

import math
from collections import defaultdict

from .data import (ANCHOR_IDS, CUPS_ALL, JUDGES_ALL, ROUNDS, S5, S100,
                   raw_tick_to_canonical)


# ---------------------------------------------------------------- union-find
class DSU:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != x:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ---------------------------------------------------------------- small linalg
def solve_linear(a, b):
    """Gaussian elimination with partial pivoting; a is n x n, b length n."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("singular system")
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= pv
        for r in range(n):
            if r == col:
                continue
            f = m[r][col]
            if f:
                for j in range(col, n + 1):
                    m[r][j] -= f * m[col][j]
    return [m[i][n] for i in range(n)]


def invert_matrix(a):
    n = len(a)
    inv = [[0.0] * n for _ in range(n)]
    for k in range(n):
        e = [1.0 if i == k else 0.0 for i in range(n)]
        col = solve_linear([row[:] for row in a], e)
        for i in range(n):
            inv[i][k] = col[i]
    return inv


# ---------------------------------------------------------------- aggregation
def aggregate(ballots):
    """Sufficient statistics over the full ballot stream.

    flavor sums are pooled across rounds (flavor is a fixed cup property);
    bitterness sums are kept per round. Everything stays in raw ticks until
    the calibrated ruler parameters are known.
    """
    f_cnt = defaultdict(int)                    # (judge, cup, scale)
    f_sum = defaultdict(float)
    b_cnt = defaultdict(int)                    # (judge, cup, scale, rnd)
    b_sum = defaultdict(float)
    edges = set()                               # judge-cup graph edges
    context = defaultdict(set)                  # (judge, scale) -> cups
    for bal in ballots:
        j, c, s, r = bal["judge"], bal["cup"], bal["scale"], bal["rnd"]
        k = (j, c, s)
        f_cnt[k] += 1
        f_sum[k] += bal["flavor_tick"]
        bk = (j, c, s, r)
        b_cnt[bk] += 1
        b_sum[bk] += bal["bitter_tick"]
        edges.add((j, c))
        context[(j, s)].add(c)
    return {
        "f_cnt": f_cnt, "f_sum": f_sum,
        "b_cnt": b_cnt, "b_sum": b_sum,
        "edges": edges, "context": context,
    }


def components(agg):
    dsu = DSU(JUDGES_ALL + CUPS_ALL)
    for j, c in agg["edges"]:
        dsu.union(j, c)
    groups = defaultdict(lambda: {"judges": [], "cups": []})
    for j in JUDGES_ALL:
        groups[dsu.find(j)]["judges"].append(j)
    for c in CUPS_ALL:
        groups[dsu.find(c)]["cups"].append(c)
    return list(groups.values())


def identifiable_cup_graph(agg):
    """Two cups are contrast-identifiable if they share a judge-ruler context."""
    dsu = DSU(CUPS_ALL)
    for cups in agg["context"].values():
        cups = list(cups)
        for c in cups[1:]:
            dsu.union(cups[0], c)
    return dsu


# ---------------------------------------------------------------- calibration
RULER_GEOMETRY = {
    # raw tick = geo_slope * canonical + geo_intercept
    S5: (1.0 / 0.25, -1.0 / 0.25),       # (x - 1)/0.25
    S100: (25.0, -25.0),                 # 25*(x - 1)
}


def calibrate_component(comp, agg, anchor_values):
    """Return (slope[scale], offset[(judge,scale)], has_anchor).

    Ruler geometry (raw = A_s * x + d_s) is fixed by the instrument; the data
    only estimates a small multiplicative calibration factor around it plus a
    judge x ruler intercept. With centering at zero, slope and intercepts are
    orthogonal in the normal equations, so each ruler is identified even when
    a judge only ever uses that one ruler.
    """
    judges, cups = set(comp["judges"]), set(comp["cups"])
    anchors = [c for c in ANCHOR_IDS if c in cups]
    if not anchors:
        return {}, {}, False

    slope, offset = {}, {}
    by_scale = defaultdict(list)       # s -> list of (q, ybar, n, j)
    for (j, c, s), n in agg["f_cnt"].items():
        if j not in judges or c not in anchors:
            continue
        by_scale[s].append((anchor_values[c],
                            agg["f_sum"][(j, c, s)] / n, n, j))

    for s, obs in by_scale.items():
        geo_a, geo_d = RULER_GEOMETRY[s]
        # center on the physical anchor mean so the intercept is free
        q_bar = sum(n * q for q, _, n, _ in obs) / sum(n for _, _, n, _ in obs)
        groups = sorted({j for _, _, _, j in obs})
        g_idx = {j: k for k, j in enumerate(groups)}
        p = 1 + len(groups)
        ata = [[0.0] * p for _ in range(p)]
        atb = [0.0] * p
        for q, y, n, j in obs:
            geo_y = geo_a * q + geo_d
            cols = [0, 1 + g_idx[j]]
            vals = [q - q_bar, 1.0]
            for ci, vi in zip(cols, vals):
                atb[ci] += n * vi * (y - geo_y)
                for cj, vj in zip(cols, vals):
                    ata[ci][cj] += n * vi * vj
        sol = solve_linear(ata, atb)
        slope[s] = geo_a + sol[0]
        for j, k in g_idx.items():
            offset[(j, s)] = geo_d + sol[1 + k] - sol[0] * q_bar
    return slope, offset, True


def convert_flavor(agg, slope, offset, judges=None, cups=None):
    """Pooled converted flavor observations per (judge, cup): (n, mean_x)."""
    pooled = defaultdict(lambda: [0.0, 0])     # (j,c) -> sum_x, n
    for (j, c, s), n in agg["f_cnt"].items():
        if (judges is not None and j not in judges) or \
           (cups is not None and c not in cups):
            continue
        if (j, s) not in offset:
            # this judge-ruler combination has no anchor calibration in the
            # component; converting it would fabricate an intercept, so the
            # evidence is excluded rather than linearly guessed away
            continue
        a = slope[s]
        g = offset[(j, s)]
        mean_raw = agg["f_sum"][(j, c, s)] / n
        mean_x = (mean_raw - g) / a
        pooled[(j, c)][0] += mean_x * n
        pooled[(j, c)][1] += n
    return {k: (v[1], v[0] / v[1]) for k, v in pooled.items()}


def fit_flavor_component(comp, obs, anchor_values, anchored):
    """Solve q_cup + b_judge = converted mean; anchor q pinned when present."""
    judges = comp["judges"]
    cups = comp["cups"]
    free_cups = [c for c in cups if not (anchored and c in ANCHOR_IDS)]
    # unknown layout: free cup q's first, then judge b's
    cup_idx = {c: i for i, c in enumerate(free_cups)}
    jdg_idx = {j: len(free_cups) + i for i, j in enumerate(judges)}
    n_unk = len(free_cups) + len(judges)
    ata = [[0.0] * n_unk for _ in range(n_unk)]
    atb = [0.0] * n_unk
    resid_ss, resid_n = 0.0, 0
    for (j, c), (n, x) in obs.items():
        if j not in jdg_idx or c not in cups:
            continue
        idx = [jdg_idx[j]]
        rhs = x
        if anchored and c in ANCHOR_IDS:
            rhs -= anchor_values[c]
        else:
            if c not in cup_idx:
                continue
            idx = [cup_idx[c]] + idx
        w = n
        for ii in idx:
            atb[ii] += w * rhs
            for jj in idx:
                ata[ii][jj] += w
        pred = rhs
        resid_ss += w * (x - pred) ** 2
        resid_n += 1
    try:
        sol = solve_linear(ata, atb)
        cov = invert_matrix(ata)
    except ValueError:
        sol = [float("nan")] * n_unk
        cov = [[float("nan")] * n_unk for _ in range(n_unk)]
    q_hat, se = {}, {}
    for c in cups:
        if anchored and c in ANCHOR_IDS:
            q_hat[c] = anchor_values[c]
            se[c] = 0.0
        elif c in cup_idx:
            i = cup_idx[c]
            q_hat[c] = sol[i]
            v = cov[i][i]
            se[c] = math.sqrt(max(v, 0.0)) if v == v else float("nan")
    b_hat = {j: sol[jdg_idx[j]] for j in judges}
    dof = max(resid_n - n_unk, 1)
    sigma2 = resid_ss / dof if resid_n else 0.0
    return q_hat, se, b_hat, sigma2


# ---------------------------------------------------------------- bitterness
def fit_bitterness(ballots, slope, offset, comp_judges):
    """Per-cup round means and per-judge round slopes in canonical units."""
    # mean converted bitterness per (cup, rnd) and per (judge, cup, rnd)
    grp = defaultdict(lambda: [0.0, 0])
    jgrp = defaultdict(lambda: [0.0, 0])
    for bal in ballots:
        j, c, s, r = bal["judge"], bal["cup"], bal["scale"], bal["rnd"]
        if r >= ROUNDS:
            continue
        if j not in comp_judges:
            continue
        if s not in slope or (j, s) not in offset:
            # unanchored component: within-ruler comparisons only; convert with
            # nominal instrument geometry so direction (slope sign) is readable
            x = raw_tick_to_canonical(bal["bitter_tick"], s)
        else:
            x = (bal["bitter_tick"] - offset[(j, s)]) / slope[s]
        grp[(c, r)][0] += x
        grp[(c, r)][1] += 1
        jgrp[(j, c, r)][0] += x
        jgrp[(j, c, r)][1] += 1
    cup_rounds = {k: v[0] / v[1] for k, v in grp.items()}
    judge_rounds = {k: v[0] / v[1] for k, v in jgrp.items()}

    slopes, judge_slopes = {}, defaultdict(dict)
    for c in {k[0] for k in cup_rounds}:
        xs = [r for r in range(ROUNDS) if (c, r) in cup_rounds]
        if len(xs) >= 2:
            ys = [cup_rounds[(c, r)] for r in xs]
            slopes[c] = _ols_slope(xs, ys)
    pairs = defaultdict(list)
    for (j, c, r), v in judge_rounds.items():
        pairs[(j, c)].append((r, v))
    for (j, c), pts in pairs.items():
        pts.sort()
        if len(pts) >= 2:
            judge_slopes[c][j] = _ols_slope([p[0] for p in pts],
                                            [p[1] for p in pts])
    return cup_rounds, slopes, dict(judge_slopes)


def _ols_slope(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


# ---------------------------------------------------------------- full fit
def fit(ballots, anchor_values):
    agg = aggregate(ballots)
    comps = components(agg)
    id_dsu = identifiable_cup_graph(agg)

    result = {
        "cups": {}, "anchored_components": set(),
        "component_of": {}, "identifiable_root": id_dsu,
        "ruler": {}, "sigma2": {},
    }
    bitter_parts = []
    for comp in comps:
        slope, offset, anchored = calibrate_component(comp, agg, anchor_values)
        cid_root = comp["cups"][0]
        for c in comp["cups"]:
            result["component_of"][c] = cid_root
            if anchored:
                result["anchored_components"].add(cid_root)
        if anchored:
            obs = convert_flavor(agg, slope, offset,
                                 set(comp["judges"]), set(comp["cups"]))
            q_hat, se, b_hat, sigma2 = fit_flavor_component(
                comp, obs, anchor_values, True)
            result["ruler"][cid_root] = {"slope": slope, "offset": offset}
            result["sigma2"][cid_root] = sigma2
            for c, q in q_hat.items():
                result["cups"][c] = {"q": q, "se": se.get(c, 0.0),
                                     "anchored": True}
            cup_rounds, slopes, jslopes = fit_bitterness(
                ballots, slope, offset, set(comp["judges"]))
            bitter_parts.append((cup_rounds, slopes, jslopes))
        else:
            # no calibration cups: report within-context contrasts only;
            # absolute q and cross-ruler contrasts stay undetermined
            for c in comp["cups"]:
                result["cups"][c] = {"q": None, "se": None,
                                     "anchored": False}
            cup_rounds, slopes, jslopes = fit_bitterness(
                ballots, {}, {}, set(comp["judges"]))
            bitter_parts.append((cup_rounds, slopes, jslopes))

    cup_rounds, slopes, jslopes = {}, {}, {}
    for cr, sl, jsl in bitter_parts:
        cup_rounds.update(cr)
        slopes.update(sl)
        for c, d in jsl.items():
            jslopes.setdefault(c, {}).update(d)
    result["bitterness_rounds"] = cup_rounds
    result["bitterness_slopes"] = slopes
    result["judge_bitterness_slopes"] = jslopes
    result["agg"] = agg
    return result


def contrast_status(result, c1, c2):
    """'determined' or the reason a cross-cup contrast is not identifiable."""
    r1 = result["component_of"].get(c1)
    r2 = result["component_of"].get(c2)
    if r1 != r2:
        return "undetermined:disconnected"
    if r1 not in result["anchored_components"]:
        if result["identifiable_root"].find(c1) != \
                result["identifiable_root"].find(c2):
            return "undetermined:no-shared-ruler-context"
    return "determined"


def ranking(result):
    """Flavor shortlist; undetermined contrasts break strict ordering."""
    anchored = [c for c, v in result["cups"].items() if v["q"] is not None]
    anchored.sort(key=lambda c: -result["cups"][c]["q"])
    floating = [c for c, v in result["cups"].items() if v["q"] is None]
    rows = []
    for rank, c in enumerate(anchored, 1):
        rows.append({"rank": rank, "cup": c,
                     "q": result["cups"][c]["q"],
                     "se": result["cups"][c]["se"], "status": "determined"})
    # group floating cups by identifiable-context clusters
    seen = set()
    for c in floating:
        root = result["identifiable_root"].find(c)
        if root in seen:
            continue
        seen.add(root)
        cluster = [x for x in floating
                   if result["identifiable_root"].find(x) == root]
        rows.append({"rank": None, "cups": sorted(cluster),
                     "q": None, "se": None,
                     "status": "undetermined:no-bridge"})
    return rows
